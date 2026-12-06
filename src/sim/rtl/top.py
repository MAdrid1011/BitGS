from __future__ import annotations

import math
from typing import Sequence

from ..functional import (
    CameraModel,
    LayeredPlanarMemory,
    covariance_3d,
    eval_sh_basis_deg3,
    fp32_bits,
    project_cov3_to_cov2,
    projection_jacobian,
    to_fp32,
)
from ..variants import Variant
from ..workload import WorkloadBatch
from .cbru import CrossChannelBitRenderingUnit
from .dblu import DynamicBitLevelLoadingUnit
from .ppu import ProgressiveProjectionUnit
from .qisu import QuantizedIntervalSortingUnit
from .records import HardwareResult
from .spec import HardwareSpec


class BitGSTop:
    """Unified BitGS top-level architecture combining cycle simulation and closed-loop 5-stage execution."""

    def __init__(self, spec: HardwareSpec | None = None) -> None:
        self.spec = spec or HardwareSpec.load()
        self.ppu = ProgressiveProjectionUnit(self.spec.ppu)
        self.qisu = QuantizedIntervalSortingUnit(self.spec.qisu)
        self.dblu = DynamicBitLevelLoadingUnit(self.spec.dblu, self.spec.dram, self.spec.clock_hz)
        self.cbru = CrossChannelBitRenderingUnit(self.spec.cbru)

    def evaluate(self, workload: WorkloadBatch, variant: Variant) -> HardwareResult:
        if variant.backend != "asic":
            raise ValueError(f"hardware simulator cannot execute {variant.backend} variant")
        coordinated_early_stop = variant.dynamic_loading and variant.bit_rendering
        modules = {
            "ppu": self.ppu.evaluate(
                workload,
                variant.dynamic_loading,
                coordinated_early_stop,
            ),
            "qisu": self.qisu.evaluate(workload, variant.dynamic_loading),
            "dblu": self.dblu.evaluate(
                workload,
                variant.dynamic_loading,
                coordinated_early_stop,
            ),
            "cbru": self.cbru.evaluate(
                workload,
                variant.bit_rendering,
                coordinated_early_stop,
            ),
        }
        module_lists = [result.service_cycles for result in modules.values()]
        throughput_cycles = [max(col) for col in zip(*module_lists, strict=True)]
        latency_cycles = [sum(col) for col in zip(*module_lists, strict=True)]
        counters: dict[str, list[int] | list[float]] = {}
        for result in modules.values():
            counters.update(result.counters)
        return HardwareResult(
            throughput_cycles=throughput_cycles,
            latency_cycles=latency_cycles,
            module_cycles={name: result.service_cycles for name, result in modules.items()},
            counters=counters,
        )

    def execute_frame(
        self,
        positions: Sequence[tuple[float, float, float]],
        scales: Sequence[tuple[float, float, float]],
        rotations: Sequence[tuple[float, float, float, float]],
        opacities: Sequence[float],
        sh_coeffs: Sequence[Sequence[float]],
        *,
        camera: CameraModel | None = None,
        tile_coord: tuple[int, int] | None = None,
        tile_size: int = 16,
    ) -> dict[str, object]:
        """Run unified closed-loop Stage 1 (GTU) -> Stage 2 (PPU) -> Stage 3 (QISU) -> Stage 4/5 (DBLU<->CBRU)."""
        camera = camera or CameraModel(width=128, height=128, fx=180.0, fy=180.0, cx=64.0, cy=64.0)
        self.ppu.pru_feedback_updates = 0
        self.dblu.reset_runtime_state()

        # Stage 1: GTU — Morton grouping, parameter-domain transforms, planar DRAM layout
        transformed = self.ppu.gtu.transform(positions, scales, rotations, opacities, sh_coeffs)
        planar_mem = LayeredPlanarMemory(transformed)

        # Stage 2: PPU — CoPU/PRU incremental progressive projection + elastic scheduling + visibility compaction
        ppu_out = self.ppu.execute_progressive_projection(
            transformed, camera=camera, planar_mem=planar_mem, tile_size=tile_size
        )
        all_records = ppu_out["records"]

        # Select target tile (default: tile with highest visible Gaussian overlap)
        tiles_x = (camera.width + tile_size - 1) // tile_size
        tiles_y = (camera.height + tile_size - 1) // tile_size
        tile_buckets: dict[tuple[int, int], list] = {}
        for rec in all_records:
            tmin_x, tmax_x, tmin_y, tmax_y = rec.tile_bounds
            for ty in range(max(0, tmin_y), min(tiles_y - 1, tmax_y) + 1):
                for tx in range(max(0, tmin_x), min(tiles_x - 1, tmax_x) + 1):
                    tile_buckets.setdefault((tx, ty), []).append(rec)

        if tile_coord is None:
            if not tile_buckets:
                raise AssertionError("no visible Gaussians intersected any screen tile")
            tile_coord = max(tile_buckets, key=lambda k: len(tile_buckets[k]))
        tile_records = tile_buckets.get(tile_coord, [])

        # Stage 3: QISU — monotonic depth-interval min-heap using [z +/- ||r||_1 R] with live PPU.PRU callbacks
        qisu_out = self.qisu.sort_projection_records(tile_records, self.ppu, planar_mem, camera)
        ordered_records = qisu_out["ordered_records"]
        qisu_pru_callbacks = self.ppu.pru_feedback_updates

        # Stage 4 <-> Stage 5: closed-loop DBLU <-> CBRU <-> PRU over the sorted tile stream
        tx, ty = tile_coord
        cbru_out = self.cbru.execute_tile_closed_loop(
            ordered_records=ordered_records,
            tile_x=tx,
            tile_y=ty,
            planar_mem=planar_mem,
            ppu=self.ppu,
            dblu=self.dblu,
            camera=camera,
            tile_size=tile_size,
        )
        dblu_pru_callbacks = self.ppu.pru_feedback_updates - qisu_pru_callbacks

        # Independent monolithic full-precision (layer-4) FP32 reference rasterization of the same tile
        max_l = self.spec.ppu.refinement_layers
        ref_records = []
        for rec in tile_records:
            gid = rec.gaussian_id
            p4 = transformed.position.reconstruct_gaussian(gid, max_l)
            cam4 = camera.world_to_camera((p4[0], p4[1], p4[2]))
            d4 = max(0.25, cam4[2])
            sx4 = camera.fx * (cam4[0] / d4) + camera.cx
            sy4 = camera.fy * (cam4[1] / d4) + camera.cy
            c3 = covariance_3d(transformed.decode_scale(gid, max_l), transformed.decode_rotation(gid, max_l))
            c2 = project_cov3_to_cov2(projection_jacobian(cam4, camera), camera.rot, c3)
            a, b, c = c2[0] + 0.3, c2[1], c2[2] + 0.3
            det = max(1e-8, a * c - b * b)
            inv_cov2 = (c / det, -b / det, a / det)
            op4 = transformed.decode_opacity(gid, max_l)
            rgb4 = transformed.decode_sh_rgb(gid, max_l, eval_sh_basis_deg3(cam4))
            ref_records.append((d4, gid, sx4, sy4, inv_cov2, op4, rgb4))
        ref_records.sort(key=lambda item: (item[0], item[1]))

        # Verify exact front-to-back order match between QISU and full-FP32 sort
        qisu_order_match = [r.gaussian_id for r in ordered_records] == [item[1] for item in ref_records]
        if not qisu_order_match:
            raise AssertionError("Stage 3 QISU order diverged from full-FP32 front-to-back sort")

        # Monolithic FP32 tile rasterization
        x0 = tx * tile_size
        y0 = ty * tile_size
        ref_rgb = [[0.0, 0.0, 0.0] for _ in range(tile_size * tile_size)]
        ref_t = [1.0] * (tile_size * tile_size)
        for _, _, sx4, sy4, (ia, ib, ic), op4, rgb4 in ref_records:
            for ly in range(tile_size):
                py = y0 + ly + 0.5
                dy = py - sy4
                for lx in range(tile_size):
                    pidx = ly * tile_size + lx
                    t_cur = ref_t[pidx]
                    if t_cur < 1e-4:
                        continue
                    px = x0 + lx + 0.5
                    dx = px - sx4
                    m2 = ia * dx * dx + 2.0 * ib * dx * dy + ic * dy * dy
                    if m2 > 18.0:
                        continue
                    alpha = min(0.99, op4 * math.exp(-0.5 * m2))
                    if alpha < (1.0 / 255.0):
                        continue
                    w = to_fp32(t_cur * alpha)
                    for ch in range(3):
                        ref_rgb[pidx][ch] = to_fp32(float(ref_rgb[pidx][ch]) + float(w) * float(rgb4[ch]))
                    ref_t[pidx] = to_fp32(t_cur * (1.0 - alpha))

        bitgs_rgb = cbru_out["pixel_rgb"]
        bitgs_t = cbru_out["pixel_transmittance"]
        rgb_bit_mismatches = sum(
            1
            for p in range(tile_size * tile_size)
            for ch in range(3)
            if fp32_bits(bitgs_rgb[p][ch]) != fp32_bits(ref_rgb[p][ch])
        )
        t_bit_mismatches = sum(
            1
            for p in range(tile_size * tile_size)
            if fp32_bits(bitgs_t[p]) != fp32_bits(ref_t[p])
        )
        if rgb_bit_mismatches != 0 or t_bit_mismatches != 0:
            raise AssertionError(
                f"Closed-loop BitGS tile diverged from full-FP32 reference: "
                f"rgb_bit_mismatches={rgb_bit_mismatches}, t_bit_mismatches={t_bit_mismatches}"
            )

        return {
            "tile": tile_coord,
            "tile_gaussians": len(tile_records),
            "qisu_order_match": qisu_order_match,
            "rgb_fp32_bit_mismatches": rgb_bit_mismatches,
            "transmittance_fp32_bit_mismatches": t_bit_mismatches,
            "planar_dram_initial_reads": planar_mem.initial_reads,
            "planar_dram_refinement_reads": planar_mem.refinement_reads,
            "stage1_gtu": {
                "gaussians": transformed.count,
                "sh_basis_count": transformed.sh_basis_count,
                "initial_effective_bits": self.ppu.gtu.codec.initial_effective_bits,
                "refinement_effective_bits_per_layer": self.ppu.gtu.codec.refinement_effective_bits_per_layer,
            },
            "stage2_ppu": {
                "visible_records": ppu_out["visible_records"],
                "culled_gaussians": ppu_out["culled_gaussians"],
                "released_groups": ppu_out["released_groups"],
                "exact_tile_bound_mismatches": ppu_out["exact_tile_bound_mismatches"],
                "copu_assists": ppu_out["copu_assists"],
                "microprogram_batches": ppu_out["microprogram_batches"],
                "pru_callbacks_from_qisu": qisu_pru_callbacks,
                "pru_callbacks_from_dblu": dblu_pru_callbacks,
            },
            "stage3_qisu": {
                "tile_gaussians": len(tile_records),
                "refinement_requests": qisu_out["refinement_requests"],
                "sift_down_steps": qisu_out["sift_down_steps"],
                "fifo_flushes": qisu_out["fifo_flushes"],
            },
            "stage4_dblu": {
                "rf_cam_hits": self.dblu.rf_cam_hits,
                "rf_cam_misses": self.dblu.rf_cam_misses,
                "rrm_merged_pixel_requests": self.dblu.rrm.merged_pixel_requests,
                "rbg_issued_bursts": self.dblu.rbg.issued_bursts,
                "rbg_burst_utilization": self.dblu.rbg.burst_utilization,
                "rlb_geometry_dispatches": self.dblu.rlb.geometry_dispatches,
                "rlb_appearance_dispatches": self.dblu.rlb.appearance_dispatches,
                "backward_cancelled_layers": self.dblu.cancelled_layers,
            },
            "stage5_cbru": {
                "blended_updates": cbru_out["blended_updates"],
                "cpc_cycles": cbru_out["cpc_cycles"],
                "cpc_multiplier_utilization": cbru_out["mean_cpc_multiplier_utilization"],
                "mean_blocks_per_channel": cbru_out["mean_blocks_per_channel"],
                "dppa_incremental_continuations": cbru_out["dppa_incremental_continuations"],
                "reuse_table_hits": cbru_out["reuse_table_hits"],
                "reuse_table_fallbacks": cbru_out["reuse_table_fallbacks"],
                "active_dppa_budget": cbru_out["active_dppa_budget"],
            },
        }
