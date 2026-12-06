from __future__ import annotations

import math
import random

from .config import SimulatorSpec
from .functional import (
    GroupTransformUnit,
    LayeredGaussianCodec,
    contribution_aware_diagonal_fma,
    coordinated_loading_diagonal_fma,
    fp32_bits,
    log_scale_decode,
    logit_opacity_decode,
    nextafter_fp32,
    tangent_to_quaternion_group,
    to_fp32,
)
from .rtl import BitGSTop, HardwareSpec
from .rtl.qisu import HeapIntervalRecord
from .variants import load_variants
from .workload import WorkloadRepository


_STAGE1_GAUSSIANS = 80
_STAGE3_TILE_GAUSSIANS = 300  # > 255 to exercise Tile Heap Buffer + DRAM spill path
_FMA_EVENTS = 256
_DYNAMIC_EVENTS = 64
_DYNAMIC_STREAMS = 4


def validate_core(device: str = "cpu") -> dict[str, object]:
    """Execute end-to-end pure-Python verification of all five BitGS stages and hardware units."""
    _ = device
    simulator = SimulatorSpec.load()
    hardware = HardwareSpec.load()
    if simulator.color_channels != hardware.cbru.color_channels:
        raise AssertionError("simulator and CBRU color-channel counts differ")
    if simulator.layered.group_size != hardware.ppu.group_size:
        raise AssertionError("simulator and PPU group sizes differ")
    if simulator.layered.refinement_layers != hardware.ppu.refinement_layers:
        raise AssertionError("simulator and PPU refinement-layer counts differ")

    rng = random.Random(2026)

    # -----------------------------------------------------------------------
    # Stage 1: GTU — Morton 3D grouping, domain transforms & 8b + 4x4b codec
    # -----------------------------------------------------------------------
    positions = [
        (rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(1.5, 6.5))
        for _ in range(_STAGE1_GAUSSIANS)
    ]
    scales = [
        (rng.uniform(0.01, 0.08), rng.uniform(0.01, 0.08), rng.uniform(0.01, 0.08))
        for _ in range(_STAGE1_GAUSSIANS)
    ]
    rotations = []
    for _ in range(_STAGE1_GAUSSIANS):
        q = (rng.gauss(1.0, 0.15), rng.gauss(0.0, 0.15), rng.gauss(0.0, 0.15), rng.gauss(0.0, 0.15))
        norm = math.sqrt(sum(c * c for c in q))
        rotations.append((q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm))
    opacities = [rng.uniform(0.05, 0.95) for _ in range(_STAGE1_GAUSSIANS)]
    sh_dc = [
        (rng.uniform(-1.0, 1.5), rng.uniform(-1.0, 1.5), rng.uniform(-1.0, 1.5))
        for _ in range(_STAGE1_GAUSSIANS)
    ]

    gtu = GroupTransformUnit(
        group_size=simulator.layered.group_size,
        initial_bits=simulator.layered.initial_bits,
        refinement_bits=simulator.layered.refinement_bits,
        refinement_layers=simulator.layered.refinement_layers,
    )
    transformed = gtu.transform(positions, scales, rotations, opacities, sh_dc)

    # Verify monotone residual bound contraction across all layers
    for encoding in (
        transformed.position,
        transformed.log_scale,
        transformed.rotation_tangent,
        transformed.logit_opacity,
        transformed.sh_dc,
    ):
        for l in range(1, encoding.layer_count):
            for g in range(encoding.group_count):
                for c in range(encoding.component_count):
                    if encoding.residual_bounds[l][g][c] > encoding.residual_bounds[l - 1][g][c] + 1e-12:
                        raise AssertionError("layered residual bounds are not monotone")

    # Verify full-layer domain reconstruction accuracy (position, log-scale, logit-opacity, quaternion tangent)
    rec_pos = transformed.position.reconstruct()
    rec_scales = log_scale_decode([tuple(r) for r in transformed.log_scale.reconstruct()])
    rec_opacities = logit_opacity_decode([r[0] for r in transformed.logit_opacity.reconstruct()])
    rec_tangents = [tuple(r) for r in transformed.rotation_tangent.reconstruct()]
    rec_quats = []
    for g_idx, mean_q in enumerate(transformed.rotation_means):
        start = g_idx * simulator.layered.group_size
        end = start + transformed.rotation_tangent.valid_per_group[g_idx]
        rec_quats.extend(tangent_to_quaternion_group(mean_q, rec_tangents[start:end]))

    pos_max_err = max(
        abs(rec_pos[i][c] - positions[transformed.morton_order[i]][c])
        for i in range(_STAGE1_GAUSSIANS)
        for c in range(3)
    )
    scale_max_err = max(
        abs(rec_scales[i][c] - scales[transformed.morton_order[i]][c])
        for i in range(_STAGE1_GAUSSIANS)
        for c in range(3)
    )
    opacity_max_err = max(
        abs(rec_opacities[i] - opacities[transformed.morton_order[i]])
        for i in range(_STAGE1_GAUSSIANS)
    )
    quat_max_angle_err = max(
        2.0 * math.acos(min(1.0, abs(sum(a * b for a, b in zip(rec_quats[i], rotations[transformed.morton_order[i]])))))
        for i in range(_STAGE1_GAUSSIANS)
    )
    if pos_max_err > 1e-5 or scale_max_err > 1e-5 or opacity_max_err > 1e-5 or quat_max_angle_err > 1e-4:
        raise AssertionError(
            f"Stage 1 GTU reconstruction error too high: pos={pos_max_err}, scale={scale_max_err}, "
            f"opacity={opacity_max_err}, quat_rad={quat_max_angle_err}"
        )

    # -----------------------------------------------------------------------
    # Stage 2: PPU — CoPU/PRU progressive projection, elastic scheduler, batch packing
    # -----------------------------------------------------------------------
    top = BitGSTop(hardware)
    ppu_result = top.ppu.execute_progressive_projection(transformed)
    if int(ppu_result["exact_tile_bound_mismatches"]) != 0:
        raise AssertionError("Stage 2 PPU progressive projection tile bounds diverged from full precision")
    if int(ppu_result["released_groups"]) != int(ppu_result["total_groups"]):
        raise AssertionError("Stage 2 Visibility Compaction Unit did not release all Morton groups")

    # -----------------------------------------------------------------------
    # Stage 3: QISU — Monotonic depth-interval min-heap + 256-entry buffer + DRAM spill
    # -----------------------------------------------------------------------
    true_depths = [rng.uniform(1.0, 20.0) for _ in range(_STAGE3_TILE_GAUSSIANS)]
    depth_codec = LayeredGaussianCodec(
        group_size=simulator.layered.group_size,
        initial_bits=simulator.layered.initial_bits,
        refinement_bits=simulator.layered.refinement_bits,
        refinement_layers=simulator.layered.refinement_layers,
    )
    depth_enc = depth_codec.encode([[d] for d in true_depths])
    depth_by_layer = [
        [row[0] for row in depth_enc.reconstruct(l + 1)]
        for l in range(simulator.layered.refinement_layers + 1)
    ]

    def _depth_interval(gid: int, layer: int) -> tuple[float, float]:
        g = gid // simulator.layered.group_size
        val = depth_by_layer[layer][gid]
        bound = 0.0 if layer == simulator.layered.refinement_layers else depth_enc.residual_bounds[layer][g][0]
        return val - bound, val + bound

    init_records = [
        HeapIntervalRecord(gid, *_depth_interval(gid, 0), layer=0)
        for gid in range(_STAGE3_TILE_GAUSSIANS)
    ]
    qisu_result = top.qisu.sort_tile_gaussians(
        init_records,
        refine_fn=_depth_interval,
        max_layers=simulator.layered.refinement_layers,
    )
    expected_order = sorted(
        range(_STAGE3_TILE_GAUSSIANS),
        key=lambda gid: (depth_by_layer[-1][gid], gid),
    )
    if qisu_result["sorted_ids"] != expected_order:
        raise AssertionError("Stage 3 QISU monotonic heap order diverged from exact front-to-back sort")
    if int(qisu_result["dram_spill_writes"]) <= 0:
        raise AssertionError("Stage 3 QISU validation did not exercise DRAM spill beyond 255 on-chip nodes")

    # -----------------------------------------------------------------------
    # Stage 4: DBLU — 128 B thermometer RF-CAM + 32-entry RRM + 32-entry RBG + 2 KB RLB
    # -----------------------------------------------------------------------
    target_vals = [
        to_fp32(0.125 + (0.75 * i) / max(1, _DYNAMIC_EVENTS - 1))
        for i in range(_DYNAMIC_EVENTS)
    ]
    radius_scales = [
        2.0 ** (simulator.layered.refinement_layers - layer)
        for layer in range(simulator.layered.refinement_layers)
    ] + [0.0]
    lower_by_layer = []
    upper_by_layer = []
    for val in target_vals:
        ulp = nextafter_fp32(val, math.inf) - val
        ev_lo = []
        ev_hi = []
        for scale in radius_scales:
            r = ulp * scale
            ev_lo.append([val - r] * (hardware.cbru.color_channels + 1))
            ev_hi.append([val + r] * (hardware.cbru.color_channels + 1))
        lower_by_layer.append(ev_lo)
        upper_by_layer.append(ev_hi)

    dblu_result = top.dblu.execute_refinement_stream(
        lower_by_layer=lower_by_layer,
        upper_by_layer=upper_by_layer,
        stream_ids=[i % _DYNAMIC_STREAMS for i in range(_DYNAMIC_EVENTS)],
        start_layers=[0] * _DYNAMIC_EVENTS,
        refinement_bits=simulator.layered.refinement_bits,
        group_size=simulator.layered.group_size,
    )
    for event_idx, expected_val in enumerate(target_vals):
        exp_bits = fp32_bits(expected_val)
        if any(fp32_bits(out_v) != exp_bits for out_v in dblu_result.rounded[event_idx]):
            raise AssertionError("Stage 4 DBLU dynamic loading altered the resolved FP32 output")
    if dblu_result.load_requests >= dblu_result.layer_reads:
        raise AssertionError("Stage 4 RF-CAM reuse did not merge progressive refinement requests")

    # -----------------------------------------------------------------------
    # Stage 5: CBRU — GCU + DPPA diagonal early-stop + CPC compaction + 2 KB Reuse Table
    # -----------------------------------------------------------------------
    accumulators = [
        (rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0))
        for _ in range(_FMA_EVENTS)
    ]
    visibilities = [rng.uniform(0.0, 0.6) for _ in range(_FMA_EVENTS)]
    colors = [
        (rng.uniform(0.0, 1.5), rng.uniform(0.0, 1.5), rng.uniform(0.0, 1.5))
        for _ in range(_FMA_EVENTS)
    ]
    diagonal = contribution_aware_diagonal_fma(
        accumulators,
        visibilities,
        colors,
        digit_bits=hardware.cbru.digit_bits,
        digits_per_operand=hardware.cbru.digits_per_operand,
    )
    coordinated = coordinated_loading_diagonal_fma(
        accumulators,
        visibilities,
        colors,
        digit_bits=hardware.cbru.digit_bits,
        digits_per_operand=hardware.cbru.digits_per_operand,
        initial_bits=simulator.layered.initial_bits,
        refinement_layers=simulator.layered.refinement_layers,
    )
    for ev in range(_FMA_EVENTS):
        for ch in range(hardware.cbru.color_channels):
            if fp32_bits(coordinated.rounded[ev][ch]) != fp32_bits(diagonal.rounded[ev][ch]):
                raise AssertionError("Stage 5 coordinated loading altered binary32 output")
            if coordinated.generated_blocks[ev][ch] > diagonal.generated_blocks[ev][ch]:
                raise AssertionError("Stage 5 coordinated blocks exceeded standalone diagonal work")
            if coordinated.refinement_layers[ev][ch] > simulator.layered.refinement_layers:
                raise AssertionError("Stage 5 coordinated refinement exceeded layer budget")

    # Execute full tile blending through GCU + DPPA + CPC + 2 KB Partial-Product Reuse Table
    tile_pixels = 32
    tile_gaussians = []
    for gid in range(12):
        # Mix wide-footprint Gaussians (exercise reuse table) and tiny-footprint Gaussians (exercise fallback)
        if gid % 4 == 3:
            m2 = [0.2 if p < 2 else 25.0 for p in range(tile_pixels)]
        else:
            m2 = [rng.uniform(0.1, 3.0) for _ in range(tile_pixels)]
        tile_gaussians.append((gid, sh_dc[gid], opacities[gid], m2))
    cbru_tile = top.cbru.execute_tile_blending(tile_gaussians, num_pixels=tile_pixels, use_reuse_table=True)
    if int(cbru_tile["reuse_table_hits"]) <= 0 or int(cbru_tile["reuse_table_fallbacks"]) <= 0:
        raise AssertionError("Stage 5 CBRU validation did not exercise both reuse hits and auto-fallback")

    # -----------------------------------------------------------------------
    # Full 138-view ASIC pipeline monotonicity verification
    # -----------------------------------------------------------------------
    variants = load_variants()
    repository = WorkloadRepository(
        simulator,
        digits_per_operand=hardware.cbru.digits_per_operand,
    )
    workload = repository.load()
    asic = {variant.id: top.evaluate(workload, variant) for variant in variants if variant.backend == "asic"}
    for weaker in ("asic_dynamic_loading", "asic_bit_rendering"):
        if not all(
            a <= b
            for a, b in zip(
                asic["asic_bitgs"].throughput_cycles,
                asic[weaker].throughput_cycles,
                strict=True,
            )
        ):
            raise AssertionError(f"full BitGS ASIC is slower than {weaker}")

    diag_blocks = [b for row in diagonal.generated_blocks for b in row]
    coord_blocks = [b for row in coordinated.generated_blocks for b in row]
    coord_layers = [l for row in coordinated.refinement_layers for l in row]
    return {
        "views": workload.view_count,
        "stage1_gtu": {
            "gaussians": _STAGE1_GAUSSIANS,
            "initial_effective_bits": gtu.codec.initial_effective_bits,
            "refinement_effective_bits_per_layer": gtu.codec.refinement_effective_bits_per_layer,
            "max_position_abs_error": pos_max_err,
            "max_scale_abs_error": scale_max_err,
            "max_opacity_abs_error": opacity_max_err,
            "max_quaternion_angle_rad": quat_max_angle_err,
        },
        "stage2_ppu": {
            "visible_records": ppu_result["visible_records"],
            "culled_gaussians": ppu_result["culled_gaussians"],
            "released_groups": ppu_result["released_groups"],
            "exact_tile_bound_mismatches": ppu_result["exact_tile_bound_mismatches"],
            "copu_assists": ppu_result["copu_assists"],
            "microprogram_batches": ppu_result["microprogram_batches"],
            "mean_position_layers": ppu_result["mean_position_layers"],
            "mean_shape_layers": ppu_result["mean_shape_layers"],
        },
        "stage3_qisu": {
            "tile_gaussians": _STAGE3_TILE_GAUSSIANS,
            "exact_order_match": True,
            "dram_spill_reads": qisu_result["dram_spill_reads"],
            "dram_spill_writes": qisu_result["dram_spill_writes"],
            "refinement_requests": qisu_result["refinement_requests"],
            "sift_down_steps": qisu_result["sift_down_steps"],
            "fifo_flushes": qisu_result["fifo_flushes"],
        },
        "stage4_dblu": {
            "layer_reads": dblu_result.layer_reads,
            "load_requests": dblu_result.load_requests,
            "rf_cam_hits": dblu_result.feature_hits,
            "rf_cam_misses": dblu_result.feature_misses,
            "rrm_merged_requests": dblu_result.rrm_merged_requests,
            "rbg_issued_bursts": dblu_result.rbg_issued_bursts,
            "rbg_burst_utilization": dblu_result.rbg_burst_utilization,
        },
        "stage5_cbru": {
            "diagonal_mean_blocks_per_channel": sum(diag_blocks) / len(diag_blocks),
            "coordinated_mean_blocks_per_channel": sum(coord_blocks) / len(coord_blocks),
            "coordinated_mean_refinement_layers": sum(coord_layers) / len(coord_layers),
            "cancelled_refinement_layers": coordinated.cancelled_refinement_layers,
            "tile_fp32_bit_mismatches": cbru_tile["fp32_bit_mismatches"],
            "tile_cpc_cycles": cbru_tile["cpc_cycles"],
            "tile_cpc_multiplier_utilization": cbru_tile["mean_cpc_multiplier_utilization"],
            "tile_reuse_table_hits": cbru_tile["reuse_table_hits"],
            "tile_reuse_table_fallbacks": cbru_tile["reuse_table_fallbacks"],
            "active_dppa_budget": cbru_tile["active_dppa_budget"],
        },
        "asic_complete_monotonic": True,
    }
