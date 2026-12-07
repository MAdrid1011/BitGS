from __future__ import annotations

import math
import random

from .config import SimulatorSpec
from .dynamic import RoundingFeatureCam, blending_rounding_feature
from .eval.dbl_cbr_analysis import audit_real_view_execution_order_dblu, compare_rf_cam_vs_direct_lut
from .functional import (
    CameraModel,
    LayeredGaussianCodec,
    bits_to_fp32,
    contribution_aware_diagonal_fma,
    coordinated_loading_diagonal_fma,
    fp32_bits,
    to_fp32,
    verify_stage45_dynamic_early_stop,
)
from .rtl import BitGSTop, HardwareSpec
from .rtl.qisu import HeapIntervalRecord
from .variants import load_variants
from .workload import WorkloadRepository


_FRAME_GAUSSIANS = 80
_DRAM_SPILL_TILE_GAUSSIANS = 300  # > 255 to exercise Tile Heap Buffer + DRAM spill path
_FMA_EVENTS = 256


def validate_core(device: str = "cpu") -> dict[str, object]:
    """Execute unified closed-loop BitGSTop.execute_frame + DRAM-spill heap + 138-view checks."""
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

    # Non-trivial camera rotation R_c so ||r||_1 > 1 and incremental R_c * delta_mu is exercised
    yaw = 0.25
    pitch = -0.15
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rot_c = (
        (cy, 0.0, sy),
        (sy * sp, cp, -cy * sp),
        (-sy * cp, sp, cy * cp),
    )
    camera = CameraModel(
        width=128,
        height=128,
        fx=180.0,
        fy=180.0,
        cx=64.0,
        cy=64.0,
        rot=rot_c,
        trans=(0.0, 0.0, 0.5),
    )

    # Build 80 3D Gaussians with full 16-basis degree-3 SH (48 SH coeffs + 11 geom/opacity = 59 params)
    positions: list[tuple[float, float, float]] = []
    scales: list[tuple[float, float, float]] = []
    rotations: list[tuple[float, float, float, float]] = []
    opacities: list[float] = []
    sh_coeffs: list[tuple[float, ...]] = []

    for i in range(_FRAME_GAUSSIANS):
        if i < 24:
            # Concentrated near center tile to exercise dense tile overlap, QISU, RRM, RF-CAM, reuse table
            pos = (rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(2.0, 4.5))
            scl = (rng.uniform(0.04, 0.12), rng.uniform(0.04, 0.12), rng.uniform(0.04, 0.12))
        elif i < 28:
            # Tiny-footprint Gaussians near center to exercise partial-product reuse auto-fallback
            pos = (rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(2.0, 3.0))
            scl = (0.005, 0.005, 0.005)
        else:
            # Spread across frustum + off-screen to exercise Visibility Compaction culling & elastic PPU
            pos = (rng.uniform(-2.2, 2.2), rng.uniform(-2.2, 2.2), rng.uniform(1.8, 6.0))
            scl = (rng.uniform(0.02, 0.09), rng.uniform(0.02, 0.09), rng.uniform(0.02, 0.09))
        q = (rng.gauss(1.0, 0.15), rng.gauss(0.0, 0.15), rng.gauss(0.0, 0.15), rng.gauss(0.0, 0.15))
        norm = math.sqrt(sum(c * c for c in q))
        positions.append(pos)
        scales.append(scl)
        rotations.append((q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm))
        opacities.append(rng.uniform(0.15, 0.85))
        # 3 RGB channels x 16 degree-3 SH coefficients
        sh = []
        for _ in range(3):
            sh.append(rng.uniform(-0.5, 1.2))
            sh.extend(rng.uniform(-0.08, 0.08) for _ in range(15))
        sh_coeffs.append(tuple(sh))

    top = BitGSTop(hardware)
    closed_loop = top.execute_frame(
        positions, scales, rotations, opacities, sh_coeffs, camera=camera
    )

    if int(closed_loop["stage2_ppu"]["exact_tile_bound_mismatches"]) != 0:
        raise AssertionError("closed-loop Stage 2 PPU reported tile-bound mismatches")
    if not bool(closed_loop["qisu_order_match"]):
        raise AssertionError("closed-loop Stage 3 QISU order mismatch")
    if int(closed_loop["rgb_fp32_bit_mismatches"]) != 0 or int(closed_loop["transmittance_fp32_bit_mismatches"]) != 0:
        raise AssertionError("closed-loop Stage 4/5 rendering had FP32 bit mismatches")

    # Stress-test Stage 3 QISU 256-entry dual-bank Tile Heap Buffer + DRAM spill (>255 nodes)
    spill_depths = [rng.uniform(1.0, 20.0) for _ in range(_DRAM_SPILL_TILE_GAUSSIANS)]
    depth_codec = LayeredGaussianCodec(
        group_size=simulator.layered.group_size,
        initial_bits=simulator.layered.initial_bits,
        refinement_bits=simulator.layered.refinement_bits,
        refinement_layers=simulator.layered.refinement_layers,
    )
    depth_enc = depth_codec.encode([[d] for d in spill_depths])
    depth_by_layer = [
        [row[0] for row in depth_enc.reconstruct(l + 1)]
        for l in range(simulator.layered.refinement_layers + 1)
    ]

    def _depth_interval(gid: int, layer: int) -> tuple[float, float]:
        val = depth_by_layer[layer][gid]
        bound = depth_enc.residual_bound_for(gid, layer)[0] * camera.depth_row_l1
        return val - bound, val + bound

    spill_init = [
        HeapIntervalRecord(gid, *_depth_interval(gid, 0), layer=0)
        for gid in range(_DRAM_SPILL_TILE_GAUSSIANS)
    ]
    spill_qisu = top.qisu.sort_tile_gaussians(
        spill_init,
        refine_fn=_depth_interval,
        max_layers=simulator.layered.refinement_layers,
    )
    expected_spill_order = sorted(
        range(_DRAM_SPILL_TILE_GAUSSIANS),
        key=lambda gid: (depth_by_layer[-1][gid], gid),
    )
    if spill_qisu["sorted_ids"] != expected_spill_order:
        raise AssertionError("QISU DRAM-spill heap sort diverged from exact order")
    if int(spill_qisu["dram_spill_writes"]) <= 0:
        raise AssertionError("QISU DRAM-spill test did not overflow 255 on-chip nodes")

    # Verify standalone vs. coordinated Stage 4/5 prefix FMA equivalence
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
                raise AssertionError("coordinated Stage 4/5 FMA diverged from exact FP32")
            if coordinated.generated_blocks[ev][ch] > diagonal.generated_blocks[ev][ch]:
                raise AssertionError("coordinated FMA exceeded standalone diagonal work")

    # Full 138-view cycle-level ASIC monotonicity verification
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

    # Verify Stage 1 B1-Compact 0-ULP IEEE-754 bijection (normals, subnormals, +-0.0, 1-ULP adjacent)
    b1_test_vals = [
        bits_to_fp32(0x3F22D0E5),
        bits_to_fp32(0x3F22D0E4),
        bits_to_fp32(0x00000000),
        bits_to_fp32(0x80000000),
        bits_to_fp32(0x00000001),
        bits_to_fp32(0x80000001),
        bits_to_fp32(0x007FFFFF),
        bits_to_fp32(0x3F800000),
        bits_to_fp32(0xBF800000),
    ] + [to_fp32(rng.uniform(-100.0, 100.0)) for _ in range(247)]
    b1_codec = LayeredGaussianCodec(
        group_size=simulator.layered.group_size,
        initial_bits=simulator.layered.initial_bits,
        refinement_bits=simulator.layered.refinement_bits,
        refinement_layers=simulator.layered.refinement_layers,
    )
    b1_enc = b1_codec.encode([[v] for v in b1_test_vals])
    b1_bit_mismatches = 0
    b1_interval_violations = 0
    for idx, orig in enumerate(b1_test_vals):
        recon = b1_enc.reconstruct_gaussian(idx, simulator.layered.refinement_layers)[0]
        if fp32_bits(recon) != fp32_bits(orig):
            b1_bit_mismatches += 1
        for k in range(simulator.layered.refinement_layers + 1):
            lo, hi = b1_enc.reconstruct_interval(idx, k)[0]
            if not (lo <= orig <= hi):
                b1_interval_violations += 1
    if b1_bit_mismatches != 0 or b1_interval_violations != 0:
        raise AssertionError(
            f"B1-Compact bijection/interval check failed: bit_mismatches={b1_bit_mismatches}, "
            f"interval_violations={b1_interval_violations}"
        )

    # Verify fixed-frontend Stage 4/5 dynamic early-stopping equivalence (21,001 updates)
    stage45_early_stop = verify_stage45_dynamic_early_stop()
    if (
        int(stage45_early_stop["accept_mismatches"]) != 0
        or int(stage45_early_stop["rgb_mismatches"]) != 0
        or int(stage45_early_stop["t_mismatches"]) != 0
        or int(stage45_early_stop["max_ulp"]) != 0
    ):
        raise AssertionError(f"Stage 4/5 dynamic early-stop mismatch: {stage45_early_stop}")
    if int(stage45_early_stop["early_stopped_channels"]) <= 0:
        raise AssertionError("Stage 4/5 dynamic early-stop check did not trigger early stops")

    # Live zero-leakage pre-fetch Eq. (2) RF-CAM online audit (20,000 real B1-Compact FP32 updates)
    pf_rng = random.Random(20260414)
    pf_n = 20000
    pf_ws = [to_fp32(math.ldexp(pf_rng.uniform(0.5, 1.0), int(pf_rng.uniform(-20.0, 0.0)))) for _ in range(pf_n)]
    pf_cs = [to_fp32(pf_rng.uniform(0.05, 1.5)) for _ in range(pf_n)]
    pf_accs = [to_fp32(pf_rng.uniform(0.25, 1.5)) for _ in range(pf_n)]
    pf_enc = b1_codec.encode([[v] for v in pf_cs])
    pf_cam = RoundingFeatureCam(entries=hardware.dblu.rf_cam_entries)
    pf_queries = pf_hits = pf_exact = pf_oneshot = pf_extra = pf_cons = pf_req = 0
    for idx in range(pf_n):
        w = pf_ws[idx]
        acc = pf_accs[idx]
        k_true = simulator.layered.refinement_layers
        for k in range(simulator.layered.refinement_layers + 1):
            clo, chi = pf_enc.reconstruct_interval(idx, k)[0]
            if fp32_bits(to_fp32(acc + to_fp32(w * clo))) == fp32_bits(to_fp32(acc + to_fp32(w * chi))):
                k_true = k
                break
        if k_true == 0:
            continue
        clo0, chi0 = pf_enc.reconstruct_interval(idx, 0)[0]
        j_pre = blending_rounding_feature(
            [min(acc + w * clo0, acc + w * chi0)],
            [max(acc + w * clo0, acc + w * chi0)],
            remaining_layers=simulator.layered.refinement_layers,
            refinement_bits=simulator.layered.refinement_bits,
        )
        stream_id = 4 if (idx & 1) == 0 else 3
        pred = pf_cam.query(stream_id, 0, j_pre)
        pf_queries += 1
        if pred is None:
            pred = 1
        else:
            pf_hits += 1
            if pred == k_true:
                pf_exact += 1
        if pred >= k_true:
            pf_oneshot += 1
        else:
            pf_extra += 1
        pf_cons += max(k_true, pred)
        pf_req += k_true
        pf_cam.update(stream_id, 0, j_pre, k_true)
    live_prefetch_rf_cam = {
        "evaluated_updates": pf_n,
        "refinement_queries": pf_queries,
        "rf_cam_hit_rate": pf_hits / max(1, pf_queries),
        "exact_delta_k_accuracy": pf_exact / max(1, pf_hits),
        "one_shot_coverage_rate": pf_oneshot / max(1, pf_queries),
        "extra_refetch_rounds_per_query": pf_extra / max(1, pf_queries),
        "overfetch_layer_overhead": (pf_cons - pf_req) / max(1, pf_req),
    }
    if live_prefetch_rf_cam["exact_delta_k_accuracy"] < 0.70 or live_prefetch_rf_cam["one_shot_coverage_rate"] < 0.80:
        raise AssertionError(f"Live pre-fetch Eq. (2) RF-CAM audit below bound: {live_prefetch_rf_cam}")

    # Compare 32-entry 128 B RF-CAM against iso-budget (~110 B) direct-indexed LUT under pre-fetch features
    real_view_dblu_audit = audit_real_view_execution_order_dblu(
        burst_bytes=hardware.dram.burst_bytes,
        peak_bandwidth_gb_s=hardware.dram.peak_read_bytes_per_second / 1.0e9,
        rtt_cycles=hardware.dram.cold_read_latency_cycles,
        max_outstanding=hardware.dram.maximum_outstanding_reads,
    )
    if (
        float(real_view_dblu_audit["exact_delta_k_accuracy"]) < 0.80
        or float(real_view_dblu_audit["one_shot_coverage_rate"]) < 0.90
        or float(real_view_dblu_audit["nonblocking_cycle_overhead"]) > 0.08
    ):
        raise AssertionError(f"Real-view execution-order DBLU audit failed: {real_view_dblu_audit}")

    rf_cam_vs_lut = compare_rf_cam_vs_direct_lut()
    if float(rf_cam_vs_lut["per_tile_cold_start"]["rf_cam_hit_rate"]) <= float(
        rf_cam_vs_lut["per_tile_cold_start"]["direct_lut_hit_rate"]
    ):
        raise AssertionError(f"RF-CAM did not exceed direct LUT cold-start hit rate: {rf_cam_vs_lut}")

    # Tile-level CBRU GCU / 2 KB reuse / pixel-state SRAM accounting from closed-loop tile run
    blended = int(closed_loop["stage5_cbru"]["blended_updates"])
    cpc_cyc = max(1, int(closed_loop["stage5_cbru"]["cpc_cycles"]))
    reuse_hits = int(closed_loop["stage5_cbru"]["reuse_table_hits"])
    cbru_tile_accounting = {
        "tile_pixels": hardware.cbru.pixels_per_buffer,
        "tile_gaussians": int(closed_loop["tile_gaussians"]),
        "gcu_physical_lanes": hardware.cbru.gcu_lanes,
        "pixels_per_gcu_lane": hardware.cbru.pixels_per_gcu_lane,
        "gcu_physical_issue_width_per_cycle": hardware.cbru.gcu_lanes * hardware.cbru.pixels_per_gcu_lane,
        "pixel_state_sram_write_width_per_cycle": (hardware.cbru.pixel_state_banks // 2) * 4,
        "steady_state_reuse_service_width": hardware.cbru.reference_blending_lanes + hardware.cbru.gcu_lanes,
        "committed_pixel_updates": blended,
        "gcu_physical_quad_issues": math.ceil(blended / hardware.cbru.pixels_per_gcu_lane),
        "reuse_table_partial_product_hits": reuse_hits,
        "cpc_cycles": cpc_cyc,
        "rgb_fp32_bit_mismatches": int(closed_loop["rgb_fp32_bit_mismatches"]),
        "transmittance_fp32_bit_mismatches": int(closed_loop["transmittance_fp32_bit_mismatches"]),
    }

    diag_blocks = [b for row in diagonal.generated_blocks for b in row]
    coord_blocks = [b for row in coordinated.generated_blocks for b in row]
    return {
        "views": workload.view_count,
        "closed_loop_pipeline": closed_loop,
        "stage1_gtu": {
            **closed_loop["stage1_gtu"],
            "b1_compact_tested_scalars": len(b1_test_vals),
            "b1_compact_bit_mismatches": b1_bit_mismatches,
            "b1_compact_interval_violations": b1_interval_violations,
        },
        "stage2_ppu": closed_loop["stage2_ppu"],
        "stage3_qisu": {
            **closed_loop["stage3_qisu"],
            "exact_order_match": True,
            "dram_spill_tile_gaussians": _DRAM_SPILL_TILE_GAUSSIANS,
            "dram_spill_reads": spill_qisu["dram_spill_reads"],
            "dram_spill_writes": spill_qisu["dram_spill_writes"],
        },
        "stage4_dblu": {
            **closed_loop["stage4_dblu"],
            "live_prefetch_rf_cam_audit": live_prefetch_rf_cam,
            "real_view_execution_order_dblu_audit": real_view_dblu_audit,
            "rf_cam_vs_direct_lut": rf_cam_vs_lut,
        },
        "stage5_cbru": {
            **closed_loop["stage5_cbru"],
            "tile_fp32_bit_mismatches": closed_loop["rgb_fp32_bit_mismatches"],
            "diagonal_mean_blocks_per_channel": sum(diag_blocks) / len(diag_blocks),
            "coordinated_mean_blocks_per_channel": sum(coord_blocks) / len(coord_blocks),
            "coordinated_cancelled_layers": coordinated.cancelled_refinement_layers,
            "fixed_frontend_dynamic_early_stop": stage45_early_stop,
            "tile_cycle_accounting": cbru_tile_accounting,
        },
        "asic_complete_monotonic": True,
    }
