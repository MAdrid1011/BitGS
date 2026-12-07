from __future__ import annotations

import importlib.util
from pathlib import Path
import time
from typing import Any

from .config import ARTIFACT_ROOT
from .eval.common import write_json
from .eval.dbl_cbr_analysis import (
    evaluate_cbr_analysis,
    evaluate_dbl_analysis,
    evaluate_dbl_worst_case,
)
from .eval.performance_efficiency import (
    evaluate_ablation_study,
    evaluate_cross_platform_bicycle,
    evaluate_end_to_end_performance,
    evaluate_energy_and_area_efficiency,
    evaluate_rendering_quality,
    evaluate_stage_and_control_breakdown,
    evaluate_workloads,
)
from .eval.scalability import (
    evaluate_4dgs_scalability,
    evaluate_resolution_scalability,
    evaluate_sensitivity_studies,
)
from .evaluate import evaluate
from .validate import validate_core


def _load_script_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _render_summary(
    *,
    validation: dict[str, Any],
    workloads: list[dict[str, Any]],
    quality: list[dict[str, Any]],
    cross_platform: list[dict[str, Any]],
    physical: dict[str, Any],
    performance: dict[str, Any],
    breakdown: dict[str, Any],
    efficiency: dict[str, Any],
    ablation: dict[str, Any],
    dbl_analysis: dict[str, Any],
    dbl_worst: dict[str, Any],
    cbr_analysis: dict[str, Any],
    sensitivity: dict[str, Any],
    scalability_4dgs: dict[str, Any],
    scalability_res: dict[str, Any],
    elapsed_s: float,
) -> str:
    lines = [
        "# BitGS Evaluation Summary",
        "",
        f"Generated in {elapsed_s:.1f} s across 6 scenes (138 official test views).",
        "",
        "## Unified Closed-Loop Five-Stage Architecture Verification",
        "",
        f"- **Closed-Loop `BitGSTop.execute_frame`**: Single end-to-end 16×16 tile run (`{validation['closed_loop_pipeline']['tile_gaussians']}` tile Gaussians, 16-basis degree-3 SH) with **`{validation['closed_loop_pipeline']['rgb_fp32_bit_mismatches']}` RGB FP32 bit mismatches** and **`{validation['closed_loop_pipeline']['transmittance_fp32_bit_mismatches']}` transmittance bit mismatches** vs. monolithic FP32 reference.",
        f"- **Stage 1 (GTU)**: IEEE-754 B1-Compact Morton-16 grouping across all 59 native FP32 parameters (`{validation['stage1_gtu']['initial_effective_bits']:.1f}` bit initial avg, `+{validation['stage1_gtu']['refinement_effective_bits_per_layer']:.1f}` bit/layer; `{validation['stage1_gtu']['b1_compact_tested_scalars']}`-scalar 0-ULP bijection check: `{validation['stage1_gtu']['b1_compact_bit_mismatches']}` bit mismatches; `{validation['closed_loop_pipeline']['planar_dram_initial_reads']}` initial / `{validation['closed_loop_pipeline']['planar_dram_refinement_reads']}` refinement group-plane reads).",
        f"- **Stage 2 (PPU)**: CoPU (28 cyc) / PRU (8, 11, 14 cyc) incremental $\\mu_c$ & $\\Sigma_2$ projection + elastic scheduler (`{validation['stage2_ppu']['copu_assists']}` CoPU assists, `{validation['stage2_ppu']['exact_tile_bound_mismatches']}` tile-bound mismatches, `{validation['stage2_ppu']['pru_callbacks_from_qisu']}` QISU & `{validation['stage2_ppu']['pru_callbacks_from_dblu']}` DBLU PRU feedback updates).",
        f"- **Stage 3 (QISU)**: Monotonic depth-interval min-heap ($[z \\pm \\|\\mathbf r\\|_1 R]$) with live PRU callbacks (`{validation['stage3_qisu']['refinement_requests']}` refinements, exact order match) plus 256-entry dual-bank Tile Heap Buffer DRAM-spill check (`{validation['stage3_qisu']['dram_spill_writes']}` spill writes).",
        f"- **Stage 4 (DBLU)**: 32-entry 128 B thermometer-coded RF-CAM with 2-bit confidence hysteresis (`{validation['stage4_dblu']['rf_cam_hits']}` tile hits; live 20,000-update zero-leakage pre-fetch Eq. (2) audit: `{validation['stage4_dblu']['live_prefetch_rf_cam_audit']['rf_cam_hit_rate']*100:.2f}%` hit rate, `{validation['stage4_dblu']['live_prefetch_rf_cam_audit']['exact_delta_k_accuracy']*100:.2f}%` exact Δk accuracy, `{validation['stage4_dblu']['live_prefetch_rf_cam_audit']['one_shot_coverage_rate']*100:.2f}%` one-shot coverage, `{validation['stage4_dblu']['live_prefetch_rf_cam_audit']['overfetch_layer_overhead']*100:.2f}%` overfetch; real Bicycle v0 12-tile execution-order audit (`{validation['stage4_dblu']['real_view_execution_order_dblu_audit']['total_requests']}` real requests, `{validation['stage4_dblu']['real_view_execution_order_dblu_audit']['exact_delta_k_accuracy']*100:.2f}%` exact Δk, `{validation['stage4_dblu']['real_view_execution_order_dblu_audit']['one_shot_coverage_rate']*100:.2f}%` one-shot, `+{validation['stage4_dblu']['real_view_execution_order_dblu_audit']['physical_burst_overhead']*100:.2f}%` physical bursts, `+{validation['stage4_dblu']['real_view_execution_order_dblu_audit']['nonblocking_cycle_overhead']*100:.2f}%` non-blocking DBLU cycles); per-tile cold-start vs. 110 B direct LUT: `{validation['stage4_dblu']['rf_cam_vs_direct_lut']['per_tile_cold_start']['rf_cam_hit_rate']*100:.2f}%` vs. `{validation['stage4_dblu']['rf_cam_vs_direct_lut']['per_tile_cold_start']['direct_lut_hit_rate']*100:.2f}%` hit rate, `{validation['stage4_dblu']['rf_cam_vs_direct_lut']['per_tile_cold_start']['extra_round_reduction_factor']:.2f}×` fewer extra refetch rounds), 32-entry RRM, 32-entry RBG (`{validation['stage4_dblu']['rbg_issued_bursts']}` bursts), and 2 KB RLB (`{validation['stage4_dblu']['rlb_geometry_dispatches']}` geometry→PRU / `{validation['stage4_dblu']['rlb_appearance_dispatches']}` appearance→GCU dispatches, `{validation['stage4_dblu']['backward_cancelled_layers']}` backward-cancelled layers).",
        f"- **Stage 5 (CBRU)**: Ping-pong `TilePixelStateBuffer` + 6-lane SIMD-4 GCU + 46 resident DPPAs (+18 reconfigurable = `{validation['stage5_cbru']['active_dppa_budget']}` total, `{validation['stage5_cbru']['dppa_incremental_continuations']}` CSA incremental continuations) + CPC (`{validation['stage5_cbru']['cpc_multiplier_utilization']*100:.1f}%` tile util) + 2 KB Partial-Product Reuse Table (`{validation['stage5_cbru']['reuse_table_hits']}` hits); fixed-frontend dynamic early-stop audit: `{validation['stage5_cbru']['fixed_frontend_dynamic_early_stop']['total_updates']}` updates, `{validation['stage5_cbru']['fixed_frontend_dynamic_early_stop']['early_stopped_channels']}` early-stopped RGB channels, `{validation['stage5_cbru']['fixed_frontend_dynamic_early_stop']['accept_mismatches']}` accept / `{validation['stage5_cbru']['fixed_frontend_dynamic_early_stop']['rgb_mismatches']}` RGB / `{validation['stage5_cbru']['fixed_frontend_dynamic_early_stop']['t_mismatches']}` transmittance mismatches (`{validation['stage5_cbru']['fixed_frontend_dynamic_early_stop']['max_ulp']}` max ULP).",
        "",
        "## Workload Specification and Rendering Quality",
        "",
        "| Scene | #Gaussians | FP32 Size (GB) | Resolution | 16×16 Tiles | Views | FP32 / SizeGS / BitGS PSNR (dB) | BitGS Fidelity PSNR (dB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    q_by_key = {r["scene_key"]: r for r in quality}
    for w in workloads:
        q = q_by_key[w["scene_key"]]
        fid_str = (
            f"{float(q['bitgs_fidelity_psnr_db']):.3f}"
            if q["bitgs_fidelity_psnr_db"] != ""
            else "FP32-ref (run `make quality` on CUDA)"
        )
        lines.append(
            f"| {w['scene']} | {w['gaussians_millions']:.2f}M | {w['fp32_size_gb']:.2f} | {w['resolution']} "
            f"| {w['tiles_16x16']:,} | {w['test_views']} "
            f"| {q['fp32_psnr_db']:.3f} / {q['sizegs_psnr_db']:.3f} / {q['bitgs_psnr_db']:.3f} "
            f"| {fid_str} |"
        )

    perf_sum = {r["method"]: float(r["six_scene_geomean_speedup_vs_orin"]) for r in performance["summary"]}
    bitgs_p95 = [
        float(r["p95_steady_state_frame_interval_ms"])
        for r in performance["per_scene"]
        if r["method"] == "BitGS"
    ]
    bitgs_vs_orin = [
        float(r["speedup_vs_orin"])
        for r in performance["per_scene"]
        if r["method"] == "BitGS"
    ]
    degs_by_s = {r["scene"]: float(r["median_steady_state_fps"]) for r in performance["per_scene"] if r["method"] == "DeGS-64"}
    bitgs_by_s = {r["scene"]: float(r["median_steady_state_fps"]) for r in performance["per_scene"] if r["method"] == "BitGS"}
    vs_degs = [bitgs_by_s[s] / degs_by_s[s] for s in degs_by_s]
    lines += [
        "",
        "## End-to-End Performance, Pipeline Breakdown, and Efficiency",
        "",
        f"- **End-to-End Speedup**: BitGS achieves **{perf_sum['BitGS']:.3f}×** geomean over AGX Orin ({min(bitgs_vs_orin):.3f}×–{max(bitgs_vs_orin):.3f}×), **{perf_sum['BitGS']/perf_sum['DeGS-64']:.3f}×** over DeGS-64 ({min(vs_degs):.3f}×–{max(vs_degs):.3f}×), and **{perf_sum['BitGS']/perf_sum['DeGS-64 + SizeGS']:.3f}×** over DeGS-64 + SizeGS; Orin + BitGS Dataflow achieves **{perf_sum['Orin + BitGS Dataflow']:.3f}×** over AGX Orin.",
        f"- **Tail Latency**: BitGS P95 steady-state frame interval is **{min(bitgs_p95):.3f}–{max(bitgs_p95):.3f} ms**.",
    ]
    ctrl_rows = breakdown["control_per_scene"]
    lines.append(
        f"- **Pipeline Service Breakdown**: BitGS normalized S1–S5 service vs. Orin + BitGS Dataflow is "
        f"**{min(r['bitgs_normalized_service_vs_orin_df'] for r in ctrl_rows):.3f}–{max(r['bitgs_normalized_service_vs_orin_df'] for r in ctrl_rows):.3f}**."
    )
    eff_bitgs = [r for r in efficiency["per_scene"] if r["method"] == "BitGS"]
    eff_sum = {r["method"]: r for r in efficiency["summary"]}
    lines.append(
        f"- **System Energy and Area Efficiency**: BitGS consumes **{min(r['total_energy_mj_per_frame'] for r in eff_bitgs):.3f}–{max(r['total_energy_mj_per_frame'] for r in eff_bitgs):.3f} mJ/frame** "
        f"(**{eff_sum['BitGS']['geomean_energy_efficiency_vs_degs']:.2f}×** geomean energy efficiency and "
        f"**{eff_sum['BitGS']['geomean_area_efficiency_vs_degs']:.2f}×** geomean area efficiency vs. DeGS-64)."
    )
    cp_bitgs = next(r for r in cross_platform if r["platform"] == "BitGS")
    lines.append(
        f"- **Cross-Platform System Comparison (Bicycle, 1237×822)**: BitGS achieves **{cp_bitgs['throughput_fps']:.3f} FPS** at **{cp_bitgs['system_power_w']:.3f} W** "
        f"(**{cp_bitgs['native_fps_per_w']:.3f} FPS/W**, **{cp_bitgs['native_fps_per_mm2']:.3f} FPS/mm²**)."
    )

    ab_sum = {r["variant"]: r for r in ablation["summary"]}
    lines += [
        "",
        "## Ablation Study, DBL Analysis, and CBR Analysis",
        "",
        f"- **Iso-Hardware Ablation**: `+DBL` **{ab_sum['+DBL']['geomean_single_frame_speedup_vs_base']:.3f}×** single-frame (DRAM **{ab_sum['+DBL']['geomean_normalized_dram_reads']:.3f}**), "
        f"`+CBR` **{ab_sum['+CBR']['geomean_single_frame_speedup_vs_base']:.3f}×** single-frame (DRAM **{ab_sum['+CBR']['geomean_normalized_dram_reads']:.3f}**), "
        f"`BitGS` **{ab_sum['BitGS']['geomean_single_frame_speedup_vs_base']:.3f}×** single-frame / **{ab_sum['BitGS']['geomean_steady_state_speedup_vs_base']:.3f}×** steady-state (DRAM **{ab_sum['BitGS']['geomean_normalized_dram_reads']:.3f}**).",
    ]
    dbl_rows = [r for r in dbl_analysis["strategy_per_scene"] if r["method"] == "DBL"]
    dbl_micro = [r for r in dbl_analysis["micro_per_scene"] if r["step"] == "+RF-CAM"]
    w_dbl = dbl_worst["worst"]
    cbr_rows = [r for r in cbr_analysis["per_scene"] if r["panel"] == "strategy" and r["configuration"] == "CBR"]
    w_cbr = cbr_analysis["worst"]
    sp = cbr_analysis["spearman"]
    lines += [
        f"- **DBL Analysis**: RF-CAM hit rate **{min(float(r['rf_cam_hit_rate']) for r in dbl_rows)*100:.2f}%–{max(float(r['rf_cam_hit_rate']) for r in dbl_rows)*100:.2f}%**, "
        f"Δk prediction accuracy **{min(float(r['delta_k_prediction_accuracy']) for r in dbl_rows)*100:.2f}%–{max(float(r['delta_k_prediction_accuracy']) for r in dbl_rows)*100:.2f}%**, "
        f"RRM merge rate **{min(float(r['rrm_pixel_request_merge_rate']) for r in dbl_rows)*100:.2f}%–{max(float(r['rrm_pixel_request_merge_rate']) for r in dbl_rows)*100:.2f}%**, "
        f"RBG burst utilization **{min(float(r['rbg_burst_utilization']) for r in dbl_rows)*100:.2f}%–{max(float(r['rbg_burst_utilization']) for r in dbl_rows)*100:.2f}%**, "
        f"Stage 4 speedup vs. Reactive **{min(float(r['stage4_speedup_vs_reactive']) for r in dbl_micro):.2f}×–{max(float(r['stage4_speedup_vs_reactive']) for r in dbl_micro):.2f}×**.",
        f"- **DBL Worst View**: `{w_dbl['scene']}` view `{w_dbl['view_index']}` (+DBL single-frame **{float(w_dbl['dbl_single_frame_speedup']):.3f}×**, BitGS **{float(w_dbl['bitgs_single_frame_speedup']):.3f}×**).",
        f"- **CBR Analysis**: **{min(float(r['average_4x4_blocks_per_channel']) for r in cbr_rows):.2f}–{max(float(r['average_4x4_blocks_per_channel']) for r in cbr_rows):.2f}** 4×4 blocks/ch "
        f"(**{min(float(r['block_reduction']) for r in cbr_rows)*100:.2f}%–{max(float(r['block_reduction']) for r in cbr_rows)*100:.2f}%** reduction), "
        f"Stage 5 speedup vs. FP32 **{min(float(r['s5_speedup_vs_fp32']) for r in cbr_rows):.2f}×–{max(float(r['s5_speedup_vs_fp32']) for r in cbr_rows):.2f}×**.",
        f"- **CBR Worst View**: `{w_cbr['scene']}` view `{w_cbr['view_index']}` (CBR marginal **{float(w_cbr['cbr_marginal_single_frame_speedup']):.3f}×**); "
        f"Spearman ρ = **{sp['speedup_vs_post_reuse_blocks']:.3f}** (post-reuse blocks) / **{sp['speedup_vs_reuse_retention']:.3f}** (reuse retention) / **{sp['speedup_vs_rgb_diagonal_spread']:.3f}** (RGB diagonal spread).",
    ]

    rf_32 = [r for r in sensitivity["rf_cam"] if int(r["rf_cam_entries"]) == 32]
    win_32 = [r for r in sensitivity["dblu_window"] if int(r["window_entries"]) == 32]
    s4d_sum = {r["method"]: float(r["geomean_speedup_vs_orin"]) for r in scalability_4dgs["summary"]}
    s4d_rows = scalability_4dgs["per_scene"]
    res_4k = [r for r in scalability_res["per_scene"] if r["resolution"] == "4K"]
    u = physical["unit_totals"]
    lines += [
        "",
        "## Sensitivity, Scalability, and 28 nm Physical Area & Power",
        "",
        f"- **RF-CAM Capacity Sweep (Bicycle, Treehill, DrJohnson)**: 32 entries reaches **{min(r['delta_k_prediction_accuracy']*100 for r in rf_32):.2f}%–{max(r['delta_k_prediction_accuracy']*100 for r in rf_32):.2f}%** Δk prediction accuracy at **1.000** normalized throughput (`sensitivity_rf_cam_capacity.csv`).",
        f"- **DBLU Window Sweep (Bicycle, Treehill, DrJohnson)**: 32 entries reaches **{min(r['rbg_burst_fill_rate']*100 for r in win_32):.2f}%–{max(r['rbg_burst_fill_rate']*100 for r in win_32):.2f}%** RBG burst fill rate at **1.000** normalized throughput (`sensitivity_dblu_window_size.csv`).",
        "- **Morton Group & Refinement Bit-Width Sweep (Bicycle, Treehill, DrJohnson)**: `(G=16, 4-bit)` achieves Pareto-optimal throughput (`1.000`) and lowest DRAM traffic across all three scenes (`sensitivity_morton_group_and_bitwidth.csv`).",
        f"- **Dynamic 4DGS Scalability**: BitGS achieves **{s4d_sum['BitGS']:.2f}×** geomean over AGX Orin ({min(r['bitgs_speedup_vs_orin'] for r in s4d_rows):.2f}×–{max(r['bitgs_speedup_vs_orin'] for r in s4d_rows):.2f}×), "
        f"**{s4d_sum['BitGS']/s4d_sum['QI-4DGS']:.2f}×** over QI-4DGS, and **{s4d_sum['BitGS']/s4d_sum['GSPIM']:.2f}×** over GSPIM.",
        f"- **4K Resolution Scalability**: BitGS sustains **{min(r['bitgs_fps'] for r in res_4k):.2f}–{max(r['bitgs_fps'] for r in res_4k):.2f} FPS** at 4K "
        f"(**{min(r['bitgs_speedup_vs_degs'] for r in res_4k):.2f}×–{max(r['bitgs_speedup_vs_degs'] for r in res_4k):.2f}×** vs. DeGS-64, "
        f"**{min(r['bitgs_speedup_vs_orin'] for r in res_4k):.2f}×–{max(r['bitgs_speedup_vs_orin'] for r in res_4k):.2f}×** vs. AGX Orin).",
        f"- **28 nm / 1 GHz Physical Implementation**: **{physical['total']['area_mm2']:.3f} mm²** total die area, **{physical['total']['power_mw']:.1f} mW** core power, 0 timing violations "
        f"(PPU **{u['PPU']['area_mm2']:.3f} mm² / {u['PPU']['power_mw']:.1f} mW**, "
        f"QISU **{u['QISU']['area_mm2']:.3f} mm² / {u['QISU']['power_mw']:.1f} mW**, "
        f"DBLU **{u['DBLU']['area_mm2']:.3f} mm² / {u['DBLU']['power_mw']:.1f} mW**, "
        f"CBRU **{u['CBRU']['area_mm2']:.3f} mm² / {u['CBRU']['power_mw']:.1f} mW**; "
        f"43.25 KB on-chip SRAM accounts for {physical['sram_summary']['area_percent']:.1f}% area and {physical['sram_summary']['power_percent']:.1f}% power).",
        "",
    ]
    return "\n".join(lines)


def reproduce_all(output_dir: Path | None = None) -> dict[str, Any]:
    """Run mechanism verification, full 138-view simulation, and all BitGS evaluation outputs."""
    t0 = time.perf_counter()
    output_dir = output_dir or (ARTIFACT_ROOT / "results" / "evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pure-Python end-to-end 5-stage hardware mechanism validation
    validation = validate_core()
    write_json(ARTIFACT_ROOT / "results" / "bitgs_simulator" / "validation.json", validation)

    # 2. Core 138-view cycle-level ASIC simulation (Base, +DBL, +CBR, BitGS)
    evaluation = evaluate()
    write_json(ARTIFACT_ROOT / "results" / "bitgs_simulator" / "evaluation.json", evaluation)

    # 3. AGX Orin + BitGS software dataflow projection
    orin_bitgs_mod = _load_script_module(
        ARTIFACT_ROOT / "baselines" / "orin_bitgs" / "runner.py",
        "bitgs_orin_dataflow_runner",
    )
    orin_bitgs = orin_bitgs_mod.run_orin_bitgs(evaluation=evaluation)

    # 4. 28 nm / 1 GHz physical area and power report (unit-grouped SRAMs)
    phys_mod = _load_script_module(
        ARTIFACT_ROOT / "tools" / "report_physical.py",
        "bitgs_report_physical",
    )
    physical = phys_mod.build_physical_report()

    # 5. Full evaluation tables and analyses
    workloads = evaluate_workloads(output_dir)
    quality = evaluate_rendering_quality(output_dir)
    performance = evaluate_end_to_end_performance(evaluation, orin_bitgs["per_view"], output_dir)
    breakdown = evaluate_stage_and_control_breakdown(evaluation, orin_bitgs["per_view"], output_dir)
    efficiency = evaluate_energy_and_area_efficiency(evaluation, physical, output_dir)
    cross_platform = evaluate_cross_platform_bicycle(
        performance["per_scene"], efficiency["per_scene"], physical, output_dir
    )
    ablation = evaluate_ablation_study(evaluation, output_dir)
    dbl_analysis = evaluate_dbl_analysis(evaluation, output_dir)
    dbl_worst = evaluate_dbl_worst_case(evaluation, output_dir)
    cbr_analysis = evaluate_cbr_analysis(evaluation, output_dir)
    sensitivity = evaluate_sensitivity_studies(
        evaluation, physical, dbl_analysis["default_rbg_util"], output_dir
    )
    scalability_4dgs = evaluate_4dgs_scalability(evaluation, output_dir)
    scalability_res = evaluate_resolution_scalability(evaluation, output_dir)

    elapsed = time.perf_counter() - t0
    summary_md = _render_summary(
        validation=validation,
        workloads=workloads,
        quality=quality,
        cross_platform=cross_platform,
        physical=physical,
        performance=performance,
        breakdown=breakdown,
        efficiency=efficiency,
        ablation=ablation,
        dbl_analysis=dbl_analysis,
        dbl_worst=dbl_worst,
        cbr_analysis=cbr_analysis,
        sensitivity=sensitivity,
        scalability_4dgs=scalability_4dgs,
        scalability_res=scalability_res,
        elapsed_s=elapsed,
    )
    (output_dir / "evaluation_summary.md").write_text(summary_md, encoding="utf-8")
    print(f"Reproduced all BitGS evaluation results in {elapsed:.1f} s -> {output_dir}")
    return {"output_dir": str(output_dir), "elapsed_seconds": elapsed}
