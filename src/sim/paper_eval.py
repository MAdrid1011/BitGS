from __future__ import annotations

import importlib.util
from pathlib import Path
import statistics
import time
from typing import Any

from .config import ARTIFACT_ROOT
from .evaluate import evaluate
from .paper import (
    generate_fig7_performance,
    generate_fig8_breakdown,
    generate_fig9_efficiency,
    generate_fig10_ablation,
    generate_fig11_dbl_analysis,
    generate_fig12_dbl_worst_case,
    generate_fig13_and_fig14_cbr,
    generate_fig18_4dgs,
    generate_fig19_resolution,
    generate_figs15_to_17_sensitivity,
    generate_table1_workloads,
    generate_table2_quality,
    generate_table3_cross_platform,
)
from .paper.common import SCENES, geomean, write_json


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _format_summary_md(
    *,
    table1: list[dict[str, Any]],
    table2: list[dict[str, Any]],
    table3: list[dict[str, Any]],
    physical: dict[str, Any],
    fig7: dict[str, Any],
    fig8: dict[str, Any],
    fig9: dict[str, Any],
    fig10: dict[str, Any],
    fig11: dict[str, Any],
    fig12: dict[str, Any],
    fig13_14: dict[str, Any],
    sens: dict[str, Any],
    fig18: dict[str, Any],
    fig19: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# BitGS Paper Evaluation Summary (Reproduced)",
        "",
        "All tables (Tables I–IV) and figures (Figs. 7–19) reproduced directly by the BitGS simulator.",
        "",
    ]

    # Table I & II
    total_views = sum(int(r["test_views"]) for r in table1)
    mean_fid_psnr = statistics.fmean(float(r["bitgs_fidelity_psnr_db"]) for r in table2)
    min_fid_psnr = min(float(r["bitgs_min_fidelity_psnr_db"]) for r in table2)
    lines += [
        "## Tables I & II: Workloads and Rendering Quality",
        f"- Static 3DGS workload: {len(table1)} scenes, {total_views} official test views.",
        f"- BitGS vs FP32 equal-scene fidelity: **{mean_fid_psnr:.3f} dB PSNR** (worst view **{min_fid_psnr:.3f} dB**).",
        "",
        "| Scene | Gaussians | Resolution | Views | FP32 PSNR | SizeGS PSNR | BitGS PSNR | Fidelity PSNR |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    t1_map = {r["scene_key"]: r for r in table1}
    for r in table2:
        t1 = t1_map[r["scene_key"]]
        lines.append(
            f"| {r['scene']} | {t1['gaussians_millions']:.2f}M | {t1['resolution']} | {r['views']} | "
            f"{r['fp32_psnr_db']:.3f} | {r['sizegs_psnr_db']:.3f} | {r['bitgs_psnr_db']:.3f} | {r['bitgs_fidelity_psnr_db']:.3f} |"
        )
    lines.append("")

    # Fig. 7
    f7_sum = {r["method"]: float(r["six_scene_geomean_speedup_vs_orin"]) for r in fig7["summary"]}
    f7_bitgs = [r for r in fig7["per_scene"] if r["method"] == "BitGS"]
    f7_degs = {r["scene"]: r for r in fig7["per_scene"] if r["method"] == "DeGS-64"}
    f7_dsize = {r["scene"]: r for r in fig7["per_scene"] if r["method"] == "DeGS-64 + SizeGS"}
    vs_degs = [float(r["speedup_vs_orin"]) / float(f7_degs[r["scene"]]["speedup_vs_orin"]) for r in f7_bitgs]
    vs_dsize = [float(r["speedup_vs_orin"]) / float(f7_dsize[r["scene"]]["speedup_vs_orin"]) for r in f7_bitgs]
    p95_vals = [float(r["p95_steady_state_frame_interval_ms"]) for r in f7_bitgs]
    lines += [
        "## Fig. 7: End-to-End Speedup and P95 Latency",
        f"- **BitGS vs AGX Orin**: **{f7_sum['BitGS']:.3f}×** geomean ({min(float(r['speedup_vs_orin']) for r in f7_bitgs):.3f}×–{max(float(r['speedup_vs_orin']) for r in f7_bitgs):.3f}×)",
        f"- **BitGS vs DeGS-64**: **{geomean(vs_degs):.3f}×** geomean ({min(vs_degs):.3f}×–{max(vs_degs):.3f}×)",
        f"- **BitGS vs DeGS-64 + SizeGS**: **{geomean(vs_dsize):.3f}×** geomean ({min(vs_dsize):.3f}×–{max(vs_dsize):.3f}×)",
        f"- **Orin + BitGS Dataflow vs Orin**: **{f7_sum['Orin + BitGS Dataflow']:.3f}×** geomean",
        f"- **BitGS P95 steady-state interval**: **{min(p95_vals):.3f}–{max(p95_vals):.3f} ms**",
        "",
    ]

    # Fig. 8
    ctrl_pcts = [float(r["total_control_percent"]) for r in fig8["control_per_scene"]]
    norm_svc = [float(r["bitgs_normalized_service_vs_orin_df"]) for r in fig8["control_per_scene"]]
    lines += [
        "## Fig. 8: Five-Stage Breakdown & Control Overhead",
        f"- Normalized cumulative service time vs Orin+DF: **{min(norm_svc):.3f}–{max(norm_svc):.3f}**",
        f"- Total 4-module control overhead share: **{min(ctrl_pcts):.2f}%–{max(ctrl_pcts):.2f}%**",
        "",
    ]

    # Fig. 9
    f9_bitgs = [r for r in fig9["per_scene"] if r["method"] == "BitGS"]
    e_eff = [float(r["system_energy_efficiency_vs_degs"]) for r in f9_bitgs]
    a_eff = [float(r["area_efficiency_vs_degs"]) for r in f9_bitgs]
    tot_e = [float(r["total_energy_mj_per_frame"]) for r in f9_bitgs]
    lines += [
        "## Fig. 9: System Energy & Area Efficiency",
        f"- BitGS total energy: **{min(tot_e):.3f}–{max(tot_e):.3f} mJ/frame**",
        f"- Energy efficiency vs DeGS-64: **{min(e_eff):.2f}×–{max(e_eff):.2f}×** (geomean {geomean(e_eff):.3f}×)",
        f"- Area efficiency vs DeGS-64: **{min(a_eff):.2f}×–{max(a_eff):.2f}×** (geomean {geomean(a_eff):.3f}×)",
        "",
    ]

    # Table III
    lines += [
        "## Table III: Cross-Platform Comparison (Bicycle, 1237×822)",
        "| Platform | Process | Area (mm²) | Power (W) | FPS | FPS/W | FPS/mm² |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in table3:
        lines.append(
            f"| {r['platform']} | {r['process']} | {r['area_mm2']:.3f} | {r['system_power_w']:.3f} | "
            f"{r['throughput_fps']:.3f} | {r['native_fps_per_w']:.3f} | {r['native_fps_per_mm2']:.3f} |"
        )
    lines.append("")

    # Table IV
    lines += [
        "## Table IV: 28 nm / 1 GHz Core Area & Power",
        f"- Total BitGS core die: **{physical['total']['area_mm2']:.3f} mm²**, **{physical['total']['power_mw']:.1f} mW** "
        f"({physical['comparison']['area_vs_degs']:.3f}× area, {physical['comparison']['power_vs_degs']:.3f}× power vs DeGS-64).",
        "- See `results/bitgs_rtl/physical.md` for the full hierarchical breakdown.",
        "",
    ]

    # Fig. 10
    f10 = {r["variant"]: r for r in fig10["summary"]}
    lines += [
        "## Fig. 10: Iso-Hardware Ablation",
        f"- `+DBL`: **{f10['+DBL']['geomean_single_frame_speedup_vs_base']:.3f}×** single-frame, **{f10['+DBL']['geomean_normalized_dram_reads']:.3f}** norm DRAM reads",
        f"- `+CBR`: **{f10['+CBR']['geomean_single_frame_speedup_vs_base']:.3f}×** single-frame, **{f10['+CBR']['geomean_normalized_dram_reads']:.3f}** norm DRAM reads",
        f"- `BitGS`: **{f10['BitGS']['geomean_single_frame_speedup_vs_base']:.3f}×** single-frame (**{f10['BitGS']['geomean_steady_state_speedup_vs_base']:.3f}×** steady-state), **{f10['BitGS']['geomean_normalized_dram_reads']:.3f}** norm DRAM reads",
        "",
    ]

    # Figs. 11–14
    f11_dbl = [r for r in fig11["strategy_per_scene"] if r["method"] == "DBL"]
    f11_cam = [r for r in fig11["micro_per_scene"] if r["step"] == "+RF-CAM"]
    f13_cbr = [r for r in fig13_14["fig13_per_scene"] if r["panel"] == "strategy" and r["configuration"] == "CBR"]
    sp = fig13_14["fig14_spearman"]
    w12 = fig12["worst"]
    w14 = fig13_14["fig14_worst"]
    lines += [
        "## Figs. 11–14: DBL & CBR Deep-Dive and Worst-Case Views",
        f"- **Fig. 11 (DBL)**: RF-CAM hit **{min(float(r['rf_cam_hit_rate']) for r in f11_dbl)*100:.2f}%–{max(float(r['rf_cam_hit_rate']) for r in f11_dbl)*100:.2f}%**, "
        f"Stage-4 speedup vs Reactive **{min(float(r['stage4_speedup_vs_reactive']) for r in f11_cam):.2f}×–{max(float(r['stage4_speedup_vs_reactive']) for r in f11_cam):.2f}×**.",
        f"- **Fig. 12 (DBL worst view)**: `{w12['scene']}` view `{w12['view_index']}` (+DBL single-frame **{float(w12['dbl_single_frame_speedup']):.3f}×**, full BitGS **{float(w12['bitgs_single_frame_speedup']):.3f}×**).",
        f"- **Fig. 13 (CBR)**: **{min(float(r['average_4x4_blocks_per_channel']) for r in f13_cbr):.3f}–{max(float(r['average_4x4_blocks_per_channel']) for r in f13_cbr):.3f}** 4×4 blocks/ch "
        f"(**{min(float(r['block_reduction']) for r in f13_cbr)*100:.2f}%–{max(float(r['block_reduction']) for r in f13_cbr)*100:.2f}%** reduction), Stage-5 speedup **{min(float(r['s5_speedup_vs_fp32']) for r in f13_cbr):.2f}×–{max(float(r['s5_speedup_vs_fp32']) for r in f13_cbr):.2f}×**.",
        f"- **Fig. 14 (CBR worst view)**: `{w14['scene']}` view `{w14['view_index']}` (CBR marginal **{float(w14['cbr_marginal_single_frame_speedup']):.3f}×**); "
        f"Spearman ρ: post-reuse blocks **{sp['speedup_vs_post_reuse_blocks']:.3f}**, reuse retention **{sp['speedup_vs_reuse_retention']:.3f}**, RGB spread **{sp['speedup_vs_rgb_diagonal_spread']:.3f}**.",
        "",
    ]

    # Figs. 15–19
    f18_sum = {r["method"]: float(r["geomean_speedup_vs_orin"]) for r in fig18["summary"]}
    f18_rows = fig18["per_scene"]
    f19_4k = [r for r in fig19["per_scene"] if r["resolution"] == "4K"]
    lines += [
        "## Figs. 15–19: Sensitivity & Scalability (4DGS, 4K)",
        f"- **Figs. 15–17**: Sweeps completed for RF-CAM (8–128), DBLU window (8–128), and Morton (G, b) configs on Bicycle & DrJohnson (`fig15/16/17_*.csv`).",
        f"- **Fig. 18 (4DGS)**: BitGS **{f18_sum['BitGS']:.2f}×** vs Orin ({min(r['bitgs_speedup_vs_orin'] for r in f18_rows):.2f}×–{max(r['bitgs_speedup_vs_orin'] for r in f18_rows):.2f}×), "
        f"**{geomean(r['bitgs_speedup_vs_qi'] for r in f18_rows):.2f}×** vs QI-4DGS, **{geomean(r['bitgs_speedup_vs_gspim'] for r in f18_rows):.2f}×** vs GSPIM.",
        f"- **Fig. 19 (4K resolution)**: BitGS maintains **{min(r['bitgs_fps'] for r in f19_4k):.2f}–{max(r['bitgs_fps'] for r in f19_4k):.2f} FPS** "
        f"(**{min(r['bitgs_speedup_vs_degs'] for r in f19_4k):.2f}×–{max(r['bitgs_speedup_vs_degs'] for r in f19_4k):.2f}×** vs DeGS-64, "
        f"**{min(r['bitgs_speedup_vs_orin'] for r in f19_4k):.2f}×–{max(r['bitgs_speedup_vs_orin'] for r in f19_4k):.2f}×** vs Orin).",
        "",
    ]
    return "\n".join(lines)


def reproduce_all(output_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir = output_dir or (ARTIFACT_ROOT / "results" / "paper")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Core BitGS 138-view ASIC cycle simulator
    evaluation = evaluate()
    write_json(ARTIFACT_ROOT / "results" / "bitgs_simulator" / "evaluation.json", evaluation)

    # 2. Orin + BitGS software dataflow projection
    orin_mod = _load_module("orin_bitgs_runner", ARTIFACT_ROOT / "baselines" / "orin_bitgs" / "runner.py")
    orin_bitgs = orin_mod.run_orin_bitgs(evaluation=evaluation)

    # 3. 28 nm physical area & power report (Table IV)
    phys_mod = _load_module("report_physical", ARTIFACT_ROOT / "tools" / "report_physical.py")
    physical = phys_mod.build_physical_report()

    # 4. Paper tables & figures (Tables I-III, Figs. 7-19)
    table1 = generate_table1_workloads(output_dir)
    table2 = generate_table2_quality(output_dir)
    fig7 = generate_fig7_performance(evaluation, orin_bitgs["per_view"], output_dir)
    fig8 = generate_fig8_breakdown(evaluation, orin_bitgs["per_view"], output_dir)
    fig9 = generate_fig9_efficiency(evaluation, physical, output_dir)
    table3 = generate_table3_cross_platform(fig7["per_scene"], fig9["per_scene"], physical, output_dir)
    fig10 = generate_fig10_ablation(evaluation, output_dir)
    fig11 = generate_fig11_dbl_analysis(evaluation, output_dir)
    fig12 = generate_fig12_dbl_worst_case(evaluation, output_dir)
    fig13_14 = generate_fig13_and_fig14_cbr(evaluation, output_dir)
    sens = generate_figs15_to_17_sensitivity(evaluation, physical, fig11["default_rbg_util"], output_dir)
    fig18 = generate_fig18_4dgs(evaluation, output_dir)
    fig19 = generate_fig19_resolution(evaluation, output_dir)

    summary_md = _format_summary_md(
        table1=table1,
        table2=table2,
        table3=table3,
        physical=physical,
        fig7=fig7,
        fig8=fig8,
        fig9=fig9,
        fig10=fig10,
        fig11=fig11,
        fig12=fig12,
        fig13_14=fig13_14,
        sens=sens,
        fig18=fig18,
        fig19=fig19,
    )
    (output_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    elapsed = time.perf_counter() - t0
    tc = evaluation["target_comparison"]
    print(
        f"Reproduced Tables I-IV & Figs. 7-19 in {elapsed:.2f}s -> {output_dir.relative_to(ARTIFACT_ROOT)}/summary.md\n"
        f"  BitGS vs DeGS-64: {tc['cross_scene_bitgs_speedup_vs_degs']:.3f}x | "
        f"BitGS vs Orin: {tc['cross_scene_bitgs_speedup_vs_orin']:.3f}x | "
        f"Orin+DF vs Orin: {orin_bitgs['manifest']['cross_scene_geomean_throughput_speedup_vs_orin']:.3f}x\n"
        f"  28 nm core: {physical['total']['area_mm2']:.3f} mm^2, {physical['total']['power_mw']:.1f} mW"
    )
    return {"elapsed_s": elapsed, "output_dir": str(output_dir)}
