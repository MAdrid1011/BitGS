from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import statistics
from typing import Any

from ..config import ARTIFACT_ROOT
from .common import (
    DISPLAY_NAMES,
    SCENES,
    data_path,
    geomean,
    index_views,
    percentile,
    read_csv,
    read_json,
    write_csv,
)

SCALAR_ATTRIBUTE_STREAMS = 3 + 3 + 4 + 1 + 3 * 16  # 59 FP32 parameters per Gaussian

# Published DeGS vs. GCC Bicycle throughput and energy-efficiency ratios.
DEGS_GCC_THROUGHPUT_BASE = 54.144531
DEGS_GCC_THROUGHPUT_GCC = 47.402344
DEGS_GCC_THROUGHPUT_DEGS = 24.875
DEGS_GCC_ENERGY_BASE = 129.4375
DEGS_GCC_ENERGY_GCC = 112.488281
DEGS_GCC_ENERGY_DEGS = 99.769531

# DeepScaleTool 8->28 nm and log-log 4->28 nm process normalization factors.
POWER_8_TO_28 = 1.98
AREA_8_TO_28 = 3.43
POWER_4_TO_28 = (28.0 / 4.0) ** (math.log(POWER_8_TO_28) / math.log(28.0 / 8.0))
AREA_4_TO_28 = (28.0 / 4.0) ** (math.log(AREA_8_TO_28) / math.log(28.0 / 8.0))


def evaluate_workloads(output_dir: Path) -> list[dict[str, Any]]:
    """Static 3DGS evaluation workloads across 6 scenes and 138 official test views."""
    logical = read_csv(data_path("traces", "logical_traffic_views.csv"))
    rows: list[dict[str, Any]] = []
    for scene in SCENES:
        selected = [r for r in logical if r["scene"] == scene]
        gaussians = int(selected[0]["gaussians"])
        fp32_size_gb = gaussians * SCALAR_ATTRIBUTE_STREAMS * 4 / (1024.0**3)
        rows.append(
            {
                "scene": DISPLAY_NAMES[scene],
                "scene_key": scene,
                "gaussians": gaussians,
                "gaussians_millions": round(gaussians / 1e6, 2),
                "fp32_size_gb": round(fp32_size_gb, 2),
                "width": int(selected[0]["width"]),
                "height": int(selected[0]["height"]),
                "resolution": f"{selected[0]['width']}x{selected[0]['height']}",
                "tiles_16x16": int(selected[0]["tiles"]),
                "test_views": len(selected),
            }
        )
    write_csv(output_dir / "workloads.csv", rows)
    return rows


def _load_fp32_quality_by_scene() -> dict[str, dict[str, float | int]]:
    rows = read_csv(data_path("quality", "fp32_quality_views.csv"))
    by_scene: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_scene[str(row["scene"])].append(row)
    result: dict[str, dict[str, float | int]] = {}
    for scene in SCENES:
        sel = by_scene[scene]
        result[scene] = {
            "views": len(sel),
            "mean_fp32_gt_psnr_db": statistics.fmean(float(r["psnr_db"]) for r in sel),
            "mean_fp32_gt_ssim": statistics.fmean(float(r["ssim"]) for r in sel),
            "mean_fp32_gt_lpips_vgg": statistics.fmean(float(r["lpips_vgg"]) for r in sel),
        }
    return result


def evaluate_rendering_quality(output_dir: Path) -> list[dict[str, Any]]:
    """Rendering quality comparison across FP32, SizeGS, and BitGS."""
    quality_path = ARTIFACT_ROOT / "results" / "quality" / "quality.json"
    bitgs_quality = read_json(quality_path) if quality_path.is_file() else None
    fp32_ref = _load_fp32_quality_by_scene()
    sizegs_rows = {
        row["scene"]: row
        for row in read_csv(data_path("baselines", "sizegs", "quality_per_scene.csv"))
    }
    rows: list[dict[str, Any]] = []
    for scene in SCENES:
        sq = sizegs_rows[scene]
        if bitgs_quality is not None and scene in bitgs_quality.get("per_scene", {}):
            bq = bitgs_quality["per_scene"][scene]
            views = int(bq["views"])
            fp32_psnr = float(bq["mean_fp32_gt_psnr_db"])
            fp32_ssim = float(bq["mean_fp32_gt_ssim"])
            fp32_lpips = float(bq["mean_fp32_gt_lpips_vgg"])
            bitgs_psnr = float(bq["mean_bitgs_gt_psnr_db"])
            bitgs_ssim = float(bq["mean_bitgs_gt_ssim"])
            bitgs_lpips = float(bq["mean_bitgs_gt_lpips_vgg"])
            fid_psnr: float | str = float(bq["mean_fidelity_psnr_db"])
            fid_min_psnr: float | str = float(bq["minimum_fidelity_psnr_db"])
            fid_ssim: float | str = float(bq["mean_fidelity_ssim"])
            fid_lpips: float | str = float(bq["mean_fidelity_lpips_vgg"])
            source = "cuda_rendered"
        else:
            ref = fp32_ref[scene]
            views = int(ref["views"])
            fp32_psnr = float(ref["mean_fp32_gt_psnr_db"])
            fp32_ssim = float(ref["mean_fp32_gt_ssim"])
            fp32_lpips = float(ref["mean_fp32_gt_lpips_vgg"])
            bitgs_psnr = fp32_psnr
            bitgs_ssim = fp32_ssim
            bitgs_lpips = fp32_lpips
            fid_psnr = ""
            fid_min_psnr = ""
            fid_ssim = ""
            fid_lpips = ""
            source = "fp32_reference_pending_cuda_quality"
        rows.append(
            {
                "scene": DISPLAY_NAMES[scene],
                "scene_key": scene,
                "views": views,
                "fp32_psnr_db": fp32_psnr,
                "fp32_ssim": fp32_ssim,
                "fp32_lpips": fp32_lpips,
                "sizegs_psnr_db": float(sq["mean_sizegs_gt_psnr_db"]),
                "sizegs_ssim": float(sq["mean_sizegs_gt_ssim"]),
                "sizegs_lpips": float(sq["mean_sizegs_gt_lpips_vgg"]),
                "bitgs_psnr_db": bitgs_psnr,
                "bitgs_ssim": bitgs_ssim,
                "bitgs_lpips": bitgs_lpips,
                "bitgs_fidelity_psnr_db": fid_psnr,
                "bitgs_min_fidelity_psnr_db": fid_min_psnr,
                "bitgs_fidelity_ssim": fid_ssim,
                "bitgs_fidelity_lpips": fid_lpips,
                "quality_source": source,
            }
        )
    write_csv(output_dir / "rendering_quality.csv", rows)
    return rows


def evaluate_end_to_end_performance(
    evaluation: dict[str, Any],
    orin_bitgs_views: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    """Six-method steady-state throughput speedup and P95 frame interval across 138 views."""
    clock_hz = int(evaluation["resolved_configuration"]["hardware"]["clock_hz"])
    orin_rows = read_csv(data_path("baselines", "orin", "per_view.csv"))
    sizegs_rows = [
        r
        for r in read_csv(data_path("baselines", "sizegs", "orin_per_view.csv"))
        if r["variant"] == "sizegs"
    ]
    degs_rows = read_csv(data_path("baselines", "degs", "per_view.csv"))
    degs_sizegs_rows = read_csv(data_path("baselines", "degs", "sizegs_per_view.csv"))
    bitgs_rows = evaluation["per_view"]["asic_bitgs"]

    def intervals(rows: list[dict[str, Any]], field: str, scale: float = 1.0) -> dict[tuple[str, int], float]:
        return {(str(r["scene"]), int(r["view_index"])): float(r[field]) * scale for r in rows}

    methods = {
        "AGX Orin": intervals(orin_rows, "gpu_median_ms"),
        "Orin + SizeGS": intervals(sizegs_rows, "gpu_median_ms"),
        "Orin + BitGS Dataflow": intervals(orin_bitgs_views, "bitgs_dataflow_ms"),
        "DeGS-64": intervals(degs_rows, "steady_state_frame_interval_ms"),
        "DeGS-64 + SizeGS": intervals(degs_sizegs_rows, "steady_state_frame_interval_ms"),
        "BitGS": intervals(bitgs_rows, "throughput_cycles", scale=1000.0 / clock_hz),
    }

    per_scene: list[dict[str, Any]] = []
    scene_speedups: dict[str, list[float]] = {m: [] for m in methods}
    for method, values in methods.items():
        for scene in SCENES:
            selected = [v for (s, _), v in values.items() if s == scene]
            base = [v for (s, _), v in methods["AGX Orin"].items() if s == scene]
            median_ms = statistics.median(selected)
            speedup = statistics.median(base) / median_ms
            scene_speedups[method].append(speedup)
            per_scene.append(
                {
                    "method": method,
                    "scene": scene,
                    "views": len(selected),
                    "median_steady_state_frame_interval_ms": median_ms,
                    "median_steady_state_fps": 1000.0 / median_ms,
                    "p95_steady_state_frame_interval_ms": percentile(selected, 0.95),
                    "speedup_vs_orin": speedup,
                }
            )

    summary = [
        {
            "method": method,
            "six_scene_geomean_speedup_vs_orin": geomean(speedups),
        }
        for method, speedups in scene_speedups.items()
    ]
    write_csv(output_dir / "end_to_end_performance_per_scene.csv", per_scene)
    write_csv(output_dir / "end_to_end_performance_summary.csv", summary)
    return {"per_scene": per_scene, "summary": summary}


def evaluate_stage_and_control_breakdown(
    evaluation: dict[str, Any],
    orin_bitgs_views: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    """Five-stage service breakdown (BitGS vs. Orin + BitGS Dataflow) and per-unit control overhead."""
    orin_rows = index_views(orin_bitgs_views)
    stage_rows = index_views(read_csv(data_path("traces", "stage_views.csv")))
    logical_rows = index_views(read_csv(data_path("traces", "logical_traffic_views.csv")))
    progressive_rows = index_views(
        r
        for r in read_csv(data_path("traces", "complete_traffic_model_views.csv"))
        if int(r["target_average_mantissa_bits"]) == 23
    )
    orin_config = read_json(ARTIFACT_ROOT / "baselines" / "orin_bitgs" / "config.json")
    bitgs_rows = index_views(evaluation["per_view"]["asic_bitgs"])

    hardware = evaluation["resolved_configuration"]["hardware"]
    clock_hz = int(hardware["clock_hz"])
    dram = hardware["dram"]
    ppu = hardware["ppu"]
    qisu = hardware["qisu"]
    dblu = hardware["dblu"]
    cycle_ms = 1000.0 / clock_hz
    views_per_scene = {s: sum(k[0] == s for k in orin_rows) for s in SCENES}

    stage_per_view: list[dict[str, Any]] = []
    control_per_view: list[dict[str, Any]] = []

    for key in sorted(orin_rows):
        scene, view_index = key
        orin = orin_rows[key]
        measured = stage_rows[key]
        logical = logical_rows[key]

        raw_stage = {
            name: float(measured[f"{name}_ms"])
            for name in ("projection", "sh", "sort", "offset", "raster", "other", "unattributed")
        }
        raw_total = sum(raw_stage.values())
        normalization = float(orin["orin_gpu_median_ms"]) / raw_total
        read_ratio = float(orin["coordinated_read_ratio"])
        skip_fraction = float(orin["contribution_skip_fraction"])
        memory: dict[str, float] = {}
        compute: dict[str, float] = {}
        for name in ("projection", "sh", "sort", "raster"):
            mem_frac = float(orin_config["memory_dependency_stall_share"][scene][name])
            memory[name] = raw_stage[name] * mem_frac * read_ratio * normalization
            comp_ratio = 1.0 - skip_fraction if name == "raster" else 1.0
            compute[name] = raw_stage[name] * (1.0 - mem_frac) * comp_ratio * normalization

        orin_stages = {
            "s1_ms": memory["projection"] + memory["sh"],
            "s2_ms": compute["projection"],
            "s3_ms": memory["sort"] + compute["sort"] + raw_stage["offset"] * normalization,
            "s4_ms": memory["raster"],
            "s5_ms": compute["sh"]
            + compute["raster"]
            + (raw_stage["other"] + raw_stage["unattributed"]) * normalization,
        }
        orin_sum = sum(orin_stages.values())
        stage_per_view.append(
            {
                "method": "Orin + BitGS Dataflow",
                "scene": scene,
                "view_index": view_index,
                "s1_online_ms": orin_stages["s1_ms"],
                "s1_gtu_amortized_ms": 0.0,
                **orin_stages,
                "resident_service_sum_ms": orin_sum,
                "amortized_service_sum_ms": orin_sum,
            }
        )

        bitgs = bitgs_rows[key]
        progressive = progressive_rows[key]
        initial_encoded_bits = 8.0 + (32.0 + 8.0) / 16.0
        initial_attr_bytes = (
            float(progressive["progressive_attribute_payload_read_bytes"])
            * initial_encoded_bits
            / 32.0
        )
        dblu_initial_cycles = (
            float(bitgs["dblu_cycles"]) * initial_attr_bytes / float(bitgs["dblu_logical_bytes"])
        )
        online_expand_cycles = int(
            int(bitgs["ppu_initial_correction_cycles"])
            // int(ppu["combined_refinement_batch_cycles"])
        )
        gtu_once_cycles = (
            math.ceil(int(logical["gaussians"]) / int(ppu["group_size"])) * SCALAR_ATTRIBUTE_STREAMS
        )
        gtu_amortized_cycles = gtu_once_cycles / views_per_scene[scene]
        bitgs_stages = {
            "s1_ms": (dblu_initial_cycles + online_expand_cycles + gtu_amortized_cycles) * cycle_ms,
            "s2_ms": (int(bitgs["ppu_cycles"]) - online_expand_cycles) * cycle_ms,
            "s3_ms": int(bitgs["qisu_cycles"]) * cycle_ms,
            "s4_ms": (int(bitgs["dblu_cycles"]) - dblu_initial_cycles) * cycle_ms,
            "s5_ms": int(bitgs["cbru_cycles"]) * cycle_ms,
        }
        resident_sum = int(bitgs["latency_cycles"]) * cycle_ms
        amortized_sum = sum(bitgs_stages.values())
        stage_per_view.append(
            {
                "method": "BitGS",
                "scene": scene,
                "view_index": view_index,
                "s1_online_ms": (dblu_initial_cycles + online_expand_cycles) * cycle_ms,
                "s1_gtu_amortized_ms": gtu_amortized_cycles * cycle_ms,
                **bitgs_stages,
                "resident_service_sum_ms": resident_sum,
                "amortized_service_sum_ms": amortized_sum,
            }
        )

        refinement_batches = math.ceil(float(bitgs["ppu_refinement_tasks"]) / int(ppu["lanes"]))
        ppu_switch_cycles = math.ceil(
            (int(bitgs["ppu_group_batches"]) + refinement_batches)
            / int(qisu["ordered_fifo_entries"])
        )
        ppu_feedback_cycles = refinement_batches
        qisu_overlap_cycles = min(int(bitgs["qisu_cycles"]), refinement_batches)
        qisu_overflow = max(0, int(logical["intersections"]) - int(logical["tiles"]) * 256)
        qisu_spill_cycles = math.ceil(
            qisu_overflow * (96 / 8) * clock_hz / float(dram["peak_read_bytes_per_second"])
        )
        dblu_rf_cam_cycles = int(logical["tiles"]) * int(dblu["cam_lookup_cycles"])
        dblu_rrm_cycles = int(logical["tiles"]) * int(dblu["request_merge_cycles"])
        refinement_block_bytes = int(ppu["group_size"]) * 4 // 8
        dblu_rbg_flush_cycles = math.ceil(
            int(logical["tiles"])
            * (int(dram["burst_bytes"]) - refinement_block_bytes)
            * clock_hz
            / float(dram["peak_read_bytes_per_second"])
        )
        cbru_rounding_cycles = max(
            0,
            int(bitgs["cbru_rounding_check_cycles"])
            - max(int(bitgs["cbru_product_cycles"]), int(bitgs["cbru_gcu_cycles"])),
        )
        cbru_cpc_cycles = int(logical["tiles"]) * 2

        ppu_ctrl = (ppu_switch_cycles + ppu_feedback_cycles) * cycle_ms
        qisu_ctrl = (qisu_overlap_cycles + qisu_spill_cycles) * cycle_ms
        dblu_ctrl = (dblu_rf_cam_cycles + dblu_rrm_cycles + dblu_rbg_flush_cycles) * cycle_ms
        cbru_ctrl = (cbru_rounding_cycles + cbru_cpc_cycles) * cycle_ms
        total_ctrl = ppu_ctrl + qisu_ctrl + dblu_ctrl + cbru_ctrl
        control_per_view.append(
            {
                "scene": scene,
                "view_index": view_index,
                "ppu_control_ms": ppu_ctrl,
                "qisu_control_ms": qisu_ctrl,
                "dblu_control_ms": dblu_ctrl,
                "cbru_control_ms": cbru_ctrl,
                "total_control_ms": total_ctrl,
                "control_fraction_of_amortized_service": total_ctrl / amortized_sum,
            }
        )

    stage_per_scene: list[dict[str, Any]] = []
    for method in ("Orin + BitGS Dataflow", "BitGS"):
        for scene in SCENES:
            selected = [r for r in stage_per_view if r["method"] == method and r["scene"] == scene]
            row: dict[str, Any] = {"method": method, "scene": scene, "views": len(selected)}
            for field in (
                "s1_online_ms",
                "s1_gtu_amortized_ms",
                "s1_ms",
                "s2_ms",
                "s3_ms",
                "s4_ms",
                "s5_ms",
                "resident_service_sum_ms",
                "amortized_service_sum_ms",
            ):
                row[field] = statistics.fmean(float(item[field]) for item in selected)
            for s in ("s1", "s2", "s3", "s4", "s5"):
                row[f"{s}_fraction"] = row[f"{s}_ms"] / row["amortized_service_sum_ms"]
            stage_per_scene.append(row)

    control_per_scene: list[dict[str, Any]] = []
    for scene in SCENES:
        selected = [r for r in control_per_view if r["scene"] == scene]
        bitgs_stage = next(
            r for r in stage_per_scene if r["method"] == "BitGS" and r["scene"] == scene
        )
        orin_stage = next(
            r
            for r in stage_per_scene
            if r["method"] == "Orin + BitGS Dataflow" and r["scene"] == scene
        )
        row = {"scene": scene, "views": len(selected)}
        for field in ("ppu_control_ms", "qisu_control_ms", "dblu_control_ms", "cbru_control_ms", "total_control_ms"):
            row[field] = statistics.fmean(float(item[field]) for item in selected)
        denom = float(bitgs_stage["amortized_service_sum_ms"])
        row["ppu_control_percent"] = 100.0 * row["ppu_control_ms"] / denom
        row["qisu_control_percent"] = 100.0 * row["qisu_control_ms"] / denom
        row["dblu_control_percent"] = 100.0 * row["dblu_control_ms"] / denom
        row["cbru_control_percent"] = 100.0 * row["cbru_control_ms"] / denom
        row["total_control_percent"] = 100.0 * row["total_control_ms"] / denom
        row["bitgs_normalized_service_vs_orin_df"] = denom / float(orin_stage["amortized_service_sum_ms"])
        control_per_scene.append(row)

    write_csv(output_dir / "pipeline_stage_breakdown.csv", stage_per_scene)
    write_csv(output_dir / "control_overhead_breakdown.csv", control_per_scene)
    return {"stage_per_scene": stage_per_scene, "control_per_scene": control_per_scene}


def evaluate_energy_and_area_efficiency(
    evaluation: dict[str, Any],
    physical: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """System energy (core + DRAMPower LPDDR5-6400) and native area efficiency across 6 scenes."""
    degs_phys = read_json(data_path("baselines", "degs", "degs64_published.json"))
    calibration = read_json(data_path("physical", "drampower", "calibration.json"))
    bitgs_total = physical["total"]

    phys_map = {
        "DeGS-64": {"area_mm2": float(degs_phys["area_mm2"]), "core_power_w": float(degs_phys["power_w"])},
        "DeGS-64 + SizeGS": {"area_mm2": float(degs_phys["area_mm2"]), "core_power_w": float(degs_phys["power_w"])},
        "BitGS": {"area_mm2": float(bitgs_total["area_mm2"]), "core_power_w": float(bitgs_total["power_mw"]) / 1000.0},
    }

    def load_degs(path: Path, method: str) -> list[dict[str, Any]]:
        out = []
        for r in read_csv(path):
            tb = (
                float(r["gaussian_equivalent_bytes"])
                + float(r["intersection_equivalent_bytes"])
                + float(r["frame_equivalent_bytes"])
            )
            out.append(
                {
                    "method": method,
                    "scene": r["scene"],
                    "view_index": int(r["view_index"]),
                    "frame_interval_s": float(r["steady_state_frame_interval_ms"]) / 1000.0,
                    "fps": float(r["steady_state_fps"]),
                    "dram_transferred_bytes": tb,
                }
            )
        return out

    raw = (
        load_degs(data_path("baselines", "degs", "per_view.csv"), "DeGS-64")
        + load_degs(data_path("baselines", "degs", "sizegs_per_view.csv"), "DeGS-64 + SizeGS")
        + [
            {
                "method": "BitGS",
                "scene": r["scene"],
                "view_index": int(r["view_index"]),
                "frame_interval_s": float(r["throughput_cycles"]) / 1.0e9,
                "fps": float(r["steady_state_fps"]),
                "dram_transferred_bytes": float(r["dblu_transferred_bytes"]),
            }
            for r in evaluation["per_view"]["asic_bitgs"]
        ]
    )

    burst_bytes = int(calibration["burst_bytes"])
    channels = int(calibration["channels"])
    idle_w = float(calibration["idle_power_w_per_channel"])
    read_j_per_burst = float(calibration["incremental_read_j_per_64b_burst"])
    refresh_period_s = float(calibration["refresh_interval_cycles"]) * float(calibration["tck_seconds"])
    refresh_j_per_ev = float(calibration["incremental_refresh_j_per_channel_event"])

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in raw:
        spec = phys_map[row["method"]]
        dt = row["frame_interval_s"]
        bursts = math.ceil(row["dram_transferred_bytes"] / burst_bytes)
        bg_j = channels * idle_w * dt
        rd_j = bursts * read_j_per_burst
        rf_j = channels * dt / refresh_period_s * refresh_j_per_ev
        dram_j = bg_j + rd_j + rf_j
        core_j = spec["core_power_w"] * dt
        total_j = core_j + dram_j
        grouped[(row["method"], row["scene"])].append(
            {
                **row,
                "core_energy_mj": core_j * 1000.0,
                "dram_bg_mj": bg_j * 1000.0,
                "dram_rd_mj": rd_j * 1000.0,
                "dram_rf_mj": rf_j * 1000.0,
                "dram_energy_mj": dram_j * 1000.0,
                "total_energy_mj": total_j * 1000.0,
            }
        )

    methods = ("DeGS-64", "DeGS-64 + SizeGS", "BitGS")
    per_scene: list[dict[str, Any]] = []
    for method in methods:
        spec = phys_map[method]
        for scene in SCENES:
            sel = grouped[(method, scene)]
            core_mj = statistics.median(r["core_energy_mj"] for r in sel)
            bg_mj = statistics.median(r["dram_bg_mj"] for r in sel)
            rd_mj = statistics.median(r["dram_rd_mj"] for r in sel)
            rf_mj = statistics.median(r["dram_rf_mj"] for r in sel)
            dram_mj = bg_mj + rd_mj + rf_mj
            total_mj = core_mj + dram_mj
            fps = 1.0 / statistics.median(r["frame_interval_s"] for r in sel)
            per_scene.append(
                {
                    "method": method,
                    "scene": scene,
                    "views": len(sel),
                    "steady_state_fps": fps,
                    "core_power_w": spec["core_power_w"],
                    "core_energy_mj_per_frame": core_mj,
                    "dram_background_mj_per_frame": bg_mj,
                    "dram_read_mj_per_frame": rd_mj,
                    "dram_refresh_mj_per_frame": rf_mj,
                    "dram_energy_mj_per_frame": dram_mj,
                    "total_energy_mj_per_frame": total_mj,
                    "dram_energy_share_percent": 100.0 * dram_mj / total_mj,
                    "area_mm2": spec["area_mm2"],
                    "area_efficiency_fps_per_mm2": fps / spec["area_mm2"],
                }
            )

    degs_by_scene = {r["scene"]: r for r in per_scene if r["method"] == "DeGS-64"}
    for row in per_scene:
        base = degs_by_scene[row["scene"]]
        row["system_energy_efficiency_vs_degs"] = (
            base["total_energy_mj_per_frame"] / row["total_energy_mj_per_frame"]
        )
        row["area_efficiency_vs_degs"] = (
            row["area_efficiency_fps_per_mm2"] / base["area_efficiency_fps_per_mm2"]
        )

    summary = []
    for method in methods:
        sel = [r for r in per_scene if r["method"] == method]
        summary.append(
            {
                "method": method,
                "six_scene_geomean_fps": geomean(r["steady_state_fps"] for r in sel),
                "geomean_total_energy_mj_per_frame": geomean(r["total_energy_mj_per_frame"] for r in sel),
                "geomean_area_efficiency_fps_per_mm2": geomean(r["area_efficiency_fps_per_mm2"] for r in sel),
                "geomean_energy_efficiency_vs_degs": geomean(r["system_energy_efficiency_vs_degs"] for r in sel),
                "geomean_area_efficiency_vs_degs": geomean(r["area_efficiency_vs_degs"] for r in sel),
            }
        )

    write_csv(output_dir / "energy_and_area_efficiency_per_scene.csv", per_scene)
    write_csv(output_dir / "energy_and_area_efficiency_summary.csv", summary)
    return {"per_scene": per_scene, "summary": summary}


def evaluate_cross_platform_bicycle(
    perf_per_scene: list[dict[str, Any]],
    eff_per_scene: list[dict[str, Any]],
    physical: dict[str, Any],
    output_dir: Path,
) -> list[dict[str, Any]]:
    """Cross-platform native system comparison on Bicycle (1237x822)."""
    degs_phys = read_json(data_path("baselines", "degs", "degs64_published.json"))
    quality_path = ARTIFACT_ROOT / "results" / "quality" / "quality.json"
    bitgs_quality = read_json(quality_path) if quality_path.is_file() else None
    fp32_ref = _load_fp32_quality_by_scene()
    orin_power_rows = read_csv(data_path("baselines", "orin", "power.csv"))

    def one(rows: list[dict[str, Any]], **cond: str) -> dict[str, Any]:
        return next(
            r
            for r in rows
            if all(str(r.get(k, "")).lower() == v.lower() for k, v in cond.items())
        )

    orin_perf = one(perf_per_scene, method="AGX Orin", scene="bicycle")
    degs_perf = one(perf_per_scene, method="DeGS-64", scene="bicycle")
    bitgs_perf = one(perf_per_scene, method="BitGS", scene="bicycle")
    orin_pwr_row = one(orin_power_rows, variant="AGX Orin", scene="bicycle")
    degs_eng = one(eff_per_scene, method="DeGS-64", scene="bicycle")
    bitgs_eng = one(eff_per_scene, method="BitGS", scene="bicycle")

    orin_fps = float(orin_perf["median_steady_state_fps"])
    degs_fps = float(degs_perf["median_steady_state_fps"])
    bitgs_fps = float(bitgs_perf["median_steady_state_fps"])
    orin_power_w = float(orin_pwr_row["module_total_mean_mw"]) / 1000.0
    degs_power_w = float(degs_eng["total_energy_mj_per_frame"]) * degs_fps / 1000.0
    bitgs_power_w = float(bitgs_eng["total_energy_mj_per_frame"]) * bitgs_fps / 1000.0

    if bitgs_quality is not None and "bicycle" in bitgs_quality.get("per_scene", {}):
        fp32_psnr = float(bitgs_quality["per_scene"]["bicycle"]["mean_fp32_gt_psnr_db"])
        bitgs_psnr = float(bitgs_quality["per_scene"]["bicycle"]["mean_bitgs_gt_psnr_db"])
    else:
        fp32_psnr = float(fp32_ref["bicycle"]["mean_fp32_gt_psnr_db"])
        bitgs_psnr = fp32_psnr

    tput_degs_over_gcc = (
        DEGS_GCC_THROUGHPUT_BASE - DEGS_GCC_THROUGHPUT_DEGS
    ) / (DEGS_GCC_THROUGHPUT_BASE - DEGS_GCC_THROUGHPUT_GCC)
    ee_degs_over_gcc = (
        DEGS_GCC_ENERGY_BASE - DEGS_GCC_ENERGY_DEGS
    ) / (DEGS_GCC_ENERGY_BASE - DEGS_GCC_ENERGY_GCC)
    gcc_fps = degs_fps / tput_degs_over_gcc
    gcc_power_w = degs_power_w * ee_degs_over_gcc / tput_degs_over_gcc

    # Published GSPIM Orin + 1z DRAM reference on Bicycle (1237x822).
    gspim_fps = 85.563
    gspim_area = 455.0 + 18.7172
    gspim_power_w = orin_power_w + 3.8363

    # Measured native FP32 gsplat reference on RTX 5090.
    rtx5090_fps = 350.342
    rtx5090_power_w = 543.620

    platforms = [
        ("AGX Orin", "8nm", 455.0, "1.301", orin_power_w, orin_fps, fp32_psnr, POWER_8_TO_28, AREA_8_TO_28),
        ("RTX 5090", "4nm", 750.0, "2.410", rtx5090_power_w, rtx5090_fps, fp32_psnr, POWER_4_TO_28, AREA_4_TO_28),
        ("GSPIM", "8nm+1z", gspim_area, "1.301/0.200", gspim_power_w, gspim_fps, fp32_psnr, POWER_8_TO_28, AREA_8_TO_28),
        ("GCC", "28nm", 2.711, "1.000", gcc_power_w, gcc_fps, fp32_psnr, 1.0, 1.0),
        ("DeGS-64", "28nm", float(degs_phys["area_mm2"]), "1.000", degs_power_w, degs_fps, fp32_psnr, 1.0, 1.0),
        ("BitGS", "28nm", float(physical["total"]["area_mm2"]), "1.000", bitgs_power_w, bitgs_fps, bitgs_psnr, 1.0, 1.0),
    ]

    rows = [
        {
            "platform": name,
            "scene": "Bicycle",
            "resolution": "1237x822",
            "process": proc,
            "area_mm2": area,
            "frequency_ghz": freq,
            "system_power_w": pwr,
            "throughput_fps": fps,
            "psnr_db": psnr,
            "native_fps_per_w": fps / pwr,
            "native_fps_per_mm2": fps / area,
            "equiv_28nm_fps_per_w": fps / (pwr * pf),
            "equiv_28nm_fps_per_mm2": fps / (area * af),
        }
        for name, proc, area, freq, pwr, fps, psnr, pf, af in platforms
    ]
    write_csv(output_dir / "cross_platform_comparison_bicycle.csv", rows)
    return rows


def evaluate_ablation_study(
    evaluation: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Iso-hardware ASIC ablation across Base-ASIC, +DBL, +CBR, and BitGS."""
    variants = (
        ("asic_base", "Base-ASIC"),
        ("asic_dynamic_loading", "+DBL"),
        ("asic_bit_rendering", "+CBR"),
        ("asic_bitgs", "BitGS"),
    )
    indexed = {mode: index_views(evaluation["per_view"][mode]) for mode, _ in variants}
    base = indexed["asic_base"]

    per_view: list[dict[str, Any]] = []
    for mode, label in variants:
        for key in sorted(base):
            row = indexed[mode][key]
            ref = base[key]
            per_view.append(
                {
                    "variant": label,
                    "scene": key[0],
                    "view_index": key[1],
                    "steady_state_interval_ms": int(row["throughput_cycles"]) / 1e6,
                    "single_frame_drain_ms": int(row["latency_cycles"]) / 1e6,
                    "steady_state_speedup_vs_base": int(ref["throughput_cycles"]) / int(row["throughput_cycles"]),
                    "single_frame_speedup_vs_base": int(ref["latency_cycles"]) / int(row["latency_cycles"]),
                    "dblu_logical_bytes": float(row["dblu_logical_bytes"]),
                    "traffic_ratio_vs_base": float(row["dblu_logical_bytes"]) / float(ref["dblu_logical_bytes"]),
                    "cbru_4x4_partial_product_blocks": float(row["cbru_partial_product_blocks"]),
                    "compute_ratio_vs_base": float(row["cbru_partial_product_blocks"]) / float(ref["cbru_partial_product_blocks"]),
                    "bottleneck_module": row["bottleneck_module"],
                }
            )

    per_scene: list[dict[str, Any]] = []
    for mode, label in variants:
        for scene in SCENES:
            rows = [indexed[mode][k] for k in indexed[mode] if k[0] == scene]
            brows = [base[k] for k in base if k[0] == scene]
            med_ss = statistics.median(int(r["throughput_cycles"]) for r in rows)
            base_ss = statistics.median(int(r["throughput_cycles"]) for r in brows)
            med_sf = statistics.median(int(r["latency_cycles"]) for r in rows)
            base_sf = statistics.median(int(r["latency_cycles"]) for r in brows)
            tr = sum(float(r["dblu_logical_bytes"]) for r in rows) / sum(float(r["dblu_logical_bytes"]) for r in brows)
            cr = sum(float(r["cbru_partial_product_blocks"]) for r in rows) / sum(float(r["cbru_partial_product_blocks"]) for r in brows)
            per_scene.append(
                {
                    "variant": label,
                    "scene": scene,
                    "views": len(rows),
                    "steady_state_speedup_vs_base": base_ss / med_ss,
                    "single_frame_speedup_vs_base": base_sf / med_sf,
                    "normalized_dram_reads": tr,
                    "dram_read_reduction": 1.0 - tr,
                    "compute_ratio_vs_base": cr,
                    "compute_reduction": 1.0 - cr,
                }
            )

    summary = []
    for _, label in variants:
        rows = [r for r in per_scene if r["variant"] == label]
        summary.append(
            {
                "variant": label,
                "geomean_steady_state_speedup_vs_base": geomean(r["steady_state_speedup_vs_base"] for r in rows),
                "geomean_single_frame_speedup_vs_base": geomean(r["single_frame_speedup_vs_base"] for r in rows),
                "geomean_normalized_dram_reads": geomean(r["normalized_dram_reads"] for r in rows),
                "geomean_compute_ratio_vs_base": geomean(r["compute_ratio_vs_base"] for r in rows),
            }
        )

    write_csv(output_dir / "ablation_study_per_scene.csv", per_scene)
    write_csv(output_dir / "ablation_study_summary.csv", summary)
    return {"per_view": per_view, "per_scene": per_scene, "summary": summary}
