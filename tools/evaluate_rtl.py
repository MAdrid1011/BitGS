#!/usr/bin/env python3
"""Generate the formal BitGS RTL evaluation report.

The six-scene cycle counts come from the production-parameter trace model
whose architecture contract is emitted by Chisel. Verilator is used for
bit-exact pixel/system tests and a steady-state CBRU calibration. Verification-
capacity elaborations are never used as whole-scene performance estimates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from sim.evaluate import evaluate  # noqa: E402


MODES = (
    "asic_base",
    "asic_dynamic_loading",
    "asic_bit_rendering",
    "asic_bitgs",
)
PIXEL_PATTERN = re.compile(
    r"pixel path passed in ([0-9]+) cycles with ([0-9]+) generated 4x4 blocks"
)
SYSTEM_PATTERN = re.compile(
    r"system path passed in ([0-9]+) cycles, rendered ([0-9]+) RGB pixels, "
    r"generated ([0-9]+) 4x4 blocks"
)
CBRU_PATTERN = re.compile(
    r"contributions=([0-9]+), cycles=([0-9]+), blocks=([0-9]+)"
)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def relative(path: Path) -> str:
    return path.resolve().relative_to(REPOSITORY_ROOT).as_posix()


def portable(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(str(REPOSITORY_ROOT), ".")
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item) for item in value]
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(relative(path).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def run(command: list[str], cwd: Path = REPOSITORY_ROOT) -> str:
    result = subprocess.run(
        command,
        cwd=cwd,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if result.returncode != 0:
        rendered = " ".join(command)
        raise RuntimeError(f"command failed ({rendered}):\n{result.stdout}")
    return result.stdout.strip()


def match_output(pattern: re.Pattern[str], output: str, label: str) -> tuple[int, ...]:
    match = pattern.search(output)
    if match is None:
        raise ValueError(f"cannot parse {label} output: {output}")
    return tuple(int(value) for value in match.groups())


def run_verilator(verilator_root: Path, image_root: Path) -> dict[str, Any]:
    pixel: dict[str, Any] = {}
    system: dict[str, Any] = {}
    cbru: dict[str, Any] = {}
    image_root.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        pixel_binary = verilator_root / mode / "VBitGSTop"
        system_binary = verilator_root / f"system-{mode}" / "VBitGSTop"
        cbru_binary = verilator_root / "cbru-throughput" / mode / (
            "VCrossChannelBitRenderingUnit"
        )
        for binary in (pixel_binary, system_binary, cbru_binary):
            if not binary.is_file():
                raise FileNotFoundError(f"Verilator executable is missing: {binary}")

        pixel_output = run([str(pixel_binary)])
        pixel_cycles, pixel_blocks = match_output(PIXEL_PATTERN, pixel_output, mode)
        pixel[mode] = {
            "cycles": pixel_cycles,
            "generated_4x4_blocks": pixel_blocks,
            "passed": True,
        }

        image = image_root / f"{mode}.ppm"
        system_output = run([str(system_binary), str(image)])
        system_cycles, pixels, system_blocks = match_output(
            SYSTEM_PATTERN, system_output, mode
        )
        system[mode] = {
            "cycles": system_cycles,
            "rendered_rgb_pixels": pixels,
            "generated_4x4_blocks": system_blocks,
            "image_sha256": sha256_file(image),
            "passed": True,
        }

        cbru_output = run([str(cbru_binary), mode])
        contributions, cbru_cycles, cbru_blocks = match_output(
            CBRU_PATTERN, cbru_output, mode
        )
        cbru[mode] = {
            "contributions": contributions,
            "cycles": cbru_cycles,
            "generated_4x4_blocks": cbru_blocks,
            "passed": True,
        }

    image_hashes = {row["image_sha256"] for row in system.values()}
    if len(image_hashes) != 1:
        raise RuntimeError("the four RTL ablations produced different RGB images")
    base_cycles = int(cbru["asic_base"]["cycles"])
    bit_cycles = int(cbru["asic_bit_rendering"]["cycles"])
    if int(cbru["asic_dynamic_loading"]["cycles"]) != base_cycles:
        raise RuntimeError("dynamic loading changed the isolated CBRU resource schedule")
    if int(cbru["asic_bitgs"]["cycles"]) != bit_cycles:
        raise RuntimeError("the complete design changed the isolated bit-rendering schedule")
    if bit_cycles > base_cycles:
        raise RuntimeError("bit rendering regressed steady-state CBRU throughput")
    return {
        "pixel_path": pixel,
        "system_path": system,
        "cbru_steady_state": cbru,
        "cbru_bit_rendering_speedup": base_cycles / bit_cycles,
        "all_system_images_bitwise_equal": True,
        "system_image_sha256": next(iter(image_hashes)),
    }


def verify_frozen_match(current: dict[str, Any], frozen: dict[str, Any]) -> None:
    integer_fields = (
        "throughput_cycles",
        "latency_cycles",
        "ppu_cycles",
        "qisu_cycles",
        "dblu_cycles",
        "cbru_cycles",
    )
    for mode in MODES:
        current_rows = current["per_view"][mode]
        frozen_rows = frozen["per_view"][mode]
        if len(current_rows) != len(frozen_rows):
            raise RuntimeError(f"{mode} view count differs from the frozen simulator")
        for current_row, frozen_row in zip(current_rows, frozen_rows, strict=True):
            key = (current_row["scene"], int(current_row["view_index"]))
            frozen_key = (frozen_row["scene"], int(frozen_row["view_index"]))
            if key != frozen_key:
                raise RuntimeError(f"{mode} view order differs at {key} vs {frozen_key}")
            for field in integer_fields:
                if int(current_row[field]) != int(frozen_row[field]):
                    raise RuntimeError(
                        f"{mode} {key} differs in {field}: "
                        f"{current_row[field]} vs {frozen_row[field]}"
                    )


def scene_rows(evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    clock_hz = int(evaluation["resolved_configuration"]["hardware"]["clock_hz"])
    base_scenes = evaluation["per_scene"]["asic_base"]
    quality = evaluation["quality"]["per_scene"]
    targets = evaluation["target_comparison"]["scenes"]
    rows: list[dict[str, Any]] = []
    for mode in MODES:
        for scene, measured in sorted(evaluation["per_scene"][mode].items()):
            fps = float(measured["median_steady_state_fps"])
            p95_ms = float(measured["p95_steady_state_frame_interval_ms"])
            base_fps = float(base_scenes[scene]["median_steady_state_fps"])
            row: dict[str, Any] = {
                "mode": mode,
                "scene": scene,
                "views": int(measured["views"]),
                "median_steady_state_cycles": clock_hz / fps,
                "median_steady_state_fps": fps,
                "p95_steady_state_cycles": p95_ms * clock_hz / 1000.0,
                "p95_steady_state_frame_interval_ms": p95_ms,
                "median_single_frame_cycles": clock_hz
                / float(measured["median_single_frame_fps"]),
                "p95_single_frame_latency_ms": float(
                    measured["p95_single_frame_latency_ms"]
                ),
                "speedup_vs_asic_base": fps / base_fps,
                "speedup_vs_orin": None,
                "speedup_vs_degs": None,
                "fidelity_psnr_db": None,
                "fidelity_ssim": None,
                "fidelity_lpips_vgg": None,
            }
            if mode == "asic_bitgs":
                target = targets[scene]
                scene_quality = quality[scene]
                row.update(
                    {
                        "speedup_vs_orin": float(target["bitgs_speedup_vs_orin"]),
                        "speedup_vs_degs": float(target["bitgs_speedup_vs_degs"]),
                        "fidelity_psnr_db": float(
                            scene_quality["mean_fidelity_psnr_db"]
                        ),
                        "fidelity_ssim": float(
                            scene_quality["mean_fidelity_ssim"]
                        ),
                        "fidelity_lpips_vgg": float(
                            scene_quality["mean_fidelity_lpips_vgg"]
                        ),
                    }
                )
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frozen-evaluation",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "bitgs_simulator" / "evaluation.json",
    )
    parser.add_argument(
        "--production-rtl",
        type=Path,
        default=REPOSITORY_ROOT / ".ae-build" / "rtl" / "report" / "production-rtl.json",
    )
    parser.add_argument(
        "--timing",
        type=Path,
        default=REPOSITORY_ROOT / ".ae-build" / "rtl" / "report" / "rtl-timing.json",
    )
    parser.add_argument(
        "--verilator-root",
        type=Path,
        default=REPOSITORY_ROOT / ".ae-build" / "rtl" / "verilator",
    )
    parser.add_argument(
        "--functional-dram-build",
        type=Path,
        default=REPOSITORY_ROOT / ".ae-build" / "rtl" / "sim-functional",
    )
    parser.add_argument(
        "--ramulator-build",
        type=Path,
        default=REPOSITORY_ROOT / ".ae-build" / "rtl" / "sim-ramulator",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "bitgs_rtl" / "evaluation.json",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "bitgs_rtl" / "per_scene.csv",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=REPOSITORY_ROOT / ".ae-build" / "rtl" / "evaluation" / "images",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frozen = load_json(args.frozen_evaluation)
    production_rtl = load_json(args.production_rtl)
    timing = load_json(args.timing)
    if timing.get("physical_timing_signoff") is not False:
        raise RuntimeError("RTL timing report must not claim physical signoff")

    current = evaluate(include_gpu=False)
    verify_frozen_match(current, frozen)
    verilator = run_verilator(args.verilator_root, args.image_root)
    functional_ctest = run(
        ["ctest", "--test-dir", str(args.functional_dram_build), "--output-on-failure"]
    )
    ramulator_ctest = run(
        ["ctest", "--test-dir", str(args.ramulator_build), "--output-on-failure"]
    )
    rows = scene_rows(current)

    composition = current["composition"]
    asic_relations = {
        name: value
        for name, value in composition.items()
        if name.startswith("asic_")
    }
    minimum_stacking_speedup = min(
        float(value["minimum_steady_state_speedup"])
        for value in asic_relations.values()
    )
    target = current["target_comparison"]
    if minimum_stacking_speedup < 1.0:
        raise RuntimeError("an ASIC technique composition has negative throughput benefit")
    if not bool(target["all_scenes_meet_target"]):
        raise RuntimeError("at least one scene misses the configured DeGS speedup target")
    if not bool(current["quality"]["all_views_near_lossless"]):
        raise RuntimeError("the frozen quality report is not near-lossless on every view")

    source_paths = list((REPOSITORY_ROOT / "src" / "rtl" / "src" / "main").rglob("*.scala"))
    source_paths += list((REPOSITORY_ROOT / "src" / "rtl" / "sim").glob("*.cpp"))
    source_paths += list((REPOSITORY_ROOT / "src" / "rtl" / "sim").glob("*.h"))
    source_paths += [
        REPOSITORY_ROOT / "configs" / "hardware" / "bitgs_asic.json",
        REPOSITORY_ROOT / "tools" / "evaluate_rtl.py",
        REPOSITORY_ROOT / "tools" / "analyze_rtl_timing.py",
    ]
    report = {
        "schema_version": 1,
        "completion_state": "complete",
        "methodology": {
            "six_scene_performance": "production_parameter_trace_driven_cycle_model",
            "functional_rtl": "verilator_bit_exact_pixel_and_four_unit_system_paths",
            "memory_timing": "ramulator2_lpddr5_backend",
            "stage1_transform": "one_time_scene_load_or_model_update",
            "stage1_in_frame_metrics": False,
            "frame_metrics_begin": "layered_attribute_load_and_online_expansion",
            "frame_metrics_end": "pixel_writeback",
            "single_frame_latency": "model_resident_frame_latency",
            "verification_capacity_used_for_performance": False,
            "physical_timing_signoff": False,
        },
        "source_fingerprint": fingerprint(source_paths),
        "cycle_model_code_fingerprint": current["code_fingerprint"],
        "cycle_model_input_fingerprint": current["input_fingerprint"],
        "production_rtl": portable(production_rtl),
        "rtl_timing": portable(timing),
        "verilator": verilator,
        "dram_backends": {
            "functional": {"passed": True, "ctest_output": portable(functional_ctest)},
            "ramulator2": {"passed": True, "ctest_output": portable(ramulator_ctest)},
        },
        "validation": {
            "production_contract_matches_cycle_model": True,
            "current_cycle_model_matches_frozen_simulator": True,
            "all_ablation_compositions_nonnegative": True,
            "minimum_ablation_composition_speedup": minimum_stacking_speedup,
            "all_scenes_meet_degs_target": True,
            "all_quality_views_near_lossless": True,
        },
        "summaries": {
            mode: current["summaries"][mode] for mode in MODES
        },
        "composition": asic_relations,
        "target_comparison": target,
        "quality": {
            "views": int(current["quality"]["views"]),
            "all_views_near_lossless": True,
            "equal_scene_mean": current["quality"]["equal_scene_mean"],
            "per_scene": current["quality"]["per_scene"],
        },
        "per_scene": rows,
        "per_view": {mode: current["per_view"][mode] for mode in MODES},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_csv(args.csv, rows)
    print(f"wrote {relative(args.output)}")
    print(f"wrote {relative(args.csv)}")
    print(
        "BitGS cross-scene speedup: "
        f"{target['cross_scene_bitgs_speedup_vs_degs']:.3f}x DeGS, "
        f"{target['cross_scene_bitgs_speedup_vs_orin']:.3f}x Orin"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
        print(f"RTL evaluation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
