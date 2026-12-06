#!/usr/bin/env python3
"""Measure the native FP32 NVIDIA Jetson AGX Orin baseline."""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch


ARTIFACT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ARTIFACT / "src"))
from sim.quality import _camera, _load_scene, _preload_gsplat_extension

_preload_gsplat_extension()
from gsplat import rasterization


GPU_FREQ_ROOT = Path("/sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu")
GPU_THERMAL = Path("/sys/class/thermal/thermal_zone1/temp")


def read_int(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def snapshot():
    temperature = read_int(GPU_THERMAL)
    return {
        "gpu_frequency_hz": read_int(GPU_FREQ_ROOT / "cur_freq"),
        "gpu_min_frequency_hz": read_int(GPU_FREQ_ROOT / "min_freq"),
        "gpu_max_frequency_hz": read_int(GPU_FREQ_ROOT / "max_freq"),
        "gpu_temperature_c": None if temperature is None else temperature / 1000.0,
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_fingerprint():
    digest = hashlib.sha256()
    roots = [Path(__file__)]
    roots.extend(path for path in (ARTIFACT / "src" / "sim").rglob("*.py"))
    for path in sorted(roots):
        digest.update(str(path.relative_to(ARTIFACT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_input_pins(dataset_manifest):
    actual = {}
    for name, expected in dataset_manifest["pins"].items():
        path = ARTIFACT / "datasets" / name
        if not path.is_file():
            raise FileNotFoundError(f"pinned input is missing: {path}")
        observed = sha256(path)
        if observed != expected:
            raise RuntimeError(
                f"input pin mismatch for {name}: {observed} != {expected}"
            )
        actual[name] = observed
    return actual


def power_mode():
    result = subprocess.run(
        ["nvpmodel", "-q"], text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False
    )
    return result.stdout.strip()


def write_json_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_csv_atomic(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def percentile(samples, fraction):
    ordered = sorted(samples)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


@torch.inference_mode()
def measure(scene, cameras, view_index, width, height, warmup, repeats):
    view, intrinsics = _camera(cameras[view_index], width, height)

    def render_native():
        return rasterization(
            **scene,
            viewmats=view,
            Ks=intrinsics,
            width=width,
            height=height,
            sh_degree=3,
            packed=False,
            tile_size=16,
        )

    image, alpha, _ = render_native()
    if not bool(torch.isfinite(image).all()) or not bool(torch.isfinite(alpha).all()):
        raise RuntimeError("non-finite reference frame")
    if float(alpha.min()) < -1e-6 or float(alpha.max()) > 1.0 + 1e-6:
        raise RuntimeError("alpha outside [0, 1]")
    del image, alpha

    for _ in range(warmup):
        render_native()
    torch.cuda.synchronize()
    before = snapshot()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    wall_samples = []
    for _ in range(repeats):
        wall_start = time.perf_counter()
        start.record()
        render_native()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        wall_samples.append((time.perf_counter() - wall_start) * 1000.0)
    after = snapshot()
    return {
        "gpu_median_ms": statistics.median(samples),
        "gpu_min_ms": min(samples),
        "gpu_p05_ms": percentile(samples, 0.05),
        "gpu_p95_ms": percentile(samples, 0.95),
        "gpu_max_ms": max(samples),
        "gpu_sample_cv": statistics.pstdev(samples) / statistics.mean(samples),
        "wall_median_ms": statistics.median(wall_samples),
        "gpu_samples_ms": samples,
        "environment_before": before,
        "environment_after": after,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--output", type=Path, default=ARTIFACT / "data" / "baselines" / "orin")
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--max-views", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())

    required = tuple(config["required_compute_capability"])
    if torch.cuda.get_device_capability() != required:
        raise RuntimeError(f"expected SM {required}, got {torch.cuda.get_device_capability()}")
    mode = power_mode()
    if "MAXN" not in mode:
        raise RuntimeError(f"AGX Orin is not in MAXN mode: {mode}")

    dataset_manifest = json.loads((ARTIFACT / "datasets" / "manifest.json").read_text())
    input_pins = verify_input_pins(dataset_manifest)
    views_manifest = json.loads(
        (ARTIFACT / "datasets" / "manifests" / "views.json").read_text()
    )
    view_map = {entry["name"]: entry for entry in views_manifest["scenes"]}
    scenes = dataset_manifest["scenes"]
    if args.scenes:
        unknown = set(args.scenes) - {entry["id"] for entry in scenes}
        if unknown:
            parser.error(f"unknown scenes: {sorted(unknown)}")
        scenes = [entry for entry in scenes if entry["id"] in args.scenes]

    warmup = int(config["timing"]["warmup_frames_per_view"])
    repeats = int(config["timing"]["measured_frames_per_view"])
    maximum_cv = float(config["stability"]["maximum_sample_cv"])
    maximum_attempts = int(
        config["stability"]["maximum_measurement_attempts_per_view"]
    )
    started = time.perf_counter()
    rows = []
    detailed = []
    for scene_config in scenes:
        scene_name = scene_config["id"]
        selected = view_map[scene_name]["test_views"]
        if args.max_views:
            selected = selected[: args.max_views]
        scene, cameras = _load_scene(
            ARTIFACT / "datasets" / "cache" / "data" / scene_name
        )
        if int(scene["means"].shape[0]) != int(scene_config["gaussians"]):
            raise RuntimeError(
                f"{scene_name} Gaussian count mismatch: "
                f"{scene['means'].shape[0]} != {scene_config['gaussians']}"
            )
        for rank, view in enumerate(selected, 1):
            attempts = []
            for _ in range(maximum_attempts):
                timing = measure(
                    scene,
                    cameras,
                    int(view["index"]),
                    int(scene_config["width"]),
                    int(scene_config["height"]),
                    warmup,
                    repeats,
                )
                attempts.append(timing)
                if timing["gpu_sample_cv"] <= maximum_cv:
                    break
            else:
                raise RuntimeError(
                    f"{scene_name} view {view['index']} exceeded CV {maximum_cv} "
                    f"for {maximum_attempts} attempts: "
                    f"{[attempt['gpu_sample_cv'] for attempt in attempts]}"
                )
            row = {
                "scene": scene_name,
                "view_index": int(view["index"]),
                "width": int(scene_config["width"]),
                "height": int(scene_config["height"]),
                "gpu_median_ms": timing["gpu_median_ms"],
                "gpu_min_ms": timing["gpu_min_ms"],
                "gpu_p05_ms": timing["gpu_p05_ms"],
                "gpu_p95_ms": timing["gpu_p95_ms"],
                "gpu_max_ms": timing["gpu_max_ms"],
                "gpu_sample_cv": timing["gpu_sample_cv"],
                "measurement_attempts": len(attempts),
                "wall_median_ms": timing["wall_median_ms"],
                "gpu_frequency_before_hz": timing["environment_before"]["gpu_frequency_hz"],
                "gpu_frequency_after_hz": timing["environment_after"]["gpu_frequency_hz"],
                "gpu_temperature_before_c": timing["environment_before"]["gpu_temperature_c"],
                "gpu_temperature_after_c": timing["environment_after"]["gpu_temperature_c"],
            }
            rows.append(row)
            detailed.append(
                {
                    **row,
                    "gpu_samples_ms": timing["gpu_samples_ms"],
                    "attempts": [
                        {
                            "gpu_samples_ms": attempt["gpu_samples_ms"],
                            "gpu_sample_cv": attempt["gpu_sample_cv"],
                        }
                        for attempt in attempts
                    ],
                }
            )
            print(f"{scene_name} {rank}/{len(selected)}: {row['gpu_median_ms']:.3f} ms", flush=True)
        del scene, cameras
        torch.cuda.empty_cache()

    summaries = []
    for scene_name in sorted({row["scene"] for row in rows}):
        scene_rows = [row for row in rows if row["scene"] == scene_name]
        medians = [row["gpu_median_ms"] for row in scene_rows]
        summaries.append(
            {
                "scene": scene_name,
                "views": len(scene_rows),
                "median_ms": statistics.median(medians),
                "fps_from_median_ms": 1000.0 / statistics.median(medians),
                "min_view_median_ms": min(medians),
                "max_view_median_ms": max(medians),
                "max_sample_cv": max(row["gpu_sample_cv"] for row in scene_rows),
            }
        )

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(args.output / "per_view.csv", rows)
    write_csv_atomic(args.output / "per_scene.csv", summaries)
    manifest = {
        "schema_version": 1,
        "id": config["id"],
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "completion_state": "complete",
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "power_mode": mode,
        "config": config,
        "views": len(rows),
        "elapsed_seconds": time.perf_counter() - started,
        "command": [str(Path(__file__).relative_to(ARTIFACT)), *sys.argv[1:]],
        "implementation_sha256": tree_fingerprint(),
        "input_sha256": input_pins,
        "config_sha256": sha256(args.config),
        "clock_lock_limitation": "jetson_clocks requires unavailable root access; MAXN is verified and per-view frequency/temperature are recorded.",
        "detailed_rows": detailed,
    }
    write_json_atomic(args.output / "manifest.json", manifest)
    print(f"completed {len(rows)} views in {manifest['elapsed_seconds']:.1f} s")
    for row in summaries:
        print(f"{row['scene']}: {row['median_ms']:.3f} ms, {row['fps_from_median_ms']:.3f} FPS")


if __name__ == "__main__":
    main()
