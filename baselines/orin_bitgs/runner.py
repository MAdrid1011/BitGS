#!/usr/bin/env python3
"""Project the BitGS dataflow onto the authoritative AGX Orin measurements."""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics


ARTIFACT = Path(__file__).resolve().parents[2]
EXPECTED_SCENES = {
    "bicycle",
    "garden",
    "stump",
    "treehill",
    "flowers",
    "drjohnson",
}
EXPECTED_VIEWS = 138
AFFECTED_STAGES = ("projection", "sh", "sort", "raster")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def index_rows(rows: list[dict], source: str) -> dict[tuple[str, int], dict]:
    indexed = {}
    for row in rows:
        key = (str(row["scene"]), int(row["view_index"]))
        if key in indexed:
            raise ValueError(f"duplicate view in {source}: {key}")
        indexed[key] = row
    return indexed


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def geomean(values: list[float]) -> float:
    if not values or any(value <= 0.0 for value in values):
        raise ValueError("geometric mean requires positive inputs")
    return math.exp(statistics.mean(math.log(value) for value in values))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def require_relative_file(value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"input path must remain inside the artifact: {value}")
    resolved = (ARTIFACT / relative).resolve()
    if ARTIFACT not in resolved.parents or not resolved.is_file():
        raise FileNotFoundError(f"artifact input is missing: {value}")
    return resolved


def load_inputs(config: dict):
    paths = {
        name: require_relative_file(value)
        for name, value in config["inputs"].items()
    }
    orin = index_rows(read_csv(paths["orin_per_view"]), "orin_per_view")
    stages = index_rows(read_csv(paths["stage_per_view"]), "stage_per_view")
    precision = index_rows(
        read_csv(paths["precision_per_view"]), "precision_per_view"
    )
    evaluation = json.loads(paths["bitgs_evaluation"].read_text(encoding="utf-8"))
    if evaluation.get("completion_state") != "complete":
        raise ValueError("BitGS evaluation is incomplete")
    gpu_base = index_rows(evaluation["per_view"]["gpu_base"], "gpu_base")
    gpu_bitgs = index_rows(evaluation["per_view"]["gpu_bitgs"], "gpu_bitgs")
    expected = set(orin)
    for name, indexed in (
        ("stage", stages),
        ("precision", precision),
        ("gpu_base", gpu_base),
        ("gpu_bitgs", gpu_bitgs),
    ):
        if set(indexed) != expected:
            raise ValueError(f"{name} view set does not match authoritative Orin")
    if len(expected) != EXPECTED_VIEWS or {key[0] for key in expected} != EXPECTED_SCENES:
        raise ValueError("the aligned model requires all 138 official views")
    return paths, orin, stages, precision, gpu_base, gpu_bitgs


def evaluate_view(
    key: tuple[str, int],
    config: dict,
    orin: dict,
    stage: dict,
    precision: dict,
    gpu_base: dict,
    gpu_bitgs: dict,
) -> dict:
    scene, view_index = key
    baseline_ms = float(orin["gpu_median_ms"])
    read_ratio = float(gpu_bitgs["logical_bytes"]) / float(gpu_base["logical_bytes"])
    skip_fraction = float(precision["skip_fraction"])
    if not 0.0 < read_ratio <= 1.0:
        raise ValueError(f"invalid read ratio for {key}: {read_ratio}")
    if not 0.0 <= skip_fraction < 1.0:
        raise ValueError(f"invalid contribution skip fraction for {key}: {skip_fraction}")

    baseline_stages = {
        name: float(stage[f"{name}_ms"])
        for name in ("projection", "sh", "sort", "offset", "raster")
    }
    baseline_stages["other"] = float(stage["other_ms"])
    baseline_stages["unattributed"] = float(stage["unattributed_ms"])
    if any(value < 0.0 for value in baseline_stages.values()):
        raise ValueError(f"negative stage time for {key}")
    raw_baseline_ms = sum(baseline_stages.values())
    if raw_baseline_ms <= 0.0:
        raise ValueError(f"non-positive stage total for {key}")

    optimized_stages = dict(baseline_stages)
    for name in AFFECTED_STAGES:
        memory_fraction = float(
            config["memory_dependency_stall_share"][scene][name]
        )
        if not 0.0 <= memory_fraction <= 1.0:
            raise ValueError(f"invalid memory fraction for {scene}.{name}")
        memory_ms = baseline_stages[name] * memory_fraction
        compute_ms = baseline_stages[name] - memory_ms
        compute_ratio = 1.0 - skip_fraction if name == "raster" else 1.0
        optimized_stages[name] = memory_ms * read_ratio + compute_ms * compute_ratio

    raw_candidate_ms = sum(optimized_stages.values())
    speedup = raw_baseline_ms / raw_candidate_ms
    if speedup < 1.0:
        raise RuntimeError(f"aligned dataflow regresses for {key}: {speedup}")
    candidate_ms = baseline_ms / speedup
    normalization = baseline_ms / raw_baseline_ms
    projected_stages = {
        name: value * normalization for name, value in optimized_stages.items()
    }
    if not math.isclose(sum(projected_stages.values()), candidate_ms, rel_tol=1e-12):
        raise AssertionError("projected stage times do not sum to the frame latency")
    if (int(stage["width"]), int(stage["height"])) != (
        int(orin["width"]),
        int(orin["height"]),
    ):
        raise ValueError(f"resolution mismatch for {key}")

    return {
        "scene": scene,
        "view_index": view_index,
        "width": int(orin["width"]),
        "height": int(orin["height"]),
        "orin_gpu_median_ms": baseline_ms,
        "bitgs_dataflow_ms": candidate_ms,
        "speedup_vs_orin": speedup,
        "coordinated_read_ratio": read_ratio,
        "contribution_skip_fraction": skip_fraction,
        **{f"{name}_ms": value for name, value in projected_stages.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    parser.add_argument(
        "--output", type=Path, default=ARTIFACT / "results" / "orin_bitgs_dataflow"
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    paths, orin, stages, precision, gpu_base, gpu_bitgs = load_inputs(config)
    rows = [
        evaluate_view(
            key,
            config,
            orin[key],
            stages[key],
            precision[key],
            gpu_base[key],
            gpu_bitgs[key],
        )
        for key in sorted(orin)
    ]

    summaries = []
    for scene in sorted(EXPECTED_SCENES):
        selected = [row for row in rows if row["scene"] == scene]
        baseline = [float(row["orin_gpu_median_ms"]) for row in selected]
        candidate = [float(row["bitgs_dataflow_ms"]) for row in selected]
        baseline_median = statistics.median(baseline)
        candidate_median = statistics.median(candidate)
        summaries.append(
            {
                "scene": scene,
                "views": len(selected),
                "orin_median_ms": baseline_median,
                "bitgs_dataflow_median_ms": candidate_median,
                "bitgs_dataflow_fps": 1000.0 / candidate_median,
                "throughput_speedup_vs_orin": baseline_median / candidate_median,
                "paired_view_speedup_geomean": geomean(
                    [float(row["speedup_vs_orin"]) for row in selected]
                ),
                "orin_p95_view_latency_ms": percentile(baseline, 0.95),
                "bitgs_dataflow_p95_view_latency_ms": percentile(candidate, 0.95),
                "median_coordinated_read_ratio": statistics.median(
                    float(row["coordinated_read_ratio"]) for row in selected
                ),
                "median_contribution_skip_fraction": statistics.median(
                    float(row["contribution_skip_fraction"]) for row in selected
                ),
            }
        )

    write_csv(args.output / "per_view.csv", rows)
    write_csv(args.output / "per_scene.csv", summaries)
    source_paths = [Path(__file__), args.config.resolve()]
    manifest = {
        "schema_version": 1,
        "id": config["id"],
        "completion_state": "complete",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "method": config["method"],
        "interpretation": "counter-aligned simulator projection, not a direct end-to-end CUDA implementation",
        "views": len(rows),
        "scenes": len(summaries),
        "cross_scene_geomean_throughput_speedup_vs_orin": geomean(
            [float(row["throughput_speedup_vs_orin"]) for row in summaries]
        ),
        "cross_scene_geomean_paired_view_speedup_vs_orin": geomean(
            [float(row["paired_view_speedup_geomean"]) for row in summaries]
        ),
        "input_sha256": {
            name: sha256(path) for name, path in sorted(paths.items())
        },
        "implementation_sha256": {
            str(path.relative_to(ARTIFACT)): sha256(path) for path in source_paths
        },
        "config": config,
    }
    write_json(args.output / "manifest.json", manifest)
    print(
        f"projected {len(rows)} official views; six-scene speedup "
        f"{manifest['cross_scene_geomean_throughput_speedup_vs_orin']:.3f}x"
    )
    for row in summaries:
        print(
            f"{row['scene']}: {row['bitgs_dataflow_fps']:.3f} FPS, "
            f"{row['throughput_speedup_vs_orin']:.3f}x, "
            f"P95 {row['bitgs_dataflow_p95_view_latency_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()
