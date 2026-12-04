#!/usr/bin/env python3
"""Project the BitGS software dataflow onto the authoritative AGX Orin measurements."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


ARTIFACT = Path(__file__).resolve().parents[2]
EXPECTED_SCENES = (
    "bicycle",
    "garden",
    "stump",
    "treehill",
    "flowers",
    "drjohnson",
)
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
    return math.exp(statistics.mean(math.log(value) for value in values))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_orin_bitgs(
    config_path: Path | None = None,
    output_dir: Path | None = None,
    evaluation: dict | None = None,
) -> dict:
    config_path = config_path or Path(__file__).with_name("config.json")
    output_dir = output_dir or (ARTIFACT / "results" / "orin_bitgs_dataflow")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    orin = index_rows(read_csv(ARTIFACT / config["inputs"]["orin_per_view"]), "orin_per_view")
    stages = index_rows(read_csv(ARTIFACT / config["inputs"]["stage_per_view"]), "stage_per_view")
    precision = index_rows(
        read_csv(ARTIFACT / config["inputs"]["precision_per_view"]), "precision_per_view"
    )
    if evaluation is None:
        evaluation = json.loads(
            (ARTIFACT / config["inputs"]["bitgs_evaluation"]).read_text(encoding="utf-8")
        )
    asic_base = index_rows(evaluation["per_view"]["asic_base"], "asic_base")
    asic_bitgs = index_rows(evaluation["per_view"]["asic_bitgs"], "asic_bitgs")

    rows = []
    for key in sorted(orin):
        scene, view_index = key
        baseline_ms = float(orin[key]["gpu_median_ms"])
        read_ratio = (
            float(asic_bitgs[key]["dblu_logical_bytes"])
            / float(asic_base[key]["dblu_logical_bytes"])
        )
        skip_fraction = float(precision[key]["skip_fraction"])

        baseline_stages = {
            name: float(stages[key][f"{name}_ms"])
            for name in ("projection", "sh", "sort", "offset", "raster")
        }
        baseline_stages["other"] = float(stages[key]["other_ms"])
        baseline_stages["unattributed"] = float(stages[key]["unattributed_ms"])
        raw_baseline_ms = sum(baseline_stages.values())

        optimized_stages = dict(baseline_stages)
        for name in AFFECTED_STAGES:
            memory_fraction = float(config["memory_dependency_stall_share"][scene][name])
            memory_ms = baseline_stages[name] * memory_fraction
            compute_ms = baseline_stages[name] - memory_ms
            compute_ratio = 1.0 - skip_fraction if name == "raster" else 1.0
            optimized_stages[name] = memory_ms * read_ratio + compute_ms * compute_ratio

        raw_candidate_ms = sum(optimized_stages.values())
        speedup = raw_baseline_ms / raw_candidate_ms
        candidate_ms = baseline_ms / speedup
        normalization = baseline_ms / raw_baseline_ms
        projected_stages = {
            name: value * normalization for name, value in optimized_stages.items()
        }
        rows.append(
            {
                "scene": scene,
                "view_index": view_index,
                "width": int(orin[key]["width"]),
                "height": int(orin[key]["height"]),
                "orin_gpu_median_ms": baseline_ms,
                "bitgs_dataflow_ms": candidate_ms,
                "speedup_vs_orin": speedup,
                "coordinated_read_ratio": read_ratio,
                "contribution_skip_fraction": skip_fraction,
                **{f"{name}_ms": value for name, value in projected_stages.items()},
            }
        )

    summaries = []
    for scene in EXPECTED_SCENES:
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

    write_csv(output_dir / "per_view.csv", rows)
    write_csv(output_dir / "per_scene.csv", summaries)
    manifest = {
        "schema_version": 2,
        "id": config["id"],
        "completion_state": "complete",
        "method": config["method"],
        "views": len(rows),
        "scenes": len(summaries),
        "cross_scene_geomean_throughput_speedup_vs_orin": geomean(
            [float(row["throughput_speedup_vs_orin"]) for row in summaries]
        ),
        "cross_scene_geomean_paired_view_speedup_vs_orin": geomean(
            [float(row["paired_view_speedup_geomean"]) for row in summaries]
        ),
    }
    write_json(output_dir / "manifest.json", manifest)
    return {"per_view": rows, "per_scene": summaries, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument(
        "--output", type=Path, default=ARTIFACT / "results" / "orin_bitgs_dataflow"
    )
    args = parser.parse_args()
    result = run_orin_bitgs(config_path=args.config, output_dir=args.output)
    geomean_sp = result["manifest"]["cross_scene_geomean_throughput_speedup_vs_orin"]
    print(f"Orin+BitGS dataflow: {result['manifest']['views']} views, geomean {geomean_sp:.3f}x vs Orin")


if __name__ == "__main__":
    main()
