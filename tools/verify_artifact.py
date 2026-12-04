#!/usr/bin/env python3
"""Verify frozen inputs, repository-local paths, and formal result coverage."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SCENES = {"bicycle", "garden", "stump", "treehill", "flowers", "drjohnson"}
EXPECTED_VIEWS = 138
TEXT_SUFFIXES = {
    ".cmake",
    ".cpp",
    ".csv",
    ".cu",
    ".h",
    ".json",
    ".md",
    ".py",
    ".sbt",
    ".scala",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    ".ae-build",
    "__pycache__",
    "cache",
    "third_party",
}
FORBIDDEN_TEXT = (
    re.compile("/" + "home/"),
    re.compile("Desktop/" + "QuantGS"),
    re.compile(r"[A-Za-z]:[\\/](?![\\/])"),
)


class Verification:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.checks = 0

    def require(self, condition: bool, message: str) -> None:
        self.checks += 1
        if not condition:
            self.failures.append(message)


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root is not an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(REPOSITORY_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _inside_repository(value: str) -> bool:
    source = Path(value)
    if source.is_absolute() or ".." in source.parts:
        return False
    resolved = (REPOSITORY_ROOT / source).resolve()
    return resolved == REPOSITORY_ROOT or REPOSITORY_ROOT in resolved.parents


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _verify_frozen_inputs(check: Verification) -> None:
    manifest = _load_json(REPOSITORY_ROOT / "data" / "manifest.json")
    for relative, expected in manifest["files"].items():
        path = REPOSITORY_ROOT / "data" / relative
        check.require(path.is_file(), f"frozen input is missing: data/{relative}")
        if path.is_file():
            check.require(
                _sha256(path) == expected,
                f"frozen input hash mismatch: data/{relative}",
            )

    datasets = _load_json(REPOSITORY_ROOT / "datasets" / "manifest.json")
    check.require(
        _inside_repository(str(datasets["data_root_relative_to_artifact"])),
        "dataset cache path escapes the repository",
    )
    for relative, expected in datasets["pins"].items():
        path = REPOSITORY_ROOT / "datasets" / relative
        check.require(path.is_file(), f"dataset manifest is missing: datasets/{relative}")
        if path.is_file():
            check.require(
                _sha256(path) == expected,
                f"dataset manifest hash mismatch: datasets/{relative}",
            )


def _verify_configured_paths(check: Verification) -> None:
    simulator = _load_json(REPOSITORY_ROOT / "configs" / "simulator.json")
    for key, value in simulator["workload"].items():
        if not isinstance(value, str):
            continue
        check.require(_inside_repository(value), f"simulator path escapes repository: {key}")
        check.require((REPOSITORY_ROOT / value).is_file(), f"simulator input is missing: {value}")

    quality = _load_json(REPOSITORY_ROOT / "evaluation" / "quality.json")
    for key in (
        "dataset_manifest",
        "ground_truth_manifest",
        "fp32_quality_views",
        "fp32_quality_manifest",
        "rendering_config",
        "output",
    ):
        value = str(quality[key])
        check.require(_inside_repository(value), f"quality path escapes repository: {key}")
        if key != "output":
            check.require((REPOSITORY_ROOT / value).is_file(), f"quality input is missing: {value}")

    targets = _load_json(REPOSITORY_ROOT / "evaluation" / "targets.json")
    for baseline in ("orin", "degs"):
        for key in ("path", "manifest_path"):
            value = str(targets[baseline][key])
            check.require(_inside_repository(value), f"target path escapes repository: {baseline}.{key}")
            check.require((REPOSITORY_ROOT / value).is_file(), f"target input is missing: {value}")

    registry = _load_json(REPOSITORY_ROOT / "baselines" / "registry.json")
    for method in registry["methods"]:
        for key in ("reference_path", "execution_entry", "frozen_result_path"):
            value = method.get(key)
            if value is not None:
                check.require(
                    _inside_repository(str(value)),
                    f"baseline path escapes repository: {method['id']}.{key}",
                )


def _verify_coverage(check: Verification) -> None:
    stage_rows = _csv_rows(REPOSITORY_ROOT / "data" / "traces" / "stage_views.csv")
    check.require(len(stage_rows) == EXPECTED_VIEWS, "stage trace does not contain 138 views")
    check.require(
        {row["scene"] for row in stage_rows} == EXPECTED_SCENES,
        "stage trace scene set is incomplete",
    )
    quality_rows = _csv_rows(REPOSITORY_ROOT / "data" / "quality" / "fp32_quality_views.csv")
    check.require(len(quality_rows) == EXPECTED_VIEWS, "frozen quality table does not contain 138 views")
    for relative in (
        "results/orin_authoritative/per_view.csv",
        "data/traces/blend_precision_views.csv",
    ):
        rows = _csv_rows(REPOSITORY_ROOT / relative)
        check.require(len(rows) == EXPECTED_VIEWS, f"{relative} does not contain 138 views")
    for relative in (
        "results/orin_authoritative/per_scene.csv",
        "data/baselines/degs/per_scene.csv",
        "results/orin_bitgs_dataflow/per_scene.csv",
    ):
        rows = _csv_rows(REPOSITORY_ROOT / relative)
        check.require(len(rows) == len(EXPECTED_SCENES), f"{relative} does not contain six scenes")
        check.require(
            {row["scene"] for row in rows} == EXPECTED_SCENES,
            f"{relative} scene set is incomplete",
        )

    precision_rows = _csv_rows(
        REPOSITORY_ROOT / "data" / "traces" / "blend_precision_views.csv"
    )
    rgb_tuple_rows = _csv_rows(
        REPOSITORY_ROOT
        / "data"
        / "traces"
        / "blend_precision_rgb_block_tuples_views.csv"
    )
    expected_updates = {
        (row["scene"], int(row["view_index"])): int(row["sampled_hit_contributions"])
        for row in precision_rows
    }
    observed_updates: dict[tuple[str, int], int] = {}
    for row in rgb_tuple_rows:
        key = (row["scene"], int(row["view_index"]))
        observed_updates[key] = observed_updates.get(key, 0) + int(
            row["sampled_blend_updates"]
        )
    check.require(
        set(observed_updates) == set(expected_updates),
        "RGB block-tuple trace view set does not match the precision trace",
    )
    for key, expected in expected_updates.items():
        check.require(
            observed_updates.get(key) == expected,
            f"RGB block-tuple histogram does not close for {key}",
        )

    reuse_rows = _csv_rows(
        REPOSITORY_ROOT / "data" / "traces" / "partial_product_reuse_profiles.csv"
    )
    check.require(len(reuse_rows) == len(EXPECTED_SCENES), "partial-product reuse profile does not contain six scenes")
    check.require(
        {row["scene"] for row in reuse_rows} == EXPECTED_SCENES,
        "partial-product reuse profile scene set is incomplete",
    )
    for row in reuse_rows:
        for digit in range(6):
            retention = float(row[f"digit{digit}_tilewide_retention"])
            check.require(
                0.0 < retention <= 1.0,
                f"invalid partial-product reuse retention for {row['scene']} digit {digit}",
            )

    orin_bitgs_rows = _csv_rows(
        REPOSITORY_ROOT / "results" / "orin_bitgs_dataflow" / "per_view.csv"
    )
    check.require(
        len(orin_bitgs_rows) == EXPECTED_VIEWS,
        "Orin BitGS dataflow result does not contain 138 views",
    )
    check.require(
        {(row["scene"], int(row["view_index"])) for row in orin_bitgs_rows}
        == {(row["scene"], int(row["view_index"])) for row in stage_rows},
        "Orin BitGS dataflow view set does not match the frozen workload",
    )
    orin_bitgs_manifest = _load_json(
        REPOSITORY_ROOT / "results" / "orin_bitgs_dataflow" / "manifest.json"
    )
    check.require(
        orin_bitgs_manifest.get("completion_state") == "complete",
        "Orin BitGS dataflow result is incomplete",
    )
    for relative, expected in orin_bitgs_manifest.get("implementation_sha256", {}).items():
        path = REPOSITORY_ROOT / relative
        check.require(path.is_file(), f"Orin BitGS implementation is missing: {relative}")
        if path.is_file():
            check.require(
                _sha256(path) == expected,
                f"Orin BitGS implementation fingerprint is stale: {relative}",
            )
    orin_bitgs_config = _load_json(
        REPOSITORY_ROOT / "baselines" / "orin_bitgs" / "config.json"
    )
    for name, relative in orin_bitgs_config["inputs"].items():
        check.require(
            orin_bitgs_manifest.get("input_sha256", {}).get(name)
            == _sha256(REPOSITORY_ROOT / relative),
            f"Orin BitGS input fingerprint is stale: {name}",
        )

    quality_result = _load_json(REPOSITORY_ROOT / "results" / "bitgs_simulator" / "quality.json")
    check.require(quality_result.get("completion_state") == "complete", "quality result is incomplete")
    check.require(len(quality_result.get("per_view", [])) == EXPECTED_VIEWS, "quality result does not contain 138 views")
    quality_config = _load_json(REPOSITORY_ROOT / "evaluation" / "quality.json")
    quality_code_paths = [
        REPOSITORY_ROOT / "src" / "sim" / "quality.py",
        REPOSITORY_ROOT / "src" / "sim" / "functional.py",
    ]
    quality_input_paths = [
        REPOSITORY_ROOT / str(quality_config[name])
        for name in (
            "dataset_manifest",
            "ground_truth_manifest",
            "fp32_quality_views",
            "fp32_quality_manifest",
            "rendering_config",
        )
    ]
    check.require(
        quality_result.get("code_fingerprint") == _fingerprint(quality_code_paths),
        "quality result code fingerprint is stale",
    )
    check.require(
        quality_result.get("input_fingerprint") == _fingerprint(quality_input_paths),
        "quality result input fingerprint is stale",
    )
    evaluation = _load_json(REPOSITORY_ROOT / "results" / "bitgs_simulator" / "evaluation.json")
    check.require(evaluation.get("completion_state") == "complete", "evaluation result is incomplete")
    timing_scope = evaluation.get("timing_scope", {})
    check.require(
        timing_scope.get("stage1_transform") == "one_time_scene_load_or_model_update",
        "evaluation does not identify Stage 1 as a one-time scene-load transform",
    )
    check.require(
        timing_scope.get("stage1_in_frame_metrics") is False,
        "evaluation timing scope incorrectly includes Stage 1 in frame metrics",
    )
    check.require(
        timing_scope.get("frame_metrics_begin")
        == "layered_attribute_load_and_online_expansion",
        "evaluation frame-timing start does not match the methodology",
    )
    check.require(
        timing_scope.get("frame_metrics_end") == "pixel_writeback",
        "evaluation frame-timing end does not match the methodology",
    )
    for variant, rows in evaluation.get("per_view", {}).items():
        check.require(len(rows) == EXPECTED_VIEWS, f"evaluation variant {variant} does not contain 138 views")
    # The frozen performance report is produced by the PyTorch/CUDA simulator.
    # RTL sources and Verilator harnesses have an independent reproducibility
    # report and must not invalidate this simulator-specific fingerprint.
    simulator_root = REPOSITORY_ROOT / "src" / "sim"
    source_paths = list(simulator_root.rglob("*.py"))
    source_paths += list(simulator_root.rglob("*.cpp"))
    source_paths += list(simulator_root.rglob("*.cu"))
    source_paths += [
        path
        for path in (REPOSITORY_ROOT / "configs").rglob("*.json")
        if path.name != "bitgs_physical_28nm.json"
    ]
    source_paths += list((REPOSITORY_ROOT / "evaluation").glob("*.json"))
    check.require(
        evaluation.get("code_fingerprint") == _fingerprint(source_paths),
        "evaluation result code fingerprint is stale",
    )
    simulator = _load_json(REPOSITORY_ROOT / "configs" / "simulator.json")
    targets = _load_json(REPOSITORY_ROOT / "evaluation" / "targets.json")
    input_paths = [
        REPOSITORY_ROOT / str(value)
        for key, value in simulator["workload"].items()
        if isinstance(value, str) and (key.endswith("views") or key in {
            "quality_report",
            "precision_histograms",
            "precision_block_pairs",
            "partial_product_reuse_profiles",
        })
    ]
    for baseline in ("orin", "degs"):
        input_paths.extend(
            REPOSITORY_ROOT / str(targets[baseline][key])
            for key in ("path", "manifest_path")
        )
    check.require(
        evaluation.get("input_fingerprint") == _fingerprint(input_paths),
        "evaluation result input fingerprint is stale",
    )


def _verify_portability(check: Verification) -> None:
    for path in REPOSITORY_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        if any(part in EXCLUDED_DIRECTORIES for part in path.relative_to(REPOSITORY_ROOT).parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        relative = path.relative_to(REPOSITORY_ROOT)
        for pattern in FORBIDDEN_TEXT:
            match = pattern.search(text)
            check.require(match is None, f"machine-specific path in {relative}: {pattern.pattern}")


def main() -> int:
    check = Verification()
    try:
        _verify_frozen_inputs(check)
        _verify_configured_paths(check)
        _verify_coverage(check)
        _verify_portability(check)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        check.failures.append(str(error))
    if check.failures:
        print(f"artifact verification failed ({len(check.failures)} issue(s)):", file=sys.stderr)
        for failure in check.failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print(f"artifact verification passed ({check.checks} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
