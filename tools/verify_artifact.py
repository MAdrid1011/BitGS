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
TEXT_SUFFIXES = {".csv", ".json", ".md", ".py", ".sh", ".toml", ".txt", ".cu", ".cpp"}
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
    ):
        rows = _csv_rows(REPOSITORY_ROOT / relative)
        check.require(len(rows) == len(EXPECTED_SCENES), f"{relative} does not contain six scenes")
        check.require(
            {row["scene"] for row in rows} == EXPECTED_SCENES,
            f"{relative} scene set is incomplete",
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
    for variant, rows in evaluation.get("per_view", {}).items():
        check.require(len(rows) == EXPECTED_VIEWS, f"evaluation variant {variant} does not contain 138 views")
    source_paths = list((REPOSITORY_ROOT / "src").rglob("*.py"))
    source_paths += list((REPOSITORY_ROOT / "src").rglob("*.cpp"))
    source_paths += list((REPOSITORY_ROOT / "src").rglob("*.cu"))
    source_paths += list((REPOSITORY_ROOT / "configs").rglob("*.json"))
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
