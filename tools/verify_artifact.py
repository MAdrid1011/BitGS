#!/usr/bin/env python3
"""Lightweight Artifact Evaluation (AE) verification for BitGS.

Checks frozen input coverage, repository portability (no hardcoded host paths),
and headline paper reproduction targets (Tables I-IV, Figs. 7-19).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SCENES = {"bicycle", "garden", "stump", "treehill", "flowers", "drjohnson"}
EXPECTED_VIEWS = 138
TEXT_SUFFIXES = {
    ".cmake", ".cpp", ".csv", ".h", ".json", ".md",
    ".py", ".sbt", ".scala", ".sh", ".tcl", ".toml", ".txt", ".yaml", ".yml",
}
EXCLUDED_DIRS = {".git", ".venv", ".ae-build", "__pycache__", "cache", "third_party", "target"}
FORBIDDEN_PATTERNS = (
    re.compile("/" + "home/"),
    re.compile("/" + "Users/"),
    re.compile("Desktop/" + "QuantGS"),
)


class Checker:
    def __init__(self) -> None:
        self.checks = 0
        self.failures: list[str] = []

    def require(self, condition: bool, message: str) -> None:
        self.checks += 1
        if not condition:
            self.failures.append(message)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _check_inputs(check: Checker) -> None:
    required_files = [
        "configs/bitgs.json",
        "configs/simulator.json",
        "configs/hardware/bitgs_asic.json",
        "configs/hardware/bitgs_physical_28nm.json",
        "configs/platforms/degs_lpddr5_204p8.json",
        "evaluation/ablations.json",
        "evaluation/targets.json",
        "evaluation/quality.json",
        "data/traces/stage_views.csv",
        "data/traces/logical_traffic_views.csv",
        "data/traces/complete_traffic_model_views.csv",
        "data/traces/complete_static_sweep.csv",
        "data/traces/complete_progressive_oracle.csv",
        "data/traces/blend_precision_views.csv",
        "data/traces/blend_precision_block_pairs_views.csv",
        "data/traces/blend_precision_rgb_block_tuples_views.csv",
        "data/traces/partial_product_reuse_profiles.csv",
        "data/baselines/degs/per_scene.csv",
        "data/baselines/degs/per_view.csv",
        "data/baselines/degs/sizegs_per_view.csv",
        "data/baselines/degs/degs64_published.json",
        "data/baselines/degs/calibration_resolved.json",
        "data/baselines/sizegs/orin_per_view.csv",
        "data/baselines/sizegs/quality_per_scene.csv",
        "data/baselines/orin/power.csv",
        "data/physical/dc_28nm_summary.json",
        "data/physical/drampower/calibration.json",
        "data/scalability/4dgs_workloads.csv",
        "data/scalability/resolution_product_broadcast.csv",
        "results/orin_authoritative/per_view.csv",
        "results/orin_authoritative/per_scene.csv",
        "results/bitgs_simulator/quality.json",
    ]
    for rel in required_files:
        check.require((REPOSITORY_ROOT / rel).is_file(), f"missing required file: {rel}")

    for rel in (
        "data/traces/stage_views.csv",
        "data/traces/logical_traffic_views.csv",
        "data/traces/blend_precision_views.csv",
        "results/orin_authoritative/per_view.csv",
        "data/baselines/degs/per_view.csv",
    ):
        path = REPOSITORY_ROOT / rel
        if path.is_file():
            rows = _read_csv(path)
            check.require(len(rows) == EXPECTED_VIEWS, f"{rel} should have {EXPECTED_VIEWS} views")
            check.require(
                {r["scene"] for r in rows} == EXPECTED_SCENES,
                f"{rel} does not cover all 6 evaluation scenes",
            )


def _check_portability(check: Checker) -> None:
    for path in REPOSITORY_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        if any(part in EXCLUDED_DIRS for part in path.relative_to(REPOSITORY_ROOT).parts):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(REPOSITORY_ROOT)
        for pattern in FORBIDDEN_PATTERNS:
            check.require(
                pattern.search(text) is None,
                f"host-specific path in {rel}: {pattern.pattern}",
            )


def _check_reproduced_results(check: Checker) -> None:
    paper_dir = REPOSITORY_ROOT / "results" / "paper"
    expected_tables = [
        "summary.md",
        "table1_workloads.csv",
        "table2_quality.csv",
        "table3_cross_platform_bicycle.csv",
        "fig7_performance_per_scene.csv",
        "fig7_performance_summary.csv",
        "fig8_stage_breakdown_per_scene.csv",
        "fig8_control_overhead_per_scene.csv",
        "fig9_efficiency_per_scene.csv",
        "fig10_ablation_per_scene.csv",
        "fig11a_dbl_strategy_per_scene.csv",
        "fig11b_dbl_microablation_per_scene.csv",
        "fig12_dbl_view_ranking.csv",
        "fig13_cbr_analysis_per_scene.csv",
        "fig14_cbr_view_ranking.csv",
        "fig15_sensitivity_rf_cam.csv",
        "fig16_sensitivity_dblu_window.csv",
        "fig17_sensitivity_morton_group.csv",
        "fig18_4dgs_per_scene.csv",
        "fig19_resolution_per_scene.csv",
    ]
    if not paper_dir.is_dir():
        return
    for filename in expected_tables:
        check.require((paper_dir / filename).is_file(), f"missing reproduced paper table: results/paper/{filename}")

    eval_path = REPOSITORY_ROOT / "results" / "bitgs_simulator" / "evaluation.json"
    if eval_path.is_file():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        tc = ev.get("target_comparison", {})
        check.require(bool(ev.get("monotonic_checks_passed")), "ASIC ablation monotonicity failed")
        check.require(bool(tc.get("all_scenes_meet_target")), "not all scenes meet 1.8x DeGS target")
        check.require(
            float(tc.get("cross_scene_bitgs_speedup_vs_degs", 0.0)) > 2.4,
            "BitGS vs DeGS geomean below 2.4x",
        )
        check.require(
            float(tc.get("cross_scene_bitgs_speedup_vs_orin", 0.0)) > 7.0,
            "BitGS vs Orin geomean below 7.0x",
        )

    phys_path = REPOSITORY_ROOT / "results" / "bitgs_rtl" / "physical.json"
    if phys_path.is_file():
        phys = json.loads(phys_path.read_text(encoding="utf-8"))
        check.require(
            abs(float(phys["total"]["area_mm2"]) - 3.043) < 0.01,
            "28 nm total die area mismatch",
        )
        check.require(
            all(int(t["violating_paths"]) == 0 for t in phys["timing"].values()),
            "28 nm DC timing has violating paths",
        )


def main() -> int:
    check = Checker()
    _check_inputs(check)
    _check_portability(check)
    _check_reproduced_results(check)
    if check.failures:
        print(f"verification failed ({len(check.failures)} issue(s)):", file=sys.stderr)
        for item in check.failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"verification passed ({check.checks} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
