#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"


def require_match(pattern: str, text: str, label: str) -> re.Match[str]:
    match = re.search(pattern, text, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"Could not parse {label}")
    return match


def joined_report_lines(text: str) -> list[str]:
    """Join hierarchy rows whose long instance name wraps before the numbers."""
    lines: list[str] = []
    pending = ""
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if pending:
            line = f"{pending} {line.lstrip()}"
            pending = ""
        wrapped_hierarchy_name = re.match(
            r"^\s+\S+(?:\s+\([^)]+\))?\s*$",
            line,
        )
        if line.strip() and (
            (not re.search(NUMBER, line) and "/" in line)
            or wrapped_hierarchy_name is not None
        ):
            pending = line
        else:
            lines.append(line)
    if pending:
        lines.append(pending)
    return lines


def parse_area_hierarchy(text: str) -> list[dict[str, object]]:
    row = re.compile(
        rf"^\s*(\S+)\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})\s+"
        rf"({NUMBER})\s+({NUMBER})\s+(\S+)\s*$"
    )
    hierarchy: list[dict[str, object]] = []
    for line in joined_report_lines(text):
        match = row.match(line)
        if match is None:
            continue
        hierarchy.append(
            {
                "instance": match.group(1),
                "design": match.group(7),
                "cell_um2": float(match.group(2)),
                "percent": float(match.group(3)),
                "local_combinational_um2": float(match.group(4)),
                "local_sequential_um2": float(match.group(5)),
                "local_black_box_um2": float(match.group(6)),
            }
        )
    return hierarchy


def parse_power_hierarchy(text: str) -> list[dict[str, object]]:
    row = re.compile(
        rf"^(\s*)(\S+)(?:\s+\(([^)]+)\))?\s+({NUMBER})\s+({NUMBER})\s+"
        rf"({NUMBER})\s+({NUMBER})\s+({NUMBER})\s*$"
    )
    hierarchy: list[dict[str, object]] = []
    for line in joined_report_lines(text):
        match = row.match(line)
        if match is None:
            continue
        hierarchy.append(
            {
                "depth": len(match.group(1)) // 2,
                "instance": match.group(2),
                "design": match.group(3),
                "switching_mw": float(match.group(4)),
                "internal_mw": float(match.group(5)),
                "leakage_mw": float(match.group(6)) / 1_000_000.0,
                "total_mw": float(match.group(7)),
                "percent": float(match.group(8)),
            }
        )
    return hierarchy


def parse_report_directory(report_directory: Path) -> dict[str, object]:
    summary = (report_directory / "summary.tsv").read_text(encoding="utf-8")
    qor = (report_directory / "qor.rpt").read_text(encoding="utf-8")
    power = (report_directory / "power.rpt").read_text(encoding="utf-8")
    area = (report_directory / "area.rpt").read_text(encoding="utf-8")

    summary_fields: dict[str, str] = {}
    for line in summary.splitlines()[1:]:
        key, value = line.split("\t", maxsplit=1)
        summary_fields[key] = value

    def qor_number(label: str) -> float:
        return float(
            require_match(
                rf"^\s*{re.escape(label)}:\s*({NUMBER})\s*$", qor, label
            ).group(1)
        )

    def qor_integer(label: str) -> int:
        return int(qor_number(label))

    top = summary_fields["top"]
    hierarchy_line = require_match(
        rf"^{re.escape(top)}\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})\s+100\.0\s*$",
        power,
        "top-level power row",
    )
    switch_power_mw = float(hierarchy_line.group(1))
    internal_power_mw = float(hierarchy_line.group(2))
    leakage_power_nw = float(hierarchy_line.group(3))
    total_power_mw = float(hierarchy_line.group(4))

    return {
        "schema_version": 1,
        "top": top,
        "library": summary_fields["target_library"],
        "constraints": {
            "clock_period_ns": float(summary_fields["clock_period_ns"]),
        },
        "timing": {
            "critical_path_ns": qor_number("Critical Path Length"),
            "slack_ns": qor_number("Critical Path Slack"),
            "logic_levels": int(qor_number("Levels of Logic")),
            "violating_paths": int(qor_number("No. of Violating Paths")),
        },
        "area": {
            "combinational_um2": qor_number("Combinational Area"),
            "sequential_um2": qor_number("Noncombinational Area"),
            "black_box_um2": qor_number("Macro/Black Box Area"),
            "cell_um2": qor_number("Cell Area"),
            "design_um2": qor_number("Design Area"),
            "leaf_cells": qor_integer("Leaf Cell Count"),
        },
        "power": {
            "switching_mw": switch_power_mw,
            "internal_mw": internal_power_mw,
            "leakage_mw": leakage_power_nw / 1_000_000.0,
            "total_mw": total_power_mw,
            "method": "vectorless input activity",
        },
        "hierarchy": {
            "area": parse_area_hierarchy(area),
            "power": parse_power_hierarchy(power),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    metrics = parse_report_directory(arguments.report_dir.resolve())
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
