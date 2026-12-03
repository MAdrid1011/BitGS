#!/usr/bin/env python3
"""Audit production BitGS RTL elaborations and emit deterministic reports."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys


MODES = (
    "asic_base",
    "asic_dynamic_loading",
    "asic_bit_rendering",
    "asic_bitgs",
)
TOP_UNITS = (
    "ProgressiveProjectionUnit",
    "QuantizedIntervalSortingUnit",
    "DynamicBitLevelLoadingUnit",
    "CrossChannelBitRenderingUnit",
)
MEMORY_MODULE_PATTERN = re.compile(r"^(?:ram|storage)_([0-9]+)x([0-9]+)$")
MODULE_PATTERN = re.compile(r"^module\s+([A-Za-z_][A-Za-z0-9_$]*)\s*\(", re.MULTILINE)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def fingerprint(root: Path, paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def module_header(source: str, name: str) -> str:
    match = re.search(rf"^module\s+{re.escape(name)}\s*\(", source, re.MULTILINE)
    if match is None:
        raise ValueError(f"module {name} is missing")
    end = source.find(");", match.end())
    if end < 0:
        raise ValueError(f"module {name} has no complete port list")
    header = source[match.start() : end + 2]
    return re.sub(r"\s+", " ", header).strip()


def count_instance(source: str, module: str) -> int:
    pattern = re.compile(
        rf"^\s*{re.escape(module)}(?:\s*#\s*\([^;]*?\))?\s+"
        rf"[A-Za-z_][A-Za-z0-9_$]*\s*\(",
        re.MULTILINE | re.DOTALL,
    )
    return len(pattern.findall(source))


def reachable_instance_counts(
    top: str,
    module_sources: dict[str, str],
) -> dict[str, int]:
    """Count elaborated instances without flattening generated RTL."""
    counts: dict[str, int] = defaultdict(int)
    pending: list[tuple[str, int]] = [(top, 1)]
    while pending:
        parent, parent_instances = pending.pop()
        source = module_sources.get(parent)
        if source is None:
            continue
        for child in module_sources:
            direct_instances = count_instance(source, child)
            if direct_instances == 0:
                continue
            child_instances = parent_instances * direct_instances
            counts[child] += child_instances
            pending.append((child, child_instances))
    return dict(counts)


def collect_mode(directory: Path) -> dict[str, object]:
    if not directory.is_dir():
        raise FileNotFoundError(f"production RTL directory is missing: {directory}")
    sv_files = sorted(directory.glob("*.sv"))
    if not sv_files:
        raise FileNotFoundError(f"no SystemVerilog files found in {directory}")
    top_path = directory / "BitGSTop.sv"
    if not top_path.is_file():
        raise FileNotFoundError(f"top-level RTL is missing: {top_path}")
    top_source = top_path.read_text(encoding="utf-8")
    module_names: list[str] = []
    module_sources: dict[str, str] = {}
    line_count = 0
    byte_count = 0
    for path in sv_files:
        source = path.read_text(encoding="utf-8")
        line_count += len(source.splitlines())
        byte_count += path.stat().st_size
        names = MODULE_PATTERN.findall(source)
        module_names.extend(names)
        for name in names:
            if name in module_sources:
                raise ValueError(f"duplicate module definition {name} in {directory}")
            module_sources[name] = source

    instance_counts = reachable_instance_counts("BitGSTop", module_sources)

    memories = []
    for module, instance_count in sorted(instance_counts.items()):
        match = MEMORY_MODULE_PATTERN.match(module)
        if match is None:
            continue
        depth = int(match.group(1))
        width = int(match.group(2))
        memories.append(
            {
                "module": module,
                "depth": depth,
                "width_bits": width,
                "instance_count": instance_count,
                "capacity_bits_per_instance": depth * width,
                "total_capacity_bits": depth * width * instance_count,
            }
        )

    return {
        "systemverilog_files": len(sv_files),
        "systemverilog_lines": line_count,
        "systemverilog_bytes": byte_count,
        "module_definitions": len(module_names),
        "unique_module_definitions": len(set(module_names)),
        "top_port_sha256": sha256_bytes(module_header(top_source, "BitGSTop").encode("utf-8")),
        "top_unit_instances": {unit: count_instance(top_source, unit) for unit in TOP_UNITS},
        "sram_macros": memories,
        "sram_macro_types": len(memories),
        "sram_macro_count": sum(int(item["instance_count"]) for item in memories),
        "sram_capacity_bits": sum(int(item["total_capacity_bits"]) for item in memories),
    }


def write_csv(path: Path, report: dict[str, object]) -> None:
    fieldnames = (
        "mode",
        "systemverilog_files",
        "systemverilog_lines",
        "systemverilog_bytes",
        "module_definitions",
        "unique_module_definitions",
        "top_port_sha256",
        "sram_macro_types",
        "sram_macro_count",
        "sram_capacity_bits",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for mode in MODES:
            row = {"mode": mode, **report["modes"][mode]}
            writer.writerow({name: row[name] for name in fieldnames})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtl-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=Path(__file__).resolve().parents[1])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repository_root = args.repository_root.resolve()
    rtl_root = args.rtl_root.resolve()
    mode_reports = {mode: collect_mode(rtl_root / mode) for mode in MODES}

    port_hashes = {str(report["top_port_sha256"]) for report in mode_reports.values()}
    if len(port_hashes) != 1:
        raise ValueError("the four production ablations do not have one fixed top-level interface")
    for mode, report in mode_reports.items():
        instances = report["top_unit_instances"]
        invalid = {unit: count for unit, count in instances.items() if count != 1}
        if invalid:
            raise ValueError(f"{mode} does not instantiate exactly one of each top unit: {invalid}")

    source_paths = list((repository_root / "src" / "rtl" / "src" / "main" / "scala").rglob("*.scala"))
    source_paths.extend(
        (
            repository_root / "src" / "rtl" / "build.sbt",
            repository_root / "src" / "rtl" / "project" / "build.properties",
        )
    )
    config_paths = sorted((repository_root / "configs" / "hardware").glob("*.json"))
    config_paths.append(repository_root / "configs" / "bitgs.json")
    report: dict[str, object] = {
        "schema_version": 1,
        "ablation_modes": list(MODES),
        "top_units": list(TOP_UNITS),
        "fixed_top_port_sha256": next(iter(port_hashes)),
        "source_fingerprint": fingerprint(repository_root, source_paths),
        "configuration_fingerprint": fingerprint(repository_root, config_paths),
        "modes": mode_reports,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(args.csv, report)
    print(f"wrote {args.output}")
    print(f"wrote {args.csv}")
    print(f"fixed top-level interface: {report['fixed_top_port_sha256']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError) as error:
        print(f"RTL report failed: {error}", file=sys.stderr)
        sys.exit(1)
