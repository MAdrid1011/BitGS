#!/usr/bin/env python3
"""Measure reproducible register-to-register RTL operator depth with Yosys.

This is a structural gate, not a foundry timing signoff. DPPA control analysis
uses sequential stubs only for the already-pipelined FP32 add/FMA blocks, while
the arithmetic pipelines are analyzed separately from their real RTL.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


@dataclass(frozen=True)
class Target:
    name: str
    unit: str
    module: str
    ablation: str
    scope: str
    sources: tuple[Path, ...]
    sequential_stubs: tuple[str, ...] = ()
    blackbox_modules: tuple[str, ...] = ()


PATH_HEADER = re.compile(
    r"Longest topological path in\s+([^\s]+)\s+\(length=([0-9]+)\):"
)
PATH_ENTRY = re.compile(r"^\s*(?:[0-9]+|ff|out):\s+(.+?)\s*$")
STAT_VALUE = re.compile(r"^\s*Number of ([a-z ]+):\s+([0-9]+)\s*$")
CELL_VALUE = re.compile(r"^\s+(\$?[A-Za-z_][A-Za-z0-9_$]*)\s+([0-9]+)\s*$")


def sha256_paths(repository_root: Path, paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        resolved = path.resolve()
        try:
            label = resolved.relative_to(repository_root).as_posix()
        except ValueError:
            label = resolved.name
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(resolved.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def yosys_version(executable: str) -> str:
    result = subprocess.run(
        [executable, "-V"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return result.stdout.strip()


def yosys_script(target: Target) -> str:
    sources = " ".join(str(path.resolve()) for path in target.sources)
    blackboxes = " ".join(
        f"blackbox {module};" for module in target.blackbox_modules
    )
    return (
        f"read_verilog -sv {sources}; "
        f"{blackboxes} "
        f"hierarchy -check -top {target.module}; "
        "proc; flatten; opt; ltp -noff; stat"
    )


def module_sources(directory: Path) -> tuple[Path, ...]:
    """Return only synthesizable files from one generated module directory."""
    return tuple(sorted(directory.glob("*.sv")))


def parse_log(target: Target, log: str) -> dict[str, object]:
    header = PATH_HEADER.search(log)
    if header is None:
        raise ValueError(f"{target.name}: Yosys did not report a longest path")
    depth = int(header.group(2))
    tail = log[header.end() :]
    path_entries: list[str] = []
    for line in tail.splitlines():
        match = PATH_ENTRY.match(line)
        if match is not None:
            path_entries.append(match.group(1))
        elif path_entries:
            break
    if len(path_entries) < 2:
        raise ValueError(f"{target.name}: incomplete longest-path endpoints")

    stats: dict[str, int] = {}
    cells: dict[str, int] = {}
    in_stats = False
    for line in log.splitlines():
        if line.strip() == f"=== {target.module} ===":
            in_stats = True
            continue
        if not in_stats:
            continue
        stat_match = STAT_VALUE.match(line)
        if stat_match is not None:
            key = stat_match.group(1).strip().replace(" ", "_")
            stats[key] = int(stat_match.group(2))
            continue
        cell_match = CELL_VALUE.match(line)
        if cell_match is not None:
            cells[cell_match.group(1)] = int(cell_match.group(2))
        elif cells and not line.strip():
            break
    required = ("wires", "wire_bits", "cells")
    missing = [key for key in required if key not in stats]
    if missing:
        raise ValueError(f"{target.name}: missing Yosys statistics {missing}")

    return {
        "name": target.name,
        "unit": target.unit,
        "module": target.module,
        "ablation": target.ablation,
        "scope": target.scope,
        "operator_depth": depth,
        "path_start": path_entries[0],
        "path_end": path_entries[-1],
        "statistics": stats,
        "cell_types": dict(sorted(cells.items())),
        "sequential_stubs": list(target.sequential_stubs),
        "blackbox_modules": list(target.blackbox_modules),
    }


def run_target(
    executable: str,
    target: Target,
    log_directory: Path,
    repository_root: Path,
) -> dict[str, object]:
    for source in target.sources:
        if not source.is_file():
            raise FileNotFoundError(f"{target.name}: missing RTL source {source}")
    source_fingerprint = sha256_paths(repository_root, target.sources)
    script = yosys_script(target)
    log_directory.mkdir(parents=True, exist_ok=True)
    log_path = log_directory / f"{target.name}.log"
    cache_path = log_directory / f"{target.name}.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            cached.get("source_fingerprint") == source_fingerprint
            and cached.get("yosys_script") == script
        ):
            cached.pop("yosys_script", None)
            return cached
    result = subprocess.run(
        [executable, "-p", script],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log_path.write_text(result.stdout, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"{target.name}: Yosys failed; see {log_path}")
    parsed = parse_log(target, result.stdout)
    parsed["source_fingerprint"] = source_fingerprint
    try:
        parsed["log"] = log_path.resolve().relative_to(repository_root).as_posix()
    except ValueError:
        parsed["log"] = log_path.name
    cache_path.write_text(
        json.dumps({**parsed, "yosys_script": script}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return parsed


def write_csv(path: Path, analyses: list[dict[str, object]]) -> None:
    fieldnames = (
        "name",
        "unit",
        "module",
        "ablation",
        "scope",
        "operator_depth",
        "path_start",
        "path_end",
        "wires",
        "wire_bits",
        "cells",
        "source_fingerprint",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for analysis in analyses:
            stats = analysis["statistics"]
            writer.writerow(
                {
                    **{name: analysis[name] for name in fieldnames[:8]},
                    "wires": stats["wires"],
                    "wire_bits": stats["wire_bits"],
                    "cells": stats["cells"],
                    "source_fingerprint": analysis["source_fingerprint"],
                }
            )


def parse_args() -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository-root", type=Path, default=repository_root)
    parser.add_argument(
        "--production-modules",
        type=Path,
        default=repository_root / ".ae-build" / "rtl" / "production-modules",
    )
    parser.add_argument(
        "--arithmetic-root",
        type=Path,
        default=repository_root / ".ae-build" / "rtl" / "production-arithmetic",
    )
    parser.add_argument(
        "--dblu-root",
        type=Path,
        default=repository_root / ".ae-build" / "rtl" / "dblu",
    )
    parser.add_argument(
        "--cbru-root",
        type=Path,
        default=repository_root / ".ae-build" / "rtl" / "cbru",
    )
    parser.add_argument(
        "--pipeline-stubs",
        type=Path,
        default=repository_root / "src" / "rtl" / "timing" / "PipelineStubs.sv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository_root / ".ae-build" / "rtl" / "report" / "rtl-timing.json",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=repository_root / ".ae-build" / "rtl" / "report" / "rtl-timing.csv",
    )
    parser.add_argument(
        "--log-directory",
        type=Path,
        default=repository_root / ".ae-build" / "rtl" / "timing",
    )
    parser.add_argument("--yosys", default="yosys")
    parser.add_argument("--frequency-target-mhz", type=int, default=1000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repository_root = args.repository_root.resolve()
    production = args.production_modules.resolve()
    arithmetic = args.arithmetic_root.resolve()
    dblu = args.dblu_root.resolve()
    cbru = args.cbru_root.resolve()
    stubs = args.pipeline_stubs.resolve()

    unit_targets = []
    for ablation in ("dynamic_off", "dynamic_on"):
        ppu_directory = production / "ppu" / ablation
        qisu_directory = production / "qisu" / ablation
        unit_targets.extend(
            (
                Target(
                    name=f"ppu_{ablation}",
                    unit="PPU",
                    module="ProgressiveProjectionUnit",
                    ablation=ablation,
                    scope="complete_top_unit",
                    sources=module_sources(ppu_directory),
                ),
                Target(
                    name=f"qisu_{ablation}",
                    unit="QISU",
                    module="QuantizedIntervalSortingUnit",
                    ablation=ablation,
                    scope="complete_top_unit",
                    sources=module_sources(qisu_directory),
                ),
            )
        )
    for ablation in ("dynamic_off", "dynamic_on"):
        unit_targets.append(
            Target(
                name=f"dblu_{ablation}",
                unit="DBLU",
                module="DynamicBitLevelLoadingUnit",
                ablation=ablation,
                scope="complete_top_unit",
                sources=module_sources(dblu / ablation),
            )
        )

    dppa_targets = []
    for ablation in ("bit_rendering_off", "bit_rendering_on"):
        directory = production / "dppa" / ablation
        dppa_targets.append(
            Target(
                name=f"dppa_{ablation}",
                unit="CBRU",
                module="DiagonalPartialProductArray",
                ablation=ablation,
                scope="control_with_fused_accumulation_boundary",
                sources=(
                    stubs,
                    directory / "DiagonalPartialProductArray.sv",
                ),
                sequential_stubs=(
                    "Fp32ScaledUInt48AddPipeline",
                    "Fp32ClampedPositiveIntervalPipeline",
                ),
            )
        )
    arithmetic_targets = (
        Target(
            name="fp32_add",
            unit="shared_arithmetic",
            module="Fp32AddPipeline",
            ablation="shared",
            scope="real_arithmetic_pipeline",
            sources=(arithmetic / "fp32-add" / "Fp32AddPipeline.sv",),
        ),
        Target(
            name="fp32_multiply",
            unit="shared_arithmetic",
            module="Fp32MultiplyPipeline",
            ablation="shared",
            scope="real_arithmetic_pipeline",
            sources=(arithmetic / "fp32-multiply" / "Fp32MultiplyPipeline.sv",),
        ),
        Target(
            name="fp32_fma",
            unit="shared_arithmetic",
            module="Fp32FmaPipeline",
            ablation="shared",
            scope="real_arithmetic_pipeline",
            sources=(arithmetic / "fp32-fma" / "Fp32FmaPipeline.sv",),
        ),
        Target(
            name="fp32_scaled_uint48_add",
            unit="shared_arithmetic",
            module="Fp32ScaledUInt48AddPipeline",
            ablation="shared",
            scope="real_arithmetic_pipeline",
            sources=(
                arithmetic
                / "fp32-scaled-uint48-add"
                / "Fp32ScaledUInt48AddPipeline.sv",
            ),
        ),
    )
    physical_dppa_sources = tuple(sorted(cbru.glob("DiagonalPartialProductArray*.sv")))
    if not physical_dppa_sources:
        raise FileNotFoundError(f"no physical DPPA shapes found under {cbru}")
    physical_dppa_modules = tuple(path.stem for path in physical_dppa_sources)
    physical_bank_sources = tuple(sorted(cbru.glob("PhysicalDppaBank*.sv")))
    if not physical_bank_sources:
        raise FileNotFoundError(f"no physical DPPA banks found under {cbru}")
    physical_bank_modules = tuple(path.stem for path in physical_bank_sources)
    cbru_component_targets = (
        Target(
            name="cbru_gaussian_contribution",
            unit="CBRU",
            module="GaussianContributionUnit",
            ablation="shared",
            scope="production_component",
            sources=tuple(
                cbru / name
                for name in (
                    "ram_8x265.sv",
                    "Queue8_GaussianContributionResult.sv",
                    "Fp32MultiplyPipeline.sv",
                    "Fp32FmaPipeline.sv",
                    "GaussianContributionUnit.sv",
                )
            ),
        ),
        Target(
            name="cbru_product_compactor",
            unit="CBRU",
            module="CrossChannelProductCompactor",
            ablation="bit_rendering_on",
            scope="production_control_with_dppa_boundary",
            sources=physical_dppa_sources + physical_bank_sources + (
                cbru / "CrossChannelProductCompactor.sv",
            ),
            blackbox_modules=physical_dppa_modules + physical_bank_modules,
        ),
        Target(
            name="cbru_pixel_state_buffer",
            unit="CBRU",
            module="TilePixelStateBuffer",
            ablation="shared",
            scope="production_control_with_sram_boundary",
            sources=tuple(
                cbru / name
                for name in (
                    "SyncSram.sv",
                    "TilePixelStateBuffer.sv",
                )
            ),
            blackbox_modules=("SyncSram",),
        ),
    )
    targets = (
        tuple(unit_targets)
        + tuple(dppa_targets)
        + cbru_component_targets
        + arithmetic_targets
    )
    analyses = [
        run_target(args.yosys, target, args.log_directory.resolve(), repository_root)
        for target in targets
    ]
    report = {
        "schema_version": 1,
        "analysis": "register_to_register_rtl_operator_depth",
        "yosys_version": yosys_version(args.yosys),
        "frequency_target_mhz": args.frequency_target_mhz,
        "physical_timing_signoff": False,
        "timing_scope_note": (
            "Operator depth validates pipeline partitioning without a foundry liberty file. "
            "The frequency is an architecture target, not a post-layout timing claim."
        ),
        "analyses": analyses,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(args.csv, analyses)
    print(f"wrote {args.output}")
    print(f"wrote {args.csv}")
    for analysis in analyses:
        print(f"{analysis['name']}: operator_depth={analysis['operator_depth']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"RTL timing analysis failed: {error}", file=sys.stderr)
        sys.exit(1)
