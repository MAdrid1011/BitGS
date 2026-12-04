#!/usr/bin/env python3
"""Collect Verilator RTL functional/performance verification and Ramulator2 status."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODES = (
    "asic_base",
    "asic_dynamic_loading",
    "asic_bit_rendering",
    "asic_bitgs",
)
SYSTEM_PATTERN = re.compile(
    r"system path passed in ([0-9]+) cycles, rendered ([0-9]+) RGB pixels, "
    r"generated ([0-9]+) 4x4 blocks"
)
CBRU_PATTERN = re.compile(
    r"contributions=([0-9]+), cycles=([0-9]+), blocks=([0-9]+)"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        raise RuntimeError(f"command failed ({' '.join(command)}):\n{result.stdout}")
    return result.stdout.strip()


def match_output(pattern: re.Pattern[str], output: str, label: str) -> tuple[int, ...]:
    match = pattern.search(output)
    if match is None:
        raise ValueError(f"cannot parse {label} output: {output}")
    return tuple(int(value) for value in match.groups())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verilator-root",
        type=Path,
        default=REPOSITORY_ROOT / ".ae-build" / "rtl" / "verilator",
    )
    parser.add_argument(
        "--ramulator-build",
        type=Path,
        default=REPOSITORY_ROOT / ".ae-build" / "rtl" / "sim-ramulator",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=REPOSITORY_ROOT / ".ae-build" / "rtl" / "evaluation" / "images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "bitgs_rtl" / "evaluation.json",
    )
    args = parser.parse_args()

    system: dict[str, Any] = {}
    cbru: dict[str, Any] = {}
    args.image_root.mkdir(parents=True, exist_ok=True)

    for mode in MODES:
        sys_bin = args.verilator_root / f"system-{mode}" / "VBitGSTop"
        cbru_bin = args.verilator_root / "cbru-throughput" / mode / "VCrossChannelBitRenderingUnit"
        image = args.image_root / f"{mode}.ppm"
        sys_out = run([str(sys_bin), str(image)])
        s_cyc, s_px, s_blk = match_output(SYSTEM_PATTERN, sys_out, mode)
        system[mode] = {
            "cycles": s_cyc,
            "rendered_rgb_pixels": s_px,
            "generated_4x4_blocks": s_blk,
            "image_sha256": sha256_file(image),
            "passed": True,
        }
        cbru_out = run([str(cbru_bin), mode])
        c_cnt, c_cyc, c_blk = match_output(CBRU_PATTERN, cbru_out, mode)
        cbru[mode] = {
            "contributions": c_cnt,
            "cycles": c_cyc,
            "generated_4x4_blocks": c_blk,
            "passed": True,
        }

    image_hashes = {row["image_sha256"] for row in system.values()}
    if len(image_hashes) != 1:
        raise RuntimeError("the four RTL ablations produced different RGB images")

    cpc_bin = args.verilator_root / "cpc-reuse-control" / "VPartialProductReuseControl"
    cpc_out = run([str(cpc_bin)])
    ramulator_out = run(
        ["ctest", "--test-dir", str(args.ramulator_build), "--output-on-failure"]
    )

    base_cbru_cyc = int(cbru["asic_base"]["cycles"])
    bit_cbru_cyc = int(cbru["asic_bitgs"]["cycles"])
    base_cbru_blk = int(cbru["asic_base"]["generated_4x4_blocks"])
    bit_cbru_blk = int(cbru["asic_bitgs"]["generated_4x4_blocks"])

    physical_path = REPOSITORY_ROOT / "results" / "bitgs_rtl" / "physical.json"
    physical_summary = None
    if physical_path.is_file():
        phys = json.loads(physical_path.read_text(encoding="utf-8"))
        physical_summary = {
            "technology_nm": phys["technology_nm"],
            "clock_hz": phys["clock_hz"],
            "total_area_mm2": phys["total"]["area_mm2"],
            "total_power_mw": phys["total"]["power_mw"],
            "all_blocks_meet_timing": all(
                int(t["violating_paths"]) == 0 and float(t["slack_ns"]) >= 0.0
                for t in phys["timing"].values()
            ),
        }

    report = {
        "schema_version": 2,
        "completion_state": "complete",
        "verilator": {
            "system_path": system,
            "all_system_images_bitwise_equal": True,
            "system_image_sha256": next(iter(image_hashes)),
            "cbru_steady_state": cbru,
            "cbru_bit_rendering_speedup": base_cbru_cyc / bit_cbru_cyc,
            "cbru_block_reduction": 1.0 - bit_cbru_blk / base_cbru_blk,
            "cpc_reuse_control": {"passed": True, "output": cpc_out},
        },
        "dram_backend": {
            "ramulator2_lpddr5": {
                "passed": True,
                "ctest_output": ramulator_out.replace(str(REPOSITORY_ROOT), "."),
            }
        },
        "physical_28nm": physical_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"RTL verification passed -> {args.output.relative_to(REPOSITORY_ROOT)}\n"
        f"  4-mode BitGSTop bit-exact RGB match (SHA-256 {next(iter(image_hashes))[:12]}...)\n"
        f"  CBRU steady-state speedup: {base_cbru_cyc / bit_cbru_cyc:.3f}x "
        f"({base_cbru_cyc} -> {bit_cbru_cyc} cycles, "
        f"{100.0 * (1.0 - bit_cbru_blk / base_cbru_blk):.1f}% block reduction)"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
        print(f"RTL verification failed: {error}", file=sys.stderr)
        raise SystemExit(1)
