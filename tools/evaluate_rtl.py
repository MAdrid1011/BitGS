#!/usr/bin/env python3
"""Run Verilator RTL + Ramulator 2.0 LPDDR5-6400 co-simulation and collect verification reports."""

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
RAMULATOR_CONFIG = REPOSITORY_ROOT / "configs" / "ramulator" / "bitgs_lpddr5.yaml"
MODES = (
    "asic_base",
    "asic_dynamic_loading",
    "asic_bit_rendering",
    "asic_bitgs",
)
SYSTEM_PATTERN = re.compile(
    r"system path passed in ([0-9]+) cycles, rendered ([0-9]+) RGB pixels, "
    r"generated ([0-9]+) 4x4 blocks, dram=([a-z0-9_]+), "
    r"dram_bursts=([0-9]+), dram_cycles=([0-9]+)"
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
        "--ramulator-config",
        type=Path,
        default=RAMULATOR_CONFIG,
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
    parser.add_argument(
        "--lpddr5-output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "bitgs_rtl" / "lpddr5_cosim.json",
    )
    args = parser.parse_args()

    system: dict[str, Any] = {}
    cbru: dict[str, Any] = {}
    args.image_root.mkdir(parents=True, exist_ok=True)
    stats_root = args.output.parent / "ramulator_stats"
    stats_root.mkdir(parents=True, exist_ok=True)

    for mode in MODES:
        sys_bin = args.verilator_root / f"system-{mode}" / "VBitGSTop"
        cbru_bin = (
            args.verilator_root
            / "cbru-throughput"
            / mode
            / "VCrossChannelBitRenderingUnit"
        )
        image = args.image_root / f"{mode}.ppm"
        stats_path = stats_root / f"system_{mode}.yaml"
        sys_out = run(
            [
                str(sys_bin),
                "--output-ppm",
                str(image),
                "--ramulator-config",
                str(args.ramulator_config),
                "--stats-out",
                str(stats_path),
            ]
        )
        match = SYSTEM_PATTERN.search(sys_out)
        if match is None:
            raise ValueError(f"cannot parse {mode} system output: {sys_out}")
        s_cyc, s_px, s_blk = int(match.group(1)), int(match.group(2)), int(match.group(3))
        dram_backend = match.group(4)
        dram_bursts = int(match.group(5))
        dram_cycles = int(match.group(6))
        if dram_backend != "ramulator2_lpddr5":
            raise RuntimeError(f"{mode} did not execute against Ramulator 2.0 LPDDR5")
        system[mode] = {
            "cycles": s_cyc,
            "rendered_rgb_pixels": s_px,
            "generated_4x4_blocks": s_blk,
            "dram_backend": dram_backend,
            "dram_bursts": dram_bursts,
            "dram_cycles": dram_cycles,
            "image_sha256": sha256_file(image),
            "passed": True,
        }

        cbru_out = run([str(cbru_bin), mode])
        cbru_match = CBRU_PATTERN.search(cbru_out)
        if cbru_match is None:
            raise ValueError(f"cannot parse {mode} CBRU output: {cbru_out}")
        cbru[mode] = {
            "contributions": int(cbru_match.group(1)),
            "cycles": int(cbru_match.group(2)),
            "generated_4x4_blocks": int(cbru_match.group(3)),
            "passed": True,
        }

    image_hashes = {row["image_sha256"] for row in system.values()}
    if len(image_hashes) != 1:
        raise RuntimeError("the four RTL ablations produced different RGB images")

    if int(system["asic_bitgs"]["dram_bursts"]) >= int(system["asic_base"]["dram_bursts"]):
        raise RuntimeError("DBLU dynamic loading did not reduce Ramulator 2.0 DRAM bursts")
    if int(cbru["asic_bitgs"]["generated_4x4_blocks"]) >= int(
        cbru["asic_base"]["generated_4x4_blocks"]
    ):
        raise RuntimeError("CBRU bit rendering did not reduce generated 4x4 blocks")
    if int(cbru["asic_bitgs"]["cycles"]) >= int(cbru["asic_base"]["cycles"]):
        raise RuntimeError("CBRU bit rendering did not reduce cycle count")

    cpc_bin = args.verilator_root / "cpc-reuse-control" / "VPartialProductReuseControl"
    cpc_out = run([str(cpc_bin)])
    ramulator_out = run(
        ["ctest", "--test-dir", str(args.ramulator_build), "--output-on-failure"]
    )

    # Steady-state 16-channel LPDDR5-6400 Ramulator 2.0 characterization at 1 GHz
    cosim_bin = args.ramulator_build / "bitgs_lpddr5_cosim"
    args.lpddr5_output.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            str(cosim_bin),
            "--config",
            str(args.ramulator_config),
            "--bursts",
            "32768",
            "--outstanding",
            "512",
            "--streams",
            "1",
            "--stride-bytes",
            "64",
            "--clock-hz",
            "1000000000",
            "--json-out",
            str(args.lpddr5_output),
            "--stats-out",
            str(stats_root / "lpddr5_steady_state.yaml"),
        ]
    )
    lpddr5_profile = json.loads(args.lpddr5_output.read_text(encoding="utf-8"))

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
        "schema_version": 3,
        "completion_state": "complete",
        "verilator": {
            "system_path": system,
            "all_system_images_bitwise_equal": True,
            "system_image_sha256": next(iter(image_hashes)),
            "cbru_steady_state": cbru,
            "cpc_reuse_control": {"passed": True, "output": cpc_out},
        },
        "dram_backend": {
            "ramulator2_lpddr5": {
                "passed": True,
                "config": str(args.ramulator_config.relative_to(REPOSITORY_ROOT)),
                "steady_state_profile": lpddr5_profile,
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
        f"Verilator + Ramulator 2.0 co-simulation passed -> {args.output.relative_to(REPOSITORY_ROOT)}\n"
        f"  4-mode BitGSTop + Ramulator 2.0 LPDDR5-6400 bit-exact RGB match "
        f"(SHA-256 {next(iter(image_hashes))[:12]}...)\n"
        f"  Ramulator 2.0 16-ch LPDDR5-6400 profile: "
        f"{lpddr5_profile['ramulator_channels_reported']} channels, "
        f"{lpddr5_profile['ramulator_read_row_hits']} row hits, "
        f"{lpddr5_profile['ramulator_refresh_events']} AllBank refresh events"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
        print(f"RTL co-simulation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
