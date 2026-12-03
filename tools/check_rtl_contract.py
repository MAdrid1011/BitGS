#!/usr/bin/env python3
"""Compare the elaborated Chisel parameter contract with the cycle model."""

from __future__ import annotations

import json
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
RTL_CONTRACT = REPOSITORY_ROOT / ".ae-build" / "rtl" / "architecture-contract.json"
HARDWARE_CONFIG = REPOSITORY_ROOT / "configs" / "hardware" / "bitgs_asic.json"
SECTIONS = ("dram", "ppu", "qisu", "dblu", "cbru")


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def main() -> int:
    rtl = load(RTL_CONTRACT)
    model = load(HARDWARE_CONFIG)
    mismatches: list[str] = []
    if rtl.get("clock_hz") != model.get("clock_hz"):
        mismatches.append(
            f"clock_hz: RTL={rtl.get('clock_hz')} model={model.get('clock_hz')}"
        )
    for section in SECTIONS:
        rtl_section = rtl.get(section)
        model_section = model.get(section)
        if rtl_section != model_section:
            rtl_fields = rtl_section if isinstance(rtl_section, dict) else {}
            model_fields = model_section if isinstance(model_section, dict) else {}
            for key in sorted(set(rtl_fields) | set(model_fields)):
                if rtl_fields.get(key) != model_fields.get(key):
                    mismatches.append(
                        f"{section}.{key}: RTL={rtl_fields.get(key)} "
                        f"model={model_fields.get(key)}"
                    )
    if mismatches:
        print("RTL/model contract mismatch:", file=sys.stderr)
        for mismatch in mismatches:
            print(f"  - {mismatch}", file=sys.stderr)
        return 1
    field_count = 1 + sum(len(rtl[section]) for section in SECTIONS)
    print(f"RTL/model architecture contract matched ({field_count} fields)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
