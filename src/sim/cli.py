from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import evaluate
from .validate import validate_core


def _write_or_print(value: dict, output: Path | None) -> None:
    encoded = json.dumps(value, indent=2, sort_keys=True)
    if output is None:
        print(encoded)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(encoded + "\n", encoding="utf-8")
    temporary.replace(output)


def evaluate_main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BitGS ASIC architecture and ablations")
    parser.add_argument("--scene")
    parser.add_argument("--view-index", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(scene=args.scene, view_index=args.view_index)
    _write_or_print(result, args.output)


def validate_main() -> None:
    parser = argparse.ArgumentParser(description="Validate all five BitGS pipeline stages and hardware units")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    _write_or_print(validate_core(device=args.device), args.output)


def quality_main() -> None:
    from .quality import evaluate_quality

    parser = argparse.ArgumentParser(
        description="Render and measure full-layer BitGS quality on the official test split"
    )
    parser.add_argument("--scene")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate_quality(scene=args.scene)
    _write_or_print(result, args.output)


def reproduce_main() -> None:
    from .reproduce import reproduce_all

    parser = argparse.ArgumentParser(
        description="Reproduce BitGS functional verification, cycle simulation, physical breakdown, and evaluation datasets"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for evaluation datasets (default: results/evaluation)",
    )
    args = parser.parse_args()
    reproduce_all(output_dir=args.output_dir)
