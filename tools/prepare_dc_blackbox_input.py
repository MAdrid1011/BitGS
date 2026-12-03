#!/usr/bin/env python3
"""Create a self-contained DC input tree with selected modules as macro stubs."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


MODULE_HEADER = re.compile(
    r"(?ms)^module\s+(?P<name>[A-Za-z_][A-Za-z0-9_$]*)\s*\(.*?^\);"
)


def blackbox_stub(source: str, expected_module: str) -> str:
    match = MODULE_HEADER.search(source)
    if match is None or match.group("name") != expected_module:
        raise ValueError(f"could not extract module header for {expected_module}")
    return (
        '(* black_box = "true", syn_black_box = 1 *)\n'
        f'{match.group(0)}\nendmodule\n'
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--blackbox", action="append", required=True)
    arguments = parser.parse_args()

    input_directory = arguments.input_dir.resolve()
    output_directory = arguments.output_dir.resolve()
    blackboxes = set(arguments.blackbox)
    source_filelist = input_directory / "filelist.f"
    if not source_filelist.is_file():
        raise FileNotFoundError(source_filelist)

    output_directory.mkdir(parents=True, exist_ok=True)
    output_lines: list[str] = []
    emitted_blackboxes: set[str] = set()
    for raw_line in source_filelist.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("verification/"):
            continue
        source_path = input_directory / line
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        module = source_path.stem
        destination = output_directory / source_path.name
        if module in blackboxes:
            destination.write_text(
                blackbox_stub(source_path.read_text(encoding="utf-8"), module),
                encoding="utf-8",
            )
            emitted_blackboxes.add(module)
        else:
            shutil.copy2(source_path, destination)
        output_lines.append(destination.name)

    missing = blackboxes - emitted_blackboxes
    if missing:
        raise ValueError(f"black-box modules missing from file list: {sorted(missing)}")
    (output_directory / "filelist.f").write_text(
        "\n".join(output_lines) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
