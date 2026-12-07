from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable

from ..config import ARTIFACT_ROOT


SCENES = ("bicycle", "garden", "stump", "treehill", "flowers", "drjohnson")
DISPLAY_NAMES = {
    "bicycle": "Bicycle",
    "garden": "Garden",
    "stump": "Stump",
    "treehill": "Treehill",
    "flowers": "Flowers",
    "drjohnson": "DrJohnson",
}
EXPECTED_VIEWS = 138


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def index_views(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["scene"]), int(row["view_index"]))
        indexed[key] = row
    return indexed


def geomean(values: Iterable[float]) -> float:
    data = list(values)
    if not data or any(v <= 0.0 for v in data):
        raise ValueError("geometric mean requires positive values")
    return math.exp(statistics.fmean(math.log(v) for v in data))


def percentile(values: Iterable[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def stable_seed(scene: str, view_index: int) -> int:
    digest = hashlib.sha256(f"{scene}:{view_index}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = statistics.fmean(rx)
    my = statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (den_x * den_y) if den_x > 0 and den_y > 0 else 0.0


def data_path(*parts: str) -> Path:
    return ARTIFACT_ROOT.joinpath("data", *parts)


def lpddr5_effective_timing(hardware: dict[str, Any]) -> tuple[float, int]:
    """Return (bandwidth_bytes_per_s, cold_latency_cycles) matching DBLU's LPDDR5-6400 timing mode."""
    import os

    dram = hardware["dram"]
    mode = os.environ.get("BITGS_DRAM_TIMING", "matched").strip().lower()
    profile_path = ARTIFACT_ROOT / "results" / "bitgs_rtl" / "lpddr5_cosim.json"
    if mode == "ramulator_eff" and profile_path.is_file():
        profile = read_json(profile_path)
        eff_bw = float(profile.get("effective_bandwidth_gb_s", 0.0)) * 1.0e9
        if eff_bw > 0.0:
            cold_lat = int(
                round(float(profile.get("mean_read_latency_cycles", dram["cold_read_latency_cycles"])))
            )
            return eff_bw, cold_lat
    return float(dram["peak_read_bytes_per_second"]), int(dram["cold_read_latency_cycles"])
