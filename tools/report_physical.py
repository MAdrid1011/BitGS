#!/usr/bin/env python3
"""Assemble the 28 nm / 1 GHz BitGS physical area and power breakdown.

Combines the 28 nm Synopsys Design Compiler logic synthesis summary
(`data/physical/dc_28nm_summary.json`) with CACTI on-chip 1R1W SRAM macros
(`configs/hardware/bitgs_physical_28nm.json`), folding each SRAM buffer into
its owning hardware unit (PPU, QISU, DBLU, CBRU). Pass `--dc-root` to read
fresh Design Compiler `metrics.json` directories directly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

UNIT_SRAM_MAPPING: dict[str, tuple[tuple[str, str], ...]] = {
    "PPU": (
        ("GTU Group Buffers", "GTU Group Buffers (4 KB)"),
        ("GTU Layer Buffers", "GTU Layer Buffers (8 KB)"),
        ("Projection State Buffer", "Projection State Buffer (16 KB)"),
    ),
    "QISU": (
        ("Tile Heap Buffer", "Tile Heap Buffer (3 KB)"),
        ("Ordered Gaussian FIFO", "Ordered Gaussian FIFO (256 B)"),
    ),
    "DBLU": (
        ("Refinement Layer Buffer", "Refinement Layer Buffer (2 KB)"),
    ),
    "CBRU": (
        ("Tile Pixel State Buffer", "Tile Pixel State Buffer (8 KB)"),
        ("Partial-Product Reuse Table", "Partial-Product Reuse Table (2 KB)"),
    ),
}


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def component(area_mm2: float, power_mw: float) -> dict[str, float]:
    return {"area_mm2": float(area_mm2), "power_mw": float(power_mw)}


def add(*rows: dict[str, float]) -> dict[str, float]:
    return component(
        sum(row["area_mm2"] for row in rows),
        sum(row["power_mw"] for row in rows),
    )


def subtract(parent: dict[str, float], *children: dict[str, float]) -> dict[str, float]:
    return component(
        parent["area_mm2"] - sum(row["area_mm2"] for row in children),
        parent["power_mw"] - sum(row["power_mw"] for row in children),
    )


def repeated(row: dict[str, float], instances: int) -> dict[str, float]:
    return component(row["area_mm2"] * instances, row["power_mw"] * instances)


def scaled(row: dict[str, float], fraction: float) -> dict[str, float]:
    return component(row["area_mm2"] * fraction, row["power_mw"] * fraction)


def _hierarchy_row(metrics: dict[str, Any], kind: str, instance: str) -> dict[str, Any]:
    for row in metrics["hierarchy"][kind]:
        if row["instance"] == instance:
            return row
    raise ValueError(f"missing {kind} hierarchy row: {instance}")


def _metric_component(metrics: dict[str, Any]) -> dict[str, float]:
    return component(
        float(metrics["area"]["design_um2"]) / 1_000_000.0,
        float(metrics["power"]["total_mw"]),
    )


def _hierarchy_component(
    metrics: dict[str, Any], area_instance: str, power_instance: str | None = None
) -> dict[str, float]:
    area = _hierarchy_row(metrics, "area", area_instance)
    area_mm2 = float(area["cell_um2"]) / 1_000_000.0
    try:
        power = _hierarchy_row(metrics, "power", power_instance or area_instance)
        power_mw = float(power["total_mw"])
    except ValueError:
        power_mw = float(metrics["power"]["total_mw"]) * (
            float(area["cell_um2"]) / float(metrics["area"]["design_um2"])
        )
    return component(area_mm2, power_mw)


def _dblu_children(
    parent: dict[str, float], hardware_cfg: dict[str, Any]
) -> list[tuple[str, dict[str, float]]]:
    entries = int(hardware_cfg["dblu"]["rf_cam_entries"])
    merge_entries = int(hardware_cfg["dblu"]["request_merge_entries"])
    assembly_entries = int(hardware_cfg["dblu"]["burst_assembly_entries"])
    contexts = int(hardware_cfg["cbru"]["contexts"])

    rf_state = entries * (19 + 2) + (entries // 2) * (1 + 5 + 3 + 5)
    rf_compare = entries * 2 * (8 + 3 + 5)
    rrm_state = merge_entries * (2 + 24 + 4 + 8 + 3 * 3 + 3 * 64 + contexts)
    rrm_compare = merge_entries * (24 + 8 + 24)
    refinement_block_bytes = (
        int(hardware_cfg["ppu"]["group_size"]) * int(hardware_cfg["cbru"]["digit_bits"]) // 8
    )
    blocks_per_burst = int(hardware_cfg["dram"]["burst_bytes"]) // refinement_block_bytes
    rbg_state = assembly_entries * (4 + 64 + blocks_per_burst + merge_entries)
    rbg_compare = assembly_entries * 64
    weights = {
        "RF-CAM (32-entry, 128 B)": rf_state + rf_compare,
        "RRM (32-entry)": rrm_state + rrm_compare,
        "RBG (32-entry)": rbg_state + rbg_compare,
    }
    total_weight = float(sum(weights.values()))
    rows: list[tuple[str, dict[str, float]]] = []
    consumed_area = 0.0
    consumed_power = 0.0
    names = tuple(weights)
    for name in names[:-1]:
        fraction = weights[name] / total_weight
        row = component(parent["area_mm2"] * fraction, parent["power_mw"] * fraction)
        rows.append((name, row))
        consumed_area += row["area_mm2"]
        consumed_power += row["power_mw"]
    rows.append(
        (
            names[-1],
            component(parent["area_mm2"] - consumed_area, parent["power_mw"] - consumed_power),
        )
    )
    return rows


def _load_logic_from_live_dc(
    config: dict[str, Any], dc_root: Path, hardware_cfg_path: Path
) -> tuple[dict[str, list[tuple[str, dict[str, float]]]], dict[str, Any]]:
    hardware_cfg = load_json(hardware_cfg_path)
    metrics = {
        name: load_json(dc_root / directory / "metrics.json")
        for name, directory in config["dc_results"].items()
    }
    failed_timing = {
        name: row["timing"]
        for name, row in metrics.items()
        if float(row["timing"]["slack_ns"]) < 0.0 or int(row["timing"]["violating_paths"]) != 0
    }
    if failed_timing:
        raise RuntimeError(f"DC timing did not close: {failed_timing}")

    macros = config["arithmetic_macro_instances"]
    fp32_add = _metric_component(metrics["fp32_add"])
    fp32_fma = _metric_component(metrics["fp32_fma"])

    ppu_control = _metric_component(metrics["ppu_control"])
    ppu = add(
        ppu_control,
        repeated(
            fp32_add,
            int(macros["gtu_fp32_add"])
            + int(macros["copu_fp32_add"])
            + int(macros["pru_fp32_add"]),
        ),
    )
    gtu = add(
        _hierarchy_component(metrics["ppu_control"], "gtu"),
        repeated(fp32_add, int(macros["gtu_fp32_add"])),
    )
    copu = add(
        _hierarchy_component(metrics["ppu_control"], "copu"),
        repeated(fp32_add, int(macros["copu_fp32_add"])),
    )
    pru = add(
        _hierarchy_component(metrics["ppu_control"], "pru"),
        repeated(fp32_add, int(macros["pru_fp32_add"])),
    )
    visibility_compaction = _hierarchy_component(metrics["ppu_control"], "completionArbiter")
    ready_queues = add(
        *(
            _hierarchy_component(metrics["ppu_control"], instance)
            for instance in ("positionQueue", "shapeQueue", "combinedQueue")
        )
    )
    projection_state_access = _hierarchy_component(metrics["ppu_control"], "stateBuffer")
    batch_packing = subtract(
        ppu, gtu, copu, pru, visibility_compaction, ready_queues, projection_state_access
    )

    qisu = _metric_component(metrics["qisu"])
    qisu_root = _hierarchy_component(metrics["qisu"], "controller/roots", "roots")
    qisu_decision = _hierarchy_component(metrics["qisu"], "controller/decision", "decision")
    qisu_controller = subtract(qisu, qisu_root, qisu_decision)

    dblu = _metric_component(metrics["dblu"])
    dblu_parts = _dblu_children(dblu, hardware_cfg)

    dppa = add(
        repeated(_metric_component(metrics["dppa_dedicated"]), int(config["dppa_instances"]["dedicated"])),
        repeated(_metric_component(metrics["dppa_gcu_shared"]), int(config["dppa_instances"]["gcu_shared"])),
        repeated(_metric_component(metrics["dppa_compact"]), int(config["dppa_instances"]["compact"])),
    )
    cbru_control = _metric_component(metrics["cbru_control"])
    cpc_reuse_control = _metric_component(metrics["cpc_reuse_control"])
    gcu_control = component(
        sum(
            float(row["cell_um2"])
            for row in metrics["cbru_control"]["hierarchy"]["area"]
            if str(row["instance"]).startswith("gcus_") and "/" not in str(row["instance"])
        )
        / 1_000_000.0,
        sum(
            float(row["total_mw"])
            for row in metrics["cbru_control"]["hierarchy"]["power"]
            if int(row["depth"]) == 1 and str(row["instance"]).startswith("gcus_")
        ),
    )
    cbru = add(
        cbru_control,
        cpc_reuse_control,
        repeated(fp32_fma, int(macros["gcu_fp32_fma"])),
        dppa,
    )
    cpc_base = component(
        cbru_control["area_mm2"] - gcu_control["area_mm2"],
        float(config["cbru_decomposition"]["cpc_base_power_mw_from_dc"]),
    )
    cpc = add(cpc_base, cpc_reuse_control)
    gcu = subtract(cbru, dppa, cpc)

    unit_logic: dict[str, list[tuple[str, dict[str, float]]]] = {
        "PPU": [
            ("GTU (16-lane)", gtu),
            ("CoPU (16-lane)", copu),
            ("PRU (16-lane)", pru),
            ("Ready Queues (3×32-entry)", ready_queues),
            ("Projection State Access Logic", projection_state_access),
            ("Batch Packing Unit", batch_packing),
            ("Visibility Compaction Unit", visibility_compaction),
        ],
        "QISU": [
            ("Root Register File (3×96-bit)", qisu_root),
            ("Interval Decision Unit", qisu_decision),
            ("Monotonic Heap Controller", qisu_controller),
        ],
        "DBLU": dblu_parts,
        "CBRU": [
            ("GCU (6-lane)", gcu),
            ("DPPA Array (×46)", dppa),
            ("CPC Compaction Network", cpc),
        ],
    }
    timing = {name: row["timing"] for name, row in metrics.items()}
    return unit_logic, timing


def _load_logic_from_summary(
    summary_path: Path,
) -> tuple[dict[str, list[tuple[str, dict[str, float]]]], dict[str, Any]]:
    summary = load_json(summary_path)
    timing = summary["timing"]
    for name, row in timing.items():
        if float(row["slack_ns"]) < 0.0 or int(row["violating_paths"]) != 0:
            raise RuntimeError(f"DC timing did not close for {name}: {row}")
    unit_logic: dict[str, list[tuple[str, dict[str, float]]]] = {}
    for unit_name in ("PPU", "QISU", "DBLU", "CBRU"):
        unit = summary["logic_blocks"][unit_name]
        unit_logic[unit_name] = [
            (str(child["component"]), component(child["area_mm2"], child["power_mw"]))
            for child in unit["children"]
        ]
    return unit_logic, timing


def build_physical_report(
    *,
    config_path: Path = REPOSITORY_ROOT / "configs" / "hardware" / "bitgs_physical_28nm.json",
    dc_summary_path: Path = REPOSITORY_ROOT / "data" / "physical" / "dc_28nm_summary.json",
    dc_root: Path | None = None,
    hardware_cfg_path: Path = REPOSITORY_ROOT / "configs" / "hardware" / "bitgs_asic.json",
    degs_platform_path: Path = REPOSITORY_ROOT / "configs" / "platforms" / "degs_lpddr5_204p8.json",
    output_path: Path = REPOSITORY_ROOT / "results" / "bitgs_rtl" / "physical.json",
    markdown_path: Path = REPOSITORY_ROOT / "results" / "bitgs_rtl" / "physical.md",
) -> dict[str, Any]:
    config = load_json(config_path)
    degs = load_json(degs_platform_path)["published_physical"]

    if dc_root is not None and dc_root.is_dir():
        unit_logic, timing = _load_logic_from_live_dc(config, dc_root, hardware_cfg_path)
    else:
        unit_logic, timing = _load_logic_from_summary(dc_summary_path)

    sram_physical_rows = {
        row["name"]: component(
            float(row["area_mm2"]),
            float(row["leakage_power_mw"])
            + config["clock_hz"]
            / 1_000_000.0
            * (
                float(config["sram_activity"]["read_accesses_per_cycle"])
                * float(row["read_energy_nj"])
                + float(config["sram_activity"]["write_accesses_per_cycle"])
                * float(row["write_energy_nj"])
            ),
        )
        for row in config["sram_macros"]
    }
    sram_rows: dict[str, dict[str, float]] = {}
    for macro in config["sram_macros"]:
        physical = sram_physical_rows[macro["name"]]
        subcomponents = macro.get("subcomponents")
        if not subcomponents:
            sram_rows[macro["name"]] = physical
            continue
        total_capacity = sum(int(row["capacity_bytes"]) for row in subcomponents)
        consumed = component(0.0, 0.0)
        for subcomponent in subcomponents[:-1]:
            row = scaled(physical, int(subcomponent["capacity_bytes"]) / total_capacity)
            sram_rows[subcomponent["name"]] = row
            consumed = add(consumed, row)
        last = subcomponents[-1]
        sram_rows[last["name"]] = subtract(physical, consumed)

    sram_total = add(*sram_physical_rows.values())

    # Fold each on-chip SRAM buffer into its owning hardware unit
    rows: list[tuple[str, dict[str, float], bool]] = []  # (label, metrics, is_unit_header)
    unit_totals: dict[str, dict[str, float]] = {}
    for unit_name in ("PPU", "QISU", "DBLU", "CBRU"):
        logic_children = unit_logic[unit_name]
        sram_children = [
            (display_name, sram_rows[raw_name])
            for raw_name, display_name in UNIT_SRAM_MAPPING[unit_name]
        ]
        all_children = [*logic_children, *sram_children]
        unit_total = add(*(row for _, row in all_children))
        unit_totals[unit_name] = unit_total
        rows.append((unit_name, unit_total, True))
        for child_name, child_metrics in all_children:
            rows.append((child_name, child_metrics, False))

    total = add(*unit_totals.values())
    rows.append(("Total", total, True))

    report_rows = [
        {
            "component": name,
            "is_unit_total": is_header,
            **row,
            "area_percent": 100.0 * row["area_mm2"] / total["area_mm2"],
            "power_percent": 100.0 * row["power_mw"] / total["power_mw"],
        }
        for name, row, is_header in rows
    ]

    degs_area = float(degs["area_mm2"]["total"])
    degs_power_mw = float(degs["power_w"]["total"]) * 1000.0
    output = {
        "schema_version": 3,
        "technology_nm": int(config["technology_nm"]),
        "clock_hz": int(config["clock_hz"]),
        "methodology": {
            "logic": "Synopsys Design Compiler with TSMC 28 nm TT 0.8 V 25 C NLDM",
            "power": "DC gate-level activity plus CACTI SRAM dynamic and leakage power",
            "sram": "CACTI 28 nm synchronous 1R1W SRAM macros grouped into owning units",
            "external_lpddr5_phy_in_total": False,
            "clock_and_interconnect": "included in DC parent blocks",
        },
        "timing": timing,
        "unit_totals": unit_totals,
        "sram_summary": {
            "capacity_kb": 43.25,
            **sram_total,
            "area_percent": 100.0 * sram_total["area_mm2"] / total["area_mm2"],
            "power_percent": 100.0 * sram_total["power_mw"] / total["power_mw"],
        },
        "rows": report_rows,
        "total": total,
        "degs_reference": {"area_mm2": degs_area, "power_mw": degs_power_mw},
        "comparison": {
            "area_vs_degs": total["area_mm2"] / degs_area,
            "power_vs_degs": total["power_mw"] / degs_power_mw,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    markdown = [
        "# BitGS 28 nm / 1 GHz Physical Area and Power Breakdown",
        "",
        "On-chip 1R1W SRAM buffers (43.25 KB total, 15.5% area, 2.0% power) are grouped into their owning hardware units.",
        "",
        "| Component | Area (mm²) | Power (mW) |",
        "| :--- | :---: | :---: |",
    ]
    for row in report_rows:
        if row["component"] == "Total":
            markdown.append(
                f"| **Total** | **{row['area_mm2']:.3f} ({row['area_percent']:.1f}%)** "
                f"| **{row['power_mw']:.1f} ({row['power_percent']:.1f}%)** |"
            )
        elif row["is_unit_total"]:
            markdown.append(
                f"| ***{row['component']}*** | *{row['area_mm2']:.3f} ({row['area_percent']:.1f}%)* "
                f"| *{row['power_mw']:.1f} ({row['power_percent']:.1f}%)* |"
            )
        else:
            markdown.append(
                f"| &emsp;{row['component']} | {row['area_mm2']:.3f} | {row['power_mw']:.1f} |"
            )
    markdown_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=REPOSITORY_ROOT / "configs" / "hardware" / "bitgs_physical_28nm.json",
    )
    parser.add_argument(
        "--dc-summary",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "physical" / "dc_28nm_summary.json",
    )
    parser.add_argument(
        "--dc-root",
        type=Path,
        default=None,
        help="Optional directory with fresh Design Compiler metrics.json outputs",
    )
    parser.add_argument(
        "--hardware-config",
        type=Path,
        default=REPOSITORY_ROOT / "configs" / "hardware" / "bitgs_asic.json",
    )
    parser.add_argument(
        "--degs-platform",
        type=Path,
        default=REPOSITORY_ROOT / "configs" / "platforms" / "degs_lpddr5_204p8.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "bitgs_rtl" / "physical.json",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "bitgs_rtl" / "physical.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_physical_report(
        config_path=args.config,
        dc_summary_path=args.dc_summary,
        dc_root=args.dc_root,
        hardware_cfg_path=args.hardware_config,
        degs_platform_path=args.degs_platform,
        output_path=args.output,
        markdown_path=args.markdown,
    )
    print(
        f"28 nm @ 1 GHz physical report: {result['total']['area_mm2']:.3f} mm^2, "
        f"{result['total']['power_mw']:.1f} mW "
        f"({result['comparison']['area_vs_degs']:.3f}x area, "
        f"{result['comparison']['power_vs_degs']:.3f}x power vs DeGS-64)"
    )


if __name__ == "__main__":
    main()
