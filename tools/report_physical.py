#!/usr/bin/env python3
"""Assemble the reproducible 28 nm BitGS area/power report (Paper Table IV).

By default, combines the checked-in 28 nm Synopsys Design Compiler logic summary
(`data/physical/dc_28nm_summary.json`) with the checked-in CACTI SRAM macros
(`configs/hardware/bitgs_physical_28nm.json`). When `--dc-root` is provided,
reads fresh DC `metrics.json` directories directly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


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
    parent: dict[str, float], contract: dict[str, Any]
) -> dict[str, dict[str, float]]:
    entries = int(contract["dblu"]["rf_cam_entries"])
    merge_entries = int(contract["dblu"]["request_merge_entries"])
    assembly_entries = int(contract["dblu"]["burst_assembly_entries"])
    contexts = int(contract["cbru"]["contexts"])

    rf_state = entries * (19 + 2) + (entries // 2) * (1 + 5 + 3 + 5)
    rf_compare = entries * 2 * (8 + 3 + 5)
    rrm_state = merge_entries * (2 + 24 + 4 + 8 + 3 * 3 + 3 * 64 + contexts)
    rrm_compare = merge_entries * (24 + 8 + 24)
    refinement_block_bytes = (
        int(contract["ppu"]["group_size"]) * int(contract["cbru"]["digit_bits"]) // 8
    )
    blocks_per_burst = int(contract["dram"]["burst_bytes"]) // refinement_block_bytes
    rbg_state = assembly_entries * (4 + 64 + blocks_per_burst + merge_entries)
    rbg_compare = assembly_entries * 64
    weights = {
        "RF-CAM (32-entry, 128 B)": rf_state + rf_compare,
        "RRM (32-entry)": rrm_state + rrm_compare,
        "RBG (32-entry)": rbg_state + rbg_compare,
    }
    total_weight = float(sum(weights.values()))
    rows: dict[str, dict[str, float]] = {}
    consumed_area = 0.0
    consumed_power = 0.0
    names = tuple(weights)
    for name in names[:-1]:
        fraction = weights[name] / total_weight
        row = component(parent["area_mm2"] * fraction, parent["power_mw"] * fraction)
        rows[name] = row
        consumed_area += row["area_mm2"]
        consumed_power += row["power_mw"]
    rows[names[-1]] = component(
        parent["area_mm2"] - consumed_area,
        parent["power_mw"] - consumed_power,
    )
    return rows


def _load_logic_from_live_dc(
    config: dict[str, Any], dc_root: Path, contract_path: Path
) -> tuple[list[tuple[str, dict[str, float]]], dict[str, dict[str, float]], dict[str, Any]]:
    contract = load_json(contract_path)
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
    completion = _hierarchy_component(metrics["ppu_control"], "completionArbiter")
    ready_queues = add(
        *(
            _hierarchy_component(metrics["ppu_control"], instance)
            for instance in ("positionQueue", "shapeQueue", "combinedQueue")
        )
    )
    projection_state_access = _hierarchy_component(metrics["ppu_control"], "stateBuffer")
    task_packer = subtract(
        ppu, gtu, copu, pru, completion, ready_queues, projection_state_access
    )

    qisu = _metric_component(metrics["qisu"])
    qisu_root = _hierarchy_component(metrics["qisu"], "controller/roots", "roots")
    qisu_decision = _hierarchy_component(metrics["qisu"], "controller/decision", "decision")
    qisu_controller = subtract(qisu, qisu_root, qisu_decision)

    dblu = _metric_component(metrics["dblu"])
    dblu_parts = _dblu_children(dblu, contract)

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

    logic_rows: list[tuple[str, dict[str, float]]] = [
        ("PPU", ppu),
        ("GTU (16-lane)", gtu),
        ("CoPU (16-lane)", copu),
        ("PRU (16-lane)", pru),
        ("Ready Queues (3×32-entry)", ready_queues),
        ("Projection State Access Logic", projection_state_access),
        ("Task Packer", task_packer),
        ("Completion Compactor", completion),
        ("QISU", qisu),
        ("Root Register File (3×96-bit)", qisu_root),
        ("Interval Decision Unit", qisu_decision),
        ("Monotonic Heap Controller", qisu_controller),
        ("DBLU", dblu),
        *(dblu_parts.items()),
        ("CBRU", cbru),
        ("GCU (6-lane, reconfigurable)", gcu),
        ("DPPA Array (×46 resident)", dppa),
        ("CPC Compaction Network", cpc),
    ]
    parents = {"PPU": ppu, "QISU": qisu, "DBLU": dblu, "CBRU": cbru}
    timing = {name: row["timing"] for name, row in metrics.items()}
    return logic_rows, parents, timing


def _load_logic_from_summary(
    summary_path: Path,
) -> tuple[list[tuple[str, dict[str, float]]], dict[str, dict[str, float]], dict[str, Any]]:
    summary = load_json(summary_path)
    timing = summary["timing"]
    for name, row in timing.items():
        if float(row["slack_ns"]) < 0.0 or int(row["violating_paths"]) != 0:
            raise RuntimeError(f"DC timing did not close for {name}: {row}")
    logic_rows: list[tuple[str, dict[str, float]]] = []
    parents: dict[str, dict[str, float]] = {}
    for unit_name in ("PPU", "QISU", "DBLU", "CBRU"):
        unit = summary["logic_blocks"][unit_name]
        parent_comp = component(unit["area_mm2"], unit["power_mw"])
        parents[unit_name] = parent_comp
        logic_rows.append((unit_name, parent_comp))
        for child in unit["children"]:
            logic_rows.append(
                (str(child["component"]), component(child["area_mm2"], child["power_mw"]))
            )
    return logic_rows, parents, timing


def build_physical_report(
    *,
    config_path: Path = REPOSITORY_ROOT / "configs" / "hardware" / "bitgs_physical_28nm.json",
    dc_summary_path: Path = REPOSITORY_ROOT / "data" / "physical" / "dc_28nm_summary.json",
    dc_root: Path | None = None,
    contract_path: Path = REPOSITORY_ROOT / "configs" / "hardware" / "bitgs_asic.json",
    degs_platform_path: Path = REPOSITORY_ROOT / "configs" / "platforms" / "degs_lpddr5_204p8.json",
    output_path: Path = REPOSITORY_ROOT / "results" / "bitgs_rtl" / "physical.json",
    markdown_path: Path = REPOSITORY_ROOT / "results" / "bitgs_rtl" / "physical.md",
) -> dict[str, Any]:
    config = load_json(config_path)
    degs = load_json(degs_platform_path)["published_physical"]

    if dc_root is not None and dc_root.is_dir():
        logic_rows, parents, timing = _load_logic_from_live_dc(config, dc_root, contract_path)
    else:
        logic_rows, parents, timing = _load_logic_from_summary(dc_summary_path)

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

    sram = add(*sram_physical_rows.values())
    parents["On-chip SRAM Buffers (CACTI)"] = sram
    total = add(*parents.values())

    rows: list[tuple[str, dict[str, float]]] = [
        *logic_rows,
        ("On-chip SRAM Buffers (CACTI)", sram),
        *(sram_rows.items()),
        ("Total die", total),
    ]
    report_rows = [
        {
            "component": name,
            **row,
            "area_percent": 100.0 * row["area_mm2"] / total["area_mm2"],
            "power_percent": 100.0 * row["power_mw"] / total["power_mw"],
        }
        for name, row in rows
    ]

    degs_area = float(degs["area_mm2"]["total"])
    degs_power_mw = float(degs["power_w"]["total"]) * 1000.0
    output = {
        "schema_version": 2,
        "technology_nm": int(config["technology_nm"]),
        "clock_hz": int(config["clock_hz"]),
        "methodology": {
            "logic": "Synopsys Design Compiler with TSMC 28 nm TT 0.8 V 25 C NLDM",
            "power": "DC vectorless activity plus CACTI SRAM dynamic/leakage power",
            "sram": "CACTI macros with synchronous 1R1W replacement boundaries",
            "external_lpddr5_phy_in_total": False,
            "clock_and_interconnect": "included in DC parent blocks; no duplicate top-level charge",
        },
        "timing": timing,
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
        "| Component | Area (mm²) | Power (mW) |",
        "| --- | :---: | :---: |",
    ]
    for row in report_rows:
        markdown.append(
            f"| {row['component']} | {row['area_mm2']:.3f} "
            f"({row['area_percent']:.1f}%) | {row['power_mw']:.1f} "
            f"({row['power_percent']:.1f}%) |"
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
        help="Optional directory with fresh DC metrics.json outputs",
    )
    parser.add_argument(
        "--contract",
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
        contract_path=args.contract,
        degs_platform_path=args.degs_platform,
        output_path=args.output,
        markdown_path=args.markdown,
    )
    print(
        f"28 nm @ 1 GHz physical report: {result['total']['area_mm2']:.3f} mm^2, "
        f"{result['total']['power_mw']:.1f} mW "
        f"({result['comparison']['area_vs_degs']:.3f}x area, "
        f"{result['comparison']['power_vs_degs']:.3f}x power vs DeGS)"
    )


if __name__ == "__main__":
    main()
