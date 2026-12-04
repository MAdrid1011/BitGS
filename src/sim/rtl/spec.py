from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..config import (
    ARTIFACT_ROOT,
    ConfigurationError,
    load_json,
    require_keys,
    require_positive_int,
    require_positive_number,
)
from ..numeric import BINARY32_SIGNIFICAND_BITS


@dataclass(frozen=True)
class DramSpec:
    peak_read_bytes_per_second: float
    burst_bytes: int
    cold_read_latency_cycles: int
    maximum_outstanding_reads: int


@dataclass(frozen=True)
class PpuSpec:
    lanes: int
    group_size: int
    coarse_batch_cycles: int
    position_refinement_batch_cycles: int
    shape_refinement_batch_cycles: int
    combined_refinement_batch_cycles: int
    refinement_layers: int


@dataclass(frozen=True)
class QisuSpec:
    keys_per_cycle: int
    baseline_radix_passes: int
    heap_compare_width: int
    ordered_fifo_entries: int


@dataclass(frozen=True)
class DbluSpec:
    rf_cam_entries: int
    request_merge_entries: int
    burst_assembly_entries: int
    cam_lookup_cycles: int
    request_merge_cycles: int


@dataclass(frozen=True)
class CbruSpec:
    gcu_lanes: int
    pixels_per_gcu_lane: int
    contexts: int
    dppa_contexts: int
    color_channels: int
    significand_bits: int
    digit_bits: int
    digits_per_operand: int
    partial_product_multipliers: int
    reference_blending_lanes: int
    dppa_instances: int
    reconfigurable_dppa_instances: int
    rounding_check_contexts_per_instance_per_cycle: int
    diagonal_rounding_check_cycles: int
    pixel_state_banks: int
    partial_product_reuse_slots: int
    partial_product_reuse_table_bytes: int
    partial_product_reuse_entry_bits: int
    partial_product_reuse_entries_per_slot: int


def _positive_fields(mapping: Mapping[str, Any], names: tuple[str, ...], scope: str) -> dict[str, int]:
    require_keys(mapping, names, scope)
    return {name: require_positive_int(mapping[name], f"{scope}.{name}") for name in names}


@dataclass(frozen=True)
class HardwareSpec:
    clock_hz: int
    dram: DramSpec
    ppu: PpuSpec
    qisu: QisuSpec
    dblu: DbluSpec
    cbru: CbruSpec

    @classmethod
    def load(cls, path: Path | None = None) -> "HardwareSpec":
        source = path or ARTIFACT_ROOT / "configs" / "hardware" / "bitgs_asic.json"
        value = load_json(source)
        require_keys(
            value,
            ("schema_version", "clock_hz", "dram", "ppu", "qisu", "dblu", "cbru", "provenance"),
            "hardware",
        )
        dram_value = value["dram"]
        dram_fields = _positive_fields(
            dram_value,
            ("burst_bytes", "cold_read_latency_cycles", "maximum_outstanding_reads"),
            "dram",
        )
        dram = DramSpec(
            peak_read_bytes_per_second=require_positive_number(
                dram_value["peak_read_bytes_per_second"], "dram.peak_read_bytes_per_second"
            ),
            **dram_fields,
        )
        ppu = PpuSpec(**_positive_fields(value["ppu"], tuple(PpuSpec.__dataclass_fields__), "ppu"))
        qisu = QisuSpec(
            **_positive_fields(value["qisu"], tuple(QisuSpec.__dataclass_fields__), "qisu")
        )
        dblu = DbluSpec(
            **_positive_fields(value["dblu"], tuple(DbluSpec.__dataclass_fields__), "dblu")
        )
        cbru = CbruSpec(
            **_positive_fields(value["cbru"], tuple(CbruSpec.__dataclass_fields__), "cbru")
        )
        if cbru.significand_bits != BINARY32_SIGNIFICAND_BITS:
            raise ConfigurationError("CBRU significand width must match binary32")
        if cbru.digit_bits * cbru.digits_per_operand != cbru.significand_bits:
            raise ConfigurationError("CBRU digitization must exactly cover the configured significand")
        expected_multipliers = cbru.color_channels * cbru.digits_per_operand
        if cbru.partial_product_multipliers != expected_multipliers:
            raise ConfigurationError(
                "each DPPA must contain one multiplier row for every operand digit and color"
            )
        if (
            cbru.dppa_instances + cbru.reconfigurable_dppa_instances
            != cbru.reference_blending_lanes
        ):
            raise ConfigurationError(
                "dedicated and reconfigurable DPPAs must cover the reference blending lanes"
            )
        expected_reuse_entries = (
            cbru.color_channels * cbru.digits_per_operand * (2**cbru.digit_bits - 1)
        )
        if cbru.partial_product_reuse_entries_per_slot != expected_reuse_entries:
            raise ConfigurationError(
                "each reuse slot must cover every nonzero visibility digit and color digit"
            )
        reuse_capacity_bits = (
            cbru.partial_product_reuse_table_bytes * 8
        )
        required_reuse_bits = (
            cbru.partial_product_reuse_slots
            * cbru.partial_product_reuse_entries_per_slot
            * cbru.partial_product_reuse_entry_bits
        )
        if required_reuse_bits > reuse_capacity_bits:
            raise ConfigurationError("partial-product reuse slots exceed table capacity")
        return cls(
            clock_hz=require_positive_int(value["clock_hz"], "clock_hz"),
            dram=dram,
            ppu=ppu,
            qisu=qisu,
            dblu=dblu,
            cbru=cbru,
        )

