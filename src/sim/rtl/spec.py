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
    ready_queue_entries: int = 32
    projection_state_banks: int = 16


@dataclass(frozen=True)
class QisuSpec:
    keys_per_cycle: int
    baseline_radix_passes: int
    heap_compare_width: int
    ordered_fifo_entries: int
    heap_entries: int = 256
    heap_banks: int = 2
    root_register_entries: int = 3


@dataclass(frozen=True)
class DbluSpec:
    rf_cam_entries: int
    request_merge_entries: int
    burst_assembly_entries: int
    cam_lookup_cycles: int
    request_merge_cycles: int
    rf_cam_feature_bits: int = 16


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
    pixel_state_buffers: int = 2
    pixels_per_buffer: int = 256
    color_register_entries: int = 32
    carry_save_window_bits: int = 48
    remaining_diagonal_entries: int = 11


def _positive_fields(mapping: Mapping[str, Any], names: tuple[str, ...], scope: str) -> dict[str, int]:
    require_keys(mapping, names, scope)
    return {name: require_positive_int(mapping[name], f"{scope}.{name}") for name in names}


def _check_arch_consistency(
    arch: Mapping[str, Any],
    ppu: PpuSpec,
    qisu: QisuSpec,
    dblu: DbluSpec,
    cbru: CbruSpec,
) -> None:
    """Verify configs/bitgs.json and configs/hardware/bitgs_asic.json define one unified architecture."""
    checks = [
        ("group_size", int(arch["group_size"]), ppu.group_size),
        ("refinement_layers", int(arch["refinement_layers"]), ppu.refinement_layers),
        ("ppu.coarse_lanes", int(arch["ppu"]["coarse_lanes"]), ppu.lanes),
        ("ppu.coarse_cycles_per_batch", int(arch["ppu"]["coarse_cycles_per_batch"]), ppu.coarse_batch_cycles),
        ("ppu.position_refinement_cycles_per_batch", int(arch["ppu"]["position_refinement_cycles_per_batch"]), ppu.position_refinement_batch_cycles),
        ("ppu.shape_refinement_cycles_per_batch", int(arch["ppu"]["shape_refinement_cycles_per_batch"]), ppu.shape_refinement_batch_cycles),
        ("ppu.combined_refinement_cycles_per_batch", int(arch["ppu"]["combined_refinement_cycles_per_batch"]), ppu.combined_refinement_batch_cycles),
        ("qisu.ordered_fifo_entries", int(arch["qisu"]["ordered_fifo_entries"]), qisu.ordered_fifo_entries),
        ("dblu.rf_cam_entries", int(arch["dblu"]["rf_cam_entries"]), dblu.rf_cam_entries),
        ("dblu.rrm_entries", int(arch["dblu"]["rrm_entries"]), dblu.request_merge_entries),
        ("dblu.burst_assembly_entries", int(arch["dblu"]["burst_assembly_entries"]), dblu.burst_assembly_entries),
        ("cbru.gcu_lanes", int(arch["cbru"]["gcu_lanes"]), cbru.gcu_lanes),
        ("cbru.pixels_per_gcu_lane", int(arch["cbru"]["pixels_per_gcu_lane"]), cbru.pixels_per_gcu_lane),
        ("cbru.dppa_instances", int(arch["cbru"]["dppa_instances"]), cbru.dppa_instances),
        ("cbru.reconfigurable_dppa_instances", int(arch["cbru"]["reconfigurable_dppa_instances"]), cbru.reconfigurable_dppa_instances),
        ("cbru.digit_bits", int(arch["cbru"]["digit_bits"]), cbru.digit_bits),
        ("cbru.digits_per_operand", int(arch["cbru"]["digits_per_operand"]), cbru.digits_per_operand),
    ]
    for field_name, arch_val, hw_val in checks:
        if arch_val != hw_val:
            raise ConfigurationError(
                f"architecture mismatch for {field_name}: bitgs.json={arch_val} vs bitgs_asic.json={hw_val}"
            )


@dataclass(frozen=True)
class HardwareSpec:
    clock_hz: int
    dram: DramSpec
    ppu: PpuSpec
    qisu: QisuSpec
    dblu: DbluSpec
    cbru: CbruSpec

    @classmethod
    def load(
        cls,
        path: Path | None = None,
        arch_path: Path | None = None,
    ) -> "HardwareSpec":
        source = path or ARTIFACT_ROOT / "configs" / "hardware" / "bitgs_asic.json"
        arch_source = arch_path or ARTIFACT_ROOT / "configs" / "bitgs.json"
        value = load_json(source)
        arch = load_json(arch_source) if arch_source.is_file() else None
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
        ppu_req = (
            "lanes",
            "group_size",
            "coarse_batch_cycles",
            "position_refinement_batch_cycles",
            "shape_refinement_batch_cycles",
            "combined_refinement_batch_cycles",
            "refinement_layers",
        )
        qisu_req = ("keys_per_cycle", "baseline_radix_passes", "heap_compare_width", "ordered_fifo_entries")
        dblu_req = ("rf_cam_entries", "request_merge_entries", "burst_assembly_entries", "cam_lookup_cycles", "request_merge_cycles")
        cbru_req = (
            "gcu_lanes",
            "pixels_per_gcu_lane",
            "contexts",
            "dppa_contexts",
            "color_channels",
            "significand_bits",
            "digit_bits",
            "digits_per_operand",
            "partial_product_multipliers",
            "reference_blending_lanes",
            "dppa_instances",
            "reconfigurable_dppa_instances",
            "rounding_check_contexts_per_instance_per_cycle",
            "diagonal_rounding_check_cycles",
            "pixel_state_banks",
            "partial_product_reuse_slots",
            "partial_product_reuse_table_bytes",
            "partial_product_reuse_entry_bits",
            "partial_product_reuse_entries_per_slot",
        )

        ppu = PpuSpec(
            **_positive_fields(value["ppu"], ppu_req, "ppu"),
            ready_queue_entries=int(arch["ppu"]["ready_queue_entries_per_type"]) if arch else 32,
            projection_state_banks=int(arch["ppu"]["projection_state_banks"]) if arch else 16,
        )
        qisu = QisuSpec(
            **_positive_fields(value["qisu"], qisu_req, "qisu"),
            heap_entries=int(arch["qisu"]["heap_entries"]) if arch else 256,
            heap_banks=int(arch["qisu"]["heap_banks"]) if arch else 2,
            root_register_entries=int(arch["qisu"]["root_register_entries"]) if arch else 3,
        )
        dblu = DbluSpec(
            **_positive_fields(value["dblu"], dblu_req, "dblu"),
            rf_cam_feature_bits=int(arch["dblu"]["rf_cam_feature_bits"]) if arch else 16,
        )
        cbru = CbruSpec(
            **_positive_fields(value["cbru"], cbru_req, "cbru"),
            pixel_state_buffers=int(arch["cbru"]["pixel_state_buffers"]) if arch else 2,
            pixels_per_buffer=int(arch["cbru"]["pixels_per_buffer"]) if arch else 256,
            color_register_entries=int(arch["cbru"]["color_register_entries"]) if arch else 32,
            carry_save_window_bits=int(arch["cbru"]["carry_save_window_bits"]) if arch else 48,
            remaining_diagonal_entries=int(arch["cbru"]["remaining_diagonal_entries"]) if arch else 11,
        )
        if arch is not None:
            _check_arch_consistency(arch, ppu, qisu, dblu, cbru)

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
        reuse_capacity_bits = cbru.partial_product_reuse_table_bytes * 8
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
