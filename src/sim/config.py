from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


ARTIFACT_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = ARTIFACT_ROOT


class ConfigurationError(ValueError):
    pass


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ConfigurationError(f"configuration root must be an object: {path}")
    return value


def require_keys(mapping: Mapping[str, Any], keys: tuple[str, ...], scope: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ConfigurationError(f"{scope} is missing keys: {missing}")


def require_positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer, got {value!r}")
    return value


def require_positive_number(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ConfigurationError(f"{name} must be positive, got {value!r}")
    return float(value)


def resolve_artifact_path(value: str, *, must_exist: bool = True) -> Path:
    path = (ARTIFACT_ROOT / value).resolve()
    if path != ARTIFACT_ROOT and ARTIFACT_ROOT not in path.parents:
        raise ConfigurationError(f"configured path escapes the artifact root: {value}")
    if must_exist and not path.is_file():
        raise ConfigurationError(f"configured input does not exist: {path}")
    return path


@dataclass(frozen=True)
class LayeredRepresentationSpec:
    group_size: int
    initial_bits: int
    refinement_bits: int
    refinement_layers: int
    shared_base_bits: int
    shared_exponent_bits: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "LayeredRepresentationSpec":
        names = (
            "group_size",
            "initial_bits",
            "refinement_bits",
            "refinement_layers",
            "shared_base_bits",
            "shared_exponent_bits",
        )
        require_keys(value, names, "layered_representation")
        return cls(
            **{
                name: require_positive_int(value[name], f"layered_representation.{name}")
                for name in names
            }
        )


@dataclass(frozen=True)
class DynamicTrafficSpec:
    reference_scalar_bits: int
    baseline_radix_key_bytes: int
    baseline_radix_value_bytes: int
    qisu_heap_record_bits: int
    qisu_ordered_record_bits: int
    qisu_stream_passes: int
    count_scan_bytes_per_gaussian: int
    intersection_prefix_bytes_per_visible_gaussian: int
    validity_mask_bytes_per_gaussian: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DynamicTrafficSpec":
        names = tuple(cls.__dataclass_fields__)
        require_keys(value, names, "dynamic_traffic")
        spec = cls(
            **{
                name: require_positive_int(value[name], f"dynamic_traffic.{name}")
                for name in names
            }
        )
        for name in ("qisu_heap_record_bits", "qisu_ordered_record_bits"):
            if getattr(spec, name) % 8:
                raise ConfigurationError(f"dynamic_traffic.{name} must contain whole bytes")
        return spec


@dataclass(frozen=True)
class SimulatorSpec:
    target_average_mantissa_bits: int
    color_channels: int
    stage_views: Path
    logical_views: Path
    progressive_views: Path
    static_quality_views: Path
    progressive_quality_views: Path
    quality_report: Path
    precision_views: Path
    precision_block_pairs: Path
    partial_product_reuse_profiles: Path
    layered: LayeredRepresentationSpec
    dynamic_traffic: DynamicTrafficSpec

    @classmethod
    def load(cls, path: Path | None = None) -> "SimulatorSpec":
        source = path or ARTIFACT_ROOT / "configs" / "simulator.json"
        value = load_json(source)
        require_keys(
            value,
            (
                "schema_version",
                "workload",
                "layered_representation",
                "dynamic_traffic",
                "contracts",
            ),
            "simulator",
        )
        workload = value["workload"]
        require_keys(
            workload,
            (
                "target_average_mantissa_bits",
                "color_channels",
                "stage_views",
                "logical_views",
                "progressive_views",
                "static_quality_views",
                "progressive_quality_views",
                "quality_report",
                "precision_views",
                "precision_block_pairs",
                "partial_product_reuse_profiles",
            ),
            "workload",
        )
        return cls(
            target_average_mantissa_bits=require_positive_int(
                workload["target_average_mantissa_bits"], "target_average_mantissa_bits"
            ),
            color_channels=require_positive_int(workload["color_channels"], "color_channels"),
            stage_views=resolve_artifact_path(workload["stage_views"]),
            logical_views=resolve_artifact_path(workload["logical_views"]),
            progressive_views=resolve_artifact_path(workload["progressive_views"]),
            static_quality_views=resolve_artifact_path(workload["static_quality_views"]),
            progressive_quality_views=resolve_artifact_path(
                workload["progressive_quality_views"]
            ),
            quality_report=resolve_artifact_path(workload["quality_report"], must_exist=False),
            precision_views=resolve_artifact_path(workload["precision_views"]),
            precision_block_pairs=resolve_artifact_path(workload["precision_block_pairs"]),
            partial_product_reuse_profiles=resolve_artifact_path(
                workload["partial_product_reuse_profiles"]
            ),
            layered=LayeredRepresentationSpec.from_mapping(value["layered_representation"]),
            dynamic_traffic=DynamicTrafficSpec.from_mapping(value["dynamic_traffic"]),
        )
