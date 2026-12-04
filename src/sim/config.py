from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


ARTIFACT_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = ARTIFACT_ROOT
CUDA_UINT4_BYTES = 16
CUDA_WARP_THREADS = 32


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


def ceil_div(numerator: int, denominator: int) -> int:
    if numerator < 0:
        raise ValueError("numerator must be nonnegative")
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    return (numerator + denominator - 1) // denominator


def resolve_artifact_path(value: str) -> Path:
    path = (ARTIFACT_ROOT / value).resolve()
    if path != ARTIFACT_ROOT and ARTIFACT_ROOT not in path.parents:
        raise ConfigurationError(f"configured path escapes the artifact root: {value}")
    if not path.is_file():
        raise ConfigurationError(f"configured input does not exist: {path}")
    return path


@dataclass(frozen=True)
class CudaReplaySpec:
    memory_window_bytes: int
    maximum_product_events: int
    warmup_iterations: int
    timed_iterations: int
    minimum_timed_duration_ms: float
    threads_per_block: int
    maximum_cuda_blocks: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "CudaReplaySpec":
        names = (
            "memory_window_bytes",
            "maximum_product_events",
            "warmup_iterations",
            "timed_iterations",
            "minimum_timed_duration_ms",
            "threads_per_block",
            "maximum_cuda_blocks",
        )
        require_keys(value, names, "cuda_replay")
        spec = cls(
            memory_window_bytes=require_positive_int(value[names[0]], names[0]),
            maximum_product_events=require_positive_int(value[names[1]], names[1]),
            warmup_iterations=require_positive_int(value[names[2]], names[2]),
            timed_iterations=require_positive_int(value[names[3]], names[3]),
            minimum_timed_duration_ms=require_positive_number(value[names[4]], names[4]),
            threads_per_block=require_positive_int(value[names[5]], names[5]),
            maximum_cuda_blocks=require_positive_int(value[names[6]], names[6]),
        )
        if spec.memory_window_bytes % CUDA_UINT4_BYTES:
            raise ConfigurationError("memory_window_bytes must be a multiple of one uint4")
        if spec.threads_per_block % CUDA_WARP_THREADS:
            raise ConfigurationError("threads_per_block must be a whole number of CUDA warps")
        return spec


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
    precision_histograms: Path
    precision_block_pairs: Path
    partial_product_reuse_profiles: Path
    cuda: CudaReplaySpec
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
                "cuda_replay",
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
                "precision_histograms",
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
            quality_report=resolve_artifact_path(workload["quality_report"]),
            precision_views=resolve_artifact_path(workload["precision_views"]),
            precision_histograms=resolve_artifact_path(workload["precision_histograms"]),
            precision_block_pairs=resolve_artifact_path(workload["precision_block_pairs"]),
            partial_product_reuse_profiles=resolve_artifact_path(
                workload["partial_product_reuse_profiles"]
            ),
            cuda=CudaReplaySpec.from_mapping(value["cuda_replay"]),
            layered=LayeredRepresentationSpec.from_mapping(value["layered_representation"]),
            dynamic_traffic=DynamicTrafficSpec.from_mapping(value["dynamic_traffic"]),
        )

