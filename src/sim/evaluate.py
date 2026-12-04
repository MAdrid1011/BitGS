from __future__ import annotations

from dataclasses import asdict, is_dataclass
import math
from pathlib import Path
import statistics
from typing import Any

from .config import REPOSITORY_ROOT, SimulatorSpec, load_json
from .rtl import BitGSTop, HardwareSpec
from .targets import EvaluationTargetSpec
from .variants import Variant, load_ablation_spec
from .workload import WorkloadBatch, WorkloadRepository


TAIL_LATENCY_PERCENTILE = 0.95


def _geometric_mean(values: list[float]) -> float:
    if not values or any(value <= 0 for value in values):
        raise ValueError("geometric mean requires positive values")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _check_monotonic(
    records: dict[str, list[dict[str, Any]]],
    relations: tuple[tuple[str, str], ...],
) -> list[str]:
    violations: list[str] = []
    for stronger, weaker in relations:
        if stronger not in records or weaker not in records:
            continue
        for metric in ("throughput_cycles", "latency_cycles"):
            bad = [
                (strong_row["scene"], int(strong_row["view_index"]))
                for strong_row, weak_row in zip(
                    records[stronger], records[weaker], strict=True
                )
                if strong_row[metric] > weak_row[metric] * (1.0 + 1e-9)
            ]
            if bad:
                violations.append(
                    f"{stronger} slower than {weaker} in {metric} ({len(bad)} views, e.g. {bad[:3]})"
                )
    return violations


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        try:
            return str(value.relative_to(REPOSITORY_ROOT))
        except ValueError:
            return str(value)
    return value


def _load_quality_report(path: Path, workload: WorkloadBatch) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    report = load_json(path)
    reported_keys = {
        (str(row["scene"]), int(row["view_index"]))
        for row in report.get("per_view", [])
    }
    if not set(workload.keys).issubset(reported_keys):
        return None
    return report


def _scene_summaries(
    variants: tuple[Variant, ...],
    records: dict[str, list[dict[str, Any]]],
    base_variants: dict[str, str],
    clock_hz: int,
) -> dict[str, dict[str, dict[str, float | int]]]:
    summaries: dict[str, dict[str, dict[str, float | int]]] = {}
    for variant in variants:
        rows = records[variant.id]
        if not rows:
            continue
        base_by_key = {
            (row["scene"], int(row["view_index"])): row
            for row in records[base_variants[variant.backend]]
        }
        scenes: dict[str, dict[str, float | int]] = {}
        for scene in sorted({str(row["scene"]) for row in rows}):
            selected = [row for row in rows if row["scene"] == scene]
            base_selected = [
                base_by_key[(row["scene"], int(row["view_index"]))] for row in selected
            ]
            speedups = [
                row["fps"] / base_row["fps"]
                for row, base_row in zip(selected, base_selected, strict=True)
            ]
            throughput_cycles = [float(row["throughput_cycles"]) for row in selected]
            intervals_ms = [1000.0 * cycles / clock_hz for cycles in throughput_cycles]
            median_cycles = statistics.median(throughput_cycles)
            median_interval_ms = 1000.0 * median_cycles / clock_hz
            median_fps = clock_hz / median_cycles
            latency_cycles = [float(row["latency_cycles"]) for row in selected]
            median_latency_cycles = statistics.median(latency_cycles)
            scenes[scene] = {
                "views": len(selected),
                "median_steady_state_frame_interval_ms": median_interval_ms,
                "p95_steady_state_frame_interval_ms": _percentile(
                    intervals_ms, TAIL_LATENCY_PERCENTILE
                ),
                "median_steady_state_fps": median_fps,
                "geomean_speedup_vs_same_backend_base": _geometric_mean(speedups),
                "minimum_speedup_vs_same_backend_base": min(speedups),
                "maximum_speedup_vs_same_backend_base": max(speedups),
                "median_single_frame_latency_ms": 1000.0 * median_latency_cycles / clock_hz,
                "p95_single_frame_latency_ms": (
                    1000.0 * _percentile(latency_cycles, TAIL_LATENCY_PERCENTILE) / clock_hz
                ),
                "median_single_frame_fps": clock_hz / median_latency_cycles,
            }
        summaries[variant.id] = scenes
    return summaries


def _target_comparison(
    targets: EvaluationTargetSpec,
    scene_summaries: dict[str, dict[str, dict[str, float | int]]],
    view_index: int | None,
) -> dict[str, Any] | None:
    if view_index is not None or targets.target_variant not in scene_summaries:
        return None
    orin = targets.orin.load()
    degs = targets.degs.load()
    comparisons: dict[str, dict[str, float | int | bool]] = {}
    for scene, measured in scene_summaries[targets.target_variant].items():
        if scene not in orin or scene not in degs:
            continue
        orin_views, orin_fps = orin[scene]
        degs_views, degs_fps = degs[scene]
        measured_views = int(measured["views"])
        if orin_views != degs_views or measured_views != orin_views:
            raise ValueError(f"view-count mismatch for target scene {scene!r}")
        bitgs_fps = float(measured["median_steady_state_fps"])
        required_fps = targets.target_speedup_over_degs * degs_fps
        comparisons[scene] = {
            "views": measured_views,
            "orin_fps": orin_fps,
            "degs_fps": degs_fps,
            "bitgs_fps": bitgs_fps,
            "bitgs_speedup_vs_orin": bitgs_fps / orin_fps,
            "bitgs_speedup_vs_degs": bitgs_fps / degs_fps,
            "required_fps": required_fps,
            "target_met": bitgs_fps >= required_fps,
        }
    return {
        "target_speedup_over_degs": targets.target_speedup_over_degs,
        "all_scenes_meet_target": all(bool(row["target_met"]) for row in comparisons.values()),
        "cross_scene_bitgs_speedup_vs_orin": _geometric_mean(
            [float(row["bitgs_speedup_vs_orin"]) for row in comparisons.values()]
        ),
        "cross_scene_bitgs_speedup_vs_degs": _geometric_mean(
            [float(row["bitgs_speedup_vs_degs"]) for row in comparisons.values()]
        ),
        "scenes": comparisons,
    }


def evaluate(
    scene: str | None = None,
    view_index: int | None = None,
    hardware_spec: HardwareSpec | None = None,
) -> dict[str, Any]:
    simulator_spec = SimulatorSpec.load()
    hardware_spec = hardware_spec or HardwareSpec.load()
    if simulator_spec.color_channels != hardware_spec.cbru.color_channels:
        raise ValueError("simulator and hardware color-channel counts differ")
    if simulator_spec.layered.group_size != hardware_spec.ppu.group_size:
        raise ValueError("simulator and PPU group sizes differ")
    if simulator_spec.layered.refinement_layers != hardware_spec.ppu.refinement_layers:
        raise ValueError("simulator and PPU refinement-layer counts differ")

    ablations = load_ablation_spec()
    targets = EvaluationTargetSpec.load()
    repository = WorkloadRepository(
        simulator_spec, digits_per_operand=hardware_spec.cbru.digits_per_operand
    )
    workload = repository.load()
    if scene is not None or view_index is not None:
        workload = workload.select(scene=scene, view_index=view_index)

    variants = tuple(v for v in ablations.variants if v.backend == "asic")
    records: dict[str, list[dict[str, Any]]] = {variant.id: [] for variant in variants}
    hardware = BitGSTop(hardware_spec)

    for variant in variants:
        result = hardware.evaluate(workload, variant)
        for index, key in enumerate(workload.keys):
            cycles = int(result.throughput_cycles[index])
            latency_cycles = int(result.latency_cycles[index])
            module_cycles = {
                name: int(values[index]) for name, values in result.module_cycles.items()
            }
            bottleneck = max(module_cycles, key=module_cycles.__getitem__)
            counters = {
                name: values[index] for name, values in result.counters.items()
            }
            records[variant.id].append(
                {
                    "scene": key[0],
                    "view_index": key[1],
                    "throughput_cycles": cycles,
                    "latency_cycles": latency_cycles,
                    "fps": hardware_spec.clock_hz / cycles,
                    "steady_state_fps": hardware_spec.clock_hz / cycles,
                    "single_frame_fps": hardware_spec.clock_hz / latency_cycles,
                    "bottleneck_module": bottleneck,
                    **{f"{name}_cycles": value for name, value in module_cycles.items()},
                    **counters,
                    "required_refinement_layers": int(
                        workload.required_refinement_layers[index]
                    ),
                    "coordinated_refinement_layers": float(
                        workload.coordinated_refinement_layers[index]
                    ),
                    "coordinated_attribute_layers": float(
                        workload.coordinated_attribute_layers[index]
                    ),
                    "layered_attribute_bits": float(
                        workload.layered_attribute_bits[index]
                    ),
                    "coordinated_attribute_bits": float(
                        workload.coordinated_attribute_bits[index]
                    ),
                }
            )

    active_relations = tuple(
        relation
        for relation in ablations.required_monotonic_relations
        if relation[0] in records and relation[1] in records
    )
    monotonic_violations = _check_monotonic(records, active_relations)

    scene_summaries = _scene_summaries(
        variants,
        records,
        ablations.base_variants,
        hardware_spec.clock_hz,
    )
    quality_report = _load_quality_report(simulator_spec.quality_report, workload)

    summaries = {}
    for variant in variants:
        rows = records[variant.id]
        base_rows = records[ablations.base_variants[variant.backend]]
        speedups = [
            row["fps"] / base_row["fps"]
            for row, base_row in zip(rows, base_rows, strict=True)
        ]
        latency_speedups = [
            row["single_frame_fps"] / base_row["single_frame_fps"]
            for row, base_row in zip(rows, base_rows, strict=True)
        ]
        summaries[variant.id] = {
            "geomean_fps": _geometric_mean([row["fps"] for row in rows]),
            "cross_scene_geomean_median_fps": _geometric_mean(
                [
                    float(value["median_steady_state_fps"])
                    for value in scene_summaries[variant.id].values()
                ]
            ),
            "cross_scene_geomean_p95_steady_state_frame_interval_ms": _geometric_mean(
                [
                    float(value["p95_steady_state_frame_interval_ms"])
                    for value in scene_summaries[variant.id].values()
                ]
            ),
            "geomean_speedup_vs_same_backend_base": _geometric_mean(
                [
                    float(value["geomean_speedup_vs_same_backend_base"])
                    for value in scene_summaries[variant.id].values()
                ]
            ),
            "minimum_speedup_vs_same_backend_base": min(speedups),
            "maximum_speedup_vs_same_backend_base": max(speedups),
            "geomean_single_frame_fps": _geometric_mean(
                [row["single_frame_fps"] for row in rows]
            ),
            "geomean_single_frame_speedup_vs_asic_base": _geometric_mean(latency_speedups),
            "module_geomean_speedups_vs_asic_base": {
                module: _geometric_mean(
                    [
                        base_row[f"{module}_cycles"] / row[f"{module}_cycles"]
                        for row, base_row in zip(rows, base_rows, strict=True)
                    ]
                )
                for module in ("ppu", "qisu", "dblu", "cbru")
            },
        }

    composition = {}
    for stronger, weaker in active_relations:
        strong_rows = records[stronger]
        weak_rows = records[weaker]
        steady_speedups = [
            strong["fps"] / weak["fps"]
            for strong, weak in zip(strong_rows, weak_rows, strict=True)
        ]
        latency_speedups = [
            weak["latency_cycles"] / strong["latency_cycles"]
            for strong, weak in zip(strong_rows, weak_rows, strict=True)
        ]
        per_scene_relation = {}
        for scene_name in scene_summaries[stronger]:
            strong_scene = scene_summaries[stronger][scene_name]
            weak_scene = scene_summaries[weaker][scene_name]
            per_scene_relation[scene_name] = {
                "median_steady_state_speedup": (
                    float(strong_scene["median_steady_state_fps"])
                    / float(weak_scene["median_steady_state_fps"])
                ),
                "p95_steady_state_frame_interval_speedup": (
                    float(weak_scene["p95_steady_state_frame_interval_ms"])
                    / float(strong_scene["p95_steady_state_frame_interval_ms"])
                ),
                "p95_single_frame_latency_speedup": (
                    float(weak_scene["p95_single_frame_latency_ms"])
                    / float(strong_scene["p95_single_frame_latency_ms"])
                ),
            }
        composition[f"{stronger}_vs_{weaker}"] = {
            "geomean_steady_state_speedup": _geometric_mean(steady_speedups),
            "minimum_steady_state_speedup": min(steady_speedups),
            "geomean_single_frame_speedup": _geometric_mean(latency_speedups),
            "minimum_single_frame_speedup": min(latency_speedups),
            "cross_scene_geomean_median_steady_state_speedup": _geometric_mean(
                [
                    float(value["median_steady_state_speedup"])
                    for value in per_scene_relation.values()
                ]
            ),
            "cross_scene_geomean_p95_steady_state_frame_interval_speedup": _geometric_mean(
                [
                    float(value["p95_steady_state_frame_interval_speedup"])
                    for value in per_scene_relation.values()
                ]
            ),
            "cross_scene_geomean_p95_single_frame_latency_speedup": _geometric_mean(
                [
                    float(value["p95_single_frame_latency_speedup"])
                    for value in per_scene_relation.values()
                ]
            ),
            "per_scene": per_scene_relation,
        }

    return {
        "schema_version": 3,
        "completion_state": "complete",
        "monotonic_checks_passed": not monotonic_violations,
        "monotonic_violations": monotonic_violations,
        "timing_scope": {
            "stage1_transform": "one_time_scene_load_or_model_update",
            "stage1_in_frame_metrics": False,
            "frame_metrics_begin": "layered_attribute_load_and_online_expansion",
            "frame_metrics_end": "pixel_writeback",
            "single_frame_latency": "model_resident_frame_latency",
        },
        "workload": {
            "views": workload.view_count,
            "scene_filter": scene,
            "view_filter": view_index,
            "target_average_mantissa_bits": simulator_spec.target_average_mantissa_bits,
        },
        "resolved_configuration": {
            "simulator": _jsonable(simulator_spec),
            "hardware": _jsonable(hardware_spec),
            "ablations": _jsonable(ablations),
            "targets": _jsonable(targets),
        },
        "summaries": summaries,
        "composition": composition,
        "per_scene": scene_summaries,
        "target_comparison": _target_comparison(targets, scene_summaries, view_index),
        "quality": quality_report,
        "per_view": records,
    }
