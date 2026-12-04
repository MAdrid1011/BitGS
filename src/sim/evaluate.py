from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import math
from pathlib import Path
import statistics
from typing import Any

import torch

from .config import ARTIFACT_ROOT, REPOSITORY_ROOT, SimulatorSpec, load_json
from .cuda import CudaReplayEngine
from .gpu import CudaDataflowModel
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
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        try:
            label = path.relative_to(REPOSITORY_ROOT)
        except ValueError:
            label = path
        digest.update(str(label).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _source_fingerprint() -> str:
    simulator_root = ARTIFACT_ROOT / "src" / "sim"
    paths = list(simulator_root.rglob("*.py"))
    paths += list(simulator_root.rglob("*.cpp"))
    paths += list(simulator_root.rglob("*.cu"))
    paths += [
        path
        for path in (ARTIFACT_ROOT / "configs").rglob("*.json")
        if path.name != "bitgs_physical_28nm.json"
    ]
    paths += list((ARTIFACT_ROOT / "evaluation").glob("*.json"))
    return _fingerprint(paths)


def _cost_sample(
    repository: WorkloadRepository,
    workload: WorkloadBatch,
    maximum_events: int,
    coordinated: bool = False,
) -> torch.Tensor:
    views = workload.view_count
    quota = max(1, maximum_events // views)
    sample_method = (
        repository.coordinated_cost_samples
        if coordinated
        else repository.diagonal_cost_samples
    )
    samples = [sample_method(key, quota) for key in workload.keys]
    result = torch.cat(samples)
    if len(result) > maximum_events:
        result = result[:maximum_events]
    return result


def _check_monotonic(
    records: dict[str, list[dict[str, Any]]],
    relations: tuple[tuple[str, str], ...],
) -> None:
    for stronger, weaker in relations:
        if stronger not in records or weaker not in records:
            continue
        if len(records[stronger]) != len(records[weaker]):
            raise AssertionError("ablation record lengths differ")
        metrics = ("frame_ms",) if stronger.startswith("gpu") else (
            "throughput_cycles",
            "latency_cycles",
        )
        for metric in metrics:
            violations = []
            for strong_row, weak_row in zip(records[stronger], records[weaker], strict=True):
                if strong_row[metric] > weak_row[metric] * (1.0 + 1e-9):
                    violations.append((strong_row["scene"], int(strong_row["view_index"])))
            if violations:
                raise RuntimeError(
                    f"{stronger} is slower than {weaker} in {metric} for "
                    f"{len(violations)} views; first violations: {violations[:3]}"
                )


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


def _load_quality_report(path: Path, workload: WorkloadBatch) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"quality report is missing; run bitgs-quality before evaluation: {path}"
        )
    report = load_json(path)
    if report.get("completion_state") != "complete":
        raise ValueError("formal evaluation requires a complete quality report")
    reported_keys = {
        (str(row["scene"]), int(row["view_index"]))
        for row in report.get("per_view", [])
    }
    expected_keys = set(workload.keys)
    if not expected_keys.issubset(reported_keys):
        missing = sorted(expected_keys - reported_keys)
        raise ValueError(
            f"quality view set mismatch: missing={missing[:3]}"
        )
    if not bool(report.get("all_views_near_lossless")):
        raise RuntimeError("at least one quality view violates the near-lossless contract")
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
            if variant.backend == "gpu":
                intervals_ms = [float(row["frame_ms"]) for row in selected]
                median_interval_ms = statistics.median(intervals_ms)
                median_fps = 1000.0 / median_interval_ms
            else:
                throughput_cycles = [
                    float(row["throughput_cycles"]) for row in selected
                ]
                intervals_ms = [
                    1000.0 * cycles / clock_hz for cycles in throughput_cycles
                ]
                median_cycles = statistics.median(throughput_cycles)
                median_interval_ms = 1000.0 * median_cycles / clock_hz
                median_fps = clock_hz / median_cycles
            scene_summary: dict[str, float | int] = {
                "views": len(selected),
                "median_steady_state_frame_interval_ms": median_interval_ms,
                "p95_steady_state_frame_interval_ms": _percentile(
                    intervals_ms, TAIL_LATENCY_PERCENTILE
                ),
                "median_steady_state_fps": median_fps,
                "geomean_speedup_vs_same_backend_base": _geometric_mean(speedups),
                "minimum_speedup_vs_same_backend_base": min(speedups),
                "maximum_speedup_vs_same_backend_base": max(speedups),
            }
            if variant.backend == "asic":
                latency_cycles = [float(row["latency_cycles"]) for row in selected]
                median_latency_cycles = statistics.median(latency_cycles)
                scene_summary.update(
                    {
                        "median_single_frame_latency_ms": (
                            1000.0 * median_latency_cycles / clock_hz
                        ),
                        "p95_single_frame_latency_ms": (
                            1000.0
                            * _percentile(latency_cycles, TAIL_LATENCY_PERCENTILE)
                            / clock_hz
                        ),
                        "median_single_frame_fps": clock_hz / median_latency_cycles,
                    }
                )
            scenes[scene] = scene_summary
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
    if set(orin) != set(degs):
        raise ValueError("Orin and DeGS target tables contain different scene sets")
    comparisons: dict[str, dict[str, float | int | bool]] = {}
    for scene, measured in scene_summaries[targets.target_variant].items():
        if scene not in orin:
            raise ValueError(f"target baselines do not contain scene {scene!r}")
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
        "all_scenes_meet_target": all(
            bool(row["target_met"]) for row in comparisons.values()
        ),
        "cross_scene_bitgs_speedup_vs_orin": _geometric_mean(
            [float(row["bitgs_speedup_vs_orin"]) for row in comparisons.values()]
        ),
        "cross_scene_bitgs_speedup_vs_degs": _geometric_mean(
            [float(row["bitgs_speedup_vs_degs"]) for row in comparisons.values()]
        ),
        "scenes": comparisons,
    }


@torch.inference_mode()
def evaluate(
    scene: str | None = None,
    view_index: int | None = None,
    include_gpu: bool = True,
) -> dict[str, Any]:
    simulator_spec = SimulatorSpec.load()
    hardware_spec = HardwareSpec.load()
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
    variants = ablations.variants
    records: dict[str, list[dict[str, Any]]] = {variant.id: [] for variant in variants}

    gpu_rates = None
    gpu_model = None
    if include_gpu:
        sample = _cost_sample(
            repository,
            workload,
            simulator_spec.cuda.maximum_product_events,
        )
        coordinated_sample = _cost_sample(
            repository,
            workload,
            simulator_spec.cuda.maximum_product_events,
            coordinated=True,
        )
        engine = CudaReplayEngine(
            simulator_spec.cuda,
            digit_bits=hardware_spec.cbru.digit_bits,
            digits_per_operand=hardware_spec.cbru.digits_per_operand,
        )
        gpu_rates = engine.calibrate(sample, coordinated_sample)
        gpu_model = CudaDataflowModel(gpu_rates)

    hardware = BitGSTop(hardware_spec)
    for variant in variants:
        if variant.backend == "gpu":
            if gpu_model is None:
                continue
            result = gpu_model.evaluate(workload, variant)
            for index, key in enumerate(workload.keys):
                records[variant.id].append(
                    {
                        "scene": key[0],
                        "view_index": key[1],
                        "frame_ms": float(result.frame_ms[index].item()),
                        "fps": 1000.0 / float(result.frame_ms[index].item()),
                        "memory_ms": float(result.memory_ms[index].item()),
                        "product_ms": float(result.product_ms[index].item()),
                        "fixed_ms": float(result.fixed_ms[index].item()),
                        "logical_bytes": float(result.counters["gpu_logical_bytes"][index].item()),
                        "partial_product_blocks": float(
                            result.counters["gpu_partial_product_blocks"][index].item()
                        ),
                        "required_refinement_layers": int(
                            workload.required_refinement_layers[index].item()
                        ),
                        "coordinated_refinement_layers": float(
                            workload.coordinated_refinement_layers[index].item()
                        ),
                        "coordinated_attribute_layers": float(
                            workload.coordinated_attribute_layers[index].item()
                        ),
                        "layered_attribute_bits": float(
                            workload.layered_attribute_bits[index].item()
                        ),
                        "coordinated_attribute_bits": float(
                            workload.coordinated_attribute_bits[index].item()
                        ),
                    }
                )
        else:
            result = hardware.evaluate(workload, variant)
            for index, key in enumerate(workload.keys):
                cycles = int(result.throughput_cycles[index].item())
                module_cycles = {
                    name: int(values[index].item()) for name, values in result.module_cycles.items()
                }
                bottleneck = max(module_cycles, key=module_cycles.__getitem__)
                counters = {
                    name: float(values[index].item())
                    if values.dtype.is_floating_point
                    else int(values[index].item())
                    for name, values in result.counters.items()
                }
                records[variant.id].append(
                    {
                        "scene": key[0],
                        "view_index": key[1],
                        "throughput_cycles": cycles,
                        "latency_cycles": int(result.latency_cycles[index].item()),
                        "fps": hardware_spec.clock_hz / cycles,
                        "steady_state_fps": hardware_spec.clock_hz / cycles,
                        "single_frame_fps": hardware_spec.clock_hz
                        / int(result.latency_cycles[index].item()),
                        "bottleneck_module": bottleneck,
                        **{f"{name}_cycles": value for name, value in module_cycles.items()},
                        **counters,
                        "required_refinement_layers": int(
                            workload.required_refinement_layers[index].item()
                        ),
                        "coordinated_refinement_layers": float(
                            workload.coordinated_refinement_layers[index].item()
                        ),
                        "coordinated_attribute_layers": float(
                            workload.coordinated_attribute_layers[index].item()
                        ),
                        "layered_attribute_bits": float(
                            workload.layered_attribute_bits[index].item()
                        ),
                        "coordinated_attribute_bits": float(
                            workload.coordinated_attribute_bits[index].item()
                        ),
                    }
                )

    comparable_records = {key: value for key, value in records.items() if value}
    active_relations = tuple(
        relation
        for relation in ablations.required_monotonic_relations
        if relation[0] in comparable_records and relation[1] in comparable_records
    )
    _check_monotonic(comparable_records, active_relations)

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
        if not rows:
            continue
        base_id = ablations.base_variants[variant.backend]
        base_rows = records[base_id]
        speedups = [
            row["fps"] / base_row["fps"]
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
        }
        if variant.backend == "asic":
            latency_speedups = [
                row["single_frame_fps"] / base_row["single_frame_fps"]
                for row, base_row in zip(rows, base_rows, strict=True)
            ]
            summaries[variant.id].update(
                {
                    "geomean_single_frame_fps": _geometric_mean(
                        [row["single_frame_fps"] for row in rows]
                    ),
                    "geomean_single_frame_speedup_vs_asic_base": _geometric_mean(
                        latency_speedups
                    ),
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
            )

    composition = {}
    for stronger, weaker in active_relations:
        strong_rows = records[stronger]
        weak_rows = records[weaker]
        steady_speedups = [
            strong["fps"] / weak["fps"]
            for strong, weak in zip(strong_rows, weak_rows, strict=True)
        ]
        relation = {
            "geomean_steady_state_speedup": _geometric_mean(steady_speedups),
            "minimum_steady_state_speedup": min(steady_speedups),
        }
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
            }
        relation.update(
            {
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
                "per_scene": per_scene_relation,
            }
        )
        if stronger.startswith("asic"):
            for scene_name, scene_relation in per_scene_relation.items():
                strong_scene = scene_summaries[stronger][scene_name]
                weak_scene = scene_summaries[weaker][scene_name]
                scene_relation["p95_single_frame_latency_speedup"] = (
                    float(weak_scene["p95_single_frame_latency_ms"])
                    / float(strong_scene["p95_single_frame_latency_ms"])
                )
            latency_speedups = [
                weak["latency_cycles"] / strong["latency_cycles"]
                for strong, weak in zip(strong_rows, weak_rows, strict=True)
            ]
            relation.update(
                {
                    "geomean_single_frame_speedup": _geometric_mean(latency_speedups),
                    "minimum_single_frame_speedup": min(latency_speedups),
                    "cross_scene_geomean_p95_single_frame_latency_speedup": _geometric_mean(
                        [
                            float(value["p95_single_frame_latency_speedup"])
                            for value in per_scene_relation.values()
                        ]
                    ),
                }
            )
        composition[f"{stronger}_vs_{weaker}"] = relation

    return {
        "schema_version": 2,
        "completion_state": "complete",
        "timing_scope": {
            "stage1_transform": "one_time_scene_load_or_model_update",
            "stage1_in_frame_metrics": False,
            "frame_metrics_begin": "layered_attribute_load_and_online_expansion",
            "frame_metrics_end": "pixel_writeback",
            "single_frame_latency": "model_resident_frame_latency",
        },
        "code_fingerprint": _source_fingerprint(),
        "input_fingerprint": _fingerprint(
            [
                simulator_spec.stage_views,
                simulator_spec.logical_views,
                simulator_spec.progressive_views,
                simulator_spec.static_quality_views,
                simulator_spec.progressive_quality_views,
                simulator_spec.quality_report,
                simulator_spec.precision_views,
                simulator_spec.precision_histograms,
                simulator_spec.precision_block_pairs,
                simulator_spec.partial_product_reuse_profiles,
                targets.orin.path,
                targets.orin.manifest_path,
                targets.degs.path,
                targets.degs.manifest_path,
            ]
        ),
        "device": (
            {
                "name": torch.cuda.get_device_name(),
                "capability": list(torch.cuda.get_device_capability()),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            }
            if include_gpu
            else None
        ),
        "workload": {
            "views": workload.view_count,
            "scene_filter": scene,
            "view_filter": view_index,
            "target_average_mantissa_bits": simulator_spec.target_average_mantissa_bits,
        },
        "cuda_service_rates": asdict(gpu_rates) if gpu_rates is not None else None,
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

