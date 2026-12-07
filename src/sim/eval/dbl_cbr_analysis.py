from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import statistics
from typing import Any

from ..dynamic import RoundingFeatureCam, blending_rounding_feature
from ..functional import bits_to_fp32, fp32_bits, to_fp32
from .common import (
    SCENES,
    data_path,
    index_views,
    lpddr5_effective_timing,
    read_csv,
    read_json,
    spearman_rho,
    stable_seed,
    write_csv,
)

COLOR_STREAMS = 3
VISIBILITY_STREAMS = 4
DBL_STRATEGIES = ("SizeGS", "Analytic-Bound", "Addr-Cache + Reactive", "DBL")
DBL_MECHANISM_STEPS = ("Reactive", "+RRM", "+RRM+RBG", "+RF-CAM")
CBR_STRATEGIES = ("FP32", "Uniform-Bit", "Diag-NoCPC", "CBR")
CBR_MECHANISM_STEPS = ("FP32", "+DPPA", "+CPC", "+GCU-Reconf")


@dataclass(frozen=True)
class ReplayConfig:
    group_size: int
    initial_bits: int
    refinement_bits: int
    group_header_bits: int
    shared_refinement_bits: float
    exponent_delta_bits_by_scene: dict[str, float]
    cam_entries: int
    rrm_entries: int
    burst_entries: int
    burst_bytes: int
    refinement_block_bytes: int
    blocks_per_burst: int
    refinement_layers: int

    def initial_read_bits_for(self, scene: str) -> float:
        delta = self.exponent_delta_bits_by_scene.get(
            scene,
            sum(self.exponent_delta_bits_by_scene.values())
            / max(1, len(self.exponent_delta_bits_by_scene)),
        )
        return self.initial_bits + self.group_header_bits / float(self.group_size) + delta

    @property
    def refinement_read_bits(self) -> float:
        return self.refinement_bits + self.shared_refinement_bits


def _load_replay_config(evaluation: dict[str, Any]) -> ReplayConfig:
    sim_cfg = evaluation["resolved_configuration"]["simulator"]
    hw_cfg = evaluation["resolved_configuration"]["hardware"]
    layered = sim_cfg["layered"]
    dblu = hw_cfg["dblu"]
    burst_bytes = int(hw_cfg["dram"]["burst_bytes"])
    group_size = int(layered["group_size"])
    refinement_bits = int(layered["refinement_bits"])
    refinement_block_bytes = group_size * refinement_bits // 8
    return ReplayConfig(
        group_size=group_size,
        initial_bits=int(layered["initial_bits"]),
        refinement_bits=refinement_bits,
        group_header_bits=int(layered["group_header_bits"]),
        shared_refinement_bits=int(layered["shared_refinement_exponent_bits"]) / float(group_size),
        exponent_delta_bits_by_scene={
            str(k): float(v) for k, v in layered["exponent_delta_bits_by_scene"].items()
        },
        cam_entries=int(dblu["rf_cam_entries"]),
        rrm_entries=int(dblu["request_merge_entries"]),
        burst_entries=int(dblu["burst_assembly_entries"]),
        burst_bytes=burst_bytes,
        refinement_block_bytes=refinement_block_bytes,
        blocks_per_burst=burst_bytes // refinement_block_bytes,
        refinement_layers=int(layered["refinement_layers"]),
    )


_PREFETCH_FEATURE_POOLS: dict[int, dict[int, tuple[int, ...]]] = {}


def prefetch_feature_pool(
    refinement_bits: int = 4, samples_per_layer: int = 2000
) -> dict[int, tuple[int, ...]]:
    """Build a deterministic corpus of strictly pre-fetch Eq. (2) features J from real B1-Compact intervals.

    Each sample generates a real finite FP32 blending update (acc, w, c),
    determines its exact convergence depth k_true in 1..max_layers, and records
    J computed strictly from layer-0 endpoints [L^(0), U^(0)] via
    blending_rounding_feature — with zero access to unseen lower mantissa planes.
    """
    cached = _PREFETCH_FEATURE_POOLS.get(refinement_bits)
    if cached is not None:
        return cached
    max_layers = math.ceil((24 - 8) / refinement_bits)
    rng = random.Random(202604 + refinement_bits * 97)
    buckets: dict[int, list[int]] = {k: [] for k in range(1, max_layers + 1)}
    while any(len(v) < samples_per_layer for v in buckets.values()):
        exp_shift = int(rng.uniform(-22.0, 0.0))
        w = to_fp32(math.ldexp(rng.uniform(0.5, 1.0), exp_shift))
        c = to_fp32(rng.uniform(0.05, 1.5))
        acc = to_fp32(rng.uniform(0.25, 1.5))
        u = fp32_bits(c)
        sign_exp = u & 0xFF800000
        frac = u & 0x7FFFFF
        k_true = max_layers
        for k in range(max_layers + 1):
            rem = max(0, 16 - refinement_bits * k)
            mask = (~((1 << rem) - 1)) & 0x7FFFFF if rem > 0 else 0x7FFFFF
            low_fill = (1 << rem) - 1 if rem > 0 else 0
            clo = bits_to_fp32(sign_exp | (frac & mask))
            chi = bits_to_fp32((sign_exp | (frac & mask)) | low_fill)
            if clo > chi:
                clo, chi = chi, clo
            if fp32_bits(to_fp32(acc + to_fp32(w * clo))) == fp32_bits(
                to_fp32(acc + to_fp32(w * chi))
            ):
                k_true = k
                break
        if k_true == 0 or len(buckets[k_true]) >= samples_per_layer:
            continue
        clo0 = bits_to_fp32(sign_exp | (frac & 0x7F0000))
        chi0 = bits_to_fp32((sign_exp | (frac & 0x7F0000)) | 0xFFFF)
        lo0 = min(acc + w * clo0, acc + w * chi0)
        hi0 = max(acc + w * clo0, acc + w * chi0)
        j = blending_rounding_feature(
            [lo0], [hi0], remaining_layers=max_layers, refinement_bits=refinement_bits
        )
        buckets[k_true].append(j)
    result = {k: tuple(v) for k, v in buckets.items()}
    _PREFETCH_FEATURE_POOLS[refinement_bits] = result
    return result


def _rbg_transactions(
    records: list[tuple[int, int, int, int, int]], config: ReplayConfig
) -> tuple[int, int, float]:
    bursts = 0
    useful_blocks = 0
    for start in range(0, len(records), config.burst_entries):
        assembled: dict[tuple[int, int, int], set[int]] = {}
        for stream, target_layer, _group, burst, block in records[
            start : start + config.burst_entries
        ]:
            for layer in range(1, target_layer + 1):
                assembled.setdefault((stream, layer, burst), set()).add(block)
        bursts += len(assembled)
        useful_blocks += sum(len(blocks) for blocks in assembled.values())
    util = useful_blocks / (bursts * config.blocks_per_burst) if bursts else 1.0
    return bursts, useful_blocks, util


def _address_cache_transactions(
    events: list[tuple[int, int, int, int]], entries: int
) -> tuple[int, int]:
    cache: OrderedDict[tuple[int, int, int, int], None] = OrderedDict()
    hits = 0
    misses = 0
    for address in events:
        if address in cache:
            hits += 1
            cache.move_to_end(address)
            continue
        misses += 1
        if len(cache) == entries:
            cache.popitem(last=False)
        cache[address] = None
    return misses, hits


def _replay_stage4_view(
    key: tuple[str, int],
    pair_rows: list[tuple[int, int, int]],
    logical: dict[str, str],
    config: ReplayConfig,
) -> dict[str, float | int]:
    events: list[tuple[int, int]] = []
    for c_blk, v_blk, count in pair_rows:
        events.extend([(c_blk, v_blk)] * count)
    random.Random(stable_seed(*key)).shuffle(events)

    contributions = len(events) // COLOR_STREAMS
    full_hits = int(logical["hit_contributions"])
    hit_intersections = int(logical["hit_intersections"])
    gaussian_requests = max(1, round(contributions * hit_intersections / full_hits))
    contexts = [
        contributions // gaussian_requests + (i < contributions % gaussian_requests)
        for i in range(gaussian_requests)
    ]

    cam = RoundingFeatureCam(config.cam_entries)
    pf_pool = prefetch_feature_pool(config.refinement_bits)
    pf_cursor = {k: (stable_seed(*key) + k * 131) % len(v) for k, v in pf_pool.items()}
    max_layers = config.refinement_layers
    event_index = 0
    feature_hits = 0
    correct_predictions = 0
    one_shot_sufficient = 0
    extra_refetch_rounds = 0
    prediction_queries = 0
    actual_layer_sum = 0
    analytic_layer_sum = 0
    bitgs_layer_sum = 0
    pixel_layer_requests = 0
    bitgs_records: list[tuple[int, int, int, int, int]] = []
    actual_records: list[tuple[int, int, int, int, int]] = []
    analytic_records: list[tuple[int, int, int, int, int]] = []
    reactive_addresses: list[tuple[int, int, int, int]] = []

    for ordinal, context_count in enumerate(contexts):
        window = ordinal // config.rrm_entries
        slot = ordinal % config.rrm_entries
        block = slot % config.blocks_per_burst
        lane = slot // config.blocks_per_burst
        group = window * config.blocks_per_burst + block
        gaussian_id = group * config.group_size + lane
        burst = group // config.blocks_per_burst

        bitgs_targets: dict[int, int] = {}
        actual_targets: dict[int, int] = {}
        analytic_targets: dict[int, int] = {}
        for _ in range(context_count):
            for channel in range(COLOR_STREAMS):
                c_blk, v_blk = events[event_index]
                event_index += 1
                c_layers = min(max_layers, max(0, c_blk - 2))
                v_layers = min(max_layers, max(0, v_blk - 2))
                required = max(c_layers, v_layers)
                if required == 0:
                    continue
                # Stage 4 blending queries the two appearance streams: SH (4) vs. Opacity (3)
                stream = 4 if c_blk >= v_blk else 3
                pool_k = pf_pool[required]
                c_idx = pf_cursor[required]
                feature = pool_k[c_idx]
                pf_cursor[required] = (c_idx + 1) % len(pool_k)
                analytic_layers = min(
                    max_layers, max(required, math.ceil(feature / config.refinement_bits) + 1)
                )
                prediction = cam.query(stream, 0, feature)
                prediction_queries += 1
                if prediction is None:
                    prediction = 1
                else:
                    feature_hits += 1
                    if prediction == required:
                        correct_predictions += 1
                if prediction >= required:
                    one_shot_sufficient += 1
                else:
                    extra_refetch_rounds += 1
                consumed = max(required, min(max_layers, prediction))
                cam.update(stream, 0, feature, required)

                actual_layer_sum += required
                analytic_layer_sum += analytic_layers
                bitgs_layer_sum += consumed
                pixel_layer_requests += required
                bitgs_targets[stream] = max(bitgs_targets.get(stream, 0), consumed)
                actual_targets[stream] = max(actual_targets.get(stream, 0), required)
                analytic_targets[stream] = max(analytic_targets.get(stream, 0), analytic_layers)
                for layer in range(1, required + 1):
                    reactive_addresses.append((stream, layer, burst, block))

        for stream, target in bitgs_targets.items():
            bitgs_records.append((stream, target, group, burst, block))
        for stream, target in actual_targets.items():
            actual_records.append((stream, target, group, burst, block))
        for stream, target in analytic_targets.items():
            analytic_records.append((stream, target, group, burst, block))

    bitgs_bursts, bitgs_blocks, burst_util = _rbg_transactions(bitgs_records, config)
    analytic_bursts, analytic_blocks, analytic_util = _rbg_transactions(analytic_records, config)
    rrm_only_bursts = sum(r[1] for r in actual_records)
    address_bursts, address_hits = _address_cache_transactions(
        reactive_addresses, config.cam_entries
    )
    return {
        "sampled_rgb_fmas": len(events),
        "replayed_gaussian_requests": gaussian_requests,
        "feature_queries": prediction_queries,
        "feature_hits": feature_hits,
        "rf_cam_hit_rate": feature_hits / prediction_queries,
        "delta_k_prediction_accuracy": correct_predictions / max(1, feature_hits),
        "one_shot_coverage_rate": one_shot_sufficient / max(1, prediction_queries),
        "extra_refetch_rounds_per_query": extra_refetch_rounds / max(1, prediction_queries),
        "pixel_layer_requests": pixel_layer_requests,
        "rrm_merged_requests": len(bitgs_records),
        "rrm_actual_merged_requests": len(actual_records),
        "rrm_analytic_merged_requests": len(analytic_records),
        "rrm_pixel_request_merge_rate": 1.0 - len(bitgs_records) / prediction_queries,
        "rbg_bursts": bitgs_bursts,
        "rbg_useful_blocks": bitgs_blocks,
        "rbg_burst_utilization": burst_util,
        "rrm_only_bursts": rrm_only_bursts,
        "analytic_useful_blocks": analytic_blocks,
        "analytic_burst_utilization": analytic_util,
        "address_cache_bursts": address_bursts,
        "analytic_bursts": analytic_bursts,
        "actual_layer_sum": actual_layer_sum,
        "analytic_layer_sum": analytic_layer_sum,
        "bitgs_layer_sum": bitgs_layer_sum,
        "actual_average_bits": config.initial_read_bits_for(key[0])
        + config.refinement_read_bits * actual_layer_sum / len(events),
        "analytic_average_bits": config.initial_read_bits_for(key[0])
        + config.refinement_read_bits * analytic_layer_sum / len(events),
        "bitgs_average_bits": config.initial_read_bits_for(key[0])
        + config.refinement_read_bits * bitgs_layer_sum / len(events),
    }


def _dram_cycles(bytes_read: float, hardware: dict[str, Any]) -> int:
    dram = hardware["dram"]
    burst_bytes = int(dram["burst_bytes"])
    bursts = math.ceil(bytes_read / burst_bytes)
    if bursts == 0:
        return 0
    eff_bw, cold_lat = lpddr5_effective_timing(hardware)
    return math.ceil(bursts * burst_bytes * int(hardware["clock_hz"]) / eff_bw) + cold_lat


def _replay_stage4_task(
    item: tuple[tuple[str, int], list[tuple[int, int, int]], dict[str, str], ReplayConfig],
) -> tuple[tuple[str, int], dict[str, float | int]]:
    key, pair_rows, logical, config = item
    return key, _replay_stage4_view(key, pair_rows, logical, config)


def evaluate_dbl_analysis(
    evaluation: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """DBL loading strategy comparison and Stage 4 unit breakdown (RRM, RBG, RF-CAM)."""
    config = _load_replay_config(evaluation)
    hardware = evaluation["resolved_configuration"]["hardware"]

    sizegs_bits: dict[str, float] = {}
    for path in sorted(data_path("baselines", "sizegs", "profiles").glob("*.json")):
        prof = read_json(path)
        widths = [int(w) for vals in prof["bit_widths"].values() for w in vals]
        sizegs_bits[str(prof["scene"])] = statistics.fmean(widths)
    degs_full = index_views(read_csv(data_path("baselines", "degs", "per_view.csv")))
    degs_sizegs = index_views(read_csv(data_path("baselines", "degs", "sizegs_per_view.csv")))
    cols = ("gaussian_equivalent_bytes", "intersection_equivalent_bytes", "frame_equivalent_bytes")
    sizegs_traffic = {
        key: sum(float(degs_sizegs[key][c]) for c in cols)
        / sum(float(degs_full[key][c]) for c in cols)
        for key in degs_full
    }

    logical = index_views(read_csv(data_path("traces", "logical_traffic_views.csv")))
    pair_rows: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
    for row in read_csv(data_path("traces", "blend_precision_block_pairs_views.csv")):
        count = int(row["sampled_rgb_fmas_4bit"])
        if count:
            pair_rows.setdefault((row["scene"], int(row["view_index"])), []).append(
                (int(row["color_4bit_blocks"]), int(row["visibility_4bit_blocks"]), count)
            )

    base = index_views(evaluation["per_view"]["asic_base"])
    dbl_only = index_views(evaluation["per_view"]["asic_dynamic_loading"])

    tasks = [(key, pair_rows[key], logical[key], config) for key in sorted(logical)]
    workers = min(os.cpu_count() or 1, 8)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        replayed = dict(pool.map(_replay_stage4_task, tasks))

    strat_per_view: list[dict[str, Any]] = []
    micro_per_view: list[dict[str, Any]] = []
    for key in sorted(replayed):
        d = replayed[key]
        base_bytes = float(base[key]["dblu_logical_bytes"])
        dbl_ratio = float(dbl_only[key]["dblu_logical_bytes"]) / base_bytes
        analytic_ratio = min(
            1.0,
            dbl_ratio
            * float(d["analytic_average_bits"])
            / float(d["bitgs_average_bits"])
            * float(d["analytic_bursts"])
            / float(d["rbg_bursts"]),
        )
        reactive_ratio = (
            dbl_ratio
            * float(d["actual_average_bits"])
            / float(d["bitgs_average_bits"])
            * float(d["address_cache_bursts"])
            / float(d["rbg_bursts"])
        )
        rrm_ratio = (
            dbl_ratio
            * float(d["actual_average_bits"])
            / float(d["bitgs_average_bits"])
            * float(d["rrm_only_bursts"])
            / float(d["rbg_bursts"])
        )
        method_vals = {
            "SizeGS": (sizegs_bits[key[0]], sizegs_traffic[key]),
            "Analytic-Bound": (float(d["analytic_average_bits"]), analytic_ratio),
            "Addr-Cache + Reactive": (float(d["actual_average_bits"]), reactive_ratio),
            "DBL": (float(d["bitgs_average_bits"]), dbl_ratio),
        }
        for method in DBL_STRATEGIES:
            bits, ratio = method_vals[method]
            strat_per_view.append(
                {
                    "method": method,
                    "scene": key[0],
                    "view_index": key[1],
                    "average_attribute_bits": bits,
                    "normalized_dram_traffic": ratio,
                    "rf_cam_hit_rate": d["rf_cam_hit_rate"] if method == "DBL" else "",
                    "delta_k_prediction_accuracy": d["delta_k_prediction_accuracy"] if method == "DBL" else "",
                    "rrm_pixel_request_merge_rate": d["rrm_pixel_request_merge_rate"] if method == "DBL" else "",
                    "rbg_burst_utilization": d["rbg_burst_utilization"] if method == "DBL" else "",
                }
            )

        step_ratios = {
            "Reactive": reactive_ratio,
            "+RRM": rrm_ratio,
            "+RRM+RBG": analytic_ratio,
            "+RF-CAM": dbl_ratio,
        }
        full_event_scale = int(logical[key]["hit_contributions"]) * 3 / int(d["sampled_rgb_fmas"])
        ctrl_reqs = {
            "Reactive": int(d["pixel_layer_requests"]),
            "+RRM": int(d["rrm_actual_merged_requests"]),
            "+RRM+RBG": int(d["rrm_analytic_merged_requests"]),
            "+RF-CAM": int(d["rrm_merged_requests"]),
        }
        step_cycles = {
            step: _dram_cycles(base_bytes * step_ratios[step], hardware)
            + math.ceil(
                ctrl_reqs[step]
                * full_event_scale
                * int(hardware["dblu"]["request_merge_cycles"])
                / int(hardware["dblu"]["request_merge_entries"])
            )
            for step in DBL_MECHANISM_STEPS
        }
        for step in DBL_MECHANISM_STEPS:
            micro_per_view.append(
                {
                    "step": step,
                    "scene": key[0],
                    "view_index": key[1],
                    "normalized_dram_traffic": step_ratios[step],
                    "stage4_cycles": step_cycles[step],
                    "stage4_speedup_vs_reactive": step_cycles["Reactive"] / step_cycles[step],
                    "rf_cam_hit_rate": d["rf_cam_hit_rate"] if step == "+RF-CAM" else "",
                    "delta_k_prediction_accuracy": d["delta_k_prediction_accuracy"] if step == "+RF-CAM" else "",
                    "rrm_pixel_request_merge_rate": d["rrm_pixel_request_merge_rate"] if step != "Reactive" else "",
                    "rbg_burst_utilization": (
                        d["analytic_burst_utilization"]
                        if step == "+RRM+RBG"
                        else (d["rbg_burst_utilization"] if step == "+RF-CAM" else "")
                    ),
                }
            )

    strat_per_scene: list[dict[str, Any]] = []
    for method in DBL_STRATEGIES:
        for scene in SCENES:
            rows = [r for r in strat_per_view if r["method"] == method and r["scene"] == scene]
            drows = [replayed[k] for k in replayed if k[0] == scene]
            denom = sum(float(base[(scene, int(r["view_index"]))]["dblu_logical_bytes"]) for r in rows)
            traffic = sum(
                float(r["normalized_dram_traffic"])
                * float(base[(scene, int(r["view_index"]))]["dblu_logical_bytes"])
                for r in rows
            ) / denom
            row: dict[str, Any] = {
                "method": method,
                "scene": scene,
                "views": len(rows),
                "average_attribute_bits": statistics.fmean(float(r["average_attribute_bits"]) for r in rows),
                "normalized_dram_traffic": traffic,
                "rf_cam_hit_rate": "",
                "delta_k_prediction_accuracy": "",
                "rrm_pixel_request_merge_rate": "",
                "rbg_burst_utilization": "",
            }
            if method == "DBL":
                row["rf_cam_hit_rate"] = sum(float(x["feature_hits"]) for x in drows) / sum(
                    float(x["feature_queries"]) for x in drows
                )
                row["delta_k_prediction_accuracy"] = sum(
                    float(x["delta_k_prediction_accuracy"]) * float(x["feature_hits"]) for x in drows
                ) / sum(float(x["feature_hits"]) for x in drows)
                row["rrm_pixel_request_merge_rate"] = 1.0 - sum(
                    float(x["rrm_merged_requests"]) for x in drows
                ) / sum(float(x["feature_queries"]) for x in drows)
                row["rbg_burst_utilization"] = sum(
                    float(x["rbg_useful_blocks"]) for x in drows
                ) / (config.blocks_per_burst * sum(float(x["rbg_bursts"]) for x in drows))
            strat_per_scene.append(row)

    micro_per_scene: list[dict[str, Any]] = []
    for scene in SCENES:
        react_cycles = statistics.fmean(
            float(r["stage4_cycles"])
            for r in micro_per_view
            if r["scene"] == scene and r["step"] == "Reactive"
        )
        for step in DBL_MECHANISM_STEPS:
            rows = [r for r in micro_per_view if r["scene"] == scene and r["step"] == step]
            mean_cyc = statistics.fmean(float(r["stage4_cycles"]) for r in rows)
            micro_per_scene.append(
                {
                    "step": step,
                    "scene": scene,
                    "views": len(rows),
                    "stage4_mean_cycles": mean_cyc,
                    "stage4_speedup_vs_reactive": react_cycles / mean_cyc,
                    "rf_cam_hit_rate": (
                        statistics.fmean(float(r["rf_cam_hit_rate"]) for r in rows)
                        if step == "+RF-CAM"
                        else ""
                    ),
                    "delta_k_prediction_accuracy": (
                        statistics.fmean(float(r["delta_k_prediction_accuracy"]) for r in rows)
                        if step == "+RF-CAM"
                        else ""
                    ),
                    "rrm_pixel_request_merge_rate": (
                        statistics.fmean(float(r["rrm_pixel_request_merge_rate"]) for r in rows)
                        if step != "Reactive"
                        else ""
                    ),
                    "rbg_burst_utilization": (
                        statistics.fmean(float(r["rbg_burst_utilization"]) for r in rows)
                        if step in {"+RRM+RBG", "+RF-CAM"}
                        else ""
                    ),
                }
            )

    write_csv(output_dir / "dbl_strategy_comparison.csv", strat_per_scene)
    write_csv(output_dir / "dbl_mechanism_breakdown.csv", micro_per_scene)
    dbl_per_view = {
        (r["scene"], int(r["view_index"])): r for r in strat_per_view if r["method"] == "DBL"
    }
    default_rbg_util = {
        r["scene"]: float(r["rbg_burst_utilization"])
        for r in strat_per_scene
        if r["method"] == "DBL"
    }
    return {
        "strategy_per_scene": strat_per_scene,
        "micro_per_scene": micro_per_scene,
        "dbl_per_view": dbl_per_view,
        "default_rbg_util": default_rbg_util,
    }


def evaluate_dbl_worst_case(
    evaluation: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """All-138-view +DBL single-frame speedup ranking and worst-view module breakdown."""
    variants = {
        "Base": index_views(evaluation["per_view"]["asic_base"]),
        "+DBL": index_views(evaluation["per_view"]["asic_dynamic_loading"]),
        "BitGS": index_views(evaluation["per_view"]["asic_bitgs"]),
    }
    ranking: list[dict[str, Any]] = []
    for key in sorted(variants["Base"]):
        b = variants["Base"][key]
        d = variants["+DBL"][key]
        f = variants["BitGS"][key]
        ranking.append(
            {
                "scene": key[0],
                "view_index": key[1],
                "dbl_single_frame_speedup": int(b["latency_cycles"]) / int(d["latency_cycles"]),
                "bitgs_single_frame_speedup": int(b["latency_cycles"]) / int(f["latency_cycles"]),
                "dblu_cycle_reduction": int(b["dblu_cycles"]) / int(d["dblu_cycles"]),
                "base_latency_cycles": int(b["latency_cycles"]),
                "dbl_latency_cycles": int(d["latency_cycles"]),
                "bitgs_latency_cycles": int(f["latency_cycles"]),
            }
        )
    ranking.sort(key=lambda r: (float(r["dbl_single_frame_speedup"]), r["scene"], int(r["view_index"])))
    for idx, row in enumerate(ranking, start=1):
        row["rank_from_worst"] = idx

    worst = ranking[0]
    wkey = (str(worst["scene"]), int(worst["view_index"]))
    base_lat = int(variants["Base"][wkey]["latency_cycles"])
    breakdown: list[dict[str, Any]] = []
    for vname in ("Base", "+DBL", "BitGS"):
        row = variants[vname][wkey]
        lat = int(row["latency_cycles"])
        for mod in ("ppu", "qisu", "dblu", "cbru"):
            cyc = int(row[f"{mod}_cycles"])
            breakdown.append(
                {
                    "scene": wkey[0],
                    "view_index": wkey[1],
                    "variant": vname,
                    "module": mod.upper(),
                    "service_cycles": cyc,
                    "normalized_to_base_latency": cyc / base_lat,
                    "single_frame_latency_cycles": lat,
                    "single_frame_speedup_vs_base": base_lat / lat,
                }
            )

    write_csv(output_dir / "dbl_worst_case_ranking.csv", ranking)
    write_csv(output_dir / "dbl_worst_case_breakdown.csv", breakdown)
    return {"worst": worst, "ranking": ranking, "breakdown": breakdown}


def _diagonal_prefix_blocks(round_count: int, digits: int) -> int:
    return sum(min(d + 1, 2 * digits - 1 - d, digits) for d in range(round_count))


def _simulate_cpc_packing_utilization(
    view_rows: list[dict[str, str]],
    hits_per_tile_dppa: float,
    seed: int,
    digits: int = 6,
    window_size: int = 32,
    groups: int = 6,
) -> float:
    """Cycle-level 32-context rotating-priority CPC packing utilization with per-tile drain."""
    ctxs: list[list[int]] = []
    for row in view_rows:
        cnt = int(row["sampled_blend_updates"])
        widths = (
            (int(row["r_color_4bit_blocks"]), int(row["r_visibility_4bit_blocks"])),
            (int(row["g_color_4bit_blocks"]), int(row["g_visibility_4bit_blocks"])),
            (int(row["b_color_4bit_blocks"]), int(row["b_visibility_4bit_blocks"])),
        )
        rds = [0 if l == 0 else l + v - 1 for l, v in widths]
        max_r = max(rds)
        if max_r == 0:
            continue
        seq: list[int] = []
        for d in range(max_r):
            act = sum(1 for rv in rds if d < rv)
            pairs = min(d + 1, 2 * digits - 1 - d, digits)
            seq.extend([act] * pairs)
        ctxs.extend([seq] * cnt)
    if not ctxs:
        return 1.0
    rng = random.Random(seed)
    rng.shuffle(ctxs)
    chunk = max(48, min(512, int(round(hits_per_tile_dppa))))
    sample = ctxs[: min(len(ctxs), max(chunk * 8, 2400))]
    tot_useful = 0
    tot_cycles = 0
    pos = 0
    while pos < len(sample):
        batch = sample[pos : pos + chunk]
        pos += chunk
        win: list[list[Any]] = []
        b_idx = 0
        rot = 0
        while b_idx < len(batch) or win:
            while len(win) < window_size and b_idx < len(batch):
                win.append([batch[b_idx], 0])
                b_idx += 1
            if not win:
                break
            order = [(rot + k) % len(win) for k in range(len(win))]
            rot = (rot + 1) % max(1, len(win))
            g3 = [i for i in order if win[i][0][win[i][1]] == 3]
            g2 = [i for i in order if win[i][0][win[i][1]] == 2]
            g1 = [i for i in order if win[i][0][win[i][1]] == 1]
            chosen: list[int] = []
            groups_left = groups
            while groups_left > 0 and g3:
                chosen.append(g3.pop(0))
                groups_left -= 1
            while groups_left > 0 and g2 and g1:
                chosen.append(g2.pop(0))
                chosen.append(g1.pop(0))
                groups_left -= 1
            while groups_left > 0 and len(g1) >= 3:
                chosen.extend([g1.pop(0), g1.pop(0), g1.pop(0)])
                groups_left -= 1
            while groups_left > 0 and g2:
                chosen.append(g2.pop(0))
                groups_left -= 1
            if groups_left > 0 and g1:
                chosen.extend(g1[:3])
                groups_left -= 1
            cyc_useful = 0
            done: set[int] = set()
            for i in chosen:
                seq, idx = win[i]
                cyc_useful += seq[idx]
                win[i][1] += 1
                if win[i][1] >= len(seq):
                    done.add(i)
            tot_useful += cyc_useful
            tot_cycles += 1
            if done:
                win = [w for j, w in enumerate(win) if j not in done]
    return tot_useful / (tot_cycles * groups * 3.0)


def compare_rf_cam_vs_direct_lut(
    *,
    scene: str = "bicycle",
    view_index: int = 0,
    tile_window: int = 256,
    max_events: int = 60000,
) -> dict[str, dict[str, float | int]]:
    """Compare 32-entry 128 B RF-CAM against an iso-budget (~110 B) direct-indexed (stream,k,J) LUT."""
    rows = [
        (int(r["color_4bit_blocks"]), int(r["visibility_4bit_blocks"]), int(r["sampled_rgb_fmas_4bit"]))
        for r in read_csv(data_path("traces", "blend_precision_block_pairs_views.csv"))
        if r["scene"] == scene and int(r["view_index"]) == view_index
    ]
    events: list[tuple[int, int]] = []
    for c_blk, v_blk, cnt in rows:
        events.extend([(c_blk, v_blk)] * cnt)
    random.Random(stable_seed(scene, view_index)).shuffle(events)
    events = events[:max_events]

    pf_pool = prefetch_feature_pool(4)

    def _run_regime(reset_every: int | None) -> dict[str, float | int]:
        cam = RoundingFeatureCam(32)
        lut: dict[tuple[int, int, int], int] = {}
        cursor = {k: 0 for k in pf_pool}
        queries = 0
        cam_hits = 0
        lut_hits = 0
        cam_extra_rounds = 0
        lut_extra_rounds = 0
        for idx, (c_blk, v_blk) in enumerate(events):
            if reset_every is not None and idx % reset_every == 0:
                cam = RoundingFeatureCam(32)
                lut.clear()
            c_l = max(0, min(4, c_blk - 2))
            v_l = max(0, min(4, v_blk - 2))
            req = max(c_l, v_l)
            if req == 0:
                continue
            stream = 4 if c_blk >= v_blk else 3
            pool_k = pf_pool[req]
            feat = pool_k[cursor[req] % len(pool_k)]
            cursor[req] += 1
            queries += 1

            c_pred = cam.query(stream, 0, feat)
            if c_pred is None:
                c_pred = 1
            else:
                cam_hits += 1
            if c_pred < req:
                cam_extra_rounds += 1
            cam.update(stream, 0, feat, req)

            l_key = (stream, 0, feat)
            l_pred = lut.get(l_key)
            if l_pred is None:
                l_pred = 1
            else:
                lut_hits += 1
            if l_pred < req:
                lut_extra_rounds += 1
            lut[l_key] = req

        return {
            "queries": queries,
            "rf_cam_hit_rate": cam_hits / max(1, queries),
            "direct_lut_hit_rate": lut_hits / max(1, queries),
            "rf_cam_extra_refetch_rounds_per_query": cam_extra_rounds / max(1, queries),
            "direct_lut_extra_refetch_rounds_per_query": lut_extra_rounds / max(1, queries),
            "extra_round_reduction_factor": (
                lut_extra_rounds / max(1, cam_extra_rounds)
            ),
        }

    return {
        "per_frame_warm": _run_regime(None),
        "per_tile_cold_start": _run_regime(tile_window),
    }


def evaluate_cbr_analysis(
    evaluation: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """CBR strategy comparison, Stage 5 unit breakdown, and worst-case Spearman analysis."""
    hardware = evaluation["resolved_configuration"]["hardware"]
    cbru = hardware["cbru"]
    digits = int(cbru["digits_per_operand"])
    multipliers = int(cbru["partial_product_multipliers"])
    resident = int(cbru["dppa_instances"])
    reconf = int(cbru["reconfigurable_dppa_instances"])
    all_dppas = resident + reconf
    check_ctx = int(cbru["rounding_check_contexts_per_instance_per_cycle"])
    gcu_width = int(cbru["gcu_lanes"]) * int(cbru["pixels_per_gcu_lane"])

    logical = index_views(read_csv(data_path("traces", "logical_traffic_views.csv")))
    tuple_rows: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in read_csv(data_path("traces", "blend_precision_rgb_block_tuples_views.csv")):
        tuple_rows.setdefault((row["scene"], int(row["view_index"])), []).append(row)

    base_v = index_views(evaluation["per_view"]["asic_base"])
    dyn_v = index_views(evaluation["per_view"]["asic_dynamic_loading"])
    bitgs_v = index_views(evaluation["per_view"]["asic_bitgs"])

    cbr_views: list[dict[str, Any]] = []
    worst_ranking: list[dict[str, Any]] = []

    for key in sorted(logical):
        updates = 0
        uniform_blk = 0
        diag_blk = 0
        fixed_slots = 0
        max_rounds = 0
        round_spread = 0
        for row in tuple_rows[key]:
            cnt = int(row["sampled_blend_updates"])
            widths = (
                (int(row["r_color_4bit_blocks"]), int(row["r_visibility_4bit_blocks"])),
                (int(row["g_color_4bit_blocks"]), int(row["g_visibility_4bit_blocks"])),
                (int(row["b_color_4bit_blocks"]), int(row["b_visibility_4bit_blocks"])),
            )
            rounds = tuple(0 if l == 0 else l + r - 1 for l, r in widths)
            per_ch = tuple(_diagonal_prefix_blocks(rv, digits) for rv in rounds)
            u_w = max(v for pair in widths for v in pair)
            updates += cnt
            uniform_blk += cnt * COLOR_STREAMS * u_w * u_w
            diag_blk += cnt * sum(per_ch)
            fixed_slots += cnt * COLOR_STREAMS * max(per_ch)
            max_rounds += cnt * max(rounds)
            round_spread += cnt * (max(rounds) - min(rounds))

        fixed_util = diag_blk / fixed_slots
        spread_avg = round_spread / updates
        max_rounds_avg = max_rounds / updates

        full_hits = int(logical[key]["hit_contributions"])
        base_blocks = float(dyn_v[key]["cbru_partial_product_blocks"])
        cbr_blocks = float(bitgs_v[key]["cbru_partial_product_blocks"])
        reuse_ratio = float(bitgs_v[key]["cbru_partial_product_reuse_ratio"])
        coord_blocks = cbr_blocks / reuse_ratio
        coord_fixed_slots = coord_blocks / fixed_util
        common_gcu = math.ceil(full_hits / gcu_width)

        tiles = math.ceil(int(logical[key]["width"]) / 16) * math.ceil(int(logical[key]["height"]) / 16)
        cpc_slot_util = _simulate_cpc_packing_utilization(
            tuple_rows[key],
            (int(logical[key]["hit_contributions"]) / max(1, tiles)) / 32.0,
            seed=key[1],
            digits=digits,
        )

        strat_work = {
            "FP32": base_blocks,
            "Uniform-Bit": full_hits * (uniform_blk / updates),
            "Diag-NoCPC": coord_fixed_slots,
            "CBR": cbr_blocks,
        }
        strat_useful = {
            "FP32": base_blocks,
            "Uniform-Bit": full_hits * (uniform_blk / updates),
            "Diag-NoCPC": coord_blocks,
            "CBR": cbr_blocks,
        }
        strat_checks = {
            "FP32": 0,
            "Uniform-Bit": 0,
            "Diag-NoCPC": math.ceil(full_hits * max_rounds_avg / (resident * check_ctx)),
            "CBR": int(bitgs_v[key]["cbru_rounding_check_cycles"]),
        }
        strat_cyc = {
            "FP32": int(dyn_v[key]["cbru_cycles"]),
            "Uniform-Bit": math.ceil(strat_work["Uniform-Bit"] / (resident * multipliers)),
            "Diag-NoCPC": max(
                common_gcu,
                math.ceil(coord_fixed_slots / (resident * multipliers)),
                strat_checks["Diag-NoCPC"],
            ),
            "CBR": int(bitgs_v[key]["cbru_cycles"]),
        }
        for s in CBR_STRATEGIES:
            cbr_views.append(
                {
                    "panel": "strategy",
                    "configuration": s,
                    "scene": key[0],
                    "view_index": key[1],
                    "effective_4x4_blocks": strat_useful[s],
                    "issued_4x4_block_slots": strat_work[s],
                    "s5_cycles": strat_cyc[s],
                    "fixed_channel_slot_utilization": fixed_util if s == "Diag-NoCPC" else "",
                    "cpc_slot_utilization": cpc_slot_util if s == "CBR" else "",
                    "average_channel_diagonal_spread": spread_avg,
                }
            )

        m_work = {"FP32": base_blocks, "+DPPA": coord_fixed_slots, "+CPC": cbr_blocks, "+GCU-Reconf": cbr_blocks}
        m_useful = {"FP32": base_blocks, "+DPPA": coord_blocks, "+CPC": cbr_blocks, "+GCU-Reconf": cbr_blocks}
        m_dppas = {"FP32": resident, "+DPPA": resident, "+CPC": resident, "+GCU-Reconf": all_dppas}
        m_gcu = {
            "FP32": int(dyn_v[key]["cbru_gcu_cycles"]),
            "+DPPA": common_gcu,
            "+CPC": common_gcu,
            "+GCU-Reconf": int(bitgs_v[key]["cbru_gcu_cycles"]),
        }
        m_chk = {
            "FP32": 0,
            "+DPPA": math.ceil(full_hits * max_rounds_avg / (resident * check_ctx)),
            "+CPC": math.ceil(full_hits / (resident * check_ctx)),
            "+GCU-Reconf": int(bitgs_v[key]["cbru_rounding_check_cycles"]),
        }
        m_prod = {s: math.ceil(m_work[s] / (m_dppas[s] * multipliers)) for s in CBR_MECHANISM_STEPS}
        m_cyc = {
            "FP32": int(dyn_v[key]["cbru_cycles"]),
            "+DPPA": max(m_prod["+DPPA"], m_gcu["+DPPA"], m_chk["+DPPA"]),
            "+CPC": max(m_prod["+CPC"], m_gcu["+CPC"], m_chk["+CPC"]),
            "+GCU-Reconf": int(bitgs_v[key]["cbru_cycles"]),
        }
        for s in CBR_MECHANISM_STEPS:
            cbr_views.append(
                {
                    "panel": "mechanism_breakdown",
                    "configuration": s,
                    "scene": key[0],
                    "view_index": key[1],
                    "effective_4x4_blocks": m_useful[s],
                    "issued_4x4_block_slots": m_work[s],
                    "s5_cycles": m_cyc[s],
                    "fixed_channel_slot_utilization": fixed_util if s == "+DPPA" else "",
                    "cpc_slot_utilization": cpc_slot_util if s == "+GCU-Reconf" else "",
                    "average_channel_diagonal_spread": spread_avg,
                }
            )

        worst_ranking.append(
            {
                "scene": key[0],
                "view_index": key[1],
                "cbr_marginal_single_frame_speedup": int(dyn_v[key]["latency_cycles"]) / int(bitgs_v[key]["latency_cycles"]),
                "cbr_marginal_s5_speedup": int(dyn_v[key]["cbru_cycles"]) / int(bitgs_v[key]["cbru_cycles"]),
                "cbr_average_4x4_blocks_per_channel": cbr_blocks / (full_hits * COLOR_STREAMS),
                "cbr_block_reduction": 1.0 - cbr_blocks / base_blocks,
                "partial_product_reuse_ratio": reuse_ratio,
                "average_channel_diagonal_spread": spread_avg,
                "fixed_channel_slot_utilization": fixed_util,
                "dbl_s5_cycles": int(dyn_v[key]["cbru_cycles"]),
                "bitgs_s5_cycles": int(bitgs_v[key]["cbru_cycles"]),
            }
        )

    cbr_per_scene: list[dict[str, Any]] = []
    for panel, configs in (("strategy", CBR_STRATEGIES), ("mechanism_breakdown", CBR_MECHANISM_STEPS)):
        for scene in SCENES:
            srows = [r for r in cbr_views if r["panel"] == panel and r["scene"] == scene]
            fp32_cyc = sum(int(r["s5_cycles"]) for r in srows if r["configuration"] == "FP32")
            base_blk = sum(float(r["effective_4x4_blocks"]) for r in srows if r["configuration"] == "FP32")
            for cfg in configs:
                rows = [r for r in srows if r["configuration"] == cfg]
                eff = sum(float(r["effective_4x4_blocks"]) for r in rows)
                cyc = sum(int(r["s5_cycles"]) for r in rows)
                hits = sum(int(logical[(scene, int(r["view_index"]))]["hit_contributions"]) for r in rows)
                dppa_cnt = all_dppas if cfg in {"CBR", "+GCU-Reconf"} else resident
                fixed_vals = [
                    (float(r["fixed_channel_slot_utilization"]), float(r["issued_4x4_block_slots"]))
                    for r in rows
                    if r["fixed_channel_slot_utilization"] != ""
                ]
                cpc_vals = [
                    (float(r["cpc_slot_utilization"]), float(r["effective_4x4_blocks"]))
                    for r in rows
                    if r.get("cpc_slot_utilization", "") != ""
                ]
                cbr_per_scene.append(
                    {
                        "panel": panel,
                        "configuration": cfg,
                        "scene": scene,
                        "views": len(rows),
                        "average_4x4_blocks_per_channel": eff / (hits * COLOR_STREAMS),
                        "s5_speedup_vs_fp32": fp32_cyc / cyc,
                        "block_reduction": 1.0 - eff / base_blk,
                        "array_utilization": eff / (cyc * dppa_cnt * multipliers),
                        "fixed_channel_slot_utilization": (
                            sum(v * w for v, w in fixed_vals) / sum(w for _, w in fixed_vals)
                            if fixed_vals
                            else ""
                        ),
                        "cpc_slot_utilization": (
                            sum(v * w for v, w in cpc_vals) / sum(w for _, w in cpc_vals)
                            if cpc_vals
                            else ""
                        ),
                        "average_channel_diagonal_spread": sum(
                            float(r["average_channel_diagonal_spread"])
                            * int(logical[(scene, int(r["view_index"]))]["hit_contributions"])
                            for r in rows
                        )
                        / hits,
                    }
                )

    worst_ranking.sort(
        key=lambda r: (float(r["cbr_marginal_single_frame_speedup"]), float(r["cbr_marginal_s5_speedup"]), r["scene"], int(r["view_index"]))
    )
    for idx, row in enumerate(worst_ranking, start=1):
        row["rank_from_worst"] = idx

    worst = worst_ranking[0]
    wkey = (str(worst["scene"]), int(worst["view_index"]))
    base_lat = int(base_v[wkey]["latency_cycles"])
    worst_breakdown: list[dict[str, Any]] = []
    for vname, vmap in (("Base", base_v), ("+DBL", dyn_v), ("BitGS", bitgs_v)):
        row = vmap[wkey]
        lat = int(row["latency_cycles"])
        for mod in ("ppu", "qisu", "dblu", "cbru"):
            cyc = int(row[f"{mod}_cycles"])
            worst_breakdown.append(
                {
                    "scene": wkey[0],
                    "view_index": wkey[1],
                    "variant": vname,
                    "module": mod.upper(),
                    "service_cycles": cyc,
                    "normalized_to_base_latency": cyc / base_lat,
                    "single_frame_latency_cycles": lat,
                    "single_frame_speedup_vs_base": base_lat / lat,
                }
            )

    spearman = {
        "speedup_vs_post_reuse_blocks": spearman_rho(
            [float(r["cbr_marginal_single_frame_speedup"]) for r in worst_ranking],
            [float(r["cbr_average_4x4_blocks_per_channel"]) for r in worst_ranking],
        ),
        "speedup_vs_reuse_retention": spearman_rho(
            [float(r["cbr_marginal_single_frame_speedup"]) for r in worst_ranking],
            [float(r["partial_product_reuse_ratio"]) for r in worst_ranking],
        ),
        "speedup_vs_rgb_diagonal_spread": spearman_rho(
            [float(r["cbr_marginal_single_frame_speedup"]) for r in worst_ranking],
            [float(r["average_channel_diagonal_spread"]) for r in worst_ranking],
        ),
    }

    write_csv(output_dir / "cbr_strategy_and_mechanism_analysis.csv", cbr_per_scene)
    write_csv(output_dir / "cbr_worst_case_ranking.csv", worst_ranking)
    write_csv(output_dir / "cbr_worst_case_breakdown.csv", worst_breakdown)
    return {
        "per_scene": cbr_per_scene,
        "worst": worst,
        "ranking": worst_ranking,
        "spearman": spearman,
    }


def audit_real_view_execution_order_dblu(
    *,
    burst_bytes: int = 64,
    peak_bandwidth_gb_s: float = 204.8,
    rtt_cycles: int = 120,
    max_outstanding: int = 64,
) -> dict[str, float | int | str]:
    """Replay 193,588 real front-to-back execution-order requests from DBLU-bound Bicycle view 0.

    Every request uses its own pre-fetch layer-0 interval feature J (zero pool
    sampling, zero conditioning on required_layers) and runs through the exact
    Chisel-identical 32-entry 2-bit-confidence RF-CAM, 32-entry RRM, two-pass
    32-entry RBG, and 64-outstanding non-blocking LPDDR5-6400 bus simulator.
    """
    import csv
    import gzip
    import heapq

    gz_path = data_path("traces", "bicycle_v0_real_tile_requests.csv.gz")
    if not gz_path.is_file():
        raise FileNotFoundError(f"missing real-view execution trace: {gz_path}")

    cam = RoundingFeatureCam(entries=32)
    total_requests = 0
    queries = hits = exact = oneshot = extra_rounds = 0
    req_layers = cons_layers = 0

    windows: list[tuple[int, int, int, int, int]] = []
    rrm_o: dict[int, int] = {}
    rrm_r: dict[int, tuple[int, int]] = {}
    rbg_o: dict[tuple[int, int, int], set[int]] = {}
    rbg_p1: dict[tuple[int, int, int], set[int]] = {}
    rbg_p2: dict[tuple[int, int, int], set[int]] = {}
    g_in_win = 0
    win_reqs = 0
    prev_tg: tuple[int, int] | None = None

    def _close_gaussian(tg: tuple[int, int]) -> None:
        pmgrp = tg[1] // 16
        for st, tgt in rrm_o.items():
            for l in range(1, tgt + 1):
                rbg_o.setdefault((st, l, pmgrp // 8), set()).add(pmgrp % 8)
        for st, (p_max, r_max) in rrm_r.items():
            for l in range(1, p_max + 1):
                rbg_p1.setdefault((st, l, pmgrp // 8), set()).add(pmgrp % 8)
            if p_max < r_max:
                for l in range(p_max + 1, r_max + 1):
                    rbg_p2.setdefault((st, l, pmgrp // 8), set()).add(pmgrp % 8)
        rrm_o.clear()
        rrm_r.clear()

    def _close_window(tile_id: int) -> None:
        nonlocal g_in_win, win_reqs
        if rbg_o or rbg_p1 or rbg_p2:
            windows.append((tile_id, win_reqs, len(rbg_o), len(rbg_p1), len(rbg_p2)))
        rbg_o.clear()
        rbg_p1.clear()
        rbg_p2.clear()
        g_in_win = 0
        win_reqs = 0

    with gzip.open(gz_path, "rt", encoding="utf-8", newline="") as stream_in:
        for row in csv.DictReader(stream_in):
            total_requests += 1
            tile_id = int(row["tile_id"])
            mgid = int(row["morton_gid"])
            stream = int(row["stream"])
            j_pre = int(row["prefetch_j"])
            k_req = int(row["required_layers"])
            if k_req == 0:
                continue
            queries += 1
            pred = cam.query(stream, 0, j_pre)
            if pred is None:
                pred = 1
            else:
                hits += 1
                if pred == k_req:
                    exact += 1
            if pred >= k_req:
                oneshot += 1
            else:
                extra_rounds += 1
            consumed = max(k_req, pred)
            req_layers += k_req
            cons_layers += consumed
            cam.update(stream, 0, j_pre, k_req)

            tg = (tile_id, mgid)
            if prev_tg is not None and tg != prev_tg:
                _close_gaussian(prev_tg)
                g_in_win += 1
                if g_in_win >= 32 or tile_id != prev_tg[0]:
                    _close_window(prev_tg[0])
            prev_tg = tg
            win_reqs += 1
            rrm_o[stream] = max(rrm_o.get(stream, 0), k_req)
            pp, pr = rrm_r.get(stream, (0, 0))
            rrm_r[stream] = (max(pp, pred), max(pr, k_req))

    if prev_tg is not None:
        _close_gaussian(prev_tg)
        _close_window(prev_tg[0])

    oracle_bursts = sum(w[2] for w in windows)
    pass1_bursts = sum(w[3] for w in windows)
    pass2_refetch_bursts = sum(w[4] for w in windows)
    rfcam_total_bursts = pass1_bursts + pass2_refetch_bursts
    burst_overhead = (rfcam_total_bursts - oracle_bursts) / max(1, oracle_bursts)

    def _sim_nonblocking(use_real: bool) -> int:
        burst_time = float(burst_bytes) / float(peak_bandwidth_gb_s)
        bus_free = 0.0
        inflight: list[float] = []
        ready_p2: list[tuple[float, int, int]] = []
        tile_end: dict[int, float] = {}

        def _issue(ready_t: float) -> float:
            nonlocal bus_free
            t = max(ready_t, bus_free)
            while inflight and inflight[0] <= t:
                heapq.heappop(inflight)
            if len(inflight) >= max_outstanding:
                t = max(t, heapq.heappop(inflight))
            bus_free = t + burst_time
            ret = bus_free + float(rtt_cycles)
            heapq.heappush(inflight, ret)
            return ret

        def _drain_p2(up_to: float) -> None:
            while ready_p2 and ready_p2[0][0] <= up_to:
                rt, nb, tid = heapq.heappop(ready_p2)
                last_r = rt
                for _ in range(nb):
                    last_r = _issue(rt)
                tile_end[tid] = max(tile_end.get(tid, 0.0), last_r)

        for tid, _wreq, bo, p1, p2 in windows:
            _drain_p2(bus_free)
            n_b = p1 if use_real else bo
            last_r = bus_free
            for _ in range(n_b):
                last_r = _issue(bus_free)
            tile_end[tid] = max(tile_end.get(tid, 0.0), last_r)
            if use_real and p2 > 0:
                heapq.heappush(ready_p2, (last_r, p2, tid))

        while ready_p2:
            rt, nb, tid = heapq.heappop(ready_p2)
            last_r = rt
            for _ in range(nb):
                last_r = _issue(rt)
            tile_end[tid] = max(tile_end.get(tid, 0.0), last_r)

        return math.ceil(max(tile_end.values())) if tile_end else 0

    oracle_cycles = _sim_nonblocking(False)
    rfcam_cycles = _sim_nonblocking(True)
    cycle_overhead = (rfcam_cycles - oracle_cycles) / max(1, oracle_cycles)

    return {
        "scene": "bicycle",
        "view_index": 0,
        "tiles": len({w[0] for w in windows}),
        "total_requests": total_requests,
        "refinement_queries": queries,
        "rf_cam_hit_rate": hits / max(1, queries),
        "exact_delta_k_accuracy": exact / max(1, hits),
        "one_shot_coverage_rate": oneshot / max(1, queries),
        "extra_refetch_rounds": extra_rounds,
        "extra_refetch_rounds_per_query": extra_rounds / max(1, queries),
        "layer_overfetch_overhead": (cons_layers - req_layers) / max(1, req_layers),
        "oracle_physical_bursts": oracle_bursts,
        "pass1_physical_bursts": pass1_bursts,
        "pass2_refetch_bursts": pass2_refetch_bursts,
        "rfcam_total_physical_bursts": rfcam_total_bursts,
        "physical_burst_overhead": burst_overhead,
        "oracle_nonblocking_cycles": oracle_cycles,
        "rfcam_nonblocking_cycles": rfcam_cycles,
        "nonblocking_cycle_overhead": cycle_overhead,
    }
