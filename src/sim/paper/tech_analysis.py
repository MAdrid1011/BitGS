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

from ..config import ARTIFACT_ROOT
from .common import (
    SCENES,
    data_path,
    geomean,
    index_views,
    read_csv,
    read_json,
    spearman_rho,
    stable_seed,
    write_csv,
)

COLOR_STREAMS = 3
VISIBILITY_STREAMS = 4
TECH1_METHODS = ("SizeGS", "Analytic-Bound", "Addr-Cache + Reactive", "DBL")
DBL_MICRO_STEPS = ("Reactive", "+RRM", "+RRM+RBG", "+RF-CAM")
CBR_STRATEGIES = ("FP32", "Uniform-Bit", "Diag-NoCPC", "CBR")
CBR_MICRO_STEPS = ("FP32", "+DPPA", "+CPC", "+GCU-Reconf")


@dataclass
class CamEntry:
    stream: int
    layer: int
    feature: int
    delta: int
    recent: bool = True


class RoundingFeatureCam:
    """Nearest thermometer-feature lookup with CLOCK replacement."""

    def __init__(self, entries: int) -> None:
        self.capacity = entries
        self.entries: list[CamEntry] = []
        self.clock_hand = 0

    def query(self, stream: int, layer: int, feature: int) -> int | None:
        selected = -1
        best_dist = 1 << 30
        best_delta = -1
        for idx, entry in enumerate(self.entries):
            if entry.stream != stream or entry.layer != layer:
                continue
            dist = abs(entry.feature - feature)
            if dist < best_dist or (dist == best_dist and entry.delta > best_delta):
                selected = idx
                best_dist = dist
                best_delta = entry.delta
        if selected < 0:
            return None
        self.entries[selected].recent = True
        return self.entries[selected].delta

    def update(self, stream: int, layer: int, feature: int, delta: int) -> None:
        for entry in self.entries:
            if (entry.stream, entry.layer, entry.feature) == (stream, layer, feature):
                entry.delta = max(entry.delta, delta)
                entry.recent = True
                return
        value = CamEntry(stream, layer, feature, delta)
        if len(self.entries) < self.capacity:
            self.entries.append(value)
            return
        while self.entries[self.clock_hand].recent:
            self.entries[self.clock_hand].recent = False
            self.clock_hand = (self.clock_hand + 1) % self.capacity
        self.entries[self.clock_hand] = value
        self.clock_hand = (self.clock_hand + 1) % self.capacity


@dataclass(frozen=True)
class ReplayConfig:
    group_size: int
    initial_bits: int
    refinement_bits: int
    shared_initial_bits: float
    shared_refinement_bits: float
    cam_entries: int
    rrm_entries: int
    burst_entries: int
    burst_bytes: int
    refinement_block_bytes: int
    blocks_per_burst: int
    refinement_layers: int

    @property
    def initial_read_bits(self) -> float:
        return self.initial_bits + self.shared_initial_bits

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
        shared_initial_bits=(
            int(layered["shared_base_bits"]) + int(layered["shared_exponent_bits"])
        )
        / group_size,
        shared_refinement_bits=int(layered["shared_exponent_bits"]) / group_size,
        cam_entries=int(dblu["rf_cam_entries"]),
        rrm_entries=int(dblu["request_merge_entries"]),
        burst_entries=int(dblu["burst_assembly_entries"]),
        burst_bytes=burst_bytes,
        refinement_block_bytes=refinement_block_bytes,
        blocks_per_burst=burst_bytes // refinement_block_bytes,
        refinement_layers=int(layered["refinement_layers"]),
    )


def _rounding_feature(color_layers: int, vis_layers: int, max_layers: int) -> int:
    terms = [2 ** (4 * l) for l in (color_layers, vis_layers) if l > 0]
    if not terms:
        return 0
    return min(4 * max_layers, math.ceil(math.log2(sum(terms))))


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
    max_layers = config.refinement_layers
    event_index = 0
    feature_hits = 0
    correct_predictions = 0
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
                stream = (
                    VISIBILITY_STREAMS + channel
                    if c_blk >= v_blk
                    else gaussian_id % VISIBILITY_STREAMS
                )
                feature = _rounding_feature(c_layers, v_layers, max_layers)
                analytic_layers = min(max_layers, math.ceil(feature / config.refinement_bits))
                prediction = cam.query(stream, 0, feature)
                prediction_queries += 1
                if prediction is None:
                    prediction = 1
                else:
                    feature_hits += 1
                    if prediction == required:
                        correct_predictions += 1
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
        "delta_k_prediction_accuracy": correct_predictions / feature_hits,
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
        "actual_average_bits": config.initial_read_bits
        + config.refinement_read_bits * actual_layer_sum / len(events),
        "analytic_average_bits": config.initial_read_bits
        + config.refinement_read_bits * analytic_layer_sum / len(events),
        "bitgs_average_bits": config.initial_read_bits
        + config.refinement_read_bits * bitgs_layer_sum / len(events),
    }


def _dram_cycles(bytes_read: float, hardware: dict[str, Any]) -> int:
    dram = hardware["dram"]
    burst_bytes = int(dram["burst_bytes"])
    bursts = math.ceil(bytes_read / burst_bytes)
    if bursts == 0:
        return 0
    return (
        math.ceil(bursts * burst_bytes * int(hardware["clock_hz"]) / int(dram["peak_read_bytes_per_second"]))
        + int(dram["cold_read_latency_cycles"])
    )


def _replay_stage4_task(
    item: tuple[tuple[str, int], list[tuple[int, int, int]], dict[str, str], ReplayConfig],
) -> tuple[tuple[str, int], dict[str, float | int]]:
    key, pair_rows, logical, config = item
    return key, _replay_stage4_view(key, pair_rows, logical, config)


def generate_fig11_dbl_analysis(
    evaluation: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Fig. 11(a,b): DBL strategy comparison and 4-step Stage-4 micro-ablation."""
    config = _load_replay_config(evaluation)
    hardware = evaluation["resolved_configuration"]["hardware"]

    # SizeGS profiles and DeGS traffic ratio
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
    tech1 = index_views(evaluation["per_view"]["asic_dynamic_loading"])

    tasks = [(key, pair_rows[key], logical[key], config) for key in sorted(logical)]
    workers = min(os.cpu_count() or 1, 8)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        replayed = dict(pool.map(_replay_stage4_task, tasks))

    # Fig. 11(a) strategy comparison
    strat_per_view: list[dict[str, Any]] = []
    micro_per_view: list[dict[str, Any]] = []
    for key in sorted(replayed):
        d = replayed[key]
        base_bytes = float(base[key]["dblu_logical_bytes"])
        formal_ratio = float(tech1[key]["dblu_logical_bytes"]) / base_bytes
        analytic_ratio = min(
            1.0,
            formal_ratio
            * float(d["analytic_average_bits"])
            / float(d["bitgs_average_bits"])
            * float(d["analytic_bursts"])
            / float(d["rbg_bursts"]),
        )
        reactive_ratio = (
            formal_ratio
            * float(d["actual_average_bits"])
            / float(d["bitgs_average_bits"])
            * float(d["address_cache_bursts"])
            / float(d["rbg_bursts"])
        )
        rrm_ratio = (
            formal_ratio
            * float(d["actual_average_bits"])
            / float(d["bitgs_average_bits"])
            * float(d["rrm_only_bursts"])
            / float(d["rbg_bursts"])
        )
        method_vals = {
            "SizeGS": (sizegs_bits[key[0]], sizegs_traffic[key]),
            "Analytic-Bound": (float(d["analytic_average_bits"]), analytic_ratio),
            "Addr-Cache + Reactive": (float(d["actual_average_bits"]), reactive_ratio),
            "DBL": (float(d["bitgs_average_bits"]), formal_ratio),
        }
        for method in TECH1_METHODS:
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

        # Fig. 11(b) 4-step micro-ablation
        step_ratios = {
            "Reactive": reactive_ratio,
            "+RRM": rrm_ratio,
            "+RRM+RBG": analytic_ratio,
            "+RF-CAM": formal_ratio,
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
            for step in DBL_MICRO_STEPS
        }
        for step in DBL_MICRO_STEPS:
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
    for method in TECH1_METHODS:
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
        for step in DBL_MICRO_STEPS:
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

    write_csv(output_dir / "fig11a_dbl_strategy_per_scene.csv", strat_per_scene)
    write_csv(output_dir / "fig11b_dbl_microablation_per_scene.csv", micro_per_scene)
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


def generate_fig12_dbl_worst_case(
    evaluation: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Fig. 12: All-138-view +DBL single-frame speedup distribution & worst-case breakdown."""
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

    write_csv(output_dir / "fig12_dbl_view_ranking.csv", ranking)
    write_csv(output_dir / "fig12_dbl_worst_case_breakdown.csv", breakdown)
    return {"worst": worst, "ranking": ranking, "breakdown": breakdown}


def _diagonal_prefix_blocks(round_count: int, digits: int) -> int:
    return sum(min(d + 1, 2 * digits - 1 - d, digits) for d in range(round_count))


def generate_fig13_and_fig14_cbr(
    evaluation: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Fig. 13 (CBR strategy + hardware micro-ablation) and Fig. 14 (CBR worst case + Spearman)."""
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

    fig13_views: list[dict[str, Any]] = []
    fig14_ranking: list[dict[str, Any]] = []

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

        # Fig. 13(a) strategy comparison under DBL-enabled iso-64-slot envelope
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
            fig13_views.append(
                {
                    "panel": "strategy",
                    "configuration": s,
                    "scene": key[0],
                    "view_index": key[1],
                    "effective_4x4_blocks": strat_useful[s],
                    "issued_4x4_block_slots": strat_work[s],
                    "s5_cycles": strat_cyc[s],
                    "fixed_channel_slot_utilization": fixed_util if s == "Diag-NoCPC" else "",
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
        m_prod = {s: math.ceil(m_work[s] / (m_dppas[s] * multipliers)) for s in CBR_MICRO_STEPS}
        m_cyc = {
            "FP32": int(dyn_v[key]["cbru_cycles"]),
            "+DPPA": max(m_prod["+DPPA"], m_gcu["+DPPA"], m_chk["+DPPA"]),
            "+CPC": max(m_prod["+CPC"], m_gcu["+CPC"], m_chk["+CPC"]),
            "+GCU-Reconf": int(bitgs_v[key]["cbru_cycles"]),
        }
        for s in CBR_MICRO_STEPS:
            fig13_views.append(
                {
                    "panel": "micro_ablation",
                    "configuration": s,
                    "scene": key[0],
                    "view_index": key[1],
                    "effective_4x4_blocks": m_useful[s],
                    "issued_4x4_block_slots": m_work[s],
                    "s5_cycles": m_cyc[s],
                    "fixed_channel_slot_utilization": fixed_util if s == "+DPPA" else "",
                    "average_channel_diagonal_spread": spread_avg,
                }
            )

        fig14_ranking.append(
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

    fig13_per_scene: list[dict[str, Any]] = []
    for panel, configs in (("strategy", CBR_STRATEGIES), ("micro_ablation", CBR_MICRO_STEPS)):
        for scene in SCENES:
            srows = [r for r in fig13_views if r["panel"] == panel and r["scene"] == scene]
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
                fig13_per_scene.append(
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
                        "average_channel_diagonal_spread": sum(
                            float(r["average_channel_diagonal_spread"])
                            * int(logical[(scene, int(r["view_index"]))]["hit_contributions"])
                            for r in rows
                        )
                        / hits,
                    }
                )

    fig14_ranking.sort(
        key=lambda r: (float(r["cbr_marginal_single_frame_speedup"]), float(r["cbr_marginal_s5_speedup"]), r["scene"], int(r["view_index"]))
    )
    for idx, row in enumerate(fig14_ranking, start=1):
        row["rank_from_worst"] = idx

    worst = fig14_ranking[0]
    wkey = (str(worst["scene"]), int(worst["view_index"]))
    base_lat = int(base_v[wkey]["latency_cycles"])
    fig14_breakdown: list[dict[str, Any]] = []
    for vname, vmap in (("Base", base_v), ("+DBL", dyn_v), ("BitGS", bitgs_v)):
        row = vmap[wkey]
        lat = int(row["latency_cycles"])
        for mod in ("ppu", "qisu", "dblu", "cbru"):
            cyc = int(row[f"{mod}_cycles"])
            fig14_breakdown.append(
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
            [float(r["cbr_marginal_single_frame_speedup"]) for r in fig14_ranking],
            [float(r["cbr_average_4x4_blocks_per_channel"]) for r in fig14_ranking],
        ),
        "speedup_vs_reuse_retention": spearman_rho(
            [float(r["cbr_marginal_single_frame_speedup"]) for r in fig14_ranking],
            [float(r["partial_product_reuse_ratio"]) for r in fig14_ranking],
        ),
        "speedup_vs_rgb_diagonal_spread": spearman_rho(
            [float(r["cbr_marginal_single_frame_speedup"]) for r in fig14_ranking],
            [float(r["average_channel_diagonal_spread"]) for r in fig14_ranking],
        ),
    }

    write_csv(output_dir / "fig13_cbr_analysis_per_scene.csv", fig13_per_scene)
    write_csv(output_dir / "fig14_cbr_view_ranking.csv", fig14_ranking)
    write_csv(output_dir / "fig14_cbr_worst_case_breakdown.csv", fig14_breakdown)
    return {
        "fig13_per_scene": fig13_per_scene,
        "fig14_worst": worst,
        "fig14_ranking": fig14_ranking,
        "fig14_spearman": spearman,
    }
