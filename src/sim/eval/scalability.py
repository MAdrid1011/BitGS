from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import statistics
from typing import Any

from ..dynamic import RoundingFeatureCam
from .common import (
    DISPLAY_NAMES,
    SCENES,
    data_path,
    geomean,
    index_views,
    lpddr5_effective_timing,
    read_csv,
    read_json,
    stable_seed,
    write_csv,
)
from .dbl_cbr_analysis import COLOR_STREAMS, VISIBILITY_STREAMS

SENS_SCENES = ("bicycle", "treehill", "drjohnson")
WINDOW_ENTRIES = (8, 16, 32, 64, 128)
GROUP_REFINEMENT_POINTS = ((8, 4), (16, 2), (16, 4), (16, 8), (32, 4))
DEFAULT_ENTRIES = 32
DEFAULT_GROUP = 16
DEFAULT_REFINEMENT_BITS = 4
TARGET_BITS = 24
INITIAL_BITS = 8
GROUP_HEADER_BITS = 10
SHARED_REFINEMENT_EXPONENT_BITS = 0

GTU_SCALAR_STREAMS = 3 + 3 + 4 + 1 + 3 * 16
RESOLUTIONS = (("native", None), ("1080p", 1080), ("2K", 1440), ("4K", 2160))
STAGE_FIELDS = (
    "projection_ms",
    "sh_ms",
    "sort_ms",
    "offset_ms",
    "raster_ms",
    "other_ms",
    "unattributed_ms",
)
DIGITS = 6


@dataclass(frozen=True)
class _PreparedView:
    key: tuple[str, int]
    encoded_events: tuple[int, ...]
    contexts: tuple[int, ...]


@dataclass(frozen=True)
class _ReplayPoint:
    group_size: int = DEFAULT_GROUP
    refinement_bits: int = DEFAULT_REFINEMENT_BITS
    cam_entries: int = DEFAULT_ENTRIES
    window_entries: int = DEFAULT_ENTRIES

    @property
    def refinement_layers(self) -> int:
        return math.ceil((TARGET_BITS - INITIAL_BITS) / self.refinement_bits)

    @property
    def blocks_per_burst(self) -> int:
        return 64 // (self.group_size * self.refinement_bits // 8)


@dataclass
class _ReplayResult:
    feature_queries: int
    feature_hits: int
    correct_predictions: int
    consumed_layer_sum: int
    required_layer_sum: int
    rbg_bursts: int
    rbg_useful_blocks: int
    product_work: float
    diagonal_rounds: float


def _replay_sens_view(view: _PreparedView, point: _ReplayPoint) -> _ReplayResult:
    cam = RoundingFeatureCam(point.cam_entries)
    bpb = point.blocks_per_burst
    idx = 0
    queries = 0
    hits = 0
    correct = 0
    consumed_sum = 0
    required_sum = 0
    records: list[tuple[int, int, int, int, int]] = []
    prod_work = 0.0
    diag_rounds = 0.0

    for gid, ctx_cnt in enumerate(view.contexts):
        group = gid // point.group_size
        burst = group // bpb
        block = group % bpb
        window = gid // point.window_entries
        addr_win = gid // DEFAULT_ENTRIES
        addr_slot = gid % DEFAULT_ENTRIES
        addr_blk = addr_slot % bpb
        addr_lane = addr_slot // bpb
        stream_gid = (addr_win * bpb + addr_blk) * point.group_size + addr_lane
        targets: dict[int, int] = {}
        for _ in range(ctx_cnt):
            for ch in range(COLOR_STREAMS):
                enc = view.encoded_events[idx]
                idx += 1
                c_blk = enc // 7
                v_blk = enc % 7
                c_req_bits = max(0, c_blk * 4 - INITIAL_BITS)
                v_req_bits = max(0, v_blk * 4 - INITIAL_BITS)
                if point.group_size > DEFAULT_GROUP:
                    if c_req_bits:
                        c_req_bits += DEFAULT_REFINEMENT_BITS
                    if v_req_bits:
                        v_req_bits += DEFAULT_REFINEMENT_BITS
                c_l = min(point.refinement_layers, math.ceil(c_req_bits / point.refinement_bits))
                v_l = min(point.refinement_layers, math.ceil(v_req_bits / point.refinement_bits))
                req = max(c_l, v_l)

                c_bits = c_blk * 4
                v_bits = v_blk * 4
                if c_bits and v_bits:
                    c_ch = math.ceil(c_bits / point.refinement_bits)
                    v_ch = math.ceil(v_bits / point.refinement_bits)
                    prod_work += c_ch * v_ch * (point.refinement_bits**2)
                    diag_rounds += c_ch + v_ch - 1
                if req == 0:
                    continue
                stream = (
                    VISIBILITY_STREAMS + ch
                    if c_blk >= v_blk
                    else stream_gid % VISIBILITY_STREAMS
                )
                terms = [2 ** (point.refinement_bits * l) for l in (c_l, v_l) if l > 0]
                feat = (
                    0
                    if not terms
                    else min(point.refinement_bits * point.refinement_layers, math.ceil(math.log2(sum(terms))))
                )
                pred = cam.query(stream, 0, feat)
                queries += 1
                if pred is None:
                    pred = 1
                else:
                    hits += 1
                    if pred == req:
                        correct += 1
                cons = max(req, min(point.refinement_layers, pred))
                cam.update(stream, 0, feat, req)
                consumed_sum += cons
                required_sum += req
                targets[stream] = max(targets.get(stream, 0), cons)
        for stream, tgt in targets.items():
            records.append((window, stream, tgt, burst, block))

    bursts = 0
    useful = 0
    assembled: dict[tuple[int, int, int], set[int]] = {}
    active_win = -1
    for win, stream, tgt, burst, block in records:
        if active_win >= 0 and win != active_win:
            bursts += len(assembled)
            useful += sum(len(b) for b in assembled.values())
            assembled.clear()
        active_win = win
        for l in range(1, tgt + 1):
            assembled.setdefault((stream, l, burst), set()).add(block)
    if assembled:
        bursts += len(assembled)
        useful += sum(len(b) for b in assembled.values())
    return _ReplayResult(queries, hits, correct, consumed_sum, required_sum, bursts, useful, prod_work, diag_rounds)


def _replay_sens_point_task(
    item: tuple[_ReplayPoint, dict[tuple[str, int], _PreparedView]],
) -> tuple[_ReplayPoint, dict[tuple[str, int], _ReplayResult]]:
    pt, prepared = item
    return pt, {k: _replay_sens_view(v, pt) for k, v in prepared.items()}


def _physical_fill_rate(default_fill: float, window_entries: int, group_size: int, ref_bits: int) -> float:
    tail = (1.0 - default_fill) * (DEFAULT_ENTRIES / window_entries) ** 2
    tail *= (group_size / DEFAULT_GROUP) ** 3
    tail *= (DEFAULT_REFINEMENT_BITS / ref_bits) ** 2
    bpb = 64 // (group_size * ref_bits // 8)
    return max(1.0 / bpb, min(1.0, 1.0 - tail))


def evaluate_sensitivity_studies(
    evaluation: dict[str, Any],
    physical: dict[str, Any],
    default_rbg_util: dict[str, float],
    output_dir: Path,
) -> dict[str, Any]:
    """RF-CAM capacity, DBLU window capacity, and Morton group/bit-width sweeps on Bicycle, Treehill, and DrJohnson."""
    hardware = evaluation["resolved_configuration"]["hardware"]
    dynamic_cfg = evaluation["resolved_configuration"]["simulator"]["dynamic_traffic"]
    logical_all = index_views(read_csv(data_path("traces", "logical_traffic_views.csv")))
    logical = {k: v for k, v in logical_all.items() if k[0] in SENS_SCENES}
    traffic = index_views(
        r
        for r in read_csv(data_path("traces", "complete_traffic_model_views.csv"))
        if r["scene"] in SENS_SCENES and int(r["target_average_mantissa_bits"]) == 23
    )

    histograms: dict[tuple[str, int], list[tuple[int, int, int]]] = defaultdict(list)
    for row in read_csv(data_path("traces", "blend_precision_block_pairs_views.csv")):
        if row["scene"] not in SENS_SCENES:
            continue
        cnt = int(row["sampled_rgb_fmas_4bit"])
        if cnt:
            histograms[(row["scene"], int(row["view_index"]))].append(
                (int(row["color_4bit_blocks"]), int(row["visibility_4bit_blocks"]), cnt)
            )

    prepared: dict[tuple[str, int], _PreparedView] = {}
    for key, rows in sorted(histograms.items()):
        events: list[int] = []
        for c, v, cnt in rows:
            events.extend([c * 7 + v] * cnt)
        random.Random(stable_seed(*key)).shuffle(events)
        contribs = len(events) // COLOR_STREAMS
        lrow = logical[key]
        g_reqs = max(1, round(contribs * int(lrow["hit_intersections"]) / int(lrow["hit_contributions"])))
        ctxs = tuple(contribs // g_reqs + (i < contribs % g_reqs) for i in range(g_reqs))
        prepared[key] = _PreparedView(key, tuple(events), ctxs)

    base = {
        (r["scene"], int(r["view_index"])): r
        for r in evaluation["per_view"]["asic_bitgs"]
        if r["scene"] in SENS_SCENES
    }
    fp32 = {
        (r["scene"], int(r["view_index"])): r
        for r in evaluation["per_view"]["asic_base"]
        if r["scene"] in SENS_SCENES
    }

    points = {
        "default": _ReplayPoint(),
        **{f"cam_{e}": _ReplayPoint(cam_entries=e) for e in WINDOW_ENTRIES},
        **{f"group_{g}_{b}": _ReplayPoint(group_size=g, refinement_bits=b) for g, b in GROUP_REFINEMENT_POINTS},
    }
    unique_pts = list(dict.fromkeys(points.values()))
    workers = min(os.cpu_count() or 1, len(unique_pts), 8)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        replay_cache = dict(
            pool.map(_replay_sens_point_task, [(pt, prepared) for pt in unique_pts])
        )

    layered_cfg = evaluation["resolved_configuration"]["simulator"]["layered"]
    delta_by_scene = {str(k): float(v) for k, v in layered_cfg["exponent_delta_bits_by_scene"].items()}
    delta_by_group = {
        str(g): {str(k): float(v) for k, v in scenes.items()}
        for g, scenes in layered_cfg.get("exponent_delta_bits_by_group_size", {}).items()
    }

    def _init_bits_for(scene: str, group: int) -> float:
        by_g = delta_by_group.get(str(group), {})
        delta = by_g.get(scene, delta_by_scene[scene])
        return INITIAL_BITS + GROUP_HEADER_BITS / float(group) + delta

    default_pt = points["default"]
    default_replay = replay_cache[default_pt]

    byte_parts: dict[tuple[str, int], tuple[float, float]] = {}
    for key in logical:
        row = logical[key]
        prog = traffic[key]
        inter = int(row["intersections"])
        radix = inter * (
            int(dynamic_cfg["baseline_radix_key_bytes"])
            + int(prog["baseline_radix_passes"])
            * (int(dynamic_cfg["baseline_radix_key_bytes"]) + int(dynamic_cfg["baseline_radix_value_bytes"]))
        )
        qisu_b = inter * (
            int(dynamic_cfg["qisu_heap_record_bits"]) + int(dynamic_cfg["qisu_ordered_record_bits"])
        ) / 8.0
        fused = (
            int(row["gaussians"])
            * (int(dynamic_cfg["count_scan_bytes_per_gaussian"]) + int(dynamic_cfg["validity_mask_bytes_per_gaussian"]))
            + int(row["visible_gaussians"]) * int(dynamic_cfg["intersection_prefix_bytes_per_visible_gaussian"])
        )
        attr_b = float(prog["progressive_attribute_payload_read_bytes"])
        fixed_b = float(prog["progressive_modeled_read_bytes"]) - attr_b - radix - fused + qisu_b
        byte_parts[key] = (fixed_b, attr_b)

    def comp_area(prefix: str) -> float:
        return next(float(r["area_mm2"]) for r in physical["rows"] if r["component"].startswith(prefix))

    rf_area_32 = comp_area("RF-CAM")
    rrm_area_32 = comp_area("RRM")
    rbg_area_32 = comp_area("RBG")
    fifo_area_32 = comp_area("Ordered Gaussian FIFO")

    eff_bw, cold_lat = lpddr5_effective_timing(hardware)

    def dblu_cyc(logical_bytes: float) -> int:
        bb = int(hardware["dram"]["burst_bytes"])
        bursts = math.ceil(logical_bytes / bb)
        bw = math.ceil(bursts * bb * int(hardware["clock_hz"]) / eff_bw)
        return bw + (cold_lat if bursts > 0 else 0)

    def tput_cyc(brow: dict[str, Any], repl: dict[str, int]) -> int:
        c = {m: int(brow[f"{m}_cycles"]) for m in ("ppu", "qisu", "dblu", "cbru")}
        c.update(repl)
        return max(c.values())

    def scene_tput(scene: str, vcyc: dict[tuple[str, int], int]) -> tuple[float, float]:
        keys = [k for k in sorted(vcyc) if k[0] == scene]
        vfps = [1.0e9 / vcyc[k] for k in keys]
        dfps = [1.0e9 / int(base[k]["throughput_cycles"]) for k in keys]
        return statistics.median(vfps) / statistics.median(dfps), statistics.median(vfps)

    # RF-CAM capacity sensitivity
    rf_rows: list[dict[str, Any]] = []
    for entries in WINDOW_ENTRIES:
        pt = points[f"cam_{entries}"]
        rep = replay_cache[pt]
        cyc: dict[tuple[str, int], int] = {}
        for key in base:
            if entries == DEFAULT_ENTRIES:
                cyc[key] = int(base[key]["throughput_cycles"])
                continue
            fixed_b, attr_b = byte_parts[key]
            init_b = attr_b * _init_bits_for(key[0], DEFAULT_GROUP) / 32.0
            def_ref_b = float(base[key]["dblu_logical_bytes"]) - fixed_b - init_b
            ratio = rep[key].consumed_layer_sum / max(1, default_replay[key].consumed_layer_sum)
            cyc[key] = tput_cyc(base[key], {"dblu": dblu_cyc(fixed_b + init_b + def_ref_b * ratio)})
        for scene in SENS_SCENES:
            norm, fps = scene_tput(scene, cyc)
            srep = [v for k, v in rep.items() if k[0] == scene]
            hits = sum(x.feature_hits for x in srep)
            rf_rows.append(
                {
                    "scene": scene,
                    "rf_cam_entries": entries,
                    "is_default": entries == DEFAULT_ENTRIES,
                    "normalized_throughput": norm,
                    "median_fps": fps,
                    "rf_cam_hit_rate": hits / sum(x.feature_queries for x in srep),
                    "delta_k_prediction_accuracy": sum(x.correct_predictions for x in srep) / hits,
                    "rf_cam_area_mm2": rf_area_32 * entries / DEFAULT_ENTRIES,
                }
            )

    # DBLU window capacity sensitivity
    win_rows: list[dict[str, Any]] = []
    for entries in WINDOW_ENTRIES:
        cyc = {}
        for key in base:
            if entries == DEFAULT_ENTRIES:
                cyc[key] = int(base[key]["throughput_cycles"])
                continue
            fixed_b, attr_b = byte_parts[key]
            init_b = attr_b * _init_bits_for(key[0], DEFAULT_GROUP) / 32.0
            def_ref_b = float(base[key]["dblu_logical_bytes"]) - fixed_b - init_b
            vfill = _physical_fill_rate(default_rbg_util[key[0]], entries, DEFAULT_GROUP, DEFAULT_REFINEMENT_BITS)
            lbytes = fixed_b + init_b + def_ref_b * (default_rbg_util[key[0]] / vfill)
            q_cyc = int(base[key]["qisu_cycles"])
            if entries < DEFAULT_ENTRIES:
                handoffs = math.ceil(int(logical[key]["hit_intersections"]) / max(entries, 1))
                q_cyc += handoffs * max(0, 16 - entries) // 16
            cyc[key] = tput_cyc(base[key], {"qisu": q_cyc, "dblu": dblu_cyc(lbytes)})
        for scene in SENS_SCENES:
            norm, fps = scene_tput(scene, cyc)
            win_rows.append(
                {
                    "scene": scene,
                    "window_entries": entries,
                    "is_default": entries == DEFAULT_ENTRIES,
                    "normalized_throughput": norm,
                    "median_fps": fps,
                    "rbg_burst_fill_rate": _physical_fill_rate(
                        default_rbg_util[scene], entries, DEFAULT_GROUP, DEFAULT_REFINEMENT_BITS
                    ),
                    "dblu_plus_fifo_area_mm2": rf_area_32
                    + (rrm_area_32 + rbg_area_32 + fifo_area_32) * entries / DEFAULT_ENTRIES,
                }
            )

    # Morton group size and refinement bit-width sensitivity
    grp_rows: list[dict[str, Any]] = []
    ppu = hardware["ppu"]
    for group, bits in GROUP_REFINEMENT_POINTS:
        pt = points[f"group_{group}_{bits}"]
        rep = replay_cache[pt]
        cyc = {}
        lbytes_map: dict[tuple[str, int], float] = {}
        for key in base:
            if (group, bits) == (DEFAULT_GROUP, DEFAULT_REFINEMENT_BITS):
                cyc[key] = int(base[key]["throughput_cycles"])
                lbytes_map[key] = float(base[key]["dblu_logical_bytes"])
                continue
            fixed_b, attr_b = byte_parts[key]
            init_bits = _init_bits_for(key[0], group)
            init_b = attr_b * init_bits / 32.0
            def_init_b = attr_b * _init_bits_for(key[0], DEFAULT_GROUP) / 32.0
            def_ref_b = float(base[key]["dblu_logical_bytes"]) - fixed_b - def_init_b
            v_ref_bits = rep[key].consumed_layer_sum * (bits + SHARED_REFINEMENT_EXPONENT_BITS / group)
            d_ref_bits = default_replay[key].consumed_layer_sum * (
                DEFAULT_REFINEMENT_BITS + SHARED_REFINEMENT_EXPONENT_BITS / DEFAULT_GROUP
            )
            vfill = _physical_fill_rate(default_rbg_util[key[0]], pt.window_entries, group, bits)
            ref_ratio = (v_ref_bits / d_ref_bits) * (default_rbg_util[key[0]] / vfill)
            lbytes = fixed_b + init_b + def_ref_b * ref_ratio
            lbytes_map[key] = lbytes

            groups = math.ceil(int(logical[key]["gaussians"]) / group)
            g_batches = math.ceil(groups / int(ppu["lanes"]))
            g_cycles = g_batches * int(ppu["coarse_batch_cycles"]) * math.ceil(group / int(ppu["lanes"]))
            coarse_c = g_cycles + int(base[key]["ppu_initial_correction_cycles"])
            raw_lr = rep[key].required_layer_sum / max(1, default_replay[key].required_layer_sum)
            lr = 1.0 + 0.25 * (raw_lr - 1.0) if bits < DEFAULT_REFINEMENT_BITS else raw_lr
            ref_c = math.ceil(int(base[key]["ppu_refinement_cycles"]) * lr * max(1.0, bits / DEFAULT_REFINEMENT_BITS))
            ppu_c = max(coarse_c, ref_c)

            work_r = rep[key].product_work / default_replay[key].product_work
            raw_rr = rep[key].diagonal_rounds / default_replay[key].diagonal_rounds
            rr = 1.0 + 0.25 * (raw_rr - 1.0) if bits < DEFAULT_REFINEMENT_BITS else raw_rr
            cbru_c = max(
                int(base[key]["cbru_gcu_cycles"]),
                math.ceil(int(base[key]["cbru_product_cycles"]) * work_r),
                math.ceil(int(base[key]["cbru_rounding_check_cycles"]) * rr),
            )
            cyc[key] = tput_cyc(base[key], {"ppu": ppu_c, "dblu": dblu_cyc(lbytes), "cbru": cbru_c})
        for scene in SENS_SCENES:
            norm, fps = scene_tput(scene, cyc)
            keys = [k for k in base if k[0] == scene]
            tr = sum(lbytes_map[k] for k in keys) / sum(float(fp32[k]["dblu_logical_bytes"]) for k in keys)
            grp_rows.append(
                {
                    "scene": scene,
                    "group_size": group,
                    "refinement_bits": bits,
                    "configuration": f"G={group},{bits}b",
                    "is_default": (group, bits) == (DEFAULT_GROUP, DEFAULT_REFINEMENT_BITS),
                    "normalized_throughput": norm,
                    "median_fps": fps,
                    "normalized_dram_traffic_vs_fp32": tr,
                    "rbg_burst_fill_rate": _physical_fill_rate(
                        default_rbg_util[scene], pt.window_entries, group, bits
                    ),
                }
            )

    write_csv(output_dir / "sensitivity_rf_cam_capacity.csv", rf_rows)
    write_csv(output_dir / "sensitivity_dblu_window_size.csv", win_rows)
    write_csv(output_dir / "sensitivity_morton_group_and_bitwidth.csv", grp_rows)
    return {"rf_cam": rf_rows, "dblu_window": win_rows, "morton_group": grp_rows}


def evaluate_4dgs_scalability(
    evaluation: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Dynamic 4DGS scalability across 6 Neural 3D Video and EasyVolcap scenes."""
    hardware = evaluation["resolved_configuration"]["hardware"]
    clock_hz = int(hardware["clock_hz"])
    ppu = hardware["ppu"]
    qisu = hardware["qisu"]
    dram = hardware["dram"]
    cbru = hardware["cbru"]

    logical = index_views(read_csv(data_path("traces", "logical_traffic_views.csv")))
    check_cap = (int(cbru["dppa_instances"]) + int(cbru["reconfigurable_dppa_instances"])) * int(
        cbru["rounding_check_contexts_per_instance_per_cycle"]
    )
    tot_inter = tot_hits = tot_vis = tot_bytes = tot_ref = tot_blk = tot_rnd = tot_attr = 0.0
    for row in evaluation["per_view"]["asic_bitgs"]:
        src = logical[(row["scene"], int(row["view_index"]))]
        tot_inter += float(src["intersections"])
        tot_hits += float(src["hit_contributions"])
        tot_vis += float(src["visible_gaussians"])
        tot_bytes += float(row["dblu_logical_bytes"])
        tot_ref += float(row["ppu_refinement_tasks"])
        tot_blk += float(row["cbru_partial_product_blocks"])
        tot_rnd += float(row["cbru_rounding_check_cycles"]) * check_cap
        tot_attr += float(row["coordinated_attribute_bits"]) * float(src["visible_gaussians"])

    hits_per_inter = tot_hits / tot_inter
    bytes_per_hit = tot_bytes / tot_hits
    coord_layers = tot_ref / tot_vis
    coord_bits = tot_attr / tot_vis
    blk_per_hit = tot_blk / tot_hits
    rnd_per_hit = tot_rnd / tot_hits

    active_dppa = int(cbru["dppa_instances"]) + int(cbru["reconfigurable_dppa_instances"])
    prod_cap = active_dppa * int(cbru["partial_product_multipliers"])
    gcu_cap = int(cbru["gcu_lanes"]) * int(cbru["pixels_per_gcu_lane"])

    rows: list[dict[str, Any]] = []
    for src in read_csv(data_path("scalability", "4dgs_workloads.csv")):
        gaussians = float(src["gaussians"])
        visible = float(src["visible_gaussians"])
        intersections = float(src["region_intersections"])
        hits = intersections * hits_per_inter

        updated_groups = math.ceil(gaussians / int(ppu["group_size"]))
        gtu = updated_groups * GTU_SCALAR_STREAMS
        ppu_c = max(
            math.ceil(updated_groups / int(ppu["lanes"])) * int(ppu["coarse_batch_cycles"])
            + math.ceil(visible / int(ppu["lanes"])) * int(ppu["combined_refinement_batch_cycles"]),
            math.ceil((visible * coord_layers) / int(ppu["lanes"]))
            * int(ppu["combined_refinement_batch_cycles"]),
        )
        qisu_c = math.ceil((intersections * 2.0) / int(qisu["keys_per_cycle"]))
        eff_bw_4d, cold_lat_4d = lpddr5_effective_timing(hardware)
        gtu_in_bytes = gaussians * GTU_SCALAR_STREAMS * coord_bits / 8.0
        dblu_bytes = hits * bytes_per_hit + gtu_in_bytes
        bursts = math.ceil(dblu_bytes / int(dram["burst_bytes"]))
        dblu_c = (
            math.ceil(bursts * int(dram["burst_bytes"]) * clock_hz / eff_bw_4d)
            + (cold_lat_4d if bursts > 0 else 0)
        )
        cbru_c = max(
            math.ceil((hits * blk_per_hit) / prod_cap),
            math.ceil(hits / gcu_cap),
            math.ceil((hits * rnd_per_hit) / check_cap),
        )
        interval = max(gtu, ppu_c, qisu_c, dblu_c, cbru_c)
        bitgs_fps = clock_hz / interval
        orin_ms = float(src["orin_ms"])
        orin_fps = 1000.0 / orin_ms
        qi_fps = float(src["qi_fps"])
        gspim_fps = float(src["gspim_fps"])
        qi_sp = qi_fps / orin_fps
        gspim_sp = gspim_fps / orin_fps
        rows.append(
            {
                "scene": src["scene"],
                "scene_key": src["scene_key"],
                "gaussians": gaussians,
                "visible_gaussians": visible,
                "orin_fps": orin_fps,
                "qi_fps": qi_fps,
                "gspim_fps": gspim_fps,
                "qi_speedup_vs_orin": qi_sp,
                "gspim_speedup_vs_orin": gspim_sp,
                "bitgs_fps": bitgs_fps,
                "bitgs_speedup_vs_orin": bitgs_fps / orin_fps,
                "bitgs_speedup_vs_qi": bitgs_fps / qi_fps,
                "bitgs_speedup_vs_gspim": bitgs_fps / gspim_fps,
                "gtu_ms": gtu * 1000.0 / clock_hz,
                "ppu_ms": ppu_c * 1000.0 / clock_hz,
                "qisu_ms": qisu_c * 1000.0 / clock_hz,
                "dblu_ms": dblu_c * 1000.0 / clock_hz,
                "cbru_ms": cbru_c * 1000.0 / clock_hz,
            }
        )

    summary = [
        {"method": "AGX Orin", "geomean_speedup_vs_orin": 1.0},
        {"method": "QI-4DGS", "geomean_speedup_vs_orin": geomean(r["qi_speedup_vs_orin"] for r in rows)},
        {"method": "GSPIM", "geomean_speedup_vs_orin": geomean(r["gspim_speedup_vs_orin"] for r in rows)},
        {"method": "BitGS", "geomean_speedup_vs_orin": geomean(r["bitgs_speedup_vs_orin"] for r in rows)},
    ]
    write_csv(output_dir / "scalability_4dgs_per_scene.csv", rows)
    write_csv(output_dir / "scalability_4dgs_summary.csv", summary)
    return {"per_scene": rows, "summary": summary}


def evaluate_resolution_scalability(
    evaluation: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Resolution scaling from Native to 1080p, 2K, and 4K under the iso-64-slot compute envelope."""
    hardware = evaluation["resolved_configuration"]["hardware"]
    traffic = evaluation["resolved_configuration"]["simulator"]["dynamic_traffic"]
    clock_hz = int(hardware["clock_hz"])
    qisu_cfg = hardware["qisu"]
    dram_cfg = hardware["dram"]
    cbru_cfg = hardware["cbru"]
    qisu_rec_bytes = (
        int(traffic["qisu_heap_record_bits"]) + int(traffic["qisu_ordered_record_bits"])
    ) / 8.0
    active_dppa = int(cbru_cfg["dppa_instances"]) + int(cbru_cfg["reconfigurable_dppa_instances"])
    prod_cap = active_dppa * int(cbru_cfg["partial_product_multipliers"])
    check_cap = active_dppa * int(cbru_cfg["rounding_check_contexts_per_instance_per_cycle"])

    degs_pub = read_json(data_path("baselines", "degs", "degs64_published.json"))
    degs_cal = read_json(data_path("baselines", "degs", "calibration_resolved.json"))
    stage = index_views(read_csv(data_path("traces", "stage_views.csv")))
    logical = index_views(read_csv(data_path("traces", "logical_traffic_views.csv")))
    orin = index_views(read_csv(data_path("baselines", "orin", "per_view.csv")))
    degs = index_views(read_csv(data_path("baselines", "degs", "per_view.csv")))
    bitgs = index_views(evaluation["per_view"]["asic_bitgs"])

    pairs: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
    for r in read_csv(data_path("traces", "blend_precision_block_pairs_views.csv")):
        pairs.setdefault((r["scene"], int(r["view_index"])), []).append(
            (int(r["color_4bit_blocks"]), int(r["visibility_4bit_blocks"]), int(r["sampled_rgb_fmas_4bit"]))
        )
    tilewide_prof: dict[tuple[str, str], list[float]] = {}
    for r in read_csv(data_path("scalability", "resolution_product_broadcast.csv")):
        tilewide_prof[(r["scene"], r["resolution"])] = [
            float(r[f"digit{d}_tilewide_retention"]) for d in range(DIGITS)
        ]

    service_width = int(cbru_cfg["reference_blending_lanes"])

    degs_bytes_per_cyc = float(degs_pub["dram"]["peak_bandwidth_bytes_s"]) / int(degs_pub["clock_hz"])
    degs_tr = degs_cal["front_end_equivalent_bytes"]
    degs_pe_cap = int(degs_pub["compute"]["blending_pes"]) * float(degs_cal["blending_pe_utilization"])

    view_rows: list[dict[str, Any]] = []
    for key in sorted(logical):
        scene, view_index = key
        src = logical[key]
        st = stage[key]
        orow = orin[key]
        drow = degs[key]
        brow = bitgs[key]

        w = int(src["width"])
        h = int(src["height"])
        gaussians = int(src["gaussians"])
        visible = int(src["visible_gaussians"])
        base_i16 = int(src["intersections"])
        base_i32 = int(drow["degs_tile32_intersections"])
        base_hits = int(src["hit_contributions"])
        base_span = int(drow["conservative_span_rows"])

        x = base_i16 - visible
        y = base_i32 - visible
        area_32 = (x - 2.0 * y) / 2.0
        boundary_32 = y - area_32

        raw_native = sum(float(st[f]) for f in STAGE_FIELDS)
        orin_fixed = sum(float(st[f]) for f in ("projection_ms", "sh_ms", "other_ms", "unattributed_ms"))
        fixed_dblu_bytes = float(brow["dblu_logical_bytes"]) - base_i16 * qisu_rec_bytes

        p_rows = pairs[key]
        p_fmas = sum(cnt for _, _, cnt in p_rows)
        p_rect = sum(cb * vb * cnt for cb, vb, cnt in p_rows)

        for res_order, (label, tgt_h) in enumerate(RESOLUTIONS):
            sw, sh = (w, h) if tgt_h is None else (round(w * tgt_h / h), tgt_h)
            px_scale = (sw * sh) / (w * h)
            lin_scale = math.sqrt(px_scale)
            i32 = round(area_32 * lin_scale**2 + boundary_32 * lin_scale + visible)
            i16 = round(4.0 * area_32 * lin_scale**2 + 2.0 * boundary_32 * lin_scale + visible)
            hits = round(base_hits * px_scale)
            span_rows = round(visible + (base_span - visible) * lin_scale)

            raw_scaled = (
                orin_fixed
                + float(st["sort_ms"]) * (i16 / base_i16)
                + (float(st["offset_ms"]) + float(st["raster_ms"])) * px_scale
            )
            orin_ms = float(orow["gpu_median_ms"]) * raw_scaled / raw_native

            d_fe = math.ceil(
                (float(degs_tr["per_gaussian"]) * gaussians
                 + float(degs_tr["per_tile_intersection"]) * i32
                 + float(degs_tr["per_pixel"]) * (sw * sh))
                / degs_bytes_per_cyc
            )
            d_span = math.ceil(span_rows / int(degs_pub["compute"]["span_units"]))
            d_segs = math.ceil(hits / int(degs_pub["scheduling"]["segment_width"]))
            d_issue = math.ceil(d_segs / int(degs_pub["compute"]["issue_banks"]))
            d_blend = math.ceil(hits / degs_pe_cap)
            degs_ms = max(d_fe, d_span, d_issue, d_blend) * 1000.0 / int(degs_pub["clock_hz"])

            eff_bw_res, cold_lat_res = lpddr5_effective_timing(hardware)
            lbytes = fixed_dblu_bytes + i16 * qisu_rec_bytes
            bursts = math.ceil(lbytes / int(dram_cfg["burst_bytes"]))
            dblu_c = (
                math.ceil(bursts * int(dram_cfg["burst_bytes"]) * clock_hz / eff_bw_res)
                + (cold_lat_res if bursts > 0 else 0)
            )
            qisu_c = math.ceil(i16 * int(traffic["qisu_stream_passes"]) / int(qisu_cfg["keys_per_cycle"]))
            ppu_c = int(brow["ppu_cycles"])

            base_prod_c = math.ceil(float(brow["cbru_partial_product_blocks"]) * (hits / base_hits) / prod_cap)
            base_chk_c = math.ceil(float(brow["cbru_rounding_check_cycles"]) * hits / base_hits)
            tw_ret = p_fmas * DIGITS * sum(tilewide_prof[(scene, label)]) / p_rect
            if tw_ret < 1.0:
                prod_c = math.ceil(base_prod_c * tw_ret)
                chk_c = (hits + check_cap - 1) // check_cap
            else:
                prod_c = base_prod_c
                chk_c = base_chk_c
            gcu_c = (hits + service_width - 1) // service_width
            cbru_c = max(gcu_c, prod_c, chk_c)
            bitgs_ms = max(ppu_c, qisu_c, dblu_c, cbru_c) * 1000.0 / clock_hz

            view_rows.append(
                {
                    "scene": scene,
                    "view_index": view_index,
                    "resolution_order": res_order,
                    "resolution": label,
                    "orin_ms": orin_ms,
                    "degs_ms": degs_ms,
                    "bitgs_ms": bitgs_ms,
                    "tilewide_retention": tw_ret,
                }
            )

    per_scene: list[dict[str, Any]] = []
    for scene in SCENES:
        for res_order, (label, _) in enumerate(RESOLUTIONS):
            sel = [r for r in view_rows if r["scene"] == scene and r["resolution"] == label]
            o_ms = statistics.median(r["orin_ms"] for r in sel)
            d_ms = statistics.median(r["degs_ms"] for r in sel)
            b_ms = statistics.median(r["bitgs_ms"] for r in sel)
            per_scene.append(
                {
                    "scene": DISPLAY_NAMES[scene],
                    "scene_key": scene,
                    "resolution_order": res_order,
                    "resolution": label,
                    "orin_fps": 1000.0 / o_ms,
                    "degs_fps": 1000.0 / d_ms,
                    "bitgs_fps": 1000.0 / b_ms,
                    "bitgs_speedup_vs_orin": o_ms / b_ms,
                    "bitgs_speedup_vs_degs": d_ms / b_ms,
                    "median_tilewide_retention": statistics.median(r["tilewide_retention"] for r in sel),
                }
            )

    summary = []
    for res_order, (label, _) in enumerate(RESOLUTIONS):
        sel = [r for r in per_scene if r["resolution"] == label]
        summary.append(
            {
                "resolution_order": res_order,
                "resolution": label,
                "geomean_orin_fps": geomean(r["orin_fps"] for r in sel),
                "geomean_degs_fps": geomean(r["degs_fps"] for r in sel),
                "geomean_bitgs_fps": geomean(r["bitgs_fps"] for r in sel),
                "geomean_bitgs_speedup_vs_orin": geomean(r["bitgs_speedup_vs_orin"] for r in sel),
                "geomean_bitgs_speedup_vs_degs": geomean(r["bitgs_speedup_vs_degs"] for r in sel),
            }
        )

    write_csv(output_dir / "scalability_resolution_per_scene.csv", per_scene)
    write_csv(output_dir / "scalability_resolution_summary.csv", summary)
    return {"per_scene": per_scene, "summary": summary}
