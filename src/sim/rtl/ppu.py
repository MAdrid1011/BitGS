from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

from ..functional import TransformedSceneGaussians
from ..workload import WorkloadBatch
from .records import ModuleResult
from .spec import PpuSpec


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


@dataclass
class ProjectionStateEntry:
    gaussian_id: int
    group_id: int
    bank_id: int
    screen_x: float
    screen_y: float
    depth: float
    radius_x: float
    radius_y: float
    pos_error: float
    shape_error: float
    layer_pos: int = 0
    layer_shape: int = 0
    busy: bool = False
    tile_min_x: int = 0
    tile_max_x: int = -1
    tile_min_y: int = 0
    tile_max_y: int = -1


@dataclass
class ReadyTask:
    gaussian_id: int
    group_id: int
    bank_id: int
    kind: str  # "position" | "shape" | "combined"
    estimated_remaining_layers: int


class ReadyQueue:
    """32-entry Ready Queue: 16 active batch entries + 16 reserve entries to prevent CoPU overflow."""

    def __init__(self, name: str, capacity: int = 32, reserve: int = 16) -> None:
        self.name = name
        self.capacity = capacity
        self.reserve = reserve
        self.items: list[ReadyTask] = []

    @property
    def free_slots(self) -> int:
        return self.capacity - len(self.items)

    @property
    def remaining_layers_sum(self) -> int:
        return sum(t.estimated_remaining_layers for t in self.items)

    def push(self, task: ReadyTask) -> None:
        if len(self.items) >= self.capacity:
            raise OverflowError(f"{self.name} ReadyQueue overflowed capacity {self.capacity}")
        self.items.append(task)


class BatchPackingUnit:
    """Bank-conflict-free 16-lane batch packer over the 16-bank Projection State Buffer."""

    def __init__(self, lanes: int = 16, banks: int = 16) -> None:
        self.lanes = lanes
        self.banks = banks

    def pack(self, queue: ReadyQueue) -> list[ReadyTask]:
        used_banks: set[int] = set()
        used_groups: set[int] = set()
        batch: list[ReadyTask] = []
        remaining: list[ReadyTask] = []
        for task in queue.items:
            if (
                len(batch) < self.lanes
                and task.bank_id not in used_banks
                and task.group_id not in used_groups
            ):
                batch.append(task)
                used_banks.add(task.bank_id)
                used_groups.add(task.group_id)
            else:
                remaining.append(task)
        # If distinct-group constraint left slots open, allow distinct banks from remaining tasks
        if len(batch) < self.lanes and remaining:
            still_remaining: list[ReadyTask] = []
            for task in remaining:
                if len(batch) < self.lanes and task.bank_id not in used_banks:
                    batch.append(task)
                    used_banks.add(task.bank_id)
                else:
                    still_remaining.append(task)
            remaining = still_remaining
        queue.items = remaining
        return batch


class ElasticPpuScheduler:
    """Dynamic CoPU/PRU elastic scheduler implementing W_C, W_R, and the reserve-16 overflow guard."""

    def __init__(self, spec: PpuSpec) -> None:
        self.spec = spec
        self.position_queue = ReadyQueue("position")
        self.shape_queue = ReadyQueue("shape")
        self.combined_queue = ReadyQueue("combined")
        self.copu_assists = 0
        self.reserve_triggers = 0

    @property
    def queues(self) -> tuple[ReadyQueue, ReadyQueue, ReadyQueue]:
        return (self.position_queue, self.shape_queue, self.combined_queue)

    def workload_cycles(self, remaining_coarse_groups: int, pru_remaining_cycles: int = 0) -> tuple[int, int]:
        w_c = self.spec.coarse_batch_cycles * remaining_coarse_groups
        h_p = self.position_queue.remaining_layers_sum
        h_s = self.shape_queue.remaining_layers_sum
        h_b = self.combined_queue.remaining_layers_sum
        w_r = (
            self.spec.position_refinement_batch_cycles * _ceil_div(h_p, self.spec.lanes)
            + self.spec.shape_refinement_batch_cycles * _ceil_div(h_s, self.spec.lanes)
            + self.spec.combined_refinement_batch_cycles * _ceil_div(h_b, self.spec.lanes)
            + pru_remaining_cycles
        )
        return w_c, w_r

    def select_copu_action(
        self,
        remaining_coarse_groups: int,
        pru_remaining_cycles: int = 0,
    ) -> tuple[str, ReadyQueue | None]:
        """Return ('coarse', None) or ('refine', queue) according to reserve-16 and W_R > W_C rules."""
        under_reserve = [q for q in self.queues if q.free_slots < q.reserve]
        if under_reserve:
            self.reserve_triggers += 1
            self.copu_assists += 1
            return "refine", min(under_reserve, key=lambda q: q.free_slots)
        w_c, w_r = self.workload_cycles(remaining_coarse_groups, pru_remaining_cycles)
        nonempty = [q for q in self.queues if q.items]
        if nonempty and (w_r > w_c or remaining_coarse_groups == 0):
            self.copu_assists += 1
            weights = {
                "position": self.spec.position_refinement_batch_cycles,
                "shape": self.spec.shape_refinement_batch_cycles,
                "combined": self.spec.combined_refinement_batch_cycles,
            }
            chosen = max(
                nonempty,
                key=lambda q: weights[q.name] * _ceil_div(q.remaining_layers_sum, self.spec.lanes),
            )
            return "refine", chosen
        return "coarse", None


@dataclass
class CompactProjectionRecord:
    gaussian_id: int
    group_id: int
    screen_x: float
    screen_y: float
    depth: float
    depth_error: float
    tile_bounds: tuple[int, int, int, int]
    layer_pos: int
    layer_shape: int


class VisibilityCompactionUnit:
    """Off-screen culling, compact projection record emission, and 16-bit group completion masks."""

    def __init__(self, group_size: int = 16) -> None:
        self.group_size = group_size
        self.group_masks: dict[int, int] = {}
        self.released_groups: int = 0
        self.culled_gaussians: int = 0
        self.records: list[CompactProjectionRecord] = []

    def complete_gaussian(
        self,
        entry: ProjectionStateEntry,
        group_valid_count: int,
        visible: bool,
    ) -> None:
        lane = entry.gaussian_id % self.group_size
        mask = self.group_masks.get(entry.group_id, 0) | (1 << lane)
        self.group_masks[entry.group_id] = mask
        if visible:
            self.records.append(
                CompactProjectionRecord(
                    gaussian_id=entry.gaussian_id,
                    group_id=entry.group_id,
                    screen_x=entry.screen_x,
                    screen_y=entry.screen_y,
                    depth=entry.depth,
                    depth_error=entry.pos_error,
                    tile_bounds=(entry.tile_min_x, entry.tile_max_x, entry.tile_min_y, entry.tile_max_y),
                    layer_pos=entry.layer_pos,
                    layer_shape=entry.layer_shape,
                )
            )
        else:
            self.culled_gaussians += 1
        full_mask = (1 << group_valid_count) - 1
        if mask == full_mask:
            self.released_groups += 1


def _tile_bounds_cross_edge(
    center: float,
    radius: float,
    err_pos: float,
    err_shape: float,
    tile_size: int = 16,
) -> tuple[bool, bool, int, int]:
    """Check whether position or shape error interval crosses any 16-pixel tile boundary."""
    lo_min = math.floor((center - radius - err_pos - err_shape) / tile_size)
    lo_max = math.floor((center - radius + err_pos + err_shape) / tile_size)
    hi_min = math.floor((center + radius - err_pos - err_shape) / tile_size)
    hi_max = math.floor((center + radius + err_pos + err_shape) / tile_size)
    ambiguous = (lo_min != lo_max) or (hi_min != hi_max)
    need_pos = ambiguous and err_pos > 0.0 and (
        math.floor((center - radius - err_pos) / tile_size)
        != math.floor((center - radius + err_pos) / tile_size)
        or math.floor((center + radius - err_pos) / tile_size)
        != math.floor((center + radius + err_pos) / tile_size)
    )
    need_shape = ambiguous and err_shape > 0.0 and (not need_pos or err_shape >= 0.25 * err_pos)
    return need_pos, need_shape, math.floor((center - radius) / tile_size), math.floor((center + radius) / tile_size)


def _estimate_remaining_layers(error: float, dist_to_edge: float, max_rem: int) -> int:
    if max_rem <= 0 or error <= 0.0:
        return 0
    if dist_to_edge <= 1e-9:
        return max_rem
    ratio = error / dist_to_edge
    if ratio <= 1.0:
        return 0
    return min(max_rem, max(1, math.ceil(math.log2(ratio) / 4.0)))


class ProgressiveProjectionUnit:
    def __init__(self, spec: PpuSpec) -> None:
        self.spec = spec

    def evaluate(
        self,
        workload: WorkloadBatch,
        dynamic_loading: bool,
        coordinated_early_stop: bool,
    ) -> ModuleResult:
        n = workload.view_count
        coarse_batches = [_ceil_div(g, self.spec.lanes) for g in workload.gaussians]
        coarse_cycles = [b * self.spec.coarse_batch_cycles for b in coarse_batches]
        if dynamic_loading:
            group_count = [_ceil_div(g, self.spec.group_size) for g in workload.gaussians]
            group_batches = [_ceil_div(c, self.spec.lanes) for c in group_count]
            group_projection_cycles = [b * self.spec.coarse_batch_cycles for b in group_batches]
            initial_correction_batches = [
                _ceil_div(d, self.spec.lanes) for d in workload.depth_valid_gaussians
            ]
            initial_correction_cycles = [
                b * self.spec.combined_refinement_batch_cycles
                for b in initial_correction_batches
            ]
            coarse_cycles = [
                gp + ic
                for gp, ic in zip(group_projection_cycles, initial_correction_cycles, strict=True)
            ]
            refinement_layers = (
                workload.coordinated_refinement_layers
                if coordinated_early_stop
                else workload.required_refinement_layers
            )
            refinement_tasks = [
                math.ceil(float(v) * float(layer))
                for v, layer in zip(workload.visible_gaussians, refinement_layers, strict=True)
            ]
            refinement_batches = [_ceil_div(t, self.spec.lanes) for t in refinement_tasks]
            refinement_cycles = [
                b * self.spec.combined_refinement_batch_cycles for b in refinement_batches
            ]
            service_cycles = [
                max(c, r) for c, r in zip(coarse_cycles, refinement_cycles, strict=True)
            ]
        else:
            zeros = [0] * n
            group_count = list(zeros)
            group_batches = list(zeros)
            group_projection_cycles = list(zeros)
            initial_correction_cycles = list(zeros)
            refinement_tasks = list(zeros)
            refinement_cycles = list(zeros)
            service_cycles = coarse_cycles
        return ModuleResult(
            service_cycles=service_cycles,
            counters={
                "ppu_coarse_batches": coarse_batches,
                "ppu_group_count": group_count,
                "ppu_group_batches": group_batches,
                "ppu_group_projection_cycles": group_projection_cycles,
                "ppu_initial_correction_cycles": initial_correction_cycles,
                "ppu_refinement_tasks": refinement_tasks,
                "ppu_refinement_cycles": refinement_cycles,
            },
        )

    def execute_progressive_projection(
        self,
        transformed: TransformedSceneGaussians,
        *,
        width: int = 256,
        height: int = 256,
        focal: float = 240.0,
        tile_size: int = 16,
    ) -> dict[str, object]:
        """Execute Stage 2 CoPU/PRU tile-boundary progressive projection with elastic scheduling."""
        pos_enc = transformed.position
        scl_enc = transformed.log_scale
        count = pos_enc.original_count
        max_layers = self.spec.refinement_layers
        pos_by_layer = [pos_enc.reconstruct(l + 1) for l in range(max_layers + 1)]
        scl_by_layer = [scl_enc.reconstruct(l + 1) for l in range(max_layers + 1)]

        scheduler = ElasticPpuScheduler(self.spec)
        packer = BatchPackingUnit(lanes=self.spec.lanes, banks=16)
        compactor = VisibilityCompactionUnit(group_size=self.spec.group_size)
        state_buffer: dict[int, ProjectionStateEntry] = {}

        def _project(gid: int, l_pos: int, l_shp: int) -> ProjectionStateEntry:
            g = gid // self.spec.group_size
            x, y, z = pos_by_layer[l_pos][gid]
            depth = max(0.25, z)
            sx = focal * (x / depth) + 0.5 * width
            sy = focal * (y / depth) + 0.5 * height
            lsx, lsy, _ = scl_by_layer[l_shp][gid]
            rx = max(0.5, 3.0 * focal * math.exp(lsx) / depth)
            ry = max(0.5, 3.0 * focal * math.exp(lsy) / depth)
            # Residual screen-space bounds from group shared-exponent residual bounds
            p_res = max(pos_enc.residual_bounds[l_pos][g]) if l_pos < max_layers else 0.0
            s_res = max(scl_enc.residual_bounds[l_shp][g]) if l_shp < max_layers else 0.0
            pos_err = focal * p_res / depth + focal * (abs(x) + abs(y)) * p_res / (depth * depth)
            shp_err = rx * (math.exp(s_res) - 1.0) if s_res > 0.0 else 0.0
            return ProjectionStateEntry(
                gaussian_id=gid,
                group_id=g,
                bank_id=gid % 16,
                screen_x=sx,
                screen_y=sy,
                depth=depth,
                radius_x=rx,
                radius_y=ry,
                pos_error=pos_err,
                shape_error=shp_err,
                layer_pos=l_pos,
                layer_shape=l_shp,
            )

        def _classify_or_finish(entry: ProjectionStateEntry) -> None:
            nx, sx_need, tmin_x, tmax_x = _tile_bounds_cross_edge(
                entry.screen_x, entry.radius_x, entry.pos_error, entry.shape_error, tile_size
            )
            ny, sy_need, tmin_y, tmax_y = _tile_bounds_cross_edge(
                entry.screen_y, entry.radius_y, entry.pos_error, entry.shape_error, tile_size
            )
            entry.tile_min_x, entry.tile_max_x = tmin_x, tmax_x
            entry.tile_min_y, entry.tile_max_y = tmin_y, tmax_y
            need_pos = (nx or ny) and entry.layer_pos < max_layers
            need_shp = (sx_need or sy_need) and entry.layer_shape < max_layers
            if not need_pos and not need_shp:
                tiles_x = _ceil_div(width, tile_size)
                tiles_y = _ceil_div(height, tile_size)
                visible = not (
                    tmax_x < 0 or tmin_x >= tiles_x or tmax_y < 0 or tmin_y >= tiles_y
                )
                compactor.complete_gaussian(
                    entry, pos_enc.valid_per_group[entry.group_id], visible
                )
                return
            rem_pos = _estimate_remaining_layers(
                entry.pos_error,
                min((entry.screen_x - entry.radius_x) % tile_size, tile_size - ((entry.screen_x + entry.radius_x) % tile_size)),
                max_layers - entry.layer_pos,
            )
            rem_shp = _estimate_remaining_layers(
                entry.shape_error,
                min((entry.screen_y - entry.radius_y) % tile_size, tile_size - ((entry.screen_y + entry.radius_y) % tile_size)),
                max_layers - entry.layer_shape,
            )
            if need_pos and need_shp:
                scheduler.combined_queue.push(
                    ReadyTask(entry.gaussian_id, entry.group_id, entry.bank_id, "combined", max(1, rem_pos, rem_shp))
                )
            elif need_pos:
                scheduler.position_queue.push(
                    ReadyTask(entry.gaussian_id, entry.group_id, entry.bank_id, "position", max(1, rem_pos))
                )
            else:
                scheduler.shape_queue.push(
                    ReadyTask(entry.gaussian_id, entry.group_id, entry.bank_id, "shape", max(1, rem_shp))
                )

        next_group = 0
        total_groups = pos_enc.group_count
        cycles = 0
        microprogram_counts = {"coarse": 0, "position": 0, "shape": 0, "combined": 0}
        pru_cycle_cost = {
            "position": self.spec.position_refinement_batch_cycles,
            "shape": self.spec.shape_refinement_batch_cycles,
            "combined": self.spec.combined_refinement_batch_cycles,
        }

        while next_group < total_groups or any(q.items for q in scheduler.queues):
            # CoPU decision at batch boundary
            action, target_queue = scheduler.select_copu_action(total_groups - next_group)
            if action == "coarse" and next_group < total_groups:
                g = next_group
                next_group += 1
                start = g * self.spec.group_size
                end = start + pos_enc.valid_per_group[g]
                for gid in range(start, end):
                    entry = _project(gid, 0, 0)
                    state_buffer[gid] = entry
                    _classify_or_finish(entry)
                microprogram_counts["coarse"] += 1
                cycles += self.spec.coarse_batch_cycles
            elif target_queue is not None and target_queue.items:
                batch = packer.pack(target_queue)
                if batch:
                    kind = target_queue.name
                    microprogram_counts[kind] += 1
                    cycles += pru_cycle_cost[kind]
                    for task in batch:
                        old = state_buffer[task.gaussian_id]
                        nl_pos = old.layer_pos + (1 if kind in ("position", "combined") else 0)
                        nl_shp = old.layer_shape + (1 if kind in ("shape", "combined") else 0)
                        updated = _project(task.gaussian_id, min(max_layers, nl_pos), min(max_layers, nl_shp))
                        state_buffer[task.gaussian_id] = updated
                        _classify_or_finish(updated)

            # PRU independently drains the highest-workload ready queue in parallel
            nonempty_pru = [q for q in scheduler.queues if q.items]
            if nonempty_pru:
                pq = max(nonempty_pru, key=lambda q: len(q.items))
                batch = packer.pack(pq)
                if batch:
                    kind = pq.name
                    microprogram_counts[kind] += 1
                    for task in batch:
                        old = state_buffer[task.gaussian_id]
                        nl_pos = old.layer_pos + (1 if kind in ("position", "combined") else 0)
                        nl_shp = old.layer_shape + (1 if kind in ("shape", "combined") else 0)
                        updated = _project(task.gaussian_id, min(max_layers, nl_pos), min(max_layers, nl_shp))
                        state_buffer[task.gaussian_id] = updated
                        _classify_or_finish(updated)

        # Verify exact tile bounds against full-precision layer-4 projection
        exact_mismatches = 0
        for rec in compactor.records:
            ref = _project(rec.gaussian_id, max_layers, max_layers)
            ref_bounds = (
                math.floor((ref.screen_x - ref.radius_x) / tile_size),
                math.floor((ref.screen_x + ref.radius_x) / tile_size),
                math.floor((ref.screen_y - ref.radius_y) / tile_size),
                math.floor((ref.screen_y + ref.radius_y) / tile_size),
            )
            if rec.tile_bounds != ref_bounds:
                exact_mismatches += 1

        return {
            "gaussians": count,
            "visible_records": len(compactor.records),
            "culled_gaussians": compactor.culled_gaussians,
            "released_groups": compactor.released_groups,
            "total_groups": total_groups,
            "exact_tile_bound_mismatches": exact_mismatches,
            "copu_assists": scheduler.copu_assists,
            "reserve_16_triggers": scheduler.reserve_triggers,
            "microprogram_batches": microprogram_counts,
            "mean_position_layers": sum(r.layer_pos for r in compactor.records) / max(1, len(compactor.records)),
            "mean_shape_layers": sum(r.layer_shape for r in compactor.records) / max(1, len(compactor.records)),
            "records": compactor.records,
        }
