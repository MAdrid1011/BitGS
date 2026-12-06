from __future__ import annotations

from dataclasses import dataclass
import math

from ..functional import (
    CameraModel,
    GroupTransformUnit,
    LayeredPlanarMemory,
    TransformedSceneGaussians,
    covariance_3d,
    mat3_sub,
    project_cov3_to_cov2,
    projection_jacobian,
)
from ..workload import WorkloadBatch
from .records import ModuleResult
from .spec import PpuSpec


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _cov2_radii(sxx: float, sxy: float, syy: float, eps2d: float = 0.3) -> tuple[float, float, float, float, float]:
    """Return (a, b, c, radius_x, radius_y) for regularized 2D covariance Sigma_2 + eps2d*I."""
    a = sxx + eps2d
    b = sxy
    c = syy + eps2d
    mid = 0.5 * (a + c)
    disc = math.sqrt(max(0.0, 0.25 * (a - c) * (a - c) + b * b))
    lam_max = max(0.1, mid + disc)
    r = max(1.0, 3.0 * math.sqrt(lam_max))
    return (a, b, c, r, r)


@dataclass
class ProjectionStateEntry:
    gaussian_id: int
    group_id: int
    bank_id: int
    cam_pos: tuple[float, float, float]
    cov3: tuple[tuple[float, float, float], ...]
    jacobian: tuple[tuple[float, float, float], tuple[float, float, float]]
    cov2: tuple[float, float, float]  # (sxx, sxy, syy)
    screen_x: float
    screen_y: float
    depth: float
    radius_x: float
    radius_y: float
    pos_error_px: float
    shape_error_px: float
    depth_error: float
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
        cap = spec.ready_queue_entries
        res = spec.lanes
        self.position_queue = ReadyQueue("position", capacity=cap, reserve=res)
        self.shape_queue = ReadyQueue("shape", capacity=cap, reserve=res)
        self.combined_queue = ReadyQueue("combined", capacity=cap, reserve=res)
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
    """Compact per-Gaussian projection record retained on-chip and updated incrementally by PRU."""

    gaussian_id: int
    group_id: int
    cam_pos: tuple[float, float, float]
    cov3: tuple[tuple[float, float, float], ...]
    jacobian: tuple[tuple[float, float, float], tuple[float, float, float]]
    cov2: tuple[float, float, float]
    screen_x: float
    screen_y: float
    depth: float
    depth_error: float
    tile_bounds: tuple[int, int, int, int]
    layer_pos: int
    layer_shape: int

    def inverse_cov2(self, eps2d: float = 0.3) -> tuple[float, float, float]:
        a = self.cov2[0] + eps2d
        b = self.cov2[1]
        c = self.cov2[2] + eps2d
        det = max(1e-8, a * c - b * b)
        inv_det = 1.0 / det
        return (c * inv_det, -b * inv_det, a * inv_det)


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
                    cam_pos=entry.cam_pos,
                    cov3=entry.cov3,
                    jacobian=entry.jacobian,
                    cov2=entry.cov2,
                    screen_x=entry.screen_x,
                    screen_y=entry.screen_y,
                    depth=entry.depth,
                    depth_error=entry.depth_error,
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
    """Stage 1 GTU + Stage 2 CoPU/PRU progressive projection unit with elastic scheduling."""

    def __init__(self, spec: PpuSpec) -> None:
        self.spec = spec
        self.gtu = GroupTransformUnit(
            group_size=spec.group_size,
            initial_bits=8,
            refinement_bits=4,
            refinement_layers=spec.refinement_layers,
        )
        self.pru_feedback_updates = 0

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

    def _coarse_project_entry(
        self,
        gid: int,
        planar_mem: LayeredPlanarMemory,
        camera: CameraModel,
    ) -> ProjectionStateEntry:
        """CoPU 28-cycle coarse projection from layer-0 initial geometry into 16-bank state buffer."""
        scene = planar_mem.scene
        g = gid // self.spec.group_size
        planar_mem.read_initial_group(LayeredPlanarMemory.STREAM_POS, g)
        planar_mem.read_initial_group(LayeredPlanarMemory.STREAM_SCALE, g)
        planar_mem.read_initial_group(LayeredPlanarMemory.STREAM_ROT, g)

        pos0 = scene.position.reconstruct_gaussian(gid, 0)
        scl0 = scene.decode_scale(gid, 0)
        rot0 = scene.decode_rotation(gid, 0)
        cam_pos = camera.world_to_camera((pos0[0], pos0[1], pos0[2]))
        depth = max(0.25, cam_pos[2])
        sx = camera.fx * (cam_pos[0] / depth) + camera.cx
        sy = camera.fy * (cam_pos[1] / depth) + camera.cy
        cov3 = covariance_3d(scl0, rot0)
        jac = projection_jacobian(cam_pos, camera)
        cov2 = project_cov3_to_cov2(jac, camera.rot, cov3)
        _, _, _, rx, ry = _cov2_radii(*cov2)

        p_res = max(scene.position.residual_bound_for(gid, 0))
        s_res = max(scene.log_scale.residual_bound_for(gid, 0))
        r_res = max(scene.rotation_tangent.residual_bound_for(gid, 0))
        depth_err = camera.depth_row_l1 * p_res
        pos_err = (
            max(camera.fx, camera.fy) * p_res / depth
            + max(camera.fx, camera.fy) * (abs(cam_pos[0]) + abs(cam_pos[1])) * depth_err / (depth * depth)
        )
        shape_err = rx * (math.exp(s_res) - 1.0 + r_res)
        return ProjectionStateEntry(
            gaussian_id=gid,
            group_id=g,
            bank_id=gid % self.spec.projection_state_banks,
            cam_pos=cam_pos,
            cov3=cov3,
            jacobian=jac,
            cov2=cov2,
            screen_x=sx,
            screen_y=sy,
            depth=depth,
            radius_x=rx,
            radius_y=ry,
            pos_error_px=pos_err,
            shape_error_px=shape_err,
            depth_error=depth_err,
            layer_pos=0,
            layer_shape=0,
        )

    def _pru_refine_entry(
        self,
        entry: ProjectionStateEntry,
        kind: str,
        planar_mem: LayeredPlanarMemory,
        camera: CameraModel,
    ) -> ProjectionStateEntry:
        """PRU incremental update: mu_c += R_c*d_mu and Sigma_2 += J*R_c*d_Sigma_3*R_c^T*J^T."""
        scene = planar_mem.scene
        gid = entry.gaussian_id
        g = entry.group_id
        max_layers = self.spec.refinement_layers

        cam_pos = entry.cam_pos
        cov3 = entry.cov3
        jac = entry.jacobian
        cov2 = entry.cov2
        l_pos = entry.layer_pos
        l_shp = entry.layer_shape

        if kind in ("position", "combined") and l_pos < max_layers:
            l_pos += 1
            planar_mem.read_refinement_layer(LayeredPlanarMemory.STREAM_POS, l_pos, g)
            d_mu = scene.position.layer_delta(gid, l_pos)
            d_cam = camera.rotate_delta((d_mu[0], d_mu[1], d_mu[2]))
            cam_pos = (cam_pos[0] + d_cam[0], cam_pos[1] + d_cam[1], cam_pos[2] + d_cam[2])
            jac = projection_jacobian(cam_pos, camera)
            cov2 = project_cov3_to_cov2(jac, camera.rot, cov3)

        if kind in ("shape", "combined") and l_shp < max_layers:
            l_shp += 1
            planar_mem.read_refinement_layer(LayeredPlanarMemory.STREAM_SCALE, l_shp, g)
            planar_mem.read_refinement_layer(LayeredPlanarMemory.STREAM_ROT, l_shp, g)
            new_cov3 = covariance_3d(scene.decode_scale(gid, l_shp), scene.decode_rotation(gid, l_shp))
            delta_cov3 = mat3_sub(new_cov3, cov3)
            d_cov2 = project_cov3_to_cov2(jac, camera.rot, delta_cov3)
            cov2 = (cov2[0] + d_cov2[0], cov2[1] + d_cov2[1], cov2[2] + d_cov2[2])
            cov3 = new_cov3

        depth = max(0.25, cam_pos[2])
        sx = camera.fx * (cam_pos[0] / depth) + camera.cx
        sy = camera.fy * (cam_pos[1] / depth) + camera.cy
        _, _, _, rx, ry = _cov2_radii(*cov2)

        p_res = max(scene.position.residual_bound_for(gid, l_pos))
        s_res = max(scene.log_scale.residual_bound_for(gid, l_shp))
        r_res = max(scene.rotation_tangent.residual_bound_for(gid, l_shp))
        depth_err = camera.depth_row_l1 * p_res
        pos_err = (
            max(camera.fx, camera.fy) * p_res / depth
            + max(camera.fx, camera.fy) * (abs(cam_pos[0]) + abs(cam_pos[1])) * depth_err / (depth * depth)
        )
        shape_err = rx * (math.exp(s_res) - 1.0 + r_res)
        return ProjectionStateEntry(
            gaussian_id=gid,
            group_id=g,
            bank_id=entry.bank_id,
            cam_pos=cam_pos,
            cov3=cov3,
            jacobian=jac,
            cov2=cov2,
            screen_x=sx,
            screen_y=sy,
            depth=depth,
            radius_x=rx,
            radius_y=ry,
            pos_error_px=pos_err,
            shape_error_px=shape_err,
            depth_error=depth_err,
            layer_pos=l_pos,
            layer_shape=l_shp,
        )

    def refine_compact_record(
        self,
        record: CompactProjectionRecord,
        kind: str,
        planar_mem: LayeredPlanarMemory,
        camera: CameraModel,
    ) -> CompactProjectionRecord:
        """PRU feedback entrypoint invoked by Stage 3 (QISU) and Stage 4 (DBLU RLB) on geometry refinement."""
        self.pru_feedback_updates += 1
        entry = ProjectionStateEntry(
            gaussian_id=record.gaussian_id,
            group_id=record.group_id,
            bank_id=record.gaussian_id % self.spec.projection_state_banks,
            cam_pos=record.cam_pos,
            cov3=record.cov3,
            jacobian=record.jacobian,
            cov2=record.cov2,
            screen_x=record.screen_x,
            screen_y=record.screen_y,
            depth=record.depth,
            radius_x=1.0,
            radius_y=1.0,
            pos_error_px=0.0,
            shape_error_px=0.0,
            depth_error=record.depth_error,
            layer_pos=record.layer_pos,
            layer_shape=record.layer_shape,
        )
        updated = self._pru_refine_entry(entry, kind, planar_mem, camera)
        record.cam_pos = updated.cam_pos
        record.cov3 = updated.cov3
        record.jacobian = updated.jacobian
        record.cov2 = updated.cov2
        record.screen_x = updated.screen_x
        record.screen_y = updated.screen_y
        record.depth = updated.depth
        record.depth_error = updated.depth_error
        record.layer_pos = updated.layer_pos
        record.layer_shape = updated.layer_shape
        return record

    def execute_progressive_projection(
        self,
        transformed: TransformedSceneGaussians,
        *,
        camera: CameraModel | None = None,
        planar_mem: LayeredPlanarMemory | None = None,
        tile_size: int = 16,
    ) -> dict[str, object]:
        """Execute Stage 2 CoPU/PRU incremental progressive projection with elastic scheduling."""
        camera = camera or CameraModel(width=256, height=256, fx=240.0, fy=240.0, cx=128.0, cy=128.0)
        planar_mem = planar_mem or LayeredPlanarMemory(transformed)
        pos_enc = transformed.position
        count = pos_enc.original_count
        max_layers = self.spec.refinement_layers

        scheduler = ElasticPpuScheduler(self.spec)
        packer = BatchPackingUnit(lanes=self.spec.lanes, banks=self.spec.projection_state_banks)
        compactor = VisibilityCompactionUnit(group_size=self.spec.group_size)
        state_buffer: dict[int, ProjectionStateEntry] = {}

        def _classify_or_finish(entry: ProjectionStateEntry) -> None:
            nx, sx_need, tmin_x, tmax_x = _tile_bounds_cross_edge(
                entry.screen_x, entry.radius_x, entry.pos_error_px, entry.shape_error_px, tile_size
            )
            ny, sy_need, tmin_y, tmax_y = _tile_bounds_cross_edge(
                entry.screen_y, entry.radius_y, entry.pos_error_px, entry.shape_error_px, tile_size
            )
            entry.tile_min_x, entry.tile_max_x = tmin_x, tmax_x
            entry.tile_min_y, entry.tile_max_y = tmin_y, tmax_y
            need_pos = (nx or ny) and entry.layer_pos < max_layers
            need_shp = (sx_need or sy_need) and entry.layer_shape < max_layers
            if not need_pos and not need_shp:
                tiles_x = _ceil_div(camera.width, tile_size)
                tiles_y = _ceil_div(camera.height, tile_size)
                visible = not (
                    tmax_x < 0 or tmin_x >= tiles_x or tmax_y < 0 or tmin_y >= tiles_y
                )
                compactor.complete_gaussian(
                    entry, pos_enc.valid_per_group[entry.group_id], visible
                )
                if visible:
                    # Visibility Compaction Unit issues initial layer-0 appearance reads only for visible Gaussians
                    planar_mem.read_initial_group(LayeredPlanarMemory.STREAM_OPACITY, entry.group_id)
                    planar_mem.read_initial_group(LayeredPlanarMemory.STREAM_SH_R, entry.group_id)
                    planar_mem.read_initial_group(LayeredPlanarMemory.STREAM_SH_G, entry.group_id)
                    planar_mem.read_initial_group(LayeredPlanarMemory.STREAM_SH_B, entry.group_id)
                return
            rem_pos = _estimate_remaining_layers(
                entry.pos_error_px,
                min(
                    (entry.screen_x - entry.radius_x) % tile_size,
                    tile_size - ((entry.screen_x + entry.radius_x) % tile_size),
                ),
                max_layers - entry.layer_pos,
            )
            rem_shp = _estimate_remaining_layers(
                entry.shape_error_px,
                min(
                    (entry.screen_y - entry.radius_y) % tile_size,
                    tile_size - ((entry.screen_y + entry.radius_y) % tile_size),
                ),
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
        microprogram_counts = {"coarse": 0, "position": 0, "shape": 0, "combined": 0}

        while next_group < total_groups or any(q.items for q in scheduler.queues):
            action, target_queue = scheduler.select_copu_action(total_groups - next_group)
            if action == "coarse" and next_group < total_groups:
                g = next_group
                next_group += 1
                start = g * self.spec.group_size
                end = start + pos_enc.valid_per_group[g]
                for gid in range(start, end):
                    entry = self._coarse_project_entry(gid, planar_mem, camera)
                    state_buffer[gid] = entry
                    _classify_or_finish(entry)
                microprogram_counts["coarse"] += 1
            elif target_queue is not None and target_queue.items:
                batch = packer.pack(target_queue)
                if batch:
                    kind = target_queue.name
                    microprogram_counts[kind] += 1
                    for task in batch:
                        updated = self._pru_refine_entry(state_buffer[task.gaussian_id], kind, planar_mem, camera)
                        state_buffer[task.gaussian_id] = updated
                        _classify_or_finish(updated)

            nonempty_pru = [q for q in scheduler.queues if q.items]
            if nonempty_pru:
                pq = max(nonempty_pru, key=lambda q: len(q.items))
                batch = packer.pack(pq)
                if batch:
                    kind = pq.name
                    microprogram_counts[kind] += 1
                    for task in batch:
                        updated = self._pru_refine_entry(state_buffer[task.gaussian_id], kind, planar_mem, camera)
                        state_buffer[task.gaussian_id] = updated
                        _classify_or_finish(updated)

        # Verify exact tile bounds against full-precision layer-4 projection
        exact_mismatches = 0
        for rec in compactor.records:
            p4 = transformed.position.reconstruct_gaussian(rec.gaussian_id, max_layers)
            cam4 = camera.world_to_camera((p4[0], p4[1], p4[2]))
            d4 = max(0.25, cam4[2])
            sx4 = camera.fx * (cam4[0] / d4) + camera.cx
            sy4 = camera.fy * (cam4[1] / d4) + camera.cy
            c3 = covariance_3d(transformed.decode_scale(rec.gaussian_id, max_layers), transformed.decode_rotation(rec.gaussian_id, max_layers))
            c2 = project_cov3_to_cov2(projection_jacobian(cam4, camera), camera.rot, c3)
            _, _, _, rx4, ry4 = _cov2_radii(*c2)
            ref_bounds = (
                math.floor((sx4 - rx4) / tile_size),
                math.floor((sx4 + rx4) / tile_size),
                math.floor((sy4 - ry4) / tile_size),
                math.floor((sy4 + ry4) / tile_size),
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
