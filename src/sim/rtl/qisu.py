from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from ..functional import CameraModel, LayeredPlanarMemory
from ..workload import WorkloadBatch
from .ppu import CompactProjectionRecord, ProgressiveProjectionUnit
from .records import ModuleResult
from .spec import QisuSpec


@dataclass
class HeapIntervalRecord:
    gaussian_id: int
    lower: float
    upper: float
    layer: int = 0
    valid: bool = True

    @property
    def width(self) -> float:
        return self.upper - self.lower


class TileHeapBuffer:
    """256-entry dual-bank Tile Heap Buffer (255 entries cover top 8 heap levels) + DRAM spill."""

    def __init__(self, on_chip_entries: int = 255) -> None:
        self.on_chip_entries = on_chip_entries
        self.nodes: list[HeapIntervalRecord] = []
        self.dram_spill_reads = 0
        self.dram_spill_writes = 0
        self.peak_size = 0

    def __len__(self) -> int:
        return len(self.nodes)

    def read(self, idx: int) -> HeapIntervalRecord:
        if idx >= self.on_chip_entries:
            self.dram_spill_reads += 1
        return self.nodes[idx]

    def write(self, idx: int, record: HeapIntervalRecord) -> None:
        if idx >= self.on_chip_entries:
            self.dram_spill_writes += 1
        self.nodes[idx] = record

    def load_all(self, records: Sequence[HeapIntervalRecord]) -> None:
        self.nodes = list(records)
        self.peak_size = max(self.peak_size, len(self.nodes))
        if len(self.nodes) > self.on_chip_entries:
            self.dram_spill_writes += len(self.nodes) - self.on_chip_entries


class RootRegisterFile:
    """3x96-bit Root Register File caching the heap root and its two immediate children."""

    def __init__(self) -> None:
        self.root: HeapIntervalRecord | None = None
        self.left: HeapIntervalRecord | None = None
        self.right: HeapIntervalRecord | None = None

    def sync(self, heap: TileHeapBuffer) -> None:
        n = len(heap)
        self.root = heap.read(0) if n > 0 else None
        self.left = heap.read(1) if n > 1 else None
        self.right = heap.read(2) if n > 2 else None


class IntervalDecisionUnit:
    """3-comparator + 2-subtractor unit deciding emit (u_1 < l_2) vs overlap refinement & intersection."""

    @staticmethod
    def _smaller_child_index(heap: TileHeapBuffer, idx: int) -> int | None:
        n = len(heap)
        left = 2 * idx + 1
        right = 2 * idx + 2
        if left >= n:
            return None
        if right >= n:
            return left
        l_rec = heap.read(left)
        r_rec = heap.read(right)
        if (l_rec.lower, l_rec.gaussian_id) <= (r_rec.lower, r_rec.gaussian_id):
            return left
        return right

    @staticmethod
    def can_emit_root(root: HeapIntervalRecord, min_child: HeapIntervalRecord | None) -> bool:
        if min_child is None:
            return True
        if root.upper < min_child.lower:
            return True
        if root.width == 0.0 and min_child.width == 0.0:
            return (root.lower, root.gaussian_id) < (min_child.lower, min_child.gaussian_id)
        return False

    @staticmethod
    def select_refinement_target(
        root_idx: int,
        root: HeapIntervalRecord,
        child_idx: int,
        child: HeapIntervalRecord,
    ) -> int:
        if root.width >= child.width and root.width > 0.0:
            return root_idx
        return child_idx

    @staticmethod
    def intersect(old: HeapIntervalRecord, new_lower: float, new_upper: float, new_layer: int) -> HeapIntervalRecord:
        lo = max(old.lower, new_lower)
        hi = min(old.upper, new_upper)
        if lo > hi:
            mid = 0.5 * (new_lower + new_upper)
            lo = hi = mid
        return HeapIntervalRecord(
            gaussian_id=old.gaussian_id,
            lower=lo,
            upper=hi,
            layer=new_layer,
            valid=True,
        )


class OrderedGaussianFIFO:
    """32-entry 64-bit handoff FIFO streaming sorted Gaussians into DBLU/CBRU."""

    def __init__(self, entries: int = 32) -> None:
        self.capacity = entries
        self.flushes = 0
        self._buffer: list[HeapIntervalRecord] = []
        self.emitted: list[HeapIntervalRecord] = []

    def push(self, record: HeapIntervalRecord) -> None:
        self._buffer.append(record)
        self.emitted.append(record)
        if len(self._buffer) >= self.capacity:
            self._buffer.clear()
            self.flushes += 1


class QuantizedIntervalSortingUnit:
    def __init__(self, spec: QisuSpec) -> None:
        self.spec = spec

    def evaluate(self, workload: WorkloadBatch, dynamic_loading: bool) -> ModuleResult:
        passes = workload.dynamic_sort_passes if dynamic_loading else workload.base_sort_passes
        key_passes = [
            i * p for i, p in zip(workload.intersections, passes, strict=True)
        ]
        k = self.spec.keys_per_cycle
        cycles = [(kp + k - 1) // k for kp in key_passes]
        return ModuleResult(
            service_cycles=cycles,
            counters={"qisu_key_passes": key_passes, "qisu_passes": list(passes)},
        )

    def sort_tile_gaussians(
        self,
        initial_intervals: Sequence[HeapIntervalRecord],
        refine_fn: Callable[[int, int], tuple[float, float]],
        max_layers: int = 4,
    ) -> dict[str, object]:
        """Execute Stage 3 monotonic depth-interval min-heap sort with on-demand PRU refinement."""
        heap = TileHeapBuffer(on_chip_entries=self.spec.heap_entries - 1)
        roots = RootRegisterFile()
        decision = IntervalDecisionUnit()
        fifo = OrderedGaussianFIFO(entries=self.spec.ordered_fifo_entries)
        heap.load_all(initial_intervals)

        sift_steps = 0
        refinement_requests = 0

        def _key(rec: HeapIntervalRecord) -> tuple[float, int]:
            return (rec.lower, rec.gaussian_id)

        def _sift_down(start_idx: int) -> None:
            nonlocal sift_steps
            idx = start_idx
            while True:
                child_idx = decision._smaller_child_index(heap, idx)
                if child_idx is None:
                    break
                parent = heap.read(idx)
                child = heap.read(child_idx)
                if _key(child) < _key(parent):
                    heap.write(idx, child)
                    heap.write(child_idx, parent)
                    idx = child_idx
                    sift_steps += 1
                else:
                    break

        for idx in range(len(heap) // 2 - 1, -1, -1):
            _sift_down(idx)

        while len(heap) > 0:
            roots.sync(heap)
            assert roots.root is not None
            child_idx = decision._smaller_child_index(heap, 0)
            min_child = heap.read(child_idx) if child_idx is not None else None
            if decision.can_emit_root(roots.root, min_child):
                fifo.push(roots.root)
                last = heap.nodes.pop()
                if len(heap) > 0:
                    heap.write(0, last)
                    _sift_down(0)
            else:
                assert child_idx is not None and min_child is not None
                target_idx = decision.select_refinement_target(0, roots.root, child_idx, min_child)
                target = heap.read(target_idx)
                if target.layer >= max_layers:
                    mid = 0.5 * (target.lower + target.upper)
                    updated = HeapIntervalRecord(target.gaussian_id, mid, mid, target.layer)
                else:
                    next_layer = target.layer + 1
                    new_lo, new_hi = refine_fn(target.gaussian_id, next_layer)
                    updated = decision.intersect(target, new_lo, new_hi, next_layer)
                    refinement_requests += 1
                heap.write(target_idx, updated)
                _sift_down(target_idx)

        return {
            "sorted_ids": [rec.gaussian_id for rec in fifo.emitted],
            "sorted_layers": [rec.layer for rec in fifo.emitted],
            "peak_heap_size": heap.peak_size,
            "dram_spill_reads": heap.dram_spill_reads,
            "dram_spill_writes": heap.dram_spill_writes,
            "refinement_requests": refinement_requests,
            "sift_down_steps": sift_steps,
            "fifo_flushes": fifo.flushes,
        }

    def sort_projection_records(
        self,
        records: Sequence[CompactProjectionRecord],
        ppu: ProgressiveProjectionUnit,
        planar_mem: LayeredPlanarMemory,
        camera: CameraModel,
    ) -> dict[str, object]:
        """Sort Stage 2 compact projection records using [z +/- ||r||_1 R] and live PPU.PRU callbacks."""
        by_id = {rec.gaussian_id: rec for rec in records}
        init_intervals = [
            HeapIntervalRecord(
                gaussian_id=rec.gaussian_id,
                lower=rec.depth - rec.depth_error,
                upper=rec.depth + rec.depth_error,
                layer=rec.layer_pos,
            )
            for rec in records
        ]

        def _pru_depth_callback(gid: int, _next_layer: int) -> tuple[float, float]:
            rec = by_id[gid]
            ppu.refine_compact_record(rec, "position", planar_mem, camera)
            return rec.depth - rec.depth_error, rec.depth + rec.depth_error

        result = self.sort_tile_gaussians(
            init_intervals,
            refine_fn=_pru_depth_callback,
            max_layers=ppu.spec.refinement_layers,
        )
        result["ordered_records"] = [by_id[gid] for gid in result["sorted_ids"]]
        return result
