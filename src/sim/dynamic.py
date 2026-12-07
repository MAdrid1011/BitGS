from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .functional import fp32_bits, nextafter_fp32, same_fp32_rounding, to_fp32


def thermometer_encode(feature: int, width: int = 16) -> int:
    """Encode capped rounding feature J in [0, width] as a width-bit thermometer code."""
    clamped = max(0, min(width, int(feature)))
    return (1 << clamped) - 1


def thermometer_distance(code_a: int, code_b: int) -> int:
    """Hardware XOR + popcount distance between two 16-bit thermometer codes."""
    return (code_a ^ code_b).bit_count()


def blending_rounding_feature(
    lower: Sequence[float],
    upper: Sequence[float],
    remaining_layers: int,
    refinement_bits: int = 4,
) -> int:
    """Compute J = min(max(ceil(log2(E_o / D_o)), 0), refinement_bits * remaining_layers)."""
    if len(lower) != len(upper) or len(lower) == 0:
        raise ValueError("rounding interval endpoints must have the same nonempty length")
    if remaining_layers < 0 or refinement_bits <= 0:
        raise ValueError("remaining_layers must be nonnegative and refinement_bits positive")
    if remaining_layers == 0:
        return 0

    cap = refinement_bits * remaining_layers
    maximum_ratio = 0.0
    for lo, hi in zip(lower, upper, strict=True):
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError("rounding interval must contain finite ordered endpoints")
        center = 0.5 * (lo + hi)
        radius = 0.5 * (hi - lo)
        rounded = to_fp32(center)
        prev_fp32 = nextafter_fp32(rounded, -math.inf)
        next_fp32 = nextafter_fp32(rounded, math.inf)
        lower_boundary = 0.5 * (prev_fp32 + rounded)
        upper_boundary = 0.5 * (rounded + next_fp32)
        half_ulp = 0.5 * (upper_boundary - lower_boundary)
        if radius == 0.0:
            ratio = 0.0
        elif radius <= half_ulp:
            boundary_distance = min(center - lower_boundary, upper_boundary - center)
            if boundary_distance <= 0.0:
                return cap
            ratio = radius / boundary_distance
        else:
            if half_ulp <= 0.0:
                return cap
            ratio = radius / half_ulp
        if ratio > maximum_ratio:
            maximum_ratio = ratio

    if maximum_ratio == 0.0:
        return 0
    if not math.isfinite(maximum_ratio):
        return cap
    uncertainty = max(0, math.ceil(math.log2(maximum_ratio)))
    return min(uncertainty, cap)


@dataclass
class _RfCamEntry:
    stream: int
    layer: int
    thermometer: int
    delta: int
    confidence: int = 1
    recent: bool = True


class RoundingFeatureCam:
    """32-entry (128 B) thermometer-coded RF-CAM with XOR+popcount matching and CLOCK replacement."""

    def __init__(self, entries: int = 32, feature_bits: int = 16) -> None:
        if entries <= 0:
            raise ValueError("entries must be positive")
        self.capacity = entries
        self.feature_bits = feature_bits
        self.entries: list[_RfCamEntry] = []
        self.clock_hand = 0

    def query(self, stream: int, layer: int, feature: int) -> int | None:
        query_code = thermometer_encode(feature, self.feature_bits)
        selected = -1
        best_dist = self.feature_bits + 1
        best_delta = -1
        for idx, entry in enumerate(self.entries):
            if entry.stream != stream or entry.layer != layer:
                continue
            dist = thermometer_distance(entry.thermometer, query_code)
            if dist < best_dist or (dist == best_dist and entry.delta > best_delta):
                selected = idx
                best_dist = dist
                best_delta = entry.delta
        if selected < 0:
            return None
        self.entries[selected].recent = True
        return self.entries[selected].delta

    def update(self, stream: int, layer: int, feature: int, delta: int) -> None:
        if delta <= 0:
            raise ValueError("RF-CAM update must request at least one layer")
        code = thermometer_encode(feature, self.feature_bits)
        for entry in self.entries:
            if (entry.stream, entry.layer, entry.thermometer) == (stream, layer, code):
                entry.recent = True
                if delta == entry.delta:
                    entry.confidence = min(3, entry.confidence + 1)
                elif entry.confidence > 0:
                    entry.confidence -= 1
                else:
                    entry.delta = delta
                    entry.confidence = 1
                return
        item = _RfCamEntry(
            stream=stream, layer=layer, thermometer=code, delta=delta, confidence=1, recent=True
        )
        if len(self.entries) < self.capacity:
            self.entries.append(item)
            return
        while self.entries[self.clock_hand].recent:
            self.entries[self.clock_hand].recent = False
            self.clock_hand = (self.clock_hand + 1) % self.capacity
        self.entries[self.clock_hand] = item
        self.clock_hand = (self.clock_hand + 1) % self.capacity


# Backward-compatible alias
RoundingFeatureTable = RoundingFeatureCam


@dataclass
class MergedRefinementRequest:
    gaussian_id: int
    stream: int
    current_layer: int
    target_layer: int
    waiting_pixel_mask: int


class RefinementRequestMerger:
    """32-entry RRM: merges per-pixel requests for the same Gaussian on its dominant stream."""

    def __init__(self, entries: int = 32) -> None:
        self.capacity = entries
        self._table: dict[int, MergedRefinementRequest] = {}
        self.total_pixel_requests = 0
        self.merged_pixel_requests = 0

    def submit(
        self,
        gaussian_id: int,
        stream: int,
        current_layer: int,
        target_layer: int,
        pixel_index: int = 0,
    ) -> bool:
        """Merge into an active entry or allocate a new one; returns False if deferred (other stream/full)."""
        self.total_pixel_requests += 1
        bit = 1 << (pixel_index & 0xFF)
        existing = self._table.get(gaussian_id)
        if existing is not None:
            if existing.stream != stream:
                # Secondary stream stays in CBRU context until dominant stream returns
                return False
            existing.target_layer = max(existing.target_layer, target_layer)
            existing.waiting_pixel_mask |= bit
            self.merged_pixel_requests += 1
            return True
        if len(self._table) >= self.capacity:
            return False
        self._table[gaussian_id] = MergedRefinementRequest(
            gaussian_id=gaussian_id,
            stream=stream,
            current_layer=current_layer,
            target_layer=target_layer,
            waiting_pixel_mask=bit,
        )
        return True

    def drain_window(self) -> list[MergedRefinementRequest]:
        items = list(self._table.values())
        self._table.clear()
        return items

    @property
    def active_entries(self) -> int:
        return len(self._table)


class RefinementBurstGenerator:
    """32-entry RBG: assembles 8 B Morton-group refinement sub-blocks into aligned 64 B DRAM bursts."""

    def __init__(
        self,
        entries: int = 32,
        burst_bytes: int = 64,
        refinement_block_bytes: int = 8,
    ) -> None:
        self.capacity = entries
        self.burst_bytes = burst_bytes
        self.refinement_block_bytes = refinement_block_bytes
        self.blocks_per_burst = burst_bytes // refinement_block_bytes
        self._assembled: dict[tuple[int, int, int], set[int]] = {}
        self.issued_bursts = 0
        self.useful_blocks = 0

    def add_block(self, stream: int, layer: int, group_id: int) -> bool:
        """Add one Morton-group refinement block; flushes immediately when burst reaches 8/8 blocks."""
        burst_id = group_id // self.blocks_per_burst
        sub_block = group_id % self.blocks_per_burst
        key = (stream, layer, burst_id)
        if key not in self._assembled and len(self._assembled) >= self.capacity:
            self.flush_all()
        blocks = self._assembled.setdefault(key, set())
        blocks.add(sub_block)
        if len(blocks) == self.blocks_per_burst:
            self.issued_bursts += 1
            self.useful_blocks += len(blocks)
            del self._assembled[key]
            return True
        return False

    def flush_all(self) -> int:
        flushed = len(self._assembled)
        for blocks in self._assembled.values():
            self.issued_bursts += 1
            self.useful_blocks += len(blocks)
        self._assembled.clear()
        return flushed

    @property
    def burst_utilization(self) -> float:
        if self.issued_bursts == 0:
            return 1.0
        return self.useful_blocks / (self.issued_bursts * self.blocks_per_burst)


class RefinementLayerBuffer:
    """2 KB RLB: buffers returned refinement bursts and dispatches geometry->PRU, appearance->GCU."""

    def __init__(self, capacity_bytes: int = 2048, burst_bytes: int = 64) -> None:
        self.capacity_bytes = capacity_bytes
        self.burst_bytes = burst_bytes
        self.max_lines = capacity_bytes // burst_bytes
        self.geometry_dispatches = 0
        self.appearance_dispatches = 0

    def receive_burst(self, stream: int, blocks: int) -> str:
        # Streams 0..3 represent geometry (pos/scale/rot/opacity-vis); streams 4..6 represent RGB SH
        if stream < 4:
            self.geometry_dispatches += blocks
            return "PRU"
        self.appearance_dispatches += blocks
        return "GCU"


@dataclass(frozen=True)
class DynamicLoadingResult:
    rounded: tuple[tuple[float, ...], ...]
    final_layers: tuple[int, ...]
    layer_reads: int
    load_requests: int
    feature_hits: int
    feature_misses: int
    feature_updates: int
    rrm_merged_requests: int
    rbg_issued_bursts: int
    rbg_burst_utilization: float


def dynamic_blending_load(
    lower_by_layer: Sequence[Sequence[Sequence[float]]],
    upper_by_layer: Sequence[Sequence[Sequence[float]]],
    stream_ids: Sequence[int],
    start_layers: Sequence[int],
    table: RoundingFeatureCam,
    refinement_bits: int = 4,
    group_size: int = 16,
    rrm_entries: int = 32,
    rbg_entries: int = 32,
) -> DynamicLoadingResult:
    """Replay Stage 4 (RF-CAM + RRM + RBG + RLB) over nested Blending output intervals."""
    events = len(lower_by_layer)
    if events == 0 or len(upper_by_layer) != events:
        raise ValueError("interval sequences must be nonempty and aligned")
    layer_states = len(lower_by_layer[0])
    if layer_states < 2:
        raise ValueError("dynamic loading requires at least two layer states")
    maximum_layer = layer_states - 1

    rrm = RefinementRequestMerger(entries=rrm_entries)
    rbg = RefinementBurstGenerator(entries=rbg_entries)
    rlb = RefinementLayerBuffer()

    rounded: list[tuple[float, ...]] = []
    final_layers: list[int] = []
    layer_reads = 0
    hits = 0
    misses = 0
    updates = 0

    for event in range(events):
        current = int(start_layers[event])
        if current < 0 or current > maximum_layer:
            raise ValueError("start layer outside encoded range")
        stream = int(stream_ids[event])
        gaussian_id = event // 2  # pairs of neighboring pixels share each Gaussian
        group_id = gaussian_id // group_size
        queries: list[tuple[int, int, int]] = []

        while not all(
            same_fp32_rounding(lo, hi)
            for lo, hi in zip(lower_by_layer[event][current], upper_by_layer[event][current], strict=True)
        ):
            remaining = maximum_layer - current
            if remaining == 0:
                raise AssertionError("final correction layer did not close the output interval")
            feature = blending_rounding_feature(
                lower_by_layer[event][current],
                upper_by_layer[event][current],
                remaining,
                refinement_bits,
            )
            predicted = table.query(stream, current, feature)
            if predicted is None:
                misses += 1
                predicted = 1
            else:
                hits += 1
            queries.append((stream, current, feature))
            target = min(maximum_layer, current + predicted)
            layer_reads += target - current
            rrm.submit(gaussian_id, stream, current, target, pixel_index=event)
            current = target

        for q_stream, q_layer, q_feature in queries:
            table.update(q_stream, q_layer, q_feature, current - q_layer)
            updates += 1

        if (event + 1) % rrm_entries == 0 or event == events - 1:
            for req in rrm.drain_window():
                for layer in range(req.current_layer + 1, req.target_layer + 1):
                    rbg.add_block(req.stream, layer, req.gaussian_id // group_size)
                    rlb.receive_burst(req.stream, 1)
            rbg.flush_all()

        resolved = tuple(to_fp32(v) for v in lower_by_layer[event][current])
        upper_resolved = tuple(to_fp32(v) for v in upper_by_layer[event][current])
        if any(fp32_bits(a) != fp32_bits(b) for a, b in zip(resolved, upper_resolved, strict=True)):
            raise AssertionError("dynamic loader returned an unresolved Blending interval")
        rounded.append(resolved)
        final_layers.append(current)
        _ = group_id

    return DynamicLoadingResult(
        rounded=tuple(rounded),
        final_layers=tuple(final_layers),
        layer_reads=layer_reads,
        load_requests=hits + misses,
        feature_hits=hits,
        feature_misses=misses,
        feature_updates=updates,
        rrm_merged_requests=rrm.merged_pixel_requests,
        rbg_issued_bursts=rbg.issued_bursts,
        rbg_burst_utilization=rbg.burst_utilization,
    )
