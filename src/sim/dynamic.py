from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .functional import fp32_bits, same_fp32_rounding


def blending_rounding_feature(
    lower: torch.Tensor,
    upper: torch.Tensor,
    remaining_layers: int,
    refinement_bits: int,
) -> int:
    """Return the capped rounding-uncertainty feature from one output interval."""
    if lower.shape != upper.shape or lower.numel() == 0:
        raise ValueError("rounding interval endpoints must have the same nonempty shape")
    if remaining_layers < 0 or refinement_bits <= 0:
        raise ValueError("remaining_layers must be nonnegative and refinement_bits positive")
    if not bool((torch.isfinite(lower) & torch.isfinite(upper) & (lower <= upper)).all()):
        raise ValueError("rounding interval must contain finite ordered endpoints")
    if remaining_layers == 0:
        return 0

    center = (lower.to(torch.float64) + upper.to(torch.float64)) * 0.5
    radius = (upper.to(torch.float64) - lower.to(torch.float64)) * 0.5
    rounded = center.to(torch.float32)
    negative_infinity = torch.full_like(rounded, -math.inf)
    positive_infinity = torch.full_like(rounded, math.inf)
    previous = torch.nextafter(rounded, negative_infinity).to(torch.float64)
    following = torch.nextafter(rounded, positive_infinity).to(torch.float64)
    rounded64 = rounded.to(torch.float64)
    lower_boundary = (previous + rounded64) * 0.5
    upper_boundary = (rounded64 + following) * 0.5
    boundary_distance = torch.minimum(center - lower_boundary, upper_boundary - center)
    ratio = torch.where(
        boundary_distance > 0,
        radius / boundary_distance,
        torch.full_like(radius, math.inf),
    )
    maximum_ratio = float(ratio.amax().item())
    if maximum_ratio == 0:
        uncertainty = 0
    elif math.isfinite(maximum_ratio):
        uncertainty = max(0, math.ceil(math.log2(maximum_ratio)))
    else:
        uncertainty = refinement_bits * remaining_layers
    return min(uncertainty, refinement_bits * remaining_layers)


@dataclass(frozen=True)
class DynamicLoadingResult:
    rounded: torch.Tensor
    final_layers: torch.Tensor
    layer_reads: int
    load_requests: int
    feature_hits: int
    feature_misses: int
    feature_updates: int


class RoundingFeatureTable:
    """Stateful RF-CAM model with nearest thermometer-feature matching and CLOCK replacement."""

    def __init__(self, entries: int) -> None:
        if entries <= 0:
            raise ValueError("entries must be positive")
        self.entries = entries
        self.valid = torch.zeros(entries, dtype=torch.bool)
        self.stream = torch.zeros(entries, dtype=torch.int64)
        self.layer = torch.zeros(entries, dtype=torch.int64)
        self.feature = torch.zeros(entries, dtype=torch.int64)
        self.delta = torch.ones(entries, dtype=torch.int64)
        self.recent = torch.zeros(entries, dtype=torch.bool)
        self.clock_hand = 0

    def query(self, stream: int, layer: int, feature: int) -> int | None:
        candidates = self.valid & (self.stream == stream) & (self.layer == layer)
        indices = torch.nonzero(candidates, as_tuple=False).flatten()
        if indices.numel() == 0:
            return None
        distances = (self.feature[indices] - feature).abs()
        minimum = distances.min()
        nearest = indices[distances == minimum]
        deltas = self.delta[nearest]
        selected = int(nearest[deltas.argmax()].item())
        self.recent[selected] = True
        return int(self.delta[selected].item())

    def _replacement_index(self) -> int:
        invalid = torch.nonzero(~self.valid, as_tuple=False).flatten()
        if invalid.numel():
            return int(invalid[0].item())
        while bool(self.recent[self.clock_hand]):
            self.recent[self.clock_hand] = False
            self.clock_hand = (self.clock_hand + 1) % self.entries
        selected = self.clock_hand
        self.clock_hand = (self.clock_hand + 1) % self.entries
        return selected

    def update(self, stream: int, layer: int, feature: int, delta: int) -> None:
        if delta <= 0:
            raise ValueError("a feature-table update must request at least one layer")
        exact = self.valid & (self.stream == stream) & (self.layer == layer) & (
            self.feature == feature
        )
        indices = torch.nonzero(exact, as_tuple=False).flatten()
        selected = int(indices[0].item()) if indices.numel() else self._replacement_index()
        self.valid[selected] = True
        self.stream[selected] = stream
        self.layer[selected] = layer
        self.feature[selected] = feature
        self.delta[selected] = max(delta, int(self.delta[selected].item())) if indices.numel() else delta
        self.recent[selected] = True


@torch.inference_mode()
def dynamic_blending_load(
    lower_by_layer: torch.Tensor,
    upper_by_layer: torch.Tensor,
    stream_ids: torch.Tensor,
    start_layers: torch.Tensor,
    table: RoundingFeatureTable,
    refinement_bits: int,
) -> DynamicLoadingResult:
    """Replay Stage 4 over precomputed nested Blending output intervals."""
    if lower_by_layer.shape != upper_by_layer.shape or lower_by_layer.ndim != 3:
        raise ValueError("interval tensors must have shape [events, layers + 1, outputs]")
    events, layer_states, outputs = lower_by_layer.shape
    if events == 0 or layer_states < 2 or outputs == 0:
        raise ValueError("dynamic loading requires nonempty events, layers, and outputs")
    if stream_ids.shape != (events,) or start_layers.shape != (events,):
        raise ValueError("stream_ids and start_layers must contain one value per event")
    if lower_by_layer.device.type != "cpu" or upper_by_layer.device.type != "cpu":
        raise ValueError("the stateful RF-CAM functional replay uses CPU tensors")
    if not bool((lower_by_layer <= upper_by_layer).all()):
        raise ValueError("all interval lower bounds must not exceed their upper bounds")
    if not bool((lower_by_layer[:, 1:] >= lower_by_layer[:, :-1]).all()):
        raise ValueError("successive lower bounds must be nested")
    if not bool((upper_by_layer[:, 1:] <= upper_by_layer[:, :-1]).all()):
        raise ValueError("successive upper bounds must be nested")

    maximum_layer = layer_states - 1
    rounded = torch.empty((events, outputs), dtype=torch.float32)
    final_layers = torch.empty(events, dtype=torch.int64)
    layer_reads = 0
    hits = 0
    misses = 0
    updates = 0
    for event in range(events):
        current = int(start_layers[event].item())
        if current < 0 or current > maximum_layer:
            raise ValueError("start layer is outside the encoded layer range")
        queries: list[tuple[int, int, int]] = []
        while not bool(
            same_fp32_rounding(
                lower_by_layer[event, current], upper_by_layer[event, current]
            ).all()
        ):
            remaining = maximum_layer - current
            if remaining == 0:
                raise AssertionError("the final correction layer does not close the output interval")
            feature = blending_rounding_feature(
                lower_by_layer[event, current],
                upper_by_layer[event, current],
                remaining,
                refinement_bits,
            )
            stream = int(stream_ids[event].item())
            predicted = table.query(stream, current, feature)
            if predicted is None:
                misses += 1
                predicted = 1
            else:
                hits += 1
            queries.append((stream, current, feature))
            target = min(maximum_layer, current + predicted)
            layer_reads += target - current
            current = target
        for stream, query_layer, feature in queries:
            table.update(stream, query_layer, feature, current - query_layer)
            updates += 1
        rounded[event] = lower_by_layer[event, current].to(torch.float32)
        final_layers[event] = current

    final_lower = lower_by_layer[torch.arange(events), final_layers]
    final_upper = upper_by_layer[torch.arange(events), final_layers]
    if not bool((fp32_bits(final_lower) == fp32_bits(final_upper)).all()):
        raise AssertionError("dynamic loader returned an unresolved Blending interval")
    return DynamicLoadingResult(
        rounded=rounded,
        final_layers=final_layers,
        layer_reads=layer_reads,
        load_requests=hits + misses,
        feature_hits=hits,
        feature_misses=misses,
        feature_updates=updates,
    )

