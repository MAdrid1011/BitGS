from __future__ import annotations

import math
from typing import Sequence

from ..dynamic import (
    DynamicLoadingResult,
    RefinementBurstGenerator,
    RefinementLayerBuffer,
    RefinementRequestMerger,
    RoundingFeatureCam,
    dynamic_blending_load,
)
from ..workload import WorkloadBatch
from .records import ModuleResult
from .spec import DbluSpec, DramSpec


class DynamicBitLevelLoadingUnit:
    """Stage 4 DBLU: 32-entry RF-CAM (128 B), 32-entry RRM, 32-entry RBG, and 2 KB RLB."""

    def __init__(self, spec: DbluSpec, dram: DramSpec, clock_hz: int) -> None:
        self.spec = spec
        self.dram = dram
        self.clock_hz = clock_hz
        self.rf_cam = RoundingFeatureCam(entries=spec.rf_cam_entries)
        self.rrm = RefinementRequestMerger(entries=spec.request_merge_entries)
        self.rbg = RefinementBurstGenerator(
            entries=spec.burst_assembly_entries,
            burst_bytes=dram.burst_bytes,
            refinement_block_bytes=8,
        )
        self.rlb = RefinementLayerBuffer(capacity_bytes=2048, burst_bytes=dram.burst_bytes)

    def evaluate(
        self,
        workload: WorkloadBatch,
        dynamic_loading: bool,
        coordinated_early_stop: bool,
    ) -> ModuleResult:
        if coordinated_early_stop:
            logical_bytes = workload.coordinated_read_bytes
        else:
            logical_bytes = (
                workload.dynamic_read_bytes if dynamic_loading else workload.base_read_bytes
            )
        burst_bytes = self.dram.burst_bytes
        bursts = [math.ceil(b / burst_bytes) for b in logical_bytes]
        transferred_bytes = [float(b) * burst_bytes for b in bursts]
        cycles = [
            math.ceil(tb * self.clock_hz / self.dram.peak_read_bytes_per_second)
            + (self.dram.cold_read_latency_cycles if nb > 0 else 0)
            for tb, nb in zip(transferred_bytes, bursts, strict=True)
        ]
        return ModuleResult(
            service_cycles=cycles,
            counters={
                "dblu_logical_bytes": list(logical_bytes),
                "dblu_transferred_bytes": transferred_bytes,
                "dblu_bursts": bursts,
            },
        )

    def execute_refinement_stream(
        self,
        lower_by_layer: Sequence[Sequence[Sequence[float]]],
        upper_by_layer: Sequence[Sequence[Sequence[float]]],
        stream_ids: Sequence[int],
        start_layers: Sequence[int],
        *,
        refinement_bits: int = 4,
        group_size: int = 16,
    ) -> DynamicLoadingResult:
        """Execute stateful Stage 4 RF-CAM + RRM + RBG + RLB replay using hardware-sized structures."""
        self.rf_cam = RoundingFeatureCam(entries=self.spec.rf_cam_entries)
        return dynamic_blending_load(
            lower_by_layer=lower_by_layer,
            upper_by_layer=upper_by_layer,
            stream_ids=stream_ids,
            start_layers=start_layers,
            table=self.rf_cam,
            refinement_bits=refinement_bits,
            group_size=group_size,
            rrm_entries=self.spec.request_merge_entries,
            rbg_entries=self.spec.burst_assembly_entries,
        )
