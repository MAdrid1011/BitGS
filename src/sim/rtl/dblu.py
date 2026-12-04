from __future__ import annotations

import math

from ..workload import WorkloadBatch
from .records import ModuleResult
from .spec import DbluSpec, DramSpec


class DynamicBitLevelLoadingUnit:
    def __init__(self, spec: DbluSpec, dram: DramSpec, clock_hz: int) -> None:
        self.spec = spec
        self.dram = dram
        self.clock_hz = clock_hz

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
