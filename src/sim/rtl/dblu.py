from __future__ import annotations

import torch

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
        bursts = torch.ceil(logical_bytes / self.dram.burst_bytes).to(torch.int64)
        transferred_bytes = bursts.to(torch.float64) * self.dram.burst_bytes
        bandwidth_cycles = torch.ceil(
            transferred_bytes * self.clock_hz / self.dram.peak_read_bytes_per_second
        ).to(torch.int64)
        nonempty = (bursts > 0).to(torch.int64)
        cycles = bandwidth_cycles + nonempty * self.dram.cold_read_latency_cycles
        return ModuleResult(
            service_cycles=cycles,
            counters={
                "dblu_logical_bytes": logical_bytes,
                "dblu_transferred_bytes": transferred_bytes,
                "dblu_bursts": bursts,
            },
        )

