from __future__ import annotations

import torch

from ..workload import WorkloadBatch
from .records import ModuleResult
from .spec import QisuSpec


class QuantizedIntervalSortingUnit:
    def __init__(self, spec: QisuSpec) -> None:
        self.spec = spec

    def evaluate(self, workload: WorkloadBatch, dynamic_loading: bool) -> ModuleResult:
        passes = workload.dynamic_sort_passes if dynamic_loading else workload.base_sort_passes
        key_passes = workload.intersections * passes
        cycles = torch.div(
            key_passes + self.spec.keys_per_cycle - 1,
            self.spec.keys_per_cycle,
            rounding_mode="floor",
        )
        return ModuleResult(
            service_cycles=cycles,
            counters={"qisu_key_passes": key_passes, "qisu_passes": passes},
        )

