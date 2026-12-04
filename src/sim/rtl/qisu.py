from __future__ import annotations

from ..workload import WorkloadBatch
from .records import ModuleResult
from .spec import QisuSpec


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
