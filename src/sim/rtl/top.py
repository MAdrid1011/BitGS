from __future__ import annotations

import torch

from ..variants import Variant
from ..workload import WorkloadBatch
from .cbru import CrossChannelBitRenderingUnit
from .dblu import DynamicBitLevelLoadingUnit
from .ppu import ProgressiveProjectionUnit
from .qisu import QuantizedIntervalSortingUnit
from .records import HardwareResult
from .spec import HardwareSpec


class BitGSTop:
    def __init__(self, spec: HardwareSpec | None = None) -> None:
        self.spec = spec or HardwareSpec.load()
        self.ppu = ProgressiveProjectionUnit(self.spec.ppu)
        self.qisu = QuantizedIntervalSortingUnit(self.spec.qisu)
        self.dblu = DynamicBitLevelLoadingUnit(self.spec.dblu, self.spec.dram, self.spec.clock_hz)
        self.cbru = CrossChannelBitRenderingUnit(self.spec.cbru)

    def evaluate(self, workload: WorkloadBatch, variant: Variant) -> HardwareResult:
        if variant.backend != "asic":
            raise ValueError(f"hardware simulator cannot execute {variant.backend} variant")
        coordinated_early_stop = variant.dynamic_loading and variant.bit_rendering
        modules = {
            "ppu": self.ppu.evaluate(
                workload,
                variant.dynamic_loading,
                coordinated_early_stop,
            ),
            "qisu": self.qisu.evaluate(workload, variant.dynamic_loading),
            "dblu": self.dblu.evaluate(
                workload,
                variant.dynamic_loading,
                coordinated_early_stop,
            ),
            "cbru": self.cbru.evaluate(
                workload,
                variant.bit_rendering,
                coordinated_early_stop,
            ),
        }
        cycle_matrix = torch.stack([result.service_cycles for result in modules.values()])
        counters = {}
        for result in modules.values():
            overlap = set(counters) & set(result.counters)
            if overlap:
                raise AssertionError(f"duplicate RTL counters: {sorted(overlap)}")
            counters.update(result.counters)
        return HardwareResult(
            throughput_cycles=cycle_matrix.amax(dim=0),
            latency_cycles=cycle_matrix.sum(dim=0),
            module_cycles={name: result.service_cycles for name, result in modules.items()},
            counters=counters,
        )

