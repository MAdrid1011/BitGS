from __future__ import annotations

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
        n = workload.view_count
        module_lists = [result.service_cycles for result in modules.values()]
        throughput_cycles = [max(col) for col in zip(*module_lists, strict=True)]
        latency_cycles = [sum(col) for col in zip(*module_lists, strict=True)]
        counters: dict[str, list[int] | list[float]] = {}
        for result in modules.values():
            counters.update(result.counters)
        return HardwareResult(
            throughput_cycles=throughput_cycles,
            latency_cycles=latency_cycles,
            module_cycles={name: result.service_cycles for name, result in modules.items()},
            counters=counters,
        )
