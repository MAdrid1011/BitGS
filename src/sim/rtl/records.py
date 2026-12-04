from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModuleResult:
    service_cycles: list[int]
    counters: dict[str, list[int] | list[float]]


@dataclass(frozen=True)
class HardwareResult:
    throughput_cycles: list[int]
    latency_cycles: list[int]
    module_cycles: dict[str, list[int]]
    counters: dict[str, list[int] | list[float]]
