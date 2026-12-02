from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModuleResult:
    service_cycles: torch.Tensor
    counters: dict[str, torch.Tensor]


@dataclass(frozen=True)
class HardwareResult:
    throughput_cycles: torch.Tensor
    latency_cycles: torch.Tensor
    module_cycles: dict[str, torch.Tensor]
    counters: dict[str, torch.Tensor]

