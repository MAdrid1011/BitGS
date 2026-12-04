from __future__ import annotations

from dataclasses import dataclass

import torch

from .cuda import CudaServiceRates
from .variants import Variant
from .workload import WorkloadBatch


@dataclass(frozen=True)
class GpuResult:
    frame_ms: torch.Tensor
    memory_ms: torch.Tensor
    product_ms: torch.Tensor
    fixed_ms: torch.Tensor
    counters: dict[str, torch.Tensor]


class CudaDataflowModel:
    """Compose service rates measured by the CUDA replay kernels over full-view work."""

    def __init__(self, rates: CudaServiceRates) -> None:
        for name, value in rates.__dict__.items():
            if isinstance(value, (int, float)) and value <= 0:
                raise ValueError(f"CUDA service rate {name} must be positive")
        self.rates = rates

    def evaluate(self, workload: WorkloadBatch, variant: Variant) -> GpuResult:
        if variant.backend != "gpu":
            raise ValueError(f"CUDA dataflow model cannot execute {variant.backend} variant")
        coordinated = variant.dynamic_loading and variant.bit_rendering
        if coordinated:
            logical_bytes = workload.coordinated_read_bytes
            blocks = workload.reused_coordinated_product_blocks
            product_rate = self.rates.coordinated_product_blocks_per_ms
        else:
            logical_bytes = (
                workload.dynamic_read_bytes
                if variant.dynamic_loading
                else workload.base_read_bytes
            )
            blocks = (
                workload.reused_diagonal_product_blocks
                if variant.bit_rendering
                else workload.base_product_blocks
            )
            product_rate = (
                self.rates.diagonal_product_blocks_per_ms
                if variant.bit_rendering
                else self.rates.full_product_blocks_per_ms
            )
        memory_ms = logical_bytes / self.rates.memory_bytes_per_ms
        product_ms = blocks / product_rate
        frame_ms = workload.fixed_gpu_ms + memory_ms + product_ms
        return GpuResult(
            frame_ms=frame_ms,
            memory_ms=memory_ms,
            product_ms=product_ms,
            fixed_ms=workload.fixed_gpu_ms,
            counters={
                "gpu_logical_bytes": logical_bytes,
                "gpu_partial_product_blocks": blocks,
                "gpu_coordinated_refinement_layers": (
                    workload.coordinated_refinement_layers
                    if coordinated
                    else workload.required_refinement_layers
                ),
            },
        )

