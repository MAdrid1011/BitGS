from __future__ import annotations

import torch

from ..workload import WorkloadBatch
from .records import ModuleResult
from .spec import PpuSpec


def _ceil_div_tensor(values: torch.Tensor, divisor: int) -> torch.Tensor:
    return torch.div(values + divisor - 1, divisor, rounding_mode="floor")


class ProgressiveProjectionUnit:
    def __init__(self, spec: PpuSpec) -> None:
        self.spec = spec

    def evaluate(
        self,
        workload: WorkloadBatch,
        dynamic_loading: bool,
        coordinated_early_stop: bool,
    ) -> ModuleResult:
        coarse_batches = _ceil_div_tensor(workload.gaussians, self.spec.lanes)
        coarse_cycles = coarse_batches * self.spec.coarse_batch_cycles
        if dynamic_loading:
            group_count = _ceil_div_tensor(workload.gaussians, self.spec.group_size)
            group_batches = _ceil_div_tensor(group_count, self.spec.lanes)
            group_projection_cycles = group_batches * self.spec.coarse_batch_cycles
            initial_correction_batches = _ceil_div_tensor(
                workload.depth_valid_gaussians, self.spec.lanes
            )
            initial_correction_cycles = (
                initial_correction_batches * self.spec.combined_refinement_batch_cycles
            )
            coarse_cycles = group_projection_cycles + initial_correction_cycles
            refinement_layers = (
                workload.coordinated_refinement_layers
                if coordinated_early_stop
                else workload.required_refinement_layers
            )
            refinement_tasks = torch.ceil(
                workload.visible_gaussians.to(torch.float64) * refinement_layers
            ).to(torch.int64)
            refinement_batches = _ceil_div_tensor(refinement_tasks, self.spec.lanes)
            refinement_cycles = refinement_batches * self.spec.combined_refinement_batch_cycles
            service_cycles = torch.maximum(coarse_cycles, refinement_cycles)
        else:
            group_count = torch.zeros_like(workload.gaussians)
            group_batches = torch.zeros_like(workload.gaussians)
            group_projection_cycles = torch.zeros_like(workload.gaussians)
            initial_correction_cycles = torch.zeros_like(workload.gaussians)
            refinement_tasks = torch.zeros_like(workload.gaussians)
            refinement_cycles = torch.zeros_like(workload.gaussians)
            service_cycles = coarse_cycles
        return ModuleResult(
            service_cycles=service_cycles,
            counters={
                "ppu_coarse_batches": coarse_batches,
                "ppu_group_count": group_count,
                "ppu_group_batches": group_batches,
                "ppu_group_projection_cycles": group_projection_cycles,
                "ppu_initial_correction_cycles": initial_correction_cycles,
                "ppu_refinement_tasks": refinement_tasks,
                "ppu_refinement_cycles": refinement_cycles,
            },
        )

