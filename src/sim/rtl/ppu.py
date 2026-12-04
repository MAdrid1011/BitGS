from __future__ import annotations

import math

from ..workload import WorkloadBatch
from .records import ModuleResult
from .spec import PpuSpec


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


class ProgressiveProjectionUnit:
    def __init__(self, spec: PpuSpec) -> None:
        self.spec = spec

    def evaluate(
        self,
        workload: WorkloadBatch,
        dynamic_loading: bool,
        coordinated_early_stop: bool,
    ) -> ModuleResult:
        n = workload.view_count
        coarse_batches = [_ceil_div(g, self.spec.lanes) for g in workload.gaussians]
        coarse_cycles = [b * self.spec.coarse_batch_cycles for b in coarse_batches]
        if dynamic_loading:
            group_count = [_ceil_div(g, self.spec.group_size) for g in workload.gaussians]
            group_batches = [_ceil_div(c, self.spec.lanes) for c in group_count]
            group_projection_cycles = [b * self.spec.coarse_batch_cycles for b in group_batches]
            initial_correction_batches = [
                _ceil_div(d, self.spec.lanes) for d in workload.depth_valid_gaussians
            ]
            initial_correction_cycles = [
                b * self.spec.combined_refinement_batch_cycles
                for b in initial_correction_batches
            ]
            coarse_cycles = [
                gp + ic
                for gp, ic in zip(group_projection_cycles, initial_correction_cycles, strict=True)
            ]
            refinement_layers = (
                workload.coordinated_refinement_layers
                if coordinated_early_stop
                else workload.required_refinement_layers
            )
            refinement_tasks = [
                math.ceil(float(v) * float(layer))
                for v, layer in zip(workload.visible_gaussians, refinement_layers, strict=True)
            ]
            refinement_batches = [_ceil_div(t, self.spec.lanes) for t in refinement_tasks]
            refinement_cycles = [
                b * self.spec.combined_refinement_batch_cycles for b in refinement_batches
            ]
            service_cycles = [
                max(c, r) for c, r in zip(coarse_cycles, refinement_cycles, strict=True)
            ]
        else:
            zeros = [0] * n
            group_count = list(zeros)
            group_batches = list(zeros)
            group_projection_cycles = list(zeros)
            initial_correction_cycles = list(zeros)
            refinement_tasks = list(zeros)
            refinement_cycles = list(zeros)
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
