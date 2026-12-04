from __future__ import annotations

import torch

from ..workload import WorkloadBatch
from .records import ModuleResult
from .spec import CbruSpec


class CrossChannelBitRenderingUnit:
    def __init__(self, spec: CbruSpec) -> None:
        self.spec = spec

    def evaluate(
        self,
        workload: WorkloadBatch,
        bit_rendering: bool,
        coordinated_early_stop: bool,
    ) -> ModuleResult:
        reuse_selected = torch.zeros_like(workload.hit_contributions, dtype=torch.bool)
        if coordinated_early_stop:
            blocks = workload.reused_coordinated_product_blocks
            rounds = workload.coordinated_diagonal_rounds
            reuse_selected = workload.partial_product_reuse_ratio < 1.0
        else:
            blocks = (
                workload.reused_diagonal_product_blocks
                if bit_rendering
                else workload.base_product_blocks
            )
            rounds = workload.diagonal_rounds
            if bit_rendering:
                reuse_selected = workload.partial_product_reuse_ratio < 1.0
        rounds = torch.where(
            reuse_selected,
            workload.reuse_final_checks,
            rounds,
        )
        active_dppa_instances = self.spec.dppa_instances + (
            self.spec.reconfigurable_dppa_instances if bit_rendering else 0
        )
        multiplier_capacity = (
            active_dppa_instances * self.spec.partial_product_multipliers
        )
        product_cycles = torch.ceil(blocks / multiplier_capacity).to(torch.int64)
        base_gcu_capacity = self.spec.gcu_lanes * self.spec.pixels_per_gcu_lane
        reuse_service_width = self.spec.reference_blending_lanes + self.spec.gcu_lanes
        service_width = torch.where(
            reuse_selected,
            torch.full_like(workload.hit_contributions, reuse_service_width),
            torch.full_like(workload.hit_contributions, base_gcu_capacity),
        )
        gcu_cycles = torch.ceil(workload.hit_contributions / service_width).to(torch.int64)
        if bit_rendering:
            check_capacity = (
                active_dppa_instances
                * self.spec.rounding_check_contexts_per_instance_per_cycle
            )
            check_cycles = torch.ceil(
                rounds
                * self.spec.diagonal_rounding_check_cycles
                / check_capacity
            ).to(torch.int64)
            service_cycles = torch.maximum(
                gcu_cycles,
                torch.maximum(product_cycles, check_cycles),
            )
        else:
            check_cycles = torch.zeros_like(product_cycles)
            service_cycles = torch.maximum(gcu_cycles, product_cycles)
        return ModuleResult(
            service_cycles=service_cycles,
            counters={
                "cbru_partial_product_blocks": blocks,
                "cbru_active_dppa_instances": torch.full_like(
                    product_cycles,
                    active_dppa_instances,
                ),
                "cbru_product_cycles": product_cycles,
                "cbru_gcu_cycles": gcu_cycles,
                "cbru_rounding_check_cycles": check_cycles,
                "cbru_partial_product_reuse_selected": reuse_selected.to(torch.int64),
                "cbru_partial_product_reuse_ratio": workload.partial_product_reuse_ratio,
                "cbru_service_width": service_width,
            },
        )

