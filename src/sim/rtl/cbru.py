from __future__ import annotations

import math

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
        n = workload.view_count
        if coordinated_early_stop:
            blocks = workload.reused_coordinated_product_blocks
            raw_rounds = workload.coordinated_diagonal_rounds
            reuse_selected = [r < 1.0 for r in workload.partial_product_reuse_ratio]
        else:
            blocks = (
                workload.reused_diagonal_product_blocks
                if bit_rendering
                else workload.base_product_blocks
            )
            raw_rounds = workload.diagonal_rounds
            reuse_selected = (
                [r < 1.0 for r in workload.partial_product_reuse_ratio]
                if bit_rendering
                else [False] * n
            )
        rounds = [
            fc if sel else rr
            for sel, fc, rr in zip(
                reuse_selected, workload.reuse_final_checks, raw_rounds, strict=True
            )
        ]
        active_dppa_instances = self.spec.dppa_instances + (
            self.spec.reconfigurable_dppa_instances if bit_rendering else 0
        )
        multiplier_capacity = (
            active_dppa_instances * self.spec.partial_product_multipliers
        )
        product_cycles = [math.ceil(b / multiplier_capacity) for b in blocks]
        base_gcu_capacity = self.spec.gcu_lanes * self.spec.pixels_per_gcu_lane
        reuse_service_width = self.spec.reference_blending_lanes + self.spec.gcu_lanes
        service_width = [
            reuse_service_width if sel else base_gcu_capacity for sel in reuse_selected
        ]
        gcu_cycles = [
            (h + sw - 1) // sw
            for h, sw in zip(workload.hit_contributions, service_width, strict=True)
        ]
        if bit_rendering:
            check_capacity = (
                active_dppa_instances
                * self.spec.rounding_check_contexts_per_instance_per_cycle
            )
            check_cycles = [
                math.ceil(r * self.spec.diagonal_rounding_check_cycles / check_capacity)
                for r in rounds
            ]
            service_cycles = [
                max(g, p, c)
                for g, p, c in zip(gcu_cycles, product_cycles, check_cycles, strict=True)
            ]
        else:
            check_cycles = [0] * n
            service_cycles = [
                max(g, p) for g, p in zip(gcu_cycles, product_cycles, strict=True)
            ]
        return ModuleResult(
            service_cycles=service_cycles,
            counters={
                "cbru_partial_product_blocks": list(blocks),
                "cbru_active_dppa_instances": [active_dppa_instances] * n,
                "cbru_product_cycles": product_cycles,
                "cbru_gcu_cycles": gcu_cycles,
                "cbru_rounding_check_cycles": check_cycles,
                "cbru_partial_product_reuse_selected": [int(s) for s in reuse_selected],
                "cbru_partial_product_reuse_ratio": list(
                    workload.partial_product_reuse_ratio
                ),
                "cbru_service_width": service_width,
            },
        )
