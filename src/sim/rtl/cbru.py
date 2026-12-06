from __future__ import annotations

import math
from typing import Sequence

from ..functional import (
    CrossChannelProductCompactor,
    DiagonalPartialProductArray,
    PartialProductReuseTable,
    fp32_bits,
    to_fp32,
)
from ..workload import WorkloadBatch
from .records import ModuleResult
from .spec import CbruSpec


class GaussianContributionUnit:
    """6-lane SIMD-4 GCU with 32-entry SH color register and 18-DPPA dynamic slice reconfiguration."""

    def __init__(self, spec: CbruSpec) -> None:
        self.lanes = spec.gcu_lanes
        self.pixels_per_lane = spec.pixels_per_gcu_lane
        self.reconfigurable_dppas = spec.reconfigurable_dppa_instances
        self.sh_color_register: dict[int, tuple[float, float, float]] = {}
        self.sh_register_capacity = spec.contexts

    def evaluate_gaussian_pixels(
        self,
        gaussian_id: int,
        sh_dc_rgb: tuple[float, float, float],
        opacity: float,
        pixel_transmittances: Sequence[float],
        pixel_mahalanobis_sq: Sequence[float],
    ) -> list[tuple[int, float, float, tuple[float, float, float]]]:
        """Compute (pixel_idx, w = T*alpha, T_new = T*(1-alpha), cached_rgb) across 4-pixel SIMD vectors."""
        if gaussian_id not in self.sh_color_register:
            if len(self.sh_color_register) >= self.sh_register_capacity:
                oldest = next(iter(self.sh_color_register))
                del self.sh_color_register[oldest]
            # Degree-0 SH constant C0 = 0.28209479177387814 + 0.5 bias, clamped >= 0
            c0 = 0.28209479177387814
            self.sh_color_register[gaussian_id] = tuple(
                to_fp32(max(0.0, 0.5 + c0 * ch)) for ch in sh_dc_rgb
            )
        color = self.sh_color_register[gaussian_id]
        results: list[tuple[int, float, float, tuple[float, float, float]]] = []
        for pix_idx, (t_val, m2) in enumerate(zip(pixel_transmittances, pixel_mahalanobis_sq, strict=True)):
            if t_val < 1e-4:
                continue
            alpha = min(0.99, opacity * math.exp(-0.5 * m2))
            if alpha < (1.0 / 255.0):
                continue
            w = to_fp32(t_val * alpha)
            t_new = to_fp32(t_val * (1.0 - alpha))
            results.append((pix_idx, w, t_new, color))
        return results


class CrossChannelBitRenderingUnit:
    """Stage 5 CBRU: 6-lane GCU, 46 resident DPPAs (+18 reconfigurable), CPC, and 2 KB Reuse Table."""

    def __init__(self, spec: CbruSpec) -> None:
        self.spec = spec
        self.gcu = GaussianContributionUnit(spec)
        self.dppa = DiagonalPartialProductArray(
            digit_bits=spec.digit_bits,
            digits_per_operand=spec.digits_per_operand,
            color_channels=spec.color_channels,
        )
        self.cpc = CrossChannelProductCompactor(
            contexts=spec.contexts,
            multipliers=spec.partial_product_multipliers,
            digit_bits=spec.digit_bits,
            digits_per_operand=spec.digits_per_operand,
        )
        self.reuse_table = PartialProductReuseTable(
            slots=spec.partial_product_reuse_slots,
            color_channels=spec.color_channels,
            digits_per_operand=spec.digits_per_operand,
            digit_bits=spec.digit_bits,
        )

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

    def execute_tile_blending(
        self,
        gaussians: Sequence[tuple[int, tuple[float, float, float], float, Sequence[float]]],
        num_pixels: int = 32,
        *,
        use_reuse_table: bool = True,
    ) -> dict[str, object]:
        """Execute GCU + DPPA + CPC + 2 KB Partial-Product Reuse Table over a tile and check FP32 bit-exactness."""
        pixel_rgb = [[0.0, 0.0, 0.0] for _ in range(num_pixels)]
        pixel_t = [1.0] * num_pixels
        ref_rgb = [[0.0, 0.0, 0.0] for _ in range(num_pixels)]
        ref_t = [1.0] * num_pixels

        reuse = (
            PartialProductReuseTable(
                slots=self.spec.partial_product_reuse_slots,
                color_channels=self.spec.color_channels,
                digits_per_operand=self.spec.digits_per_operand,
                digit_bits=self.spec.digit_bits,
            )
            if use_reuse_table
            else None
        )
        total_cpc_cycles = 0
        util_samples: list[float] = []
        total_blocks = 0
        total_updates = 0

        for gid, sh_dc, opacity, mahalanobis_sq in gaussians:
            active = self.gcu.evaluate_gaussian_pixels(
                gid, sh_dc, opacity, pixel_t, mahalanobis_sq
            )
            if not active:
                continue
            # Auto-fallback check: use reuse table only when shared pixels justify table fills
            table_for_gaussian = reuse if (reuse is not None and len(active) >= 4) else None
            if reuse is not None and table_for_gaussian is None:
                reuse.fallbacks += 1

            for start in range(0, len(active), self.spec.contexts):
                chunk = active[start : start + self.spec.contexts]
                batch_tasks = [
                    (gid, tuple(pixel_rgb[pidx]), w, col)
                    for pidx, w, _, col in chunk
                ]
                out = self.cpc.execute_batch(batch_tasks, reuse_table=table_for_gaussian)
                total_cpc_cycles += int(out["cycles"])
                util_samples.append(float(out["multiplier_utilization"]))
                total_blocks += sum(out["blocks_per_context"])
                total_updates += len(chunk)
                for (pidx, w, t_new, col), new_rgb in zip(chunk, out["results"], strict=True):
                    pixel_rgb[pidx] = list(new_rgb)
                    pixel_t[pidx] = t_new
                    # Reference full FP32 blending
                    for ch in range(3):
                        ref_rgb[pidx][ch] = to_fp32(float(ref_rgb[pidx][ch]) + float(w) * float(col[ch]))
                    ref_t[pidx] = t_new

        bit_mismatches = sum(
            1
            for p in range(num_pixels)
            for ch in range(3)
            if fp32_bits(pixel_rgb[p][ch]) != fp32_bits(ref_rgb[p][ch])
        )
        if bit_mismatches != 0:
            raise AssertionError(f"CBRU tile blending had {bit_mismatches} FP32 bit mismatches")

        return {
            "pixels": num_pixels,
            "blended_updates": total_updates,
            "fp32_bit_mismatches": bit_mismatches,
            "cpc_cycles": total_cpc_cycles,
            "mean_cpc_multiplier_utilization": sum(util_samples) / max(1, len(util_samples)),
            "mean_blocks_per_channel": total_blocks / max(1, total_updates * 3),
            "reuse_table_hits": reuse.hits if reuse is not None else 0,
            "reuse_table_fills": reuse.fills if reuse is not None else 0,
            "reuse_table_fallbacks": reuse.fallbacks if reuse is not None else 0,
            "active_dppa_budget": self.spec.dppa_instances + self.spec.reconfigurable_dppa_instances,
        }
