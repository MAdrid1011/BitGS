from __future__ import annotations

import math
from typing import Sequence

from ..dynamic import blending_rounding_feature
from ..functional import (
    CameraModel,
    CrossChannelProductCompactor,
    DiagonalPartialProductArray,
    DppaIncrementalState,
    LayeredPlanarMemory,
    PartialProductReuseTable,
    eval_sh_basis_deg3,
    fp32_bits,
    same_fp32_rounding,
    to_fp32,
)
from ..workload import WorkloadBatch
from .dblu import DynamicBitLevelLoadingUnit
from .ppu import CompactProjectionRecord, ProgressiveProjectionUnit
from .records import ModuleResult
from .spec import CbruSpec


class TilePixelStateBuffer:
    """Two ping-pong 256-entry (16x16 tile) 128-bit pixel state buffers with per-pixel busy bitmap."""

    def __init__(self, pixels_per_buffer: int = 256) -> None:
        self.pixels_per_buffer = pixels_per_buffer
        self.active_bank = 0
        self.rgb = [
            [[0.0, 0.0, 0.0] for _ in range(pixels_per_buffer)]
            for _ in range(2)
        ]
        self.transmittance = [[1.0] * pixels_per_buffer for _ in range(2)]
        self.busy_bitmap = [0, 0]

    def reset_active_tile(self) -> None:
        b = self.active_bank
        for p in range(self.pixels_per_buffer):
            self.rgb[b][p] = [0.0, 0.0, 0.0]
            self.transmittance[b][p] = 1.0
        self.busy_bitmap[b] = 0

    def swap_ping_pong(self) -> None:
        self.active_bank ^= 1

    def acquire_pixel(self, pixel_idx: int) -> tuple[tuple[float, float, float], float]:
        b = self.active_bank
        mask = 1 << pixel_idx
        if self.busy_bitmap[b] & mask:
            raise RuntimeError(f"pixel {pixel_idx} busy hazard violated")
        self.busy_bitmap[b] |= mask
        c = self.rgb[b][pixel_idx]
        return (c[0], c[1], c[2]), self.transmittance[b][pixel_idx]

    def commit_pixel(self, pixel_idx: int, new_rgb: tuple[float, float, float], new_t: float) -> None:
        b = self.active_bank
        self.rgb[b][pixel_idx] = [to_fp32(new_rgb[0]), to_fp32(new_rgb[1]), to_fp32(new_rgb[2])]
        self.transmittance[b][pixel_idx] = to_fp32(new_t)
        self.busy_bitmap[b] &= ~(1 << pixel_idx)


class GaussianContributionUnit:
    """6-lane SIMD-4 GCU with 32-entry SH color/basis register and 18-DPPA slice reconfiguration."""

    def __init__(self, spec: CbruSpec) -> None:
        self.lanes = spec.gcu_lanes
        self.pixels_per_lane = spec.pixels_per_gcu_lane
        self.reconfigurable_dppas = spec.reconfigurable_dppa_instances
        self.sh_color_register: dict[int, tuple[tuple[float, ...], tuple[float, float, float], int, int]] = {}
        self.sh_register_capacity = spec.color_register_entries

    def cache_or_update_sh_color(
        self,
        gaussian_id: int,
        view_dir: tuple[float, float, float],
        planar_mem: LayeredPlanarMemory,
        sh_layer: int,
        pos_layer: int = 0,
    ) -> tuple[float, float, float]:
        """Evaluate 16-term degree-3 SH on tile entry, refreshing basis on position update and color on SH refinement."""
        cached = self.sh_color_register.get(gaussian_id)
        if cached is not None and cached[2] == sh_layer and cached[3] == pos_layer:
            return cached[1]
        if cached is not None and cached[3] == pos_layer:
            basis = cached[0]
        else:
            if gaussian_id not in self.sh_color_register and len(self.sh_color_register) >= self.sh_register_capacity:
                oldest = next(iter(self.sh_color_register))
                del self.sh_color_register[oldest]
            basis = eval_sh_basis_deg3(view_dir)
        rgb = planar_mem.scene.decode_sh_rgb(gaussian_id, sh_layer, basis)
        self.sh_color_register[gaussian_id] = (basis, rgb, sh_layer, pos_layer)
        return rgb

    def evaluate_gaussian_pixels(
        self,
        gaussian_id: int,
        sh_dc_rgb: tuple[float, float, float],
        opacity: float,
        pixel_transmittances: Sequence[float],
        pixel_mahalanobis_sq: Sequence[float],
    ) -> list[tuple[int, float, float, tuple[float, float, float]]]:
        c0 = 0.28209479177387814
        color = tuple(to_fp32(max(0.0, 0.5 + c0 * ch)) for ch in sh_dc_rgb)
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
    """Stage 5 CBRU: ping-pong TilePixelStateBuffer, 6-lane GCU, 46+18 DPPAs, CPC, and 2 KB Reuse Table."""

    def __init__(self, spec: CbruSpec) -> None:
        self.spec = spec
        self.pixel_buffer = TilePixelStateBuffer(pixels_per_buffer=spec.pixels_per_buffer)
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

    def execute_tile_closed_loop(
        self,
        ordered_records: Sequence[CompactProjectionRecord],
        tile_x: int,
        tile_y: int,
        planar_mem: LayeredPlanarMemory,
        ppu: ProgressiveProjectionUnit,
        dblu: DynamicBitLevelLoadingUnit,
        camera: CameraModel,
        *,
        tile_size: int = 16,
    ) -> dict[str, object]:
        """Closed-loop Stage 4 (DBLU) <-> Stage 5 (CBRU) <-> PRU execution over one 16x16 tile."""
        self.pixel_buffer.reset_active_tile()
        self.gcu.sh_color_register.clear()
        reuse = PartialProductReuseTable(
            slots=self.spec.partial_product_reuse_slots,
            color_channels=self.spec.color_channels,
            digits_per_operand=self.spec.digits_per_operand,
            digit_bits=self.spec.digit_bits,
        )
        max_layers = ppu.spec.refinement_layers
        scene = planar_mem.scene
        x0 = tile_x * tile_size
        y0 = tile_y * tile_size
        num_pixels = tile_size * tile_size

        total_updates = 0
        total_dppa_continuations = 0
        total_cpc_cycles = 0
        cpc_utils: list[float] = []
        total_blocks = 0

        # Track per-Gaussian current loaded appearance layers (opacity & RGB SH)
        op_layers: dict[int, int] = {}
        sh_layers: dict[int, int] = {}

        for rec in ordered_records:
            gid = rec.gaussian_id
            op_l = op_layers.get(gid, 0)
            sh_l = sh_layers.get(gid, 0)
            # Include all non-saturated pixels in the tile (interval check inside loop skips out-of-footprint)
            bank = self.pixel_buffer.active_bank
            candidate_pixels = [
                pidx
                for pidx in range(num_pixels)
                if self.pixel_buffer.transmittance[bank][pidx] >= 1e-4
            ]
            if not candidate_pixels:
                continue

            # Pre-filter pixels guaranteed outside 18.0 Mahalanobis^2 even under max geometry residual
            inv_a0, inv_b0, inv_c0 = rec.inverse_cov2()
            eig_inv_max = 0.5 * ((inv_a0 + inv_c0) + math.sqrt((inv_a0 - inv_c0) ** 2 + 4.0 * inv_b0 * inv_b0))
            p_res0 = max(scene.position.residual_bound_for(gid, rec.layer_pos))
            s_res0 = max(scene.log_scale.residual_bound_for(gid, rec.layer_shape))
            r_res0 = max(scene.rotation_tangent.residual_bound_for(gid, rec.layer_shape))
            z_min0 = max(0.25, rec.depth - rec.depth_error)
            dx_pad0 = (
                max(camera.fx, camera.fy)
                * (sum(abs(v) for v in camera.rot[0]) * p_res0 + (abs(rec.cam_pos[0]) + abs(rec.cam_pos[1])) * rec.depth_error / z_min0)
                / z_min0
            )
            shp_scale0 = math.exp(2.0 * s_res0) * (1.0 + 4.0 * r_res0)
            filtered_pixels: list[int] = []
            for pidx in candidate_pixels:
                lx = pidx % tile_size
                ly = pidx // tile_size
                dx = (x0 + lx + 0.5) - rec.screen_x
                dy = (y0 + ly + 0.5) - rec.screen_y
                m2_cur = inv_a0 * dx * dx + 2.0 * inv_b0 * dx * dy + inv_c0 * dy * dy
                rad_cur = math.sqrt(max(0.0, m2_cur))
                rad_min = max(0.0, rad_cur - math.sqrt(max(0.0, eig_inv_max)) * 2.0 * dx_pad0)
                m2_lo = (rad_min * rad_min) / max(1.0, shp_scale0)
                if m2_lo <= 18.0:
                    filtered_pixels.append(pidx)

            if not filtered_pixels:
                continue

            use_reuse = len(filtered_pixels) >= 4
            if not use_reuse:
                reuse.fallbacks += 1
            active_reuse = reuse if use_reuse else None

            # Stage 4/5 closed-loop per pixel in tile: check interval -> request DBLU if needed -> DPPA/CPC
            cpc_batch: list[tuple[int, int, tuple[float, float, float], float, float, tuple[float, float, float]]] = []

            for pidx in filtered_pixels:
                acc_rgb, t_val = self.pixel_buffer.acquire_pixel(pidx)
                lx = pidx % tile_size
                ly = pidx // tile_size
                px = x0 + lx + 0.5
                py = y0 + ly + 0.5

                # Start from currently available prefix layers and refine via DBLU until [L, U] closes
                csa_states: list[DppaIncrementalState | None] = [None, None, None]
                resolved_rgb = list(acc_rgb)
                resolved_t = t_val
                queries: list[tuple[int, int, int]] = []
                skipped_pixel = False

                while True:
                    inv_a, inv_b, inv_c = rec.inverse_cov2()
                    dx = px - rec.screen_x
                    dy = py - rec.screen_y
                    m2 = inv_a * dx * dx + 2.0 * inv_b * dx * dy + inv_c * dy * dy
                    logit_op = scene.logit_opacity.reconstruct_gaussian(gid, op_l)[0]
                    opacity = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit_op))))
                    rgb = self.gcu.cache_or_update_sh_color(gid, rec.cam_pos, planar_mem, sh_l, rec.layer_pos)
                    sh_basis = self.gcu.sh_color_register[gid][0]

                    # Strictly sound residual bounds from unread planar layers
                    pos_r = max(scene.position.residual_bound_for(gid, rec.layer_pos))
                    s_r = max(scene.log_scale.residual_bound_for(gid, rec.layer_shape))
                    r_r = max(scene.rotation_tangent.residual_bound_for(gid, rec.layer_shape))
                    op_r = scene.logit_opacity.residual_bound_for(gid, op_l)[0]
                    sh_bounds = scene.sh_coeffs.residual_bound_for(gid, sh_l)

                    # Exact monotone sigmoid interval for opacity
                    op_lo = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit_op - op_r))))
                    op_hi = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit_op + op_r))))

                    # Strictly sound Mahalanobis^2 interval [m2_lo, m2_hi] under unread pos/scale/rot bounds
                    if pos_r == 0.0 and s_r == 0.0 and r_r == 0.0:
                        m2_lo = m2_hi = m2
                    else:
                        eig_inv = 0.5 * ((inv_a + inv_c) + math.sqrt((inv_a - inv_c) ** 2 + 4.0 * inv_b * inv_b))
                        z_min = max(0.25, rec.depth - rec.depth_error)
                        dx_pad = (
                            max(camera.fx, camera.fy)
                            * (
                                (sum(abs(v) for v in camera.rot[0]) + sum(abs(v) for v in camera.rot[1])) * pos_r
                                + (abs(rec.cam_pos[0]) + abs(rec.cam_pos[1])) * rec.depth_error / z_min
                            )
                            / z_min
                        )
                        rad = math.sqrt(max(0.0, m2))
                        d_rad = math.sqrt(max(0.0, eig_inv)) * 2.0 * dx_pad
                        # Account for scale, rotation, and Jacobian depth perturbation
                        j_scale = (rec.depth + rec.depth_error) / z_min
                        shp_factor = math.exp(2.0 * s_r) * (1.0 + 6.0 * r_r) * (j_scale * j_scale)
                        m2_lo = (max(0.0, rad - d_rad) ** 2) / max(1.0, shp_factor)
                        m2_hi = ((rad + d_rad) ** 2) * shp_factor

                    # Footprint skip if entire m2 interval is strictly above 18.0
                    if m2_lo > 18.0:
                        skipped_pixel = True
                        break

                    alpha = min(0.99, opacity * math.exp(-0.5 * m2))
                    alpha_lo = 0.0 if m2_hi > 18.0 else min(0.99, op_lo * math.exp(-0.5 * m2_hi))
                    alpha_hi = min(0.99, op_hi * math.exp(-0.5 * m2_lo))

                    # Exact alpha-threshold skip if entire interval stays below 1/255
                    if alpha_hi < (1.0 / 255.0):
                        skipped_pixel = True
                        break

                    # Exact triangle-inequality SH color error bound per channel (+ view-dir shift if pos unread)
                    b_cnt = scene.sh_basis_count
                    cam_norm = max(0.25, math.sqrt(sum(v * v for v in rec.cam_pos)))
                    dir_err = (2.0 * math.sqrt(3.0) * pos_r / cam_norm) if pos_r > 0.0 else 0.0
                    sh_l1_norm = sum(abs(v) for v in scene.sh_coeffs.reconstruct_gaussian(gid, sh_l)) / 3.0 if dir_err > 0.0 else 0.0
                    d_color = [
                        sum(abs(sh_basis[b]) * sh_bounds[ch * b_cnt + b] for b in range(b_cnt))
                        + dir_err * 4.0 * sh_l1_norm
                        for ch in range(3)
                    ]

                    w = to_fp32(t_val * alpha)
                    t_new = to_fp32(t_val * (1.0 - alpha))
                    t_lo = t_val * (1.0 - alpha_hi)
                    t_hi = t_val * (1.0 - alpha_lo)

                    w_lo = t_val * alpha_lo
                    w_hi = t_val * alpha_hi
                    err_c = []
                    for ch in range(3):
                        c_lo = max(0.0, rgb[ch] - d_color[ch])
                        c_hi = rgb[ch] + d_color[ch]
                        prod_cur = float(w) * float(rgb[ch])
                        err_c.append(max(abs(w_hi * c_hi - prod_cur), abs(prod_cur - w_lo * c_lo)))

                    avail_digits = min(
                        self.spec.digits_per_operand,
                        2 + min(rec.layer_pos, rec.layer_shape, op_l, sh_l),
                    )
                    # Require unambiguous acceptance (alpha_lo >= 1/255 and m2_hi <= 18.0) before early commit
                    unambiguous_hit = (m2_hi <= 18.0) and (alpha_lo >= (1.0 / 255.0))
                    all_closed = unambiguous_hit and same_fp32_rounding(t_lo, t_hi)
                    lowers = [t_lo]
                    uppers = [t_hi]
                    for ch in range(3):
                        done_ch, val_ch, st_ch, (lo_ch, hi_ch) = self.dppa.evaluate_prefix_incremental(
                            csa_states[ch],
                            acc_rgb[ch],
                            w,
                            rgb[ch],
                            available_digits=avail_digits,
                            unread_error_bound=err_c[ch],
                            gaussian_id=gid,
                            channel=ch,
                            reuse_table=active_reuse,
                        )
                        csa_states[ch] = st_ch
                        resolved_rgb[ch] = val_ch
                        lowers.append(lo_ch)
                        uppers.append(hi_ch)
                        if not done_ch:
                            all_closed = False

                    at_full_precision = (
                        rec.layer_pos >= max_layers
                        and rec.layer_shape >= max_layers
                        and op_l >= max_layers
                        and sh_l >= max_layers
                    )
                    if all_closed or at_full_precision:
                        if m2 > 18.0 or alpha < (1.0 / 255.0):
                            skipped_pixel = True
                        else:
                            resolved_t = t_new
                            cpc_batch.append((pidx, gid, acc_rgb, w, resolved_t, rgb))
                        break

                    # Select dominant attribute stream with largest remaining error contribution
                    candidates: list[tuple[float, int, int]] = []
                    if rec.layer_pos < max_layers and pos_r > 0.0:
                        candidates.append(((alpha_hi - alpha_lo + dir_err) * (1.0 + sum(rgb)), LayeredPlanarMemory.STREAM_POS, rec.layer_pos))
                    if rec.layer_shape < max_layers and (s_r > 0.0 or r_r > 0.0):
                        candidates.append(((alpha_hi - alpha_lo) * 0.95 * (1.0 + sum(rgb)), LayeredPlanarMemory.STREAM_SCALE, rec.layer_shape))
                    if op_l < max_layers and op_r > 0.0:
                        candidates.append(((op_hi - op_lo) * math.exp(-0.5 * m2_lo) * (1.0 + sum(rgb)), LayeredPlanarMemory.STREAM_OPACITY, op_l))
                    if sh_l < max_layers and max(sh_bounds) > 0.0:
                        candidates.append((t_val * alpha_hi * sum(d_color), LayeredPlanarMemory.STREAM_SH_R, sh_l))
                    if not candidates:
                        if m2 > 18.0 or alpha < (1.0 / 255.0):
                            skipped_pixel = True
                        else:
                            resolved_t = t_new
                            cpc_batch.append((pidx, gid, acc_rgb, w, resolved_t, rgb))
                        break

                    _, dom_stream, cur_k = max(candidates, key=lambda x: x[0])
                    feat = blending_rounding_feature(
                        lowers, uppers, remaining_layers=max_layers - cur_k, refinement_bits=4
                    )
                    queries.append((dom_stream, cur_k, feat))
                    new_l = dblu.predict_and_load_refinement(
                        record=rec,
                        stream=dom_stream,
                        current_layer=cur_k,
                        rounding_feature=feat,
                        pixel_index=pidx,
                        max_layers=max_layers,
                        planar_mem=planar_mem,
                        ppu=ppu,
                        camera=camera,
                    )
                    if dom_stream == LayeredPlanarMemory.STREAM_POS:
                        reuse.invalidate(gid)
                    elif dom_stream == LayeredPlanarMemory.STREAM_OPACITY:
                        op_l = new_l
                        op_layers[gid] = op_l
                    elif dom_stream >= LayeredPlanarMemory.STREAM_SH_R:
                        sh_l = new_l
                        sh_layers[gid] = sh_l
                        reuse.invalidate(gid)
                        planar_mem.read_refinement_layer(LayeredPlanarMemory.STREAM_SH_G, sh_l, rec.group_id)
                        planar_mem.read_refinement_layer(LayeredPlanarMemory.STREAM_SH_B, sh_l, rec.group_id)

                # Tally DPPA continuations & feed actual delta_k back to RF-CAM + cancel unread layers
                for st in csa_states:
                    if st is not None:
                        total_dppa_continuations += st.continuations
                final_layer_by_stream = {
                    LayeredPlanarMemory.STREAM_POS: rec.layer_pos,
                    LayeredPlanarMemory.STREAM_SCALE: rec.layer_shape,
                    LayeredPlanarMemory.STREAM_OPACITY: op_l,
                    LayeredPlanarMemory.STREAM_SH_R: sh_l,
                }
                for q_stream, q_k, q_feat in queries:
                    fin_k = final_layer_by_stream.get(q_stream, max_layers)
                    dblu.record_convergence_feedback(
                        q_stream, q_k, q_feat, fin_k - q_k, max_layers - fin_k
                    )
                if not queries:
                    # Early-stopped at initial prefix without any Stage 4 refinement fetch
                    dblu.cancelled_layers += (
                        (max_layers - rec.layer_pos)
                        + (max_layers - rec.layer_shape)
                        + (max_layers - op_l)
                        + (max_layers - sh_l)
                    )

                if skipped_pixel:
                    self.pixel_buffer.commit_pixel(pidx, acc_rgb, t_val)

            # Execute active pixels for this Gaussian through CPC (cross-channel compaction + reuse table)
            for start in range(0, len(cpc_batch), self.spec.contexts):
                chunk = cpc_batch[start : start + self.spec.contexts]
                tasks = [(gid, acc, w, col) for _, gid, acc, w, _, col in chunk]
                out = self.cpc.execute_batch(tasks, reuse_table=active_reuse)
                total_cpc_cycles += int(out["cycles"])
                cpc_utils.append(float(out["multiplier_utilization"]))
                total_blocks += sum(out["blocks_per_context"])
                total_updates += len(chunk)
                for (pidx, _, _, _, t_new, _), final_rgb in zip(chunk, out["results"], strict=True):
                    self.pixel_buffer.commit_pixel(pidx, final_rgb, t_new)

        dblu.flush_window()
        bank = self.pixel_buffer.active_bank
        if self.pixel_buffer.busy_bitmap[bank] != 0:
            raise AssertionError("TilePixelStateBuffer busy bitmap not cleared after tile drain")

        return {
            "tile": (tile_x, tile_y),
            "pixels": num_pixels,
            "blended_updates": total_updates,
            "pixel_rgb": [tuple(c) for c in self.pixel_buffer.rgb[bank]],
            "pixel_transmittance": list(self.pixel_buffer.transmittance[bank]),
            "cpc_cycles": total_cpc_cycles,
            "mean_cpc_multiplier_utilization": sum(cpc_utils) / max(1, len(cpc_utils)),
            "mean_blocks_per_channel": total_blocks / max(1, total_updates * 3),
            "dppa_incremental_continuations": total_dppa_continuations,
            "reuse_table_hits": reuse.hits,
            "reuse_table_fills": reuse.fills,
            "reuse_table_fallbacks": reuse.fallbacks,
            "active_dppa_budget": self.spec.dppa_instances + self.spec.reconfigurable_dppa_instances,
        }

    def execute_tile_blending(
        self,
        gaussians: Sequence[tuple[int, tuple[float, float, float], float, Sequence[float]]],
        num_pixels: int = 32,
        *,
        use_reuse_table: bool = True,
    ) -> dict[str, object]:
        """Standalone CBRU tile blending helper verifying bit-exact FP32 RGB updates."""
        pixel_rgb = [[0.0, 0.0, 0.0] for _ in range(num_pixels)]
        pixel_t = [1.0] * num_pixels
        ref_rgb = [[0.0, 0.0, 0.0] for _ in range(num_pixels)]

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
                    for ch in range(3):
                        ref_rgb[pidx][ch] = to_fp32(float(ref_rgb[pidx][ch]) + float(w) * float(col[ch]))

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
