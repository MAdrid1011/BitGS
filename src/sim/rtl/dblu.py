from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
from typing import Sequence

from ..config import ARTIFACT_ROOT
from ..dynamic import (
    DynamicLoadingResult,
    RefinementBurstGenerator,
    RefinementLayerBuffer,
    RefinementRequestMerger,
    RoundingFeatureCam,
    dynamic_blending_load,
)
from ..functional import CameraModel, LayeredPlanarMemory
from ..workload import WorkloadBatch
from .ppu import CompactProjectionRecord, ProgressiveProjectionUnit
from .records import ModuleResult
from .spec import DbluSpec, DramSpec


class DynamicBitLevelLoadingUnit:
    """Stage 4 DBLU: 32-entry RF-CAM (128 B), 32-entry RRM, 32-entry RBG, and 2 KB RLB."""

    def __init__(self, spec: DbluSpec, dram: DramSpec, clock_hz: int) -> None:
        self.spec = spec
        self.dram = dram
        self.clock_hz = clock_hz
        self.rf_cam = RoundingFeatureCam(
            entries=spec.rf_cam_entries,
            feature_bits=spec.rf_cam_feature_bits,
        )
        self.rrm = RefinementRequestMerger(entries=spec.request_merge_entries)
        self.rbg = RefinementBurstGenerator(
            entries=spec.burst_assembly_entries,
            burst_bytes=dram.burst_bytes,
            refinement_block_bytes=8,
        )
        self.rlb = RefinementLayerBuffer(capacity_bytes=2048, burst_bytes=dram.burst_bytes)
        self.rf_cam_hits = 0
        self.rf_cam_misses = 0
        self.cancelled_layers = 0

    def reset_runtime_state(self) -> None:
        self.rf_cam = RoundingFeatureCam(
            entries=self.spec.rf_cam_entries,
            feature_bits=self.spec.rf_cam_feature_bits,
        )
        self.rrm = RefinementRequestMerger(entries=self.spec.request_merge_entries)
        self.rbg = RefinementBurstGenerator(
            entries=self.spec.burst_assembly_entries,
            burst_bytes=self.dram.burst_bytes,
            refinement_block_bytes=8,
        )
        self.rlb = RefinementLayerBuffer(capacity_bytes=2048, burst_bytes=self.dram.burst_bytes)
        self.rf_cam_hits = 0
        self.rf_cam_misses = 0
        self.cancelled_layers = 0

    def _resolve_lpddr5_timing(self) -> tuple[float, int, str]:
        """Resolve LPDDR5-6400 effective read bandwidth from Ramulator 2.0 co-simulation."""
        profile_path = ARTIFACT_ROOT / "results" / "bitgs_rtl" / "lpddr5_cosim.json"
        cosim_bin = ARTIFACT_ROOT / ".ae-build" / "rtl" / "sim-ramulator" / "bitgs_lpddr5_cosim"
        ram_cfg = ARTIFACT_ROOT / "configs" / "ramulator" / "bitgs_lpddr5.yaml"
        if not profile_path.is_file() and cosim_bin.is_file() and ram_cfg.is_file():
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    str(cosim_bin),
                    "--config",
                    str(ram_cfg),
                    "--bursts",
                    "32768",
                    "--outstanding",
                    "512",
                    "--streams",
                    "1",
                    "--stride-bytes",
                    str(self.dram.burst_bytes),
                    "--clock-hz",
                    str(self.clock_hz),
                    "--json-out",
                    str(profile_path),
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        if profile_path.is_file():
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            eff_bw = float(profile["effective_bandwidth_gb_s"]) * 1.0e9
            if eff_bw > 0.0:
                cold_lat = int(
                    round(float(profile.get("mean_read_latency_cycles", self.dram.cold_read_latency_cycles)))
                )
                return eff_bw, cold_lat, "ramulator2_lpddr5"
        return (
            float(self.dram.peak_read_bytes_per_second),
            int(self.dram.cold_read_latency_cycles),
            "peak_lpddr5_bound",
        )

    def evaluate(
        self,
        workload: WorkloadBatch,
        dynamic_loading: bool,
        coordinated_early_stop: bool,
    ) -> ModuleResult:
        if coordinated_early_stop:
            logical_bytes = workload.coordinated_read_bytes
        else:
            logical_bytes = (
                workload.dynamic_read_bytes if dynamic_loading else workload.base_read_bytes
            )
        eff_bw_bps, cold_latency, _ = self._resolve_lpddr5_timing()
        burst_bytes = self.dram.burst_bytes
        bursts = [math.ceil(b / burst_bytes) for b in logical_bytes]
        transferred_bytes = [float(b) * burst_bytes for b in bursts]
        cycles = [
            math.ceil(tb * self.clock_hz / eff_bw_bps)
            + (cold_latency if nb > 0 else 0)
            for tb, nb in zip(transferred_bytes, bursts, strict=True)
        ]
        return ModuleResult(
            service_cycles=cycles,
            counters={
                "dblu_logical_bytes": list(logical_bytes),
                "dblu_transferred_bytes": transferred_bytes,
                "dblu_bursts": bursts,
            },
        )

    def predict_and_load_refinement(
        self,
        *,
        record: CompactProjectionRecord,
        stream: int,
        current_layer: int,
        rounding_feature: int,
        pixel_index: int,
        max_layers: int,
        planar_mem: LayeredPlanarMemory,
        ppu: ProgressiveProjectionUnit,
        camera: CameraModel,
    ) -> int:
        """Closed-loop Stage 4 request: RF-CAM predict -> RRM merge -> RBG burst -> RLB dispatch (PRU/GCU)."""
        pred = self.rf_cam.query(stream, current_layer, rounding_feature)
        if pred is None:
            self.rf_cam_misses += 1
            delta = 1
        else:
            self.rf_cam_hits += 1
            delta = pred
        target_layer = min(max_layers, current_layer + delta)
        self.rrm.submit(
            gaussian_id=record.gaussian_id,
            stream=stream,
            current_layer=current_layer,
            target_layer=target_layer,
            pixel_index=pixel_index,
        )
        # Assemble and serve requested refinement layers via RBG -> Planar DRAM -> RLB
        for layer in range(current_layer + 1, target_layer + 1):
            planar_mem.read_refinement_layer(stream, layer, record.group_id)
            self.rbg.add_block(stream, layer, record.group_id)
            dest = self.rlb.receive_burst(stream, 1)
            if dest == "PRU":
                if stream == LayeredPlanarMemory.STREAM_POS:
                    ppu.refine_compact_record(record, "position", planar_mem, camera)
                elif stream in (LayeredPlanarMemory.STREAM_SCALE, LayeredPlanarMemory.STREAM_ROT):
                    ppu.refine_compact_record(record, "shape", planar_mem, camera)
        return target_layer

    def record_convergence_feedback(
        self,
        stream: int,
        query_layer: int,
        rounding_feature: int,
        used_delta: int,
        remaining_unread_layers: int,
    ) -> None:
        """Write actual consumed delta_k back to RF-CAM and tally backward-cancelled unread layers."""
        if used_delta > 0:
            self.rf_cam.update(stream, query_layer, rounding_feature, used_delta)
        if remaining_unread_layers > 0:
            self.cancelled_layers += remaining_unread_layers

    def flush_window(self) -> None:
        self.rrm.drain_window()
        self.rbg.flush_all()

    def execute_refinement_stream(
        self,
        lower_by_layer: Sequence[Sequence[Sequence[float]]],
        upper_by_layer: Sequence[Sequence[Sequence[float]]],
        stream_ids: Sequence[int],
        start_layers: Sequence[int],
        *,
        refinement_bits: int = 4,
        group_size: int = 16,
    ) -> DynamicLoadingResult:
        """Execute stateful Stage 4 RF-CAM + RRM + RBG + RLB replay using hardware-sized structures."""
        self.rf_cam = RoundingFeatureCam(
            entries=self.spec.rf_cam_entries,
            feature_bits=self.spec.rf_cam_feature_bits,
        )
        return dynamic_blending_load(
            lower_by_layer=lower_by_layer,
            upper_by_layer=upper_by_layer,
            stream_ids=stream_ids,
            start_layers=start_layers,
            table=self.rf_cam,
            refinement_bits=refinement_bits,
            group_size=group_size,
            rrm_entries=self.spec.request_merge_entries,
            rbg_entries=self.spec.burst_assembly_entries,
        )
