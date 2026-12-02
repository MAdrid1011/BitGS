from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import statistics
from typing import Callable

import torch
from torch.utils.cpp_extension import load

from ..config import CUDA_UINT4_BYTES, CudaReplaySpec


_EXTENSION = None


def _load_extension():
    global _EXTENSION
    if _EXTENSION is None:
        source_root = Path(__file__).resolve().parent
        sources = [source_root / "extension.cpp", source_root / "replay.cu"]
        digest = hashlib.sha256()
        for source in sources:
            digest.update(source.read_bytes())
        name = f"bitgs_cuda_{digest.hexdigest()[:12]}"
        _EXTENSION = load(
            name=name,
            sources=[str(source) for source in sources],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _EXTENSION


def _median_cuda_ms(
    operation: Callable[[], None], warmup: int, iterations: int, minimum_duration_ms: float
) -> float:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    probe_start = torch.cuda.Event(enable_timing=True)
    probe_end = torch.cuda.Event(enable_timing=True)
    probe_start.record()
    operation()
    probe_end.record()
    probe_end.synchronize()
    probe_ms = max(float(probe_start.elapsed_time(probe_end)), torch.finfo(torch.float32).eps)
    operations_per_sample = max(1, int(minimum_duration_ms / probe_ms + 0.999999))
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iterations):
        start.record()
        for _ in range(operations_per_sample):
            operation()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)) / operations_per_sample)
    return statistics.median(samples)


@dataclass(frozen=True)
class CudaServiceRates:
    memory_bytes_per_ms: float
    full_product_blocks_per_ms: float
    diagonal_product_blocks_per_ms: float
    coordinated_product_blocks_per_ms: float
    full_product_sample_ms: float
    diagonal_product_sample_ms: float
    coordinated_product_sample_ms: float
    product_sample_events: int


class CudaReplayEngine:
    def __init__(self, spec: CudaReplaySpec, digit_bits: int, digits_per_operand: int) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA replay requires a CUDA-capable PyTorch installation")
        if digit_bits <= 0 or digits_per_operand <= 0:
            raise ValueError("digit configuration must be positive")
        self.spec = spec
        self.digit_bits = digit_bits
        self.digits_per_operand = digits_per_operand
        self.extension = _load_extension()
        self.device = torch.device("cuda")

    def _memory_rate(self) -> float:
        payload = torch.arange(
            self.spec.memory_window_bytes,
            dtype=torch.uint8,
            device=self.device,
        )
        maximum_threads = self.spec.maximum_cuda_blocks * self.spec.threads_per_block
        vector_count = self.spec.memory_window_bytes // CUDA_UINT4_BYTES
        active_threads = min(maximum_threads, vector_count)
        blocks = (active_threads + self.spec.threads_per_block - 1) // self.spec.threads_per_block
        output = torch.empty(
            blocks * self.spec.threads_per_block,
            dtype=torch.int32,
            device=self.device,
        )
        elapsed = _median_cuda_ms(
            lambda: self.extension.memory_replay(
                payload,
                output,
                self.spec.memory_window_bytes,
                self.spec.threads_per_block,
            ),
            self.spec.warmup_iterations,
            self.spec.timed_iterations,
            self.spec.minimum_timed_duration_ms,
        )
        return self.spec.memory_window_bytes / elapsed

    def _product_rate(self, costs: torch.Tensor) -> tuple[float, float]:
        costs = costs.to(device=self.device, dtype=torch.uint8, non_blocking=False).contiguous()
        output = torch.empty(len(costs), dtype=torch.int32, device=self.device)
        elapsed = _median_cuda_ms(
            lambda: self.extension.product_replay(
                costs, output, self.digit_bits, self.spec.threads_per_block
            ),
            self.spec.warmup_iterations,
            self.spec.timed_iterations,
            self.spec.minimum_timed_duration_ms,
        )
        blocks = int(costs.to(torch.int64).sum().item())
        if blocks <= 0:
            raise ValueError("product replay sample contains no generated blocks")
        return blocks / elapsed, elapsed

    def calibrate(
        self,
        diagonal_costs: torch.Tensor,
        coordinated_costs: torch.Tensor,
    ) -> CudaServiceRates:
        if diagonal_costs.ndim != 1 or diagonal_costs.numel() == 0:
            raise ValueError("diagonal_costs must be a nonempty vector")
        if coordinated_costs.shape != diagonal_costs.shape:
            raise ValueError("coordinated and diagonal samples must have matching shapes")
        if diagonal_costs.numel() > self.spec.maximum_product_events:
            raise ValueError("diagonal cost sample exceeds configured maximum_product_events")
        if coordinated_costs.to(torch.int64).sum() > diagonal_costs.to(torch.int64).sum():
            raise ValueError("coordinated sample increases aggregate diagonal work")
        full_cost = self.digits_per_operand**2
        full_costs = torch.full_like(diagonal_costs, full_cost)
        full_rate, full_ms = self._product_rate(full_costs)
        diagonal_rate, diagonal_ms = self._product_rate(diagonal_costs)
        coordinated_rate, coordinated_ms = self._product_rate(coordinated_costs)
        return CudaServiceRates(
            memory_bytes_per_ms=self._memory_rate(),
            full_product_blocks_per_ms=full_rate,
            diagonal_product_blocks_per_ms=diagonal_rate,
            coordinated_product_blocks_per_ms=coordinated_rate,
            full_product_sample_ms=full_ms,
            diagonal_product_sample_ms=diagonal_ms,
            coordinated_product_sample_ms=coordinated_ms,
            product_sample_events=len(diagonal_costs),
        )

