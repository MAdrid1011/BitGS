from __future__ import annotations

import torch

from .config import SimulatorSpec
from .dynamic import RoundingFeatureTable, dynamic_blending_load
from .functional import (
    LayeredGaussianCodec,
    contribution_aware_diagonal_fma,
    coordinated_loading_diagonal_fma,
    fp32_bits,
)
from .rtl import BitGSTop, HardwareSpec
from .variants import load_variants
from .workload import WorkloadRepository


_CODEC_VALIDATION_GAUSSIANS = 67
_CODEC_VALIDATION_COMPONENTS = 11
_FMA_VALIDATION_EVENTS = 4096
_DYNAMIC_VALIDATION_EVENTS = 64
_DYNAMIC_VALIDATION_STREAMS = 4


@torch.inference_mode()
def validate_core(device: str = "cpu") -> dict[str, object]:
    simulator = SimulatorSpec.load()
    hardware = HardwareSpec.load()
    if simulator.color_channels != hardware.cbru.color_channels:
        raise AssertionError("simulator and CBRU color-channel counts differ")
    if simulator.layered.group_size != hardware.ppu.group_size:
        raise AssertionError("simulator and PPU group sizes differ")
    if simulator.layered.refinement_layers != hardware.ppu.refinement_layers:
        raise AssertionError("simulator and PPU refinement-layer counts differ")
    variants = load_variants()
    repository = WorkloadRepository(
        simulator,
        digits_per_operand=hardware.cbru.digits_per_operand,
    )
    workload = repository.load()

    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    attributes = torch.randn(
        (_CODEC_VALIDATION_GAUSSIANS, _CODEC_VALIDATION_COMPONENTS),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    codec = LayeredGaussianCodec(
        group_size=simulator.layered.group_size,
        initial_bits=simulator.layered.initial_bits,
        refinement_bits=simulator.layered.refinement_bits,
        refinement_layers=simulator.layered.refinement_layers,
    )
    encoded = codec.encode(attributes)
    reconstructed = encoded.reconstruct()
    residual = (attributes - reconstructed).abs()
    if not bool(torch.isfinite(reconstructed).all()):
        raise AssertionError("layered reconstruction is not finite")
    if not bool((encoded.residual_bounds[1:] <= encoded.residual_bounds[:-1] + 1e-30).all()):
        raise AssertionError("layered residual bounds are not monotone")

    sample_shape = (_FMA_VALIDATION_EVENTS,)
    accumulator = torch.rand(
        (*sample_shape, hardware.cbru.color_channels),
        generator=generator,
        device=device,
    )
    visibility = torch.rand(sample_shape, generator=generator, device=device)
    color = torch.randn(
        (*sample_shape, hardware.cbru.color_channels),
        generator=generator,
        device=device,
    )
    diagonal = contribution_aware_diagonal_fma(
        accumulator,
        visibility,
        color,
        digit_bits=hardware.cbru.digit_bits,
        digits_per_operand=hardware.cbru.digits_per_operand,
    )
    if not bool((diagonal.generated_blocks <= hardware.cbru.digits_per_operand**2).all()):
        raise AssertionError("diagonal product generated more than the full block matrix")
    coordinated = coordinated_loading_diagonal_fma(
        accumulator,
        visibility,
        color,
        digit_bits=hardware.cbru.digit_bits,
        digits_per_operand=hardware.cbru.digits_per_operand,
        initial_bits=simulator.layered.initial_bits,
        refinement_layers=simulator.layered.refinement_layers,
    )
    if not bool(
        (fp32_bits(coordinated.rounded) == fp32_bits(diagonal.rounded)).all()
    ):
        raise AssertionError("coordinated loading changes the target binary32 result")
    if not bool(
        (
            coordinated.generated_blocks
            <= diagonal.generated_blocks
        ).all()
    ):
        raise AssertionError("coordinated loading exceeds standalone diagonal work")
    if not bool(
        (coordinated.refinement_layers <= simulator.layered.refinement_layers).all()
    ):
        raise AssertionError("coordinated loading exceeds the encoded refinement range")

    target = torch.linspace(
        0.125,
        0.875,
        _DYNAMIC_VALIDATION_EVENTS,
        dtype=torch.float32,
    )
    following = torch.nextafter(target, torch.full_like(target, torch.inf))
    ulp = (following.to(torch.float64) - target.to(torch.float64)).unsqueeze(-1)
    radius_scales = torch.tensor(
        [
            2.0 ** (simulator.layered.refinement_layers - layer)
            for layer in range(simulator.layered.refinement_layers)
        ]
        + [0.0],
        dtype=torch.float64,
    )
    centers = target.to(torch.float64)[:, None, None].expand(
        -1,
        simulator.layered.refinement_layers + 1,
        hardware.cbru.color_channels + 1,
    )
    radii = ulp[:, None, :].expand_as(centers) * radius_scales[None, :, None]
    table = RoundingFeatureTable(hardware.dblu.rf_cam_entries)
    dynamic = dynamic_blending_load(
        centers - radii,
        centers + radii,
        torch.arange(_DYNAMIC_VALIDATION_EVENTS) % _DYNAMIC_VALIDATION_STREAMS,
        torch.zeros(_DYNAMIC_VALIDATION_EVENTS, dtype=torch.int64),
        table,
        simulator.layered.refinement_bits,
    )
    expected_dynamic = target[:, None].expand(-1, hardware.cbru.color_channels + 1)
    if not bool((fp32_bits(dynamic.rounded) == fp32_bits(expected_dynamic)).all()):
        raise AssertionError("dynamic loading does not preserve the resolved output")
    if dynamic.load_requests >= dynamic.layer_reads:
        raise AssertionError("rounding-feature reuse did not merge progressive load requests")

    top = BitGSTop(hardware)
    asic = {variant.id: top.evaluate(workload, variant) for variant in variants if variant.backend == "asic"}
    if not all(
        a <= b
        for a, b in zip(
            asic["asic_bitgs"].throughput_cycles,
            asic["asic_dynamic_loading"].throughput_cycles,
            strict=True,
        )
    ):
        raise AssertionError("complete ASIC is slower than technique 1")
    if not all(
        a <= b
        for a, b in zip(
            asic["asic_bitgs"].throughput_cycles,
            asic["asic_bit_rendering"].throughput_cycles,
            strict=True,
        )
    ):
        raise AssertionError("complete ASIC is slower than technique 2")
    return {
        "views": workload.view_count,
        "codec_max_abs_residual": float(residual.max().item()),
        "codec_mean_abs_residual": float(residual.mean().item()),
        "diagonal_mean_blocks": float(diagonal.generated_blocks.to(torch.float64).mean().item()),
        "coordinated_mean_blocks": float(
            coordinated.generated_blocks.to(torch.float64).mean().item()
        ),
        "coordinated_mean_refinement_layers": float(
            coordinated.refinement_layers.to(torch.float64).mean().item()
        ),
        "diagonal_bitwise_checksum": int(fp32_bits(diagonal.rounded).to(torch.int64).sum().item()),
        "dynamic_layer_reads": dynamic.layer_reads,
        "dynamic_load_requests": dynamic.load_requests,
        "dynamic_feature_hits": dynamic.feature_hits,
        "dynamic_feature_misses": dynamic.feature_misses,
        "asic_complete_monotonic": True,
    }

