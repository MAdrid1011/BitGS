from __future__ import annotations

from dataclasses import dataclass

import torch

from .numeric import (
    BINARY32_EXPONENT_BIAS,
    BINARY32_EXPONENT_BITS,
    BINARY32_FRACTION_BITS,
    BINARY32_MIN_SUBNORMAL_EXPONENT,
    BINARY32_SIGNIFICAND_BITS,
)
from .workload import diagonal_schedule


@dataclass(frozen=True)
class LayeredEncoding:
    base: torch.Tensor
    exponents: torch.Tensor
    corrections: torch.Tensor
    residual_bounds: torch.Tensor
    valid_per_group: torch.Tensor
    original_count: int

    @property
    def group_size(self) -> int:
        return int(self.corrections.shape[2])

    @property
    def layer_count(self) -> int:
        return int(self.corrections.shape[0])

    def reconstruct(self, layers: int | torch.Tensor | None = None) -> torch.Tensor:
        if layers is None:
            layers = self.layer_count
        scale = torch.ldexp(
            torch.ones_like(self.exponents, dtype=self.base.dtype), self.exponents.to(torch.int32)
        )
        terms = self.corrections.to(self.base.dtype) * scale[:, :, None, :]
        if isinstance(layers, int):
            if layers < 0 or layers > self.layer_count:
                raise ValueError(f"layers must be in [0, {self.layer_count}]")
            correction = terms[:layers].sum(dim=0) if layers else torch.zeros_like(terms[0])
        else:
            expected = self.corrections.shape[1:3]
            if tuple(layers.shape) != tuple(expected):
                raise ValueError(f"per-Gaussian layer tensor must have shape {expected}")
            layer_ids = torch.arange(self.layer_count, device=layers.device)[:, None, None]
            correction = (terms * (layer_ids < layers[None, :, :, None])).sum(dim=0)
        decoded = self.base[:, None, :] + correction
        return decoded.reshape(-1, decoded.shape[-1])[: self.original_count]


class LayeredGaussianCodec:
    def __init__(
        self,
        group_size: int,
        initial_bits: int,
        refinement_bits: int,
        refinement_layers: int,
    ) -> None:
        for name, value in (
            ("group_size", group_size),
            ("initial_bits", initial_bits),
            ("refinement_bits", refinement_bits),
            ("refinement_layers", refinement_layers),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if initial_bits > 8 or refinement_bits > 8:
            raise ValueError("the packed artifact stores each correction in signed int8")
        self.group_size = group_size
        self.layer_bits = (initial_bits,) + (refinement_bits,) * refinement_layers

    @torch.inference_mode()
    def encode(self, attributes: torch.Tensor) -> LayeredEncoding:
        if attributes.ndim != 2 or not attributes.is_floating_point():
            raise ValueError("attributes must be a floating tensor with shape [gaussians, components]")
        if not bool(torch.isfinite(attributes).all()):
            raise ValueError("attributes contain non-finite values")
        count, components = attributes.shape
        if count == 0 or components == 0:
            raise ValueError("attributes must be nonempty")
        groups = (count + self.group_size - 1) // self.group_size
        padded_count = groups * self.group_size
        padded = torch.zeros((padded_count, components), dtype=attributes.dtype, device=attributes.device)
        padded[:count] = attributes
        grouped = padded.reshape(groups, self.group_size, components)
        valid_per_group = torch.full(
            (groups,), self.group_size, dtype=torch.int64, device=attributes.device
        )
        valid_per_group[-1] = count - (groups - 1) * self.group_size
        valid = (
            torch.arange(self.group_size, device=attributes.device)[None, :]
            < valid_per_group[:, None]
        )
        base = (grouped * valid[:, :, None]).sum(dim=1) / valid_per_group[:, None]
        residual = grouped - base[:, None, :]
        residual = torch.where(valid[:, :, None], residual, torch.zeros_like(residual))
        correction_layers = []
        exponent_layers = []
        bound_layers = []
        for bits in self.layer_bits:
            maximum_integer = (1 << (bits - 1)) - 1
            if maximum_integer <= 0:
                raise ValueError("signed symmetric correction layers require at least 2 bits")
            radius = residual.abs().amax(dim=1)
            ratio = radius / maximum_integer
            exponent = torch.where(
                radius > 0,
                torch.ceil(torch.log2(ratio)).to(torch.int32),
                torch.zeros_like(radius, dtype=torch.int32),
            )
            step = torch.ldexp(torch.ones_like(residual), exponent[:, None, :])
            correction = torch.round(residual / step).clamp(-maximum_integer, maximum_integer)
            correction = torch.where(valid[:, :, None], correction, torch.zeros_like(correction))
            residual = residual - correction * step
            correction_layers.append(correction.to(torch.int8))
            exponent_layers.append(exponent)
            bound_layers.append(residual.abs().amax(dim=1))
        return LayeredEncoding(
            base=base,
            exponents=torch.stack(exponent_layers),
            corrections=torch.stack(correction_layers),
            residual_bounds=torch.stack(bound_layers),
            valid_per_group=valid_per_group,
            original_count=count,
        )


def fp32_bits(values: torch.Tensor) -> torch.Tensor:
    return values.to(torch.float32).contiguous().view(torch.int32)


def same_fp32_rounding(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    if lower.shape != upper.shape:
        raise ValueError("rounding interval endpoints must have the same shape")
    return fp32_bits(lower) == fp32_bits(upper)


def _decompose_binary32(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    binary = values.to(torch.float32).contiguous().view(torch.int32).to(torch.int64)
    sign_bit = BINARY32_EXPONENT_BITS + BINARY32_FRACTION_BITS
    exponent_mask = (1 << BINARY32_EXPONENT_BITS) - 1
    fraction_mask = (1 << BINARY32_FRACTION_BITS) - 1
    sign = torch.where(
        (binary >> sign_bit) != 0,
        -torch.ones_like(binary),
        torch.ones_like(binary),
    )
    exponent_field = (binary >> BINARY32_FRACTION_BITS) & exponent_mask
    fraction = binary & fraction_mask
    if bool((exponent_field == exponent_mask).any()):
        raise ValueError("partial-product model accepts only finite binary32 operands")
    normal = exponent_field != 0
    significand = torch.where(normal, fraction | (1 << BINARY32_FRACTION_BITS), fraction)
    exponent = torch.where(
        normal,
        exponent_field - BINARY32_EXPONENT_BIAS - BINARY32_FRACTION_BITS,
        torch.full_like(exponent_field, BINARY32_MIN_SUBNORMAL_EXPONENT),
    )
    return sign, significand, exponent.to(torch.int32)


@dataclass(frozen=True)
class DiagonalProductResult:
    rounded: torch.Tensor
    generated_blocks: torch.Tensor
    completed_diagonals: torch.Tensor


@dataclass(frozen=True)
class CoordinatedProductResult:
    rounded: torch.Tensor
    refinement_layers: torch.Tensor
    generated_blocks: torch.Tensor
    completed_diagonals: torch.Tensor
    color_blocks: torch.Tensor
    visibility_blocks: torch.Tensor


def _truncate_significand_blocks(
    values: torch.Tensor,
    blocks: int,
    digit_bits: int,
    digits_per_operand: int,
) -> torch.Tensor:
    if blocks <= 0 or blocks > digits_per_operand:
        raise ValueError("blocks must select a nonempty significand prefix")
    retained_bits = blocks * digit_bits
    clear_bits = BINARY32_SIGNIFICAND_BITS - retained_bits
    binary = values.to(torch.float32).contiguous().view(torch.int32)
    if clear_bits == 0:
        return binary.view(torch.float32)
    low_mask = (1 << clear_bits) - 1
    return (binary & ~low_mask).view(torch.float32)


@torch.inference_mode()
def coordinated_loading_diagonal_fma(
    accumulator: torch.Tensor,
    visibility: torch.Tensor,
    color: torch.Tensor,
    digit_bits: int,
    digits_per_operand: int,
    initial_bits: int,
    refinement_layers: int,
) -> CoordinatedProductResult:
    """Replay exact Stage 4/5 prefix authorization over binary32 contributions."""
    if accumulator.shape != color.shape or color.ndim == 0 or color.shape[-1] <= 0:
        raise ValueError("accumulator and color must have matching [..., channels] shapes")
    if visibility.shape != color.shape[:-1]:
        raise ValueError("visibility must match the leading color dimensions")
    if digit_bits * digits_per_operand != BINARY32_SIGNIFICAND_BITS:
        raise ValueError("configured digits must exactly cover a binary32 significand")
    if initial_bits <= 0 or initial_bits % digit_bits:
        raise ValueError("initial_bits must contain whole nonempty compute digits")
    initial_blocks = initial_bits // digit_bits
    if initial_blocks + refinement_layers != digits_per_operand:
        raise ValueError("functional exact replay must be able to expose every operand digit")
    if not bool((visibility >= 0).all()):
        raise ValueError("3DGS visibility weights must be nonnegative")

    exact = (
        accumulator.to(torch.float64)
        + visibility.to(torch.float64)[..., None] * color.to(torch.float64)
    ).to(torch.float32)
    exact_bits = fp32_bits(exact)
    no_effect = exact_bits == fp32_bits(accumulator)
    matches: list[list[torch.Tensor]] = []
    for color_width in range(1, digits_per_operand + 1):
        truncated_color = _truncate_significand_blocks(
            color,
            color_width,
            digit_bits,
            digits_per_operand,
        )
        row = []
        for visibility_width in range(1, digits_per_operand + 1):
            truncated_visibility = _truncate_significand_blocks(
                visibility,
                visibility_width,
                digit_bits,
                digits_per_operand,
            )
            candidate = (
                accumulator.to(torch.float64)
                + truncated_visibility.to(torch.float64)[..., None]
                * truncated_color.to(torch.float64)
            ).to(torch.float32)
            row.append(fp32_bits(candidate) == exact_bits)
        matches.append(row)

    suffix: list[list[torch.Tensor | None]] = [
        [None for _ in range(digits_per_operand)]
        for _ in range(digits_per_operand)
    ]
    for color_index in range(digits_per_operand - 1, -1, -1):
        for visibility_index in range(digits_per_operand - 1, -1, -1):
            value = matches[color_index][visibility_index]
            if color_index + 1 < digits_per_operand:
                value = value & suffix[color_index + 1][visibility_index]
            if visibility_index + 1 < digits_per_operand:
                value = value & suffix[color_index][visibility_index + 1]
            suffix[color_index][visibility_index] = value

    best_color = torch.full_like(exact_bits, digits_per_operand, dtype=torch.int64)
    best_visibility = torch.full_like(exact_bits, digits_per_operand, dtype=torch.int64)
    best_cost = best_color * best_visibility
    for color_width in range(1, digits_per_operand + 1):
        for visibility_width in range(1, digits_per_operand + 1):
            valid = suffix[color_width - 1][visibility_width - 1]
            cost = color_width * visibility_width
            candidate_max = max(color_width, visibility_width)
            current_max = torch.maximum(best_color, best_visibility)
            candidate_sum = color_width + visibility_width
            current_sum = best_color + best_visibility
            better = (cost < best_cost) | (
                (cost == best_cost)
                & (
                    (candidate_max < current_max)
                    | (
                        (candidate_max == current_max)
                        & (
                            (candidate_sum < current_sum)
                            | (
                                (candidate_sum == current_sum)
                                & (color_width < best_color)
                            )
                        )
                    )
                )
            )
            update = valid & better
            best_color = torch.where(update, color_width, best_color)
            best_visibility = torch.where(update, visibility_width, best_visibility)
            best_cost = torch.where(update, cost, best_cost)

    best_color = torch.where(no_effect, 0, best_color)
    best_visibility = torch.where(no_effect, 0, best_visibility)
    best_cost = torch.where(no_effect, 0, best_cost)

    required_blocks = torch.maximum(best_color, best_visibility)
    used_layers = torch.clamp(required_blocks - initial_blocks, min=0)
    generated_blocks = torch.zeros_like(best_cost)
    completed_diagonals = torch.zeros_like(best_cost)
    for color_width in range(1, digits_per_operand + 1):
        for visibility_width in range(1, digits_per_operand + 1):
            active_blocks = max(initial_blocks, color_width, visibility_width)
            final_diagonal = color_width + visibility_width - 2
            block_count = sum(
                1
                for color_index in range(active_blocks)
                for visibility_index in range(active_blocks)
                if color_index + visibility_index <= final_diagonal
            )
            selected = (best_color == color_width) & (best_visibility == visibility_width)
            generated_blocks = torch.where(selected, block_count, generated_blocks)
            completed_diagonals = torch.where(
                selected,
                final_diagonal + 1,
                completed_diagonals,
            )

    standalone = contribution_aware_diagonal_fma(
        accumulator,
        visibility,
        color,
        digit_bits,
        digits_per_operand,
    )
    use_standalone = standalone.generated_blocks < generated_blocks
    generated_blocks = torch.minimum(
        generated_blocks,
        standalone.generated_blocks,
    )
    completed_diagonals = torch.where(
        use_standalone,
        standalone.completed_diagonals,
        completed_diagonals,
    )
    used_layers = torch.where(
        use_standalone,
        refinement_layers,
        used_layers,
    )

    return CoordinatedProductResult(
        rounded=exact,
        refinement_layers=used_layers,
        generated_blocks=generated_blocks,
        completed_diagonals=completed_diagonals,
        color_blocks=best_color,
        visibility_blocks=best_visibility,
    )


@torch.inference_mode()
def contribution_aware_diagonal_fma(
    accumulator: torch.Tensor,
    visibility: torch.Tensor,
    color: torch.Tensor,
    digit_bits: int,
    digits_per_operand: int,
) -> DiagonalProductResult:
    if accumulator.shape != color.shape or color.ndim == 0 or color.shape[-1] <= 0:
        raise ValueError("accumulator and color must have matching [..., channels] shapes")
    if visibility.shape != color.shape[:-1]:
        raise ValueError("visibility must match the leading color dimensions")
    if digit_bits * digits_per_operand != BINARY32_SIGNIFICAND_BITS:
        raise ValueError("configured digits must exactly cover a binary32 significand")
    if not bool((visibility >= 0).all()):
        raise ValueError("3DGS visibility weights must be nonnegative")
    w_sign, w_mantissa, w_exponent = _decompose_binary32(visibility)
    c_sign, c_mantissa, c_exponent = _decompose_binary32(color)
    if not bool((w_sign >= 0).all()):
        raise ValueError("visibility contains a negative binary32 encoding")
    mask = (1 << digit_bits) - 1
    w_digits = torch.stack(
        [
            (w_mantissa >> (digit_bits * (digits_per_operand - 1 - index))) & mask
            for index in range(digits_per_operand)
        ],
        dim=-1,
    )
    c_digits = torch.stack(
        [
            (c_mantissa >> (digit_bits * (digits_per_operand - 1 - index))) & mask
            for index in range(digits_per_operand)
        ],
        dim=-1,
    )
    exact_integer = w_mantissa[..., None] * c_mantissa
    partial_integer = torch.zeros_like(exact_integer)
    generated_blocks = torch.zeros_like(exact_integer)
    completed_diagonals = torch.zeros_like(exact_integer)
    finished = torch.zeros_like(exact_integer, dtype=torch.bool)
    result = torch.zeros_like(accumulator, dtype=torch.float32)
    diagonal_lengths, _ = diagonal_schedule(digits_per_operand)
    for diagonal, diagonal_length in enumerate(diagonal_lengths):
        for w_index in range(digits_per_operand):
            c_index = diagonal - w_index
            if 0 <= c_index < digits_per_operand:
                shift = digit_bits * (
                    2 * (digits_per_operand - 1) - w_index - c_index
                )
                block = (
                    w_digits[..., w_index, None]
                    * c_digits[..., c_index]
                ) << shift
                partial_integer = partial_integer + torch.where(finished, 0, block)
        generated_blocks = generated_blocks + (~finished).to(generated_blocks.dtype) * diagonal_length
        completed_diagonals = completed_diagonals + (~finished).to(completed_diagonals.dtype)
        remaining_integer = exact_integer - partial_integer
        scale_exponent = w_exponent[..., None] + c_exponent
        known = torch.ldexp(partial_integer.to(torch.float64), scale_exponent)
        remaining = torch.ldexp(remaining_integer.to(torch.float64), scale_exponent)
        positive = c_sign > 0
        lower_product = torch.where(positive, known, -(known + remaining))
        upper_product = torch.where(positive, known + remaining, -known)
        lower = accumulator.to(torch.float64) + lower_product
        upper = accumulator.to(torch.float64) + upper_product
        now = (~finished) & same_fp32_rounding(lower, upper)
        result = torch.where(now, lower.to(torch.float32), result)
        finished = finished | now
    if not bool(finished.all()):
        raise AssertionError("full significand product did not close its rounding interval")
    exact = torch.ldexp(exact_integer.to(torch.float64), w_exponent[..., None] + c_exponent)
    exact = accumulator.to(torch.float64) + torch.where(c_sign > 0, exact, -exact)
    exact_rounded = exact.to(torch.float32)
    if not bool((fp32_bits(result) == fp32_bits(exact_rounded)).all()):
        raise AssertionError("diagonal interval result differs from complete product rounding")
    return DiagonalProductResult(
        rounded=result,
        generated_blocks=generated_blocks,
        completed_diagonals=completed_diagonals,
    )

