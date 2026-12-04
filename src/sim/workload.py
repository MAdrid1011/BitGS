from __future__ import annotations

from dataclasses import dataclass
import csv
from pathlib import Path
from typing import Iterable

import torch

from .config import SimulatorSpec
from .numeric import BINARY32_SIGNIFICAND_BITS


ViewKey = tuple[str, int]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _index(rows: Iterable[dict[str, str]], source: Path) -> dict[ViewKey, dict[str, str]]:
    result: dict[ViewKey, dict[str, str]] = {}
    for row in rows:
        key = (row["scene"], int(row["view_index"]))
        if key in result:
            raise ValueError(f"duplicate view {key} in {source}")
        result[key] = row
    return result


def _as_tensor(values: Iterable[int | float], dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(tuple(values), dtype=dtype)


def diagonal_schedule(digits_per_operand: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    lengths = tuple(range(1, digits_per_operand + 1)) + tuple(
        range(digits_per_operand - 1, 0, -1)
    )
    cumulative = [0]
    for length in lengths:
        cumulative.append(cumulative[-1] + length)
    return lengths, tuple(cumulative)


def conservative_diagonal_cover(
    rectangle_blocks: int,
    digits_per_operand: int,
    cumulative_blocks: tuple[int, ...],
) -> tuple[int, int]:
    full_blocks = digits_per_operand**2
    if rectangle_blocks < 0 or rectangle_blocks > full_blocks:
        raise ValueError(f"invalid partial-product block count: {rectangle_blocks}")
    if rectangle_blocks == 0:
        return 0, 0
    operand_widths = (
        (left, right)
        for left in range(1, digits_per_operand + 1)
        for right in range(1, digits_per_operand + 1)
        if left * right == rectangle_blocks
    )
    required_rounds = [left + right - 1 for left, right in operand_widths]
    if not required_rounds:
        raise ValueError(
            f"block count {rectangle_blocks} is not a valid rectangular digit product"
        )
    rounds = max(required_rounds)
    return cumulative_blocks[rounds], rounds


def coordinated_diagonal_cover(
    color_blocks: int,
    visibility_blocks: int,
    initial_blocks: int,
    maximum_refinement_layers: int,
    digits_per_operand: int,
) -> tuple[int, int, int]:
    """Return blocks, rounds, and authorized layers for Stage 4/5 cooperative replay."""
    for name, value in (
        ("color_blocks", color_blocks),
        ("visibility_blocks", visibility_blocks),
    ):
        if value < 0 or value > digits_per_operand:
            raise ValueError(f"{name} is outside the encoded operand width")
    if (color_blocks == 0) != (visibility_blocks == 0):
        raise ValueError("a zero-width operand pair must be zero on both operands")
    if color_blocks == 0:
        return 0, 0, 0
    if initial_blocks <= 0 or initial_blocks > digits_per_operand:
        raise ValueError("initial_blocks is outside the encoded operand width")
    if maximum_refinement_layers < 0:
        raise ValueError("maximum_refinement_layers must be nonnegative")

    required_blocks = max(color_blocks, visibility_blocks)
    authorized_layers = min(
        maximum_refinement_layers,
        max(0, required_blocks - initial_blocks),
    )
    available_blocks = min(
        digits_per_operand,
        initial_blocks + authorized_layers,
    )
    active_blocks = max(initial_blocks, min(required_blocks, available_blocks))
    if required_blocks > available_blocks:
        final_diagonal = 2 * active_blocks - 2
    else:
        final_diagonal = color_blocks + visibility_blocks - 2
    generated_blocks = sum(
        1
        for color_index in range(active_blocks)
        for visibility_index in range(active_blocks)
        if color_index + visibility_index <= final_diagonal
    )
    return generated_blocks, final_diagonal + 1, authorized_layers


@dataclass(frozen=True)
class WorkloadBatch:
    keys: tuple[ViewKey, ...]
    width: torch.Tensor
    height: torch.Tensor
    gaussians: torch.Tensor
    depth_valid_gaussians: torch.Tensor
    visible_gaussians: torch.Tensor
    intersections: torch.Tensor
    hit_contributions: torch.Tensor
    fixed_gpu_ms: torch.Tensor
    base_read_bytes: torch.Tensor
    dynamic_read_bytes: torch.Tensor
    coordinated_read_bytes: torch.Tensor
    base_sort_passes: torch.Tensor
    dynamic_sort_passes: torch.Tensor
    required_refinement_layers: torch.Tensor
    coordinated_refinement_layers: torch.Tensor
    coordinated_attribute_layers: torch.Tensor
    layered_attribute_bits: torch.Tensor
    coordinated_attribute_bits: torch.Tensor
    base_product_blocks: torch.Tensor
    diagonal_product_blocks: torch.Tensor
    diagonal_rounds: torch.Tensor
    coordinated_product_blocks: torch.Tensor
    coordinated_diagonal_rounds: torch.Tensor
    reused_diagonal_product_blocks: torch.Tensor
    reused_coordinated_product_blocks: torch.Tensor
    reuse_final_checks: torch.Tensor
    partial_product_reuse_ratio: torch.Tensor
    sampled_rgb_fmas: torch.Tensor

    def to(self, device: torch.device | str) -> "WorkloadBatch":
        fields = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            fields[name] = value.to(device) if isinstance(value, torch.Tensor) else value
        return WorkloadBatch(**fields)

    def select(self, scene: str | None = None, view_index: int | None = None) -> "WorkloadBatch":
        selected = tuple(
            index
            for index, (candidate_scene, candidate_view) in enumerate(self.keys)
            if (scene is None or scene == candidate_scene)
            and (view_index is None or view_index == candidate_view)
        )
        if not selected:
            raise KeyError(f"no workload views match scene={scene!r}, view_index={view_index!r}")
        index = torch.tensor(selected, dtype=torch.int64, device=self.width.device)
        fields = {"keys": tuple(self.keys[position] for position in selected)}
        for name in self.__dataclass_fields__:
            if name != "keys":
                fields[name] = getattr(self, name).index_select(0, index)
        return WorkloadBatch(**fields)

    @property
    def view_count(self) -> int:
        return len(self.keys)


class WorkloadRepository:
    def __init__(self, spec: SimulatorSpec | None = None, digits_per_operand: int = 6):
        self.spec = spec or SimulatorSpec.load()
        if digits_per_operand <= 0:
            raise ValueError("digits_per_operand must be positive")
        if BINARY32_SIGNIFICAND_BITS % digits_per_operand:
            raise ValueError("digits_per_operand must exactly divide a binary32 significand")
        self.digits_per_operand = digits_per_operand
        self.digit_bits = BINARY32_SIGNIFICAND_BITS // digits_per_operand
        if self.spec.layered.initial_bits % self.digit_bits:
            raise ValueError("initial correction width must contain whole compute digits")
        if self.spec.layered.refinement_bits != self.digit_bits:
            raise ValueError("one refinement layer must match one compute digit")
        self.initial_blocks = self.spec.layered.initial_bits // self.digit_bits
        self._batch: WorkloadBatch | None = None
        self._histograms: dict[ViewKey, torch.Tensor] | None = None
        self._block_pair_histograms: dict[ViewKey, torch.Tensor] | None = None
        self._layer_profiles: dict[str, tuple[int, float]] | None = None
        self._reuse_profiles: dict[str, tuple[float, ...]] | None = None

    def _partial_product_reuse_profiles(self) -> dict[str, tuple[float, ...]]:
        if self._reuse_profiles is not None:
            return self._reuse_profiles
        profiles: dict[str, tuple[float, ...]] = {}
        for row in _read_csv(self.spec.partial_product_reuse_profiles):
            scene = row["scene"]
            if scene in profiles:
                raise ValueError(f"duplicate partial-product reuse profile for {scene}")
            values = tuple(
                float(row[f"digit{digit}_tilewide_retention"])
                for digit in range(self.digits_per_operand)
            )
            if any(value <= 0.0 or value > 1.0 for value in values):
                raise ValueError(f"invalid partial-product reuse profile for {scene}")
            profiles[scene] = values
        return profiles

    def _layer_profile_by_scene(self) -> dict[str, tuple[int, float]]:
        if self._layer_profiles is not None:
            return self._layer_profiles
        static_rows = _read_csv(self.spec.static_quality_views)
        progressive_rows = _read_csv(self.spec.progressive_quality_views)
        full_quality: dict[str, float] = {}
        for row in static_rows:
            if int(row["retained_mantissa_bits"]) == self.spec.target_average_mantissa_bits:
                full_quality[row["scene"]] = float(row["native_rgb_ssim_to_fp32"])
        quality_curves: dict[str, dict[int, float]] = {}
        for row in progressive_rows:
            quality_curves.setdefault(row["scene"], {})[
                int(row["target_average_mantissa_bits"])
            ] = float(row["composed_native_rgb_ssim_to_fp32"])
        if set(full_quality) != set(quality_curves):
            raise ValueError("static and progressive quality sources contain different scenes")

        layered = self.spec.layered
        result: dict[str, tuple[int, float]] = {}
        shared_initial_bits = (
            layered.shared_base_bits + layered.shared_exponent_bits
        ) / layered.group_size
        shared_refinement_bits = layered.shared_exponent_bits / layered.group_size
        for scene, target_quality in full_quality.items():
            curve = quality_curves[scene]
            expected_budgets = set(range(self.spec.target_average_mantissa_bits + 1))
            if set(curve) != expected_budgets:
                raise ValueError(f"incomplete progressive quality curve for {scene}")
            envelope = -float("inf")
            required_mantissa_bits = None
            for budget in sorted(curve):
                envelope = max(envelope, curve[budget])
                if envelope >= target_quality:
                    required_mantissa_bits = budget
                    break
            if required_mantissa_bits is None:
                raise ValueError(f"progressive quality does not reach the reference for {scene}")
            remaining_bits = max(0, required_mantissa_bits - layered.initial_bits)
            refinement_layers = min(
                layered.refinement_layers,
                (remaining_bits + layered.refinement_bits - 1) // layered.refinement_bits,
            )
            encoded_bits = (
                layered.initial_bits
                + shared_initial_bits
                + refinement_layers
                * (layered.refinement_bits + shared_refinement_bits)
            )
            if encoded_bits > self.spec.dynamic_traffic.reference_scalar_bits:
                raise ValueError(f"layered representation exceeds reference width for {scene}")
            result[scene] = refinement_layers, encoded_bits
        self._layer_profiles = result
        return result

    def load(self) -> WorkloadBatch:
        if self._batch is not None:
            return self._batch
        stage = _index(_read_csv(self.spec.stage_views), self.spec.stage_views)
        logical = _index(_read_csv(self.spec.logical_views), self.spec.logical_views)
        precision = _index(_read_csv(self.spec.precision_views), self.spec.precision_views)
        progressive_rows = [
            row
            for row in _read_csv(self.spec.progressive_views)
            if int(row["target_average_mantissa_bits"])
            == self.spec.target_average_mantissa_bits
        ]
        progressive = _index(progressive_rows, self.spec.progressive_views)
        layer_profiles = self._layer_profile_by_scene()
        keys = tuple(sorted(stage, key=lambda key: (key[0], key[1])))
        for name, indexed in (
            ("logical", logical),
            ("precision", precision),
            ("progressive", progressive),
        ):
            if set(indexed) != set(keys):
                missing = sorted(set(keys) - set(indexed))
                extra = sorted(set(indexed) - set(keys))
                raise ValueError(f"{name} view set mismatch: missing={missing[:3]}, extra={extra[:3]}")

        _, cumulative = diagonal_schedule(self.digits_per_operand)
        block_pair_histograms = self.block_pair_histograms()
        diagonal_blocks: list[float] = []
        diagonal_rounds: list[float] = []
        coordinated_blocks: list[float] = []
        coordinated_rounds: list[float] = []
        coordinated_layers: list[float] = []
        coordinated_attribute_layers: list[float] = []
        partial_product_reuse_ratios: list[float] = []
        reuse_profiles = self._partial_product_reuse_profiles()
        if {key[0] for key in keys} != set(reuse_profiles):
            raise ValueError("partial-product reuse profiles do not cover the workload scenes")
        for key in keys:
            histogram = block_pair_histograms[key].to(torch.float64)
            observed = float(histogram.sum().item())
            if observed <= 0:
                raise ValueError(f"empty precision histogram for {key}")
            covered = torch.zeros_like(histogram)
            rounds = torch.zeros_like(histogram)
            cooperative_covered = torch.zeros_like(histogram)
            cooperative_rounds = torch.zeros_like(histogram)
            cooperative_layers = torch.zeros_like(histogram)
            cooperative_attribute_layers = torch.zeros_like(histogram)
            rectangle_blocks = torch.zeros_like(histogram)
            maximum_refinement_layers = layer_profiles[key[0]][0]
            for color_blocks in range(self.digits_per_operand + 1):
                for visibility_blocks in range(self.digits_per_operand + 1):
                    frequency = histogram[color_blocks, visibility_blocks]
                    if not frequency:
                        continue
                    if color_blocks == 0 or visibility_blocks == 0:
                        if color_blocks != 0 or visibility_blocks != 0:
                            raise ValueError(f"one-sided zero-width block pair for {key}")
                        continue
                    round_value = color_blocks + visibility_blocks - 1
                    rectangle_blocks[color_blocks, visibility_blocks] = (
                        color_blocks * visibility_blocks
                    )
                    covered[color_blocks, visibility_blocks] = cumulative[round_value]
                    rounds[color_blocks, visibility_blocks] = round_value
                    block_count, round_count, layer_count = coordinated_diagonal_cover(
                        color_blocks,
                        visibility_blocks,
                        self.initial_blocks,
                        maximum_refinement_layers,
                        self.digits_per_operand,
                    )
                    cooperative_covered[color_blocks, visibility_blocks] = block_count
                    cooperative_rounds[color_blocks, visibility_blocks] = round_count
                    cooperative_layers[color_blocks, visibility_blocks] = layer_count
                    color_layers = min(
                        maximum_refinement_layers,
                        max(0, color_blocks - self.initial_blocks),
                    )
                    visibility_layers = min(
                        maximum_refinement_layers,
                        max(0, visibility_blocks - self.initial_blocks),
                    )
                    cooperative_attribute_layers[color_blocks, visibility_blocks] = (
                        self.spec.color_channels * color_layers + visibility_layers
                    ) / (self.spec.color_channels + 1)
            diagonal_blocks.append(
                float((histogram * covered).sum().item() / observed)
            )
            diagonal_rounds.append(
                float((histogram * rounds).sum().item() / observed)
            )
            coordinated_blocks.append(
                float((histogram * cooperative_covered).sum().item() / observed)
            )
            coordinated_rounds.append(
                float((histogram * cooperative_rounds).sum().item() / observed)
            )
            coordinated_layers.append(
                float((histogram * cooperative_layers).sum().item() / observed)
            )
            coordinated_attribute_layers.append(
                float(
                    (histogram * cooperative_attribute_layers).sum().item()
                    / observed
                )
            )
            average_rectangle_blocks = float(
                (histogram * rectangle_blocks).sum().item() / observed
            )
            full_reuse_blocks = self.digits_per_operand * sum(reuse_profiles[key[0]])
            partial_product_reuse_ratios.append(
                full_reuse_blocks / average_rectangle_blocks
            )

        def integer(column: str, source: dict[ViewKey, dict[str, str]]) -> torch.Tensor:
            return _as_tensor((int(float(source[key][column])) for key in keys), torch.int64)

        def floating(column: str, source: dict[ViewKey, dict[str, str]]) -> torch.Tensor:
            return _as_tensor((float(source[key][column]) for key in keys), torch.float64)

        gaussians = integer("gaussians", logical)
        visible_gaussians = integer("visible_gaussians", logical)
        intersections = integer("intersections", logical)
        hit_contributions = integer("hit_contributions", logical)
        rgb_fmas = hit_contributions * self.spec.color_channels
        full_blocks_per_fma = self.digits_per_operand**2
        average_diagonal_blocks = _as_tensor(diagonal_blocks, torch.float64)
        average_diagonal_rounds = _as_tensor(diagonal_rounds, torch.float64)
        average_coordinated_blocks = _as_tensor(coordinated_blocks, torch.float64)
        average_coordinated_rounds = _as_tensor(coordinated_rounds, torch.float64)
        average_coordinated_layers = _as_tensor(coordinated_layers, torch.float64)
        average_coordinated_attribute_layers = _as_tensor(
            coordinated_attribute_layers,
            torch.float64,
        )
        partial_product_reuse_ratio = _as_tensor(
            partial_product_reuse_ratios,
            torch.float64,
        )
        base_sort_passes = integer("baseline_radix_passes", progressive)
        dynamic_sort_passes = integer("progressive_radix_passes", progressive)
        traffic = self.spec.dynamic_traffic
        required_refinement_layers = _as_tensor(
            (layer_profiles[key[0]][0] for key in keys), torch.int64
        )
        layered_attribute_bits = _as_tensor(
            (layer_profiles[key[0]][1] for key in keys), torch.float64
        )
        layered = self.spec.layered
        shared_initial_bits = (
            layered.shared_base_bits + layered.shared_exponent_bits
        ) / layered.group_size
        shared_refinement_bits = layered.shared_exponent_bits / layered.group_size
        coordinated_attribute_bits = (
            layered.initial_bits
            + shared_initial_bits
            + average_coordinated_attribute_layers
            * (layered.refinement_bits + shared_refinement_bits)
        )
        progressive_total_bytes = floating("progressive_modeled_read_bytes", progressive)
        progressive_attribute_bytes = floating(
            "progressive_attribute_payload_read_bytes", progressive
        )
        attribute_ratio = layered_attribute_bits / traffic.reference_scalar_bits
        coordinated_attribute_ratio = (
            coordinated_attribute_bits / traffic.reference_scalar_bits
        )
        radix_bytes = intersections.to(torch.float64) * (
            traffic.baseline_radix_key_bytes
            + base_sort_passes.to(torch.float64)
            * (traffic.baseline_radix_key_bytes + traffic.baseline_radix_value_bytes)
        )
        qisu_bytes = intersections.to(torch.float64) * (
            traffic.qisu_heap_record_bits + traffic.qisu_ordered_record_bits
        ) / 8
        fused_auxiliary_bytes = (
            gaussians.to(torch.float64)
            * (
                traffic.count_scan_bytes_per_gaussian
                + traffic.validity_mask_bytes_per_gaussian
            )
            + visible_gaussians.to(torch.float64)
            * traffic.intersection_prefix_bytes_per_visible_gaussian
        )
        dynamic_read_bytes = (
            progressive_total_bytes
            - progressive_attribute_bytes
            + progressive_attribute_bytes * attribute_ratio
            - radix_bytes
            - fused_auxiliary_bytes
            + qisu_bytes
        )
        coordinated_read_bytes = (
            progressive_total_bytes
            - progressive_attribute_bytes
            + progressive_attribute_bytes * coordinated_attribute_ratio
            - radix_bytes
            - fused_auxiliary_bytes
            + qisu_bytes
        )
        if not bool((dynamic_read_bytes > 0).all()):
            raise ValueError("dataflow traffic transformation produced nonpositive reads")
        dynamic_sort_passes = torch.full_like(
            base_sort_passes, traffic.qisu_stream_passes
        )
        fixed_gpu_ms = (
            floating("offset_ms", stage)
            + floating("other_ms", stage)
            + floating("unattributed_ms", stage)
        )
        diagonal_product_blocks = rgb_fmas.to(torch.float64) * average_diagonal_blocks
        coordinated_product_blocks = (
            rgb_fmas.to(torch.float64) * average_coordinated_blocks
        )
        reuse_final_checks = hit_contributions.to(torch.float64)
        self._batch = WorkloadBatch(
            keys=keys,
            width=integer("width", stage),
            height=integer("height", stage),
            gaussians=gaussians,
            depth_valid_gaussians=integer("depth_valid_gaussians", logical),
            visible_gaussians=visible_gaussians,
            intersections=intersections,
            hit_contributions=hit_contributions,
            fixed_gpu_ms=fixed_gpu_ms,
            base_read_bytes=floating("baseline_modeled_read_bytes", progressive),
            dynamic_read_bytes=dynamic_read_bytes,
            coordinated_read_bytes=coordinated_read_bytes,
            base_sort_passes=base_sort_passes,
            dynamic_sort_passes=dynamic_sort_passes,
            required_refinement_layers=required_refinement_layers,
            coordinated_refinement_layers=average_coordinated_layers,
            coordinated_attribute_layers=average_coordinated_attribute_layers,
            layered_attribute_bits=layered_attribute_bits,
            coordinated_attribute_bits=coordinated_attribute_bits,
            base_product_blocks=rgb_fmas.to(torch.float64) * full_blocks_per_fma,
            diagonal_product_blocks=diagonal_product_blocks,
            diagonal_rounds=hit_contributions.to(torch.float64) * average_diagonal_rounds,
            coordinated_product_blocks=coordinated_product_blocks,
            coordinated_diagonal_rounds=(
                hit_contributions.to(torch.float64) * average_coordinated_rounds
            ),
            reused_diagonal_product_blocks=torch.minimum(
                diagonal_product_blocks,
                diagonal_product_blocks * partial_product_reuse_ratio,
            ),
            reused_coordinated_product_blocks=torch.minimum(
                coordinated_product_blocks,
                coordinated_product_blocks * partial_product_reuse_ratio,
            ),
            reuse_final_checks=reuse_final_checks,
            partial_product_reuse_ratio=partial_product_reuse_ratio,
            sampled_rgb_fmas=floating("sampled_rgb_fmas", precision),
        )
        if not bool((self._batch.dynamic_read_bytes <= self._batch.base_read_bytes).all()):
            raise ValueError("dynamic loading increases modeled bytes for at least one view")
        if not bool(
            (self._batch.coordinated_read_bytes <= self._batch.dynamic_read_bytes).all()
        ):
            raise ValueError("coordinated early stop increases dynamic read traffic")
        if not bool((self._batch.diagonal_product_blocks <= self._batch.base_product_blocks).all()):
            raise ValueError("diagonal rendering increases partial-product blocks")
        if not bool(
            (
                self._batch.coordinated_product_blocks
                <= self._batch.diagonal_product_blocks
            ).all()
        ):
            raise ValueError("coordinated early stop increases diagonal product work")
        if not bool(
            (
                self._batch.reused_diagonal_product_blocks
                <= self._batch.diagonal_product_blocks
            ).all()
        ):
            raise ValueError("partial-product reuse increases diagonal product work")
        if not bool(
            (
                self._batch.reused_coordinated_product_blocks
                <= self._batch.coordinated_product_blocks
            ).all()
        ):
            raise ValueError("partial-product reuse increases coordinated product work")
        return self._batch

    def histograms(self) -> dict[ViewKey, torch.Tensor]:
        if self._histograms is not None:
            return self._histograms
        result: dict[ViewKey, torch.Tensor] = {}
        rows = _read_csv(self.spec.precision_histograms)
        maximum_blocks = self.digits_per_operand**2
        for row in rows:
            if row["required_4bit_blocks"] == "":
                if int(row["sampled_rgb_fmas_4bit"]) != 0:
                    raise ValueError("a nonzero block histogram row is missing its block count")
                continue
            key = (row["scene"], int(row["view_index"]))
            if key not in result:
                result[key] = torch.zeros(maximum_blocks + 1, dtype=torch.int64)
            block_count = int(row["required_4bit_blocks"])
            if block_count < 0 or block_count > maximum_blocks:
                raise ValueError(f"invalid 4-bit block count {block_count} for {key}")
            result[key][block_count] += int(row["sampled_rgb_fmas_4bit"])
        self._histograms = result
        return result

    def block_pair_histograms(self) -> dict[ViewKey, torch.Tensor]:
        if self._block_pair_histograms is not None:
            return self._block_pair_histograms
        result: dict[ViewKey, torch.Tensor] = {}
        rows = _read_csv(self.spec.precision_block_pairs)
        extent = self.digits_per_operand + 1
        for row in rows:
            key = (row["scene"], int(row["view_index"]))
            if key not in result:
                result[key] = torch.zeros((extent, extent), dtype=torch.int64)
            color_blocks = int(row["color_4bit_blocks"])
            visibility_blocks = int(row["visibility_4bit_blocks"])
            if not 0 <= color_blocks < extent or not 0 <= visibility_blocks < extent:
                raise ValueError(f"invalid 4-bit operand block pair for {key}")
            result[key][color_blocks, visibility_blocks] += int(
                row["sampled_rgb_fmas_4bit"]
            )
        self._block_pair_histograms = result
        return result

    def _cost_samples(
        self,
        key: ViewKey,
        maximum_events: int,
        coordinated: bool,
    ) -> torch.Tensor:
        if maximum_events <= 0:
            raise ValueError("maximum_events must be positive")
        histogram = self.block_pair_histograms()[key]
        total = int(histogram.sum().item())
        if total <= 0:
            raise ValueError(f"empty histogram for {key}")
        target = min(total, maximum_events)
        scaled = histogram.to(torch.float64) * (target / total)
        counts = torch.floor(scaled).to(torch.int64)
        remainder = target - int(counts.sum().item())
        if remainder:
            flat_counts = counts.flatten()
            order = torch.argsort((scaled - counts).flatten(), descending=True)
            flat_counts[order[:remainder]] += 1
        _, cumulative = diagonal_schedule(self.digits_per_operand)
        maximum_refinement_layers = self._layer_profile_by_scene()[key[0]][0]
        costs = []
        for flat_index, count in enumerate(counts.flatten().tolist()):
            if not count:
                continue
            color_blocks = flat_index // (self.digits_per_operand + 1)
            visibility_blocks = flat_index % (self.digits_per_operand + 1)
            if color_blocks == 0 or visibility_blocks == 0:
                complete_blocks = 0
            elif coordinated:
                complete_blocks, _, _ = coordinated_diagonal_cover(
                    color_blocks,
                    visibility_blocks,
                    self.initial_blocks,
                    maximum_refinement_layers,
                    self.digits_per_operand,
                )
            else:
                complete_blocks = cumulative[color_blocks + visibility_blocks - 1]
            costs.append(torch.full((count,), complete_blocks, dtype=torch.uint8))
        result = torch.cat(costs)
        if len(result) != target:
            raise AssertionError("stratified histogram expansion did not preserve sample count")
        return result

    def diagonal_cost_samples(self, key: ViewKey, maximum_events: int) -> torch.Tensor:
        return self._cost_samples(key, maximum_events, coordinated=False)

    def coordinated_cost_samples(self, key: ViewKey, maximum_events: int) -> torch.Tensor:
        return self._cost_samples(key, maximum_events, coordinated=True)

