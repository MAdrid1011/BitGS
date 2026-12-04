from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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


def diagonal_schedule(digits_per_operand: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    lengths = tuple(range(1, digits_per_operand + 1)) + tuple(
        range(digits_per_operand - 1, 0, -1)
    )
    cumulative = [0]
    for length in lengths:
        cumulative.append(cumulative[-1] + length)
    return lengths, tuple(cumulative)


def coordinated_diagonal_cover(
    color_blocks: int,
    visibility_blocks: int,
    initial_blocks: int,
    maximum_refinement_layers: int,
    digits_per_operand: int,
) -> tuple[int, int, int]:
    """Return blocks, rounds, and authorized layers for Stage 4/5 cooperative replay."""
    if color_blocks == 0 and visibility_blocks == 0:
        return 0, 0, 0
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
    width: list[int]
    height: list[int]
    gaussians: list[int]
    depth_valid_gaussians: list[int]
    visible_gaussians: list[int]
    intersections: list[int]
    hit_contributions: list[int]
    base_read_bytes: list[float]
    dynamic_read_bytes: list[float]
    coordinated_read_bytes: list[float]
    base_sort_passes: list[int]
    dynamic_sort_passes: list[int]
    required_refinement_layers: list[int]
    coordinated_refinement_layers: list[float]
    coordinated_attribute_layers: list[float]
    layered_attribute_bits: list[float]
    coordinated_attribute_bits: list[float]
    base_product_blocks: list[float]
    diagonal_product_blocks: list[float]
    diagonal_rounds: list[float]
    coordinated_product_blocks: list[float]
    coordinated_diagonal_rounds: list[float]
    reused_diagonal_product_blocks: list[float]
    reused_coordinated_product_blocks: list[float]
    reuse_final_checks: list[float]
    partial_product_reuse_ratio: list[float]
    sampled_rgb_fmas: list[float]

    def select(self, scene: str | None = None, view_index: int | None = None) -> "WorkloadBatch":
        selected = [
            index
            for index, (candidate_scene, candidate_view) in enumerate(self.keys)
            if (scene is None or scene == candidate_scene)
            and (view_index is None or view_index == candidate_view)
        ]
        if not selected:
            raise KeyError(f"no workload views match scene={scene!r}, view_index={view_index!r}")
        fields: dict[str, object] = {"keys": tuple(self.keys[i] for i in selected)}
        for name in self.__dataclass_fields__:
            if name != "keys":
                seq = getattr(self, name)
                fields[name] = [seq[i] for i in selected]
        return WorkloadBatch(**fields)

    @property
    def view_count(self) -> int:
        return len(self.keys)


class WorkloadRepository:
    def __init__(self, spec: SimulatorSpec | None = None, digits_per_operand: int = 6):
        self.spec = spec or SimulatorSpec.load()
        if BINARY32_SIGNIFICAND_BITS % digits_per_operand:
            raise ValueError("digits_per_operand must divide a binary32 significand")
        self.digits_per_operand = digits_per_operand
        self.digit_bits = BINARY32_SIGNIFICAND_BITS // digits_per_operand
        self.initial_blocks = self.spec.layered.initial_bits // self.digit_bits
        self._batch: WorkloadBatch | None = None
        self._block_pair_histograms: dict[ViewKey, list[list[int]]] | None = None
        self._layer_profiles: dict[str, tuple[int, float]] | None = None
        self._reuse_profiles: dict[str, tuple[float, ...]] | None = None

    def _partial_product_reuse_profiles(self) -> dict[str, tuple[float, ...]]:
        if self._reuse_profiles is not None:
            return self._reuse_profiles
        profiles: dict[str, tuple[float, ...]] = {}
        for row in _read_csv(self.spec.partial_product_reuse_profiles):
            scene = row["scene"]
            profiles[scene] = tuple(
                float(row[f"digit{digit}_tilewide_retention"])
                for digit in range(self.digits_per_operand)
            )
        self._reuse_profiles = profiles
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

        layered = self.spec.layered
        result: dict[str, tuple[int, float]] = {}
        shared_initial_bits = (
            layered.shared_base_bits + layered.shared_exponent_bits
        ) / layered.group_size
        shared_refinement_bits = layered.shared_exponent_bits / layered.group_size
        for scene, target_quality in full_quality.items():
            curve = quality_curves[scene]
            envelope = -float("inf")
            required_mantissa_bits = self.spec.target_average_mantissa_bits
            for budget in sorted(curve):
                envelope = max(envelope, curve[budget])
                if envelope >= target_quality:
                    required_mantissa_bits = budget
                    break
            remaining_bits = max(0, required_mantissa_bits - layered.initial_bits)
            refinement_layers = min(
                layered.refinement_layers,
                (remaining_bits + layered.refinement_bits - 1) // layered.refinement_bits,
            )
            encoded_bits = (
                layered.initial_bits
                + shared_initial_bits
                + refinement_layers * (layered.refinement_bits + shared_refinement_bits)
            )
            result[scene] = (refinement_layers, encoded_bits)
        self._layer_profiles = result
        return result

    def block_pair_histograms(self) -> dict[ViewKey, list[list[int]]]:
        if self._block_pair_histograms is not None:
            return self._block_pair_histograms
        result: dict[ViewKey, list[list[int]]] = {}
        rows = _read_csv(self.spec.precision_block_pairs)
        extent = self.digits_per_operand + 1
        for row in rows:
            key = (row["scene"], int(row["view_index"]))
            if key not in result:
                result[key] = [[0] * extent for _ in range(extent)]
            c = int(row["color_4bit_blocks"])
            v = int(row["visibility_4bit_blocks"])
            result[key][c][v] += int(row["sampled_rgb_fmas_4bit"])
        self._block_pair_histograms = result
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

        _, cumulative = diagonal_schedule(self.digits_per_operand)
        block_pair_histograms = self.block_pair_histograms()
        reuse_profiles = self._partial_product_reuse_profiles()

        diagonal_blocks_avg: list[float] = []
        diagonal_rounds_avg: list[float] = []
        coordinated_blocks_avg: list[float] = []
        coordinated_rounds_avg: list[float] = []
        coordinated_layers_avg: list[float] = []
        coordinated_attribute_layers_avg: list[float] = []
        partial_product_reuse_ratios: list[float] = []

        extent = self.digits_per_operand + 1
        for key in keys:
            hist = block_pair_histograms[key]
            observed = float(sum(sum(row) for row in hist))
            max_layers = layer_profiles[key[0]][0]
            sum_diag_blocks = 0.0
            sum_diag_rounds = 0.0
            sum_coord_blocks = 0.0
            sum_coord_rounds = 0.0
            sum_coord_layers = 0.0
            sum_coord_attr_layers = 0.0
            sum_rect_blocks = 0.0
            for c in range(extent):
                for v in range(extent):
                    freq = hist[c][v]
                    if not freq or c == 0 or v == 0:
                        continue
                    f = float(freq)
                    r = c + v - 1
                    sum_rect_blocks += f * (c * v)
                    sum_diag_blocks += f * cumulative[r]
                    sum_diag_rounds += f * r
                    cb, cr, cl = coordinated_diagonal_cover(
                        c, v, self.initial_blocks, max_layers, self.digits_per_operand
                    )
                    sum_coord_blocks += f * cb
                    sum_coord_rounds += f * cr
                    sum_coord_layers += f * cl
                    c_layers = min(max_layers, max(0, c - self.initial_blocks))
                    v_layers = min(max_layers, max(0, v - self.initial_blocks))
                    attr_l = (self.spec.color_channels * c_layers + v_layers) / (
                        self.spec.color_channels + 1
                    )
                    sum_coord_attr_layers += f * attr_l

            diagonal_blocks_avg.append(sum_diag_blocks / observed)
            diagonal_rounds_avg.append(sum_diag_rounds / observed)
            coordinated_blocks_avg.append(sum_coord_blocks / observed)
            coordinated_rounds_avg.append(sum_coord_rounds / observed)
            coordinated_layers_avg.append(sum_coord_layers / observed)
            coordinated_attribute_layers_avg.append(sum_coord_attr_layers / observed)
            avg_rect = sum_rect_blocks / observed
            full_reuse_blocks = self.digits_per_operand * sum(reuse_profiles[key[0]])
            partial_product_reuse_ratios.append(full_reuse_blocks / avg_rect)

        def col_int(column: str, source: dict[ViewKey, dict[str, str]]) -> list[int]:
            return [int(float(source[key][column])) for key in keys]

        def col_float(column: str, source: dict[ViewKey, dict[str, str]]) -> list[float]:
            return [float(source[key][column]) for key in keys]

        gaussians = col_int("gaussians", logical)
        depth_valid_gaussians = col_int("depth_valid_gaussians", logical)
        visible_gaussians = col_int("visible_gaussians", logical)
        intersections = col_int("intersections", logical)
        hit_contributions = col_int("hit_contributions", logical)
        rgb_fmas = [float(h * self.spec.color_channels) for h in hit_contributions]
        full_blocks_per_fma = float(self.digits_per_operand**2)

        base_sort_passes = col_int("baseline_radix_passes", progressive)
        traffic = self.spec.dynamic_traffic
        dynamic_sort_passes = [traffic.qisu_stream_passes] * len(keys)
        required_refinement_layers = [layer_profiles[key[0]][0] for key in keys]
        layered_attribute_bits = [layer_profiles[key[0]][1] for key in keys]

        layered = self.spec.layered
        shared_initial_bits = (
            layered.shared_base_bits + layered.shared_exponent_bits
        ) / layered.group_size
        shared_refinement_bits = layered.shared_exponent_bits / layered.group_size
        coordinated_attribute_bits = [
            layered.initial_bits
            + shared_initial_bits
            + al * (layered.refinement_bits + shared_refinement_bits)
            for al in coordinated_attribute_layers_avg
        ]

        progressive_total_bytes = col_float("progressive_modeled_read_bytes", progressive)
        progressive_attribute_bytes = col_float(
            "progressive_attribute_payload_read_bytes", progressive
        )
        base_read_bytes = col_float("baseline_modeled_read_bytes", progressive)

        dynamic_read_bytes: list[float] = []
        coordinated_read_bytes: list[float] = []
        for idx in range(len(keys)):
            radix_bytes = float(intersections[idx]) * (
                traffic.baseline_radix_key_bytes
                + float(base_sort_passes[idx])
                * (traffic.baseline_radix_key_bytes + traffic.baseline_radix_value_bytes)
            )
            qisu_bytes = float(intersections[idx]) * (
                traffic.qisu_heap_record_bits + traffic.qisu_ordered_record_bits
            ) / 8.0
            fused_aux = (
                float(gaussians[idx])
                * (traffic.count_scan_bytes_per_gaussian + traffic.validity_mask_bytes_per_gaussian)
                + float(visible_gaussians[idx])
                * traffic.intersection_prefix_bytes_per_visible_gaussian
            )
            non_attr = (
                progressive_total_bytes[idx]
                - progressive_attribute_bytes[idx]
                - radix_bytes
                - fused_aux
                + qisu_bytes
            )
            attr_ratio = layered_attribute_bits[idx] / traffic.reference_scalar_bits
            coord_ratio = coordinated_attribute_bits[idx] / traffic.reference_scalar_bits
            dynamic_read_bytes.append(non_attr + progressive_attribute_bytes[idx] * attr_ratio)
            coordinated_read_bytes.append(
                non_attr + progressive_attribute_bytes[idx] * coord_ratio
            )

        base_product_blocks = [f * full_blocks_per_fma for f in rgb_fmas]
        diagonal_product_blocks = [
            f * b for f, b in zip(rgb_fmas, diagonal_blocks_avg, strict=True)
        ]
        coordinated_product_blocks = [
            f * b for f, b in zip(rgb_fmas, coordinated_blocks_avg, strict=True)
        ]
        diagonal_rounds = [
            float(h) * r for h, r in zip(hit_contributions, diagonal_rounds_avg, strict=True)
        ]
        coordinated_diagonal_rounds = [
            float(h) * r for h, r in zip(hit_contributions, coordinated_rounds_avg, strict=True)
        ]
        reused_diagonal_product_blocks = [
            min(b, b * r)
            for b, r in zip(diagonal_product_blocks, partial_product_reuse_ratios, strict=True)
        ]
        reused_coordinated_product_blocks = [
            min(b, b * r)
            for b, r in zip(coordinated_product_blocks, partial_product_reuse_ratios, strict=True)
        ]
        reuse_final_checks = [float(h) for h in hit_contributions]

        self._batch = WorkloadBatch(
            keys=keys,
            width=col_int("width", stage),
            height=col_int("height", stage),
            gaussians=gaussians,
            depth_valid_gaussians=depth_valid_gaussians,
            visible_gaussians=visible_gaussians,
            intersections=intersections,
            hit_contributions=hit_contributions,
            base_read_bytes=base_read_bytes,
            dynamic_read_bytes=dynamic_read_bytes,
            coordinated_read_bytes=coordinated_read_bytes,
            base_sort_passes=base_sort_passes,
            dynamic_sort_passes=dynamic_sort_passes,
            required_refinement_layers=required_refinement_layers,
            coordinated_refinement_layers=coordinated_layers_avg,
            coordinated_attribute_layers=coordinated_attribute_layers_avg,
            layered_attribute_bits=layered_attribute_bits,
            coordinated_attribute_bits=coordinated_attribute_bits,
            base_product_blocks=base_product_blocks,
            diagonal_product_blocks=diagonal_product_blocks,
            diagonal_rounds=diagonal_rounds,
            coordinated_product_blocks=coordinated_product_blocks,
            coordinated_diagonal_rounds=coordinated_diagonal_rounds,
            reused_diagonal_product_blocks=reused_diagonal_product_blocks,
            reused_coordinated_product_blocks=reused_coordinated_product_blocks,
            reuse_final_checks=reuse_final_checks,
            partial_product_reuse_ratio=partial_product_reuse_ratios,
            sampled_rgb_fmas=col_float("sampled_rgb_fmas", precision),
        )
        return self._batch
