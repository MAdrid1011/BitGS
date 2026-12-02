from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .config import ARTIFACT_ROOT, REPOSITORY_ROOT, SimulatorSpec, load_json
from .functional import LayeredGaussianCodec


@dataclass(frozen=True)
class QualitySpec:
    dataset_manifest: Path
    ground_truth_manifest: Path
    fp32_quality_views: Path
    fp32_quality_manifest: Path
    rendering_config: Path
    output: Path
    morton_bits_per_axis: int
    ssim_window_size: int
    ssim_sigma: float
    lpips_network: str
    lpips_version: str
    quality_tolerances: dict[str, float]

    @classmethod
    def load(cls, path: Path | None = None) -> "QualitySpec":
        source = path or ARTIFACT_ROOT / "evaluation" / "quality.json"
        root = load_json(source)

        def resolve(name: str) -> Path:
            result = (ARTIFACT_ROOT / str(root[name])).resolve()
            if result != ARTIFACT_ROOT and ARTIFACT_ROOT not in result.parents:
                raise ValueError(f"quality path escapes the artifact root: {root[name]}")
            if name != "output" and not result.is_file():
                raise FileNotFoundError(result)
            return result

        return cls(
            dataset_manifest=resolve("dataset_manifest"),
            ground_truth_manifest=resolve("ground_truth_manifest"),
            fp32_quality_views=resolve("fp32_quality_views"),
            fp32_quality_manifest=resolve("fp32_quality_manifest"),
            rendering_config=resolve("rendering_config"),
            output=resolve("output"),
            morton_bits_per_axis=int(root["morton_bits_per_axis"]),
            ssim_window_size=int(root["ssim_window_size"]),
            ssim_sigma=float(root["ssim_sigma"]),
            lpips_network=str(root["lpips_network"]),
            lpips_version=str(root["lpips_version"]),
            quality_tolerances={
                str(name): float(value)
                for name, value in root["quality_tolerances"].items()
            },
        )


def _fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(REPOSITORY_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _preload_gsplat_extension() -> None:
    configured = os.environ.get("QUANTGS_GSPLAT_EXTENSION")
    candidates = (
        [Path(configured)]
        if configured
        else [
            ARTIFACT_ROOT / "build/torch_extensions/gsplat_cuda.so",
        ]
    )
    extension = next((candidate for candidate in candidates if candidate.is_file()), None)
    if extension is None or "gsplat_cuda" in sys.modules:
        return
    module_spec = importlib.util.spec_from_file_location("gsplat_cuda", extension)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"cannot load gsplat extension: {extension}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules["gsplat_cuda"] = module
    module_spec.loader.exec_module(module)
    sys.modules["gsplat.csrc"] = module


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _load_scene(scene_directory: Path) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    point_cloud = scene_directory / "point_cloud.ply"
    fields: list[str] = []
    count = None
    with point_cloud.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {point_cloud}")
        if stream.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError(f"unsupported PLY encoding: {point_cloud}")
        while True:
            line = stream.readline().decode().strip()
            if line.startswith("element vertex "):
                count = int(line.split()[-1])
            elif line.startswith("property "):
                _, kind, name = line.split()
                if kind != "float":
                    raise ValueError(f"unsupported PLY property {kind}: {point_cloud}")
                fields.append(name)
            elif line == "end_header":
                break
        offset = stream.tell()
    if count is None:
        raise ValueError(f"missing vertex count: {point_cloud}")
    mapped = np.memmap(
        point_cloud,
        dtype="<f4",
        mode="r",
        offset=offset,
        shape=(count, len(fields)),
    )

    def take(names: list[str]) -> torch.Tensor:
        indices = [fields.index(name) for name in names]
        return torch.from_numpy(mapped[:, indices].copy()).cuda()

    means = take(["x", "y", "z"])
    dc = take([f"f_dc_{index}" for index in range(3)]).reshape(count, 1, 3)
    rest = (
        take([f"f_rest_{index}" for index in range(45)])
        .reshape(count, 3, 15)
        .transpose(1, 2)
    )
    scene = {
        "means": means,
        "scales": take([f"scale_{index}" for index in range(3)]).exp(),
        "quats": take([f"rot_{index}" for index in range(4)]),
        "opacities": take(["opacity"]).sigmoid().flatten(),
        "colors": torch.cat([dc, rest], dim=1).contiguous(),
    }
    cameras = json.loads((scene_directory / "cameras.json").read_text())
    return scene, cameras


def _part_one_by_two(values: torch.Tensor, bits_per_axis: int) -> torch.Tensor:
    if bits_per_axis > 10:
        raise ValueError("the 30-bit Morton encoder supports at most 10 bits per axis")
    mask = (1 << bits_per_axis) - 1
    values = values.to(torch.int64) & mask
    values = (values | (values << 16)) & 0x30000FF
    values = (values | (values << 8)) & 0x300F00F
    values = (values | (values << 4)) & 0x30C30C3
    values = (values | (values << 2)) & 0x9249249
    return values


def _morton_order(means: torch.Tensor, bits_per_axis: int) -> torch.Tensor:
    lower = means.amin(dim=0)
    extent = (means.amax(dim=0) - lower).clamp_min(torch.finfo(means.dtype).eps)
    levels = (1 << bits_per_axis) - 1
    quantized = torch.round((means - lower) / extent * levels).clamp(0, levels)
    x, y, z = (quantized[:, index] for index in range(3))
    keys = (
        _part_one_by_two(x, bits_per_axis)
        | (_part_one_by_two(y, bits_per_axis) << 1)
        | (_part_one_by_two(z, bits_per_axis) << 2)
    )
    return torch.argsort(keys, stable=True)


def _codec_attribute(
    attribute: torch.Tensor,
    order: torch.Tensor,
    codec: LayeredGaussianCodec,
) -> torch.Tensor:
    original_shape = attribute.shape
    flattened = attribute.reshape(len(attribute), -1)
    encoding = codec.encode(flattened.index_select(0, order))
    reconstructed = encoding.reconstruct()
    output = torch.empty_like(flattened)
    output.index_copy_(0, order, reconstructed)
    return output.reshape(original_shape)


def _quaternion_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    lw, lx, ly, lz = left.unbind(dim=-1)
    rw, rx, ry, rz = right.unbind(dim=-1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=-1,
    )


def _codec_rotations(
    quaternions: torch.Tensor,
    order: torch.Tensor,
    codec: LayeredGaussianCodec,
) -> torch.Tensor:
    epsilon = torch.finfo(quaternions.dtype).eps
    ordered = quaternions.index_select(0, order)
    ordered = ordered / ordered.norm(dim=-1, keepdim=True).clamp_min(epsilon)
    groups = math.ceil(len(ordered) / codec.group_size)
    padded_count = groups * codec.group_size
    padded = torch.zeros(
        (padded_count, ordered.shape[-1]),
        dtype=ordered.dtype,
        device=ordered.device,
    )
    padded[: len(ordered)] = ordered
    grouped = padded.reshape(groups, codec.group_size, ordered.shape[-1])
    reference = grouped[:, :1]
    signs = torch.where(
        (grouped * reference).sum(dim=-1, keepdim=True) < 0,
        -torch.ones((), device=ordered.device, dtype=ordered.dtype),
        torch.ones((), device=ordered.device, dtype=ordered.dtype),
    )
    valid = (
        torch.arange(padded_count, device=ordered.device).reshape(groups, codec.group_size)
        < len(ordered)
    )
    aligned = grouped * signs * valid[..., None]
    mean = aligned.sum(dim=1)
    mean = mean / mean.norm(dim=-1, keepdim=True).clamp_min(epsilon)
    mean_per_gaussian = mean.repeat_interleave(codec.group_size, dim=0)[: len(ordered)]
    conjugate = mean_per_gaussian.clone()
    conjugate[:, 1:] *= -1
    relative = _quaternion_multiply(conjugate, aligned.reshape(-1, 4)[: len(ordered)])
    relative = torch.where(relative[:, :1] < 0, -relative, relative)
    vector = relative[:, 1:]
    vector_norm = vector.norm(dim=-1, keepdim=True)
    half_angle = torch.atan2(vector_norm, relative[:, :1].clamp_min(0))
    tangent = vector * torch.where(
        vector_norm > epsilon,
        half_angle / vector_norm,
        torch.ones_like(vector_norm),
    )
    tangent_encoding = codec.encode(tangent)
    reconstructed_tangent = tangent_encoding.reconstruct()
    angle = reconstructed_tangent.norm(dim=-1, keepdim=True)
    delta = torch.cat(
        (
            torch.cos(angle),
            reconstructed_tangent
            * torch.where(
                angle > epsilon,
                torch.sin(angle) / angle,
                torch.ones_like(angle),
            ),
        ),
        dim=-1,
    )
    reconstructed = _quaternion_multiply(mean_per_gaussian, delta)
    reconstructed /= reconstructed.norm(dim=-1, keepdim=True).clamp_min(epsilon)
    output = torch.empty_like(reconstructed)
    output.index_copy_(0, order, reconstructed)
    return output


def _encode_scene(
    scene: dict[str, torch.Tensor],
    simulator: SimulatorSpec,
    morton_bits_per_axis: int,
) -> dict[str, torch.Tensor]:
    layered = simulator.layered
    codec = LayeredGaussianCodec(
        layered.group_size,
        layered.initial_bits,
        layered.refinement_bits,
        layered.refinement_layers,
    )
    order = _morton_order(scene["means"], morton_bits_per_axis)
    opacity_epsilon = torch.finfo(scene["opacities"].dtype).eps
    return {
        "means": _codec_attribute(scene["means"], order, codec),
        "scales": _codec_attribute(scene["scales"].log(), order, codec).exp(),
        "quats": _codec_rotations(scene["quats"], order, codec),
        "opacities": _codec_attribute(
            torch.logit(scene["opacities"].clamp(opacity_epsilon, 1 - opacity_epsilon))[
                :, None
            ],
            order,
            codec,
        )
        .sigmoid()
        .flatten(),
        "colors": _codec_attribute(scene["colors"], order, codec),
    }


def _camera(record: dict[str, Any], width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
    camera_to_world = np.eye(4, dtype=np.float32)
    camera_to_world[:3, :3] = record["rotation"]
    camera_to_world[:3, 3] = record["position"]
    view = torch.tensor(np.linalg.inv(camera_to_world), device="cuda")[None]
    intrinsics = torch.tensor(
        [
            [record["fx"] * width / record["width"], 0, width / 2],
            [0, record["fy"] * height / record["height"], height / 2],
            [0, 0, 1],
        ],
        device="cuda",
        dtype=torch.float32,
    )[None]
    return view, intrinsics


def _load_ground_truth(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    return (
        torch.from_numpy(array)
        .to(device="cuda", dtype=torch.float32)
        .permute(2, 0, 1)[None]
        / 255.0
    )


def _quantize_png(image: torch.Tensor) -> torch.Tensor:
    return (image.clamp(0, 1) * 255.0 + 0.5).floor() / 255.0


def _psnr(image: torch.Tensor, reference: torch.Tensor) -> float:
    mse = (image.to(torch.float64) - reference.to(torch.float64)).square().mean()
    if float(mse.item()) == 0.0:
        return float("inf")
    return float((-10.0 * torch.log10(mse)).item())


def _ssim(
    image: torch.Tensor,
    reference: torch.Tensor,
    window_size: int,
    sigma: float,
) -> float:
    if window_size % 2 != 1:
        raise ValueError("SSIM window size must be odd")
    radius = window_size // 2
    coordinates = torch.arange(
        window_size, device=image.device, dtype=image.dtype
    ) - radius
    kernel = torch.exp(-coordinates.square() / (2 * sigma**2))
    kernel /= kernel.sum()
    channels = image.shape[1]
    window = torch.outer(kernel, kernel)[None, None].expand(channels, 1, window_size, window_size)
    image_mean = F.conv2d(image, window, groups=channels)
    reference_mean = F.conv2d(reference, window, groups=channels)
    image_variance = F.conv2d(image.square(), window, groups=channels) - image_mean.square()
    reference_variance = (
        F.conv2d(reference.square(), window, groups=channels) - reference_mean.square()
    )
    covariance = F.conv2d(image * reference, window, groups=channels) - image_mean * reference_mean
    value = (
        (2 * image_mean * reference_mean + 0.01**2) * (2 * covariance + 0.03**2)
    ) / (
        (image_mean.square() + reference_mean.square() + 0.01**2)
        * (image_variance + reference_variance + 0.03**2)
    )
    return float(value.mean().item())


def _quality_pass(row: dict[str, float], tolerances: dict[str, float]) -> bool:
    return (
        row["fidelity_psnr_db"] >= tolerances["minimum_fidelity_psnr_db"]
        and row["fidelity_ssim"] >= tolerances["minimum_fidelity_ssim"]
        and row["fidelity_lpips_vgg"] <= tolerances["maximum_fidelity_lpips_vgg"]
        and abs(row["gt_psnr_delta_db"]) <= tolerances["maximum_absolute_gt_psnr_delta_db"]
        and abs(row["gt_ssim_delta"]) <= tolerances["maximum_absolute_gt_ssim_delta"]
        and abs(row["gt_lpips_vgg_delta"]) <= tolerances["maximum_absolute_gt_lpips_vgg_delta"]
    )


def _mean(rows: list[dict[str, Any]], field: str) -> float:
    return statistics.fmean(float(row[field]) for row in rows)


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = (
        "fp32_gt_psnr_db",
        "fp32_gt_ssim",
        "fp32_gt_lpips_vgg",
        "frozen_fp32_gt_psnr_db",
        "frozen_fp32_gt_ssim",
        "frozen_fp32_gt_lpips_vgg",
        "fp32_reference_psnr_drift_db",
        "fp32_reference_ssim_drift",
        "fp32_reference_lpips_vgg_drift",
        "bitgs_gt_psnr_db",
        "bitgs_gt_ssim",
        "bitgs_gt_lpips_vgg",
        "gt_psnr_delta_db",
        "gt_ssim_delta",
        "gt_lpips_vgg_delta",
        "fidelity_psnr_db",
        "fidelity_ssim",
        "fidelity_lpips_vgg",
    )
    return {
        "views": len(rows),
        **{f"mean_{metric}": _mean(rows, metric) for metric in metrics},
        "minimum_fidelity_psnr_db": min(float(row["fidelity_psnr_db"]) for row in rows),
        "minimum_fidelity_ssim": min(float(row["fidelity_ssim"]) for row in rows),
        "maximum_fidelity_lpips_vgg": max(
            float(row["fidelity_lpips_vgg"]) for row in rows
        ),
        "all_views_near_lossless": all(bool(row["near_lossless"]) for row in rows),
    }


@torch.inference_mode()
def evaluate_quality(
    scene: str | None = None,
    quality_spec: QualitySpec | None = None,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("quality evaluation requires CUDA rendering")
    spec = quality_spec or QualitySpec.load()
    simulator = SimulatorSpec.load()
    datasets = load_json(spec.dataset_manifest)
    ground_truth = load_json(spec.ground_truth_manifest)
    rendering = load_json(spec.rendering_config)
    gt_scenes = {entry["name"]: entry for entry in ground_truth["scenes"]}
    baseline_rows = {
        (row["scene"], int(row["view_index"])): row
        for row in _read_csv(spec.fp32_quality_views)
    }
    selected_scenes = [
        entry for entry in datasets["scenes"] if scene is None or entry["id"] == scene
    ]
    if not selected_scenes:
        raise KeyError(f"unknown quality scene: {scene}")

    _preload_gsplat_extension()
    import lpips
    from gsplat import rasterization

    perceptual = lpips.LPIPS(
        net=spec.lpips_network,
        version=spec.lpips_version,
        verbose=False,
    ).eval().cuda()
    fp32_quality_manifest = load_json(spec.fp32_quality_manifest)
    vgg_candidates = tuple(
        (Path.home() / ".cache/torch/hub/checkpoints").glob("vgg16-*.pth")
    )
    vgg_weights = next(
        (
            path
            for path in vgg_candidates
            if _file_sha256(path) == fp32_quality_manifest["vgg16_weights_sha256"]
        ),
        None,
    )
    lpips_weights = (
        Path(lpips.__file__).parent
        / "weights"
        / f"v{spec.lpips_version}"
        / "vgg.pth"
    )
    if vgg_weights is None:
        raise RuntimeError("the VGG16 weights do not match the frozen quality protocol")
    if _file_sha256(lpips_weights) != fp32_quality_manifest["lpips_linear_weights_sha256"]:
        raise RuntimeError("the LPIPS linear weights do not match the frozen quality protocol")
    data_root = (ARTIFACT_ROOT / datasets["data_root_relative_to_artifact"]).resolve()
    if data_root != ARTIFACT_ROOT and ARTIFACT_ROOT not in data_root.parents:
        raise ValueError("dataset cache path escapes the artifact root")
    rows: list[dict[str, Any]] = []
    for scene_entry in selected_scenes:
        scene_name = scene_entry["id"]
        source_scene, cameras = _load_scene(data_root / "data" / scene_name)
        bitgs_scene = _encode_scene(
            source_scene,
            simulator,
            spec.morton_bits_per_axis,
        )
        for gt_record in gt_scenes[scene_name]["images"]:
            view_index = int(gt_record["view_index"])
            width = int(gt_record["width"])
            height = int(gt_record["height"])
            view, intrinsics = _camera(cameras[view_index], width, height)
            render_arguments = {
                "viewmats": view,
                "Ks": intrinsics,
                "width": width,
                "height": height,
                "sh_degree": int(rendering["sh_degree"]),
                "packed": False,
                "tile_size": int(rendering["tile_width"]),
            }
            fp32 = rasterization(**source_scene, **render_arguments)[0].permute(0, 3, 1, 2)
            bitgs = rasterization(**bitgs_scene, **render_arguments)[0].permute(0, 3, 1, 2)
            target = _load_ground_truth(data_root / gt_record["path"])
            fp32_clamped = fp32.clamp(0, 1)
            bitgs_clamped = bitgs.clamp(0, 1)
            fp32_png = _quantize_png(fp32_clamped)
            bitgs_png = _quantize_png(bitgs_clamped)
            baseline = baseline_rows[(scene_name, view_index)]
            measured_fp32 = {
                "psnr_db": _psnr(fp32_png, target),
                "ssim": _ssim(
                    fp32_png, target, spec.ssim_window_size, spec.ssim_sigma
                ),
                "lpips_vgg": float(
                    perceptual(fp32_png, target, normalize=True).mean().item()
                ),
            }
            row = {
                "scene": scene_name,
                "view_index": view_index,
                "width": width,
                "height": height,
                "fp32_gt_psnr_db": measured_fp32["psnr_db"],
                "fp32_gt_ssim": measured_fp32["ssim"],
                "fp32_gt_lpips_vgg": measured_fp32["lpips_vgg"],
                "frozen_fp32_gt_psnr_db": float(baseline["psnr_db"]),
                "frozen_fp32_gt_ssim": float(baseline["ssim"]),
                "frozen_fp32_gt_lpips_vgg": float(baseline["lpips_vgg"]),
                "bitgs_gt_psnr_db": _psnr(bitgs_png, target),
                "bitgs_gt_ssim": _ssim(
                    bitgs_png, target, spec.ssim_window_size, spec.ssim_sigma
                ),
                "bitgs_gt_lpips_vgg": float(
                    perceptual(bitgs_png, target, normalize=True).mean().item()
                ),
                "fidelity_psnr_db": _psnr(bitgs_clamped, fp32_clamped),
                "fidelity_ssim": _ssim(
                    bitgs_clamped,
                    fp32_clamped,
                    spec.ssim_window_size,
                    spec.ssim_sigma,
                ),
                "fidelity_lpips_vgg": float(
                    perceptual(bitgs_clamped, fp32_clamped, normalize=True).mean().item()
                ),
            }
            row.update(
                {
                    "gt_psnr_delta_db": row["bitgs_gt_psnr_db"] - row["fp32_gt_psnr_db"],
                    "gt_ssim_delta": row["bitgs_gt_ssim"] - row["fp32_gt_ssim"],
                    "gt_lpips_vgg_delta": (
                        row["bitgs_gt_lpips_vgg"] - row["fp32_gt_lpips_vgg"]
                    ),
                    "fp32_reference_psnr_drift_db": (
                        row["fp32_gt_psnr_db"] - row["frozen_fp32_gt_psnr_db"]
                    ),
                    "fp32_reference_ssim_drift": (
                        row["fp32_gt_ssim"] - row["frozen_fp32_gt_ssim"]
                    ),
                    "fp32_reference_lpips_vgg_drift": (
                        row["fp32_gt_lpips_vgg"] - row["frozen_fp32_gt_lpips_vgg"]
                    ),
                }
            )
            row["near_lossless"] = _quality_pass(row, spec.quality_tolerances)
            rows.append(row)
            del fp32, bitgs, target, fp32_clamped, bitgs_clamped, fp32_png, bitgs_png
        del source_scene, bitgs_scene
        torch.cuda.empty_cache()

    per_scene = {
        scene_name: _summarize([row for row in rows if row["scene"] == scene_name])
        for scene_name in sorted({str(row["scene"]) for row in rows})
    }
    all_view_summary = _summarize(rows)
    equal_scene_mean = {
        field: statistics.fmean(float(summary[field]) for summary in per_scene.values())
        for field in next(iter(per_scene.values()))
        if field.startswith("mean_")
    }
    return {
        "schema_version": 1,
        "completion_state": "complete" if scene is None else "filtered",
        "device": {
            "name": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "metric_implementation": {
            "lpips_version": fp32_quality_manifest["lpips_version"],
            "torchvision_version": fp32_quality_manifest["torchvision_version"],
            "vgg16_weights_sha256": _file_sha256(vgg_weights),
            "lpips_linear_weights_sha256": _file_sha256(lpips_weights),
        },
        "protocol": {
            "test_split": "official held-out views",
            "fp32_reference": "native gsplat binary32 render",
            "full_layer_encoding": "Morton-16 shared base, 8-bit initial correction, four 4-bit corrections",
            "dynamic_execution_contract": "Stage 4/5 output is bitwise equal to the full-layer reference",
            "absolute_metrics": "paired 8-bit PNG-equivalent FP32 and BitGS renders versus ground truth",
            "fidelity_metrics": "native-float BitGS render versus native-float FP32 render",
            "frozen_reference": "pinned FP32 metrics record protocol drift but are not mixed into paired BitGS quality deltas",
        },
        "quality_tolerances": spec.quality_tolerances,
        "code_fingerprint": _fingerprint(
            [Path(__file__), Path(__file__).with_name("functional.py")]
        ),
        "input_fingerprint": _fingerprint(
            [
                spec.dataset_manifest,
                spec.ground_truth_manifest,
                spec.fp32_quality_views,
                spec.fp32_quality_manifest,
                spec.rendering_config,
            ]
        ),
        "views": len(rows),
        "all_views_near_lossless": all(bool(row["near_lossless"]) for row in rows),
        "all_view_mean": all_view_summary,
        "equal_scene_mean": equal_scene_mean,
        "per_scene": per_scene,
        "per_view": rows,
    }
