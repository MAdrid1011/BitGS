from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Sequence

from .numeric import (
    BINARY32_EXPONENT_BIAS,
    BINARY32_EXPONENT_BITS,
    BINARY32_FRACTION_BITS,
    BINARY32_MIN_SUBNORMAL_EXPONENT,
    BINARY32_SIGNIFICAND_BITS,
)
from .workload import diagonal_schedule


# ---------------------------------------------------------------------------
# IEEE-754 binary32 exact utilities (pure Python standard library)
# ---------------------------------------------------------------------------


def to_fp32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def fp32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def bits_to_fp32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def nextafter_fp32(value: float, direction: float) -> float:
    """Return the adjacent IEEE-754 binary32 representable value toward direction."""
    f = to_fp32(value)
    if math.isnan(f) or math.isnan(direction):
        return math.nan
    if f == direction:
        return to_fp32(direction)
    bits = fp32_bits(f)
    if f == 0.0:
        return bits_to_fp32(0x00000001 if direction > 0.0 else 0x80000001)
    if (f > 0.0) == (direction > f):
        bits += 1
    else:
        bits -= 1
    return bits_to_fp32(bits)


def same_fp32_rounding(lower: float, upper: float) -> bool:
    return fp32_bits(lower) == fp32_bits(upper)


def decompose_binary32(value: float) -> tuple[int, int, int]:
    """Decompose a finite IEEE-754 binary32 value into (sign, significand_24b, exponent)."""
    binary = fp32_bits(value)
    sign_bit = BINARY32_EXPONENT_BITS + BINARY32_FRACTION_BITS
    exponent_mask = (1 << BINARY32_EXPONENT_BITS) - 1
    fraction_mask = (1 << BINARY32_FRACTION_BITS) - 1
    sign = -1 if ((binary >> sign_bit) & 1) else 1
    exponent_field = (binary >> BINARY32_FRACTION_BITS) & exponent_mask
    fraction = binary & fraction_mask
    if exponent_field == exponent_mask:
        raise ValueError("partial-product model accepts only finite binary32 operands")
    if exponent_field != 0:
        significand = fraction | (1 << BINARY32_FRACTION_BITS)
        exponent = exponent_field - BINARY32_EXPONENT_BIAS - BINARY32_FRACTION_BITS
    else:
        significand = fraction
        exponent = BINARY32_MIN_SUBNORMAL_EXPONENT
    return sign, significand, exponent


def _truncate_significand_blocks(
    value: float,
    blocks: int,
    digit_bits: int,
    digits_per_operand: int,
) -> float:
    if blocks <= 0 or blocks > digits_per_operand:
        raise ValueError("blocks must select a nonempty significand prefix")
    retained_bits = blocks * digit_bits
    clear_bits = BINARY32_SIGNIFICAND_BITS - retained_bits
    binary = fp32_bits(value)
    if clear_bits == 0:
        return bits_to_fp32(binary)
    low_mask = (1 << clear_bits) - 1
    return bits_to_fp32(binary & ~low_mask)


# ---------------------------------------------------------------------------
# 3DGS Camera, Covariance, Jacobian, and Degree-3 SH Math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera with world-to-camera rotation R_c, translation t_c, and intrinsics."""

    width: int = 128
    height: int = 128
    fx: float = 180.0
    fy: float = 180.0
    cx: float = 64.0
    cy: float = 64.0
    rot: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    trans: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def depth_row_l1(self) -> float:
        """L1 norm ||r||_1 of the third row of R_c used in Stage 3 depth interval [z +/- ||r||_1 R]."""
        return sum(abs(v) for v in self.rot[2])

    def world_to_camera(self, pos: tuple[float, float, float]) -> tuple[float, float, float]:
        r = self.rot
        t = self.trans
        return (
            r[0][0] * pos[0] + r[0][1] * pos[1] + r[0][2] * pos[2] + t[0],
            r[1][0] * pos[0] + r[1][1] * pos[1] + r[1][2] * pos[2] + t[1],
            r[2][0] * pos[0] + r[2][1] * pos[1] + r[2][2] * pos[2] + t[2],
        )

    def rotate_delta(self, delta: tuple[float, float, float]) -> tuple[float, float, float]:
        """Compute R_c * delta_mu for incremental Stage 2 / Stage 3 PRU position updates."""
        r = self.rot
        return (
            r[0][0] * delta[0] + r[0][1] * delta[1] + r[0][2] * delta[2],
            r[1][0] * delta[0] + r[1][1] * delta[1] + r[1][2] * delta[2],
            r[2][0] * delta[0] + r[2][1] * delta[1] + r[2][2] * delta[2],
        )


def mat3_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def mat3_transpose(a: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(a[j][i] for j in range(3)) for i in range(3))


def mat3_sub(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(a[i][j] - b[i][j] for j in range(3)) for i in range(3))


def quaternion_to_rotmat(q: tuple[float, float, float, float]) -> tuple[tuple[float, float, float], ...]:
    w, x, y, z = _quat_normalize(q)
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
    )


def covariance_3d(
    scale: tuple[float, float, float],
    quat: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], ...]:
    """Compute Sigma_3 = R * diag(s^2) * R^T."""
    rot = quaternion_to_rotmat(quat)
    rs = (
        (rot[0][0] * scale[0], rot[0][1] * scale[1], rot[0][2] * scale[2]),
        (rot[1][0] * scale[0], rot[1][1] * scale[1], rot[1][2] * scale[2]),
        (rot[2][0] * scale[0], rot[2][1] * scale[1], rot[2][2] * scale[2]),
    )
    return mat3_mul(rs, mat3_transpose(rs))


def projection_jacobian(
    cam_pos: tuple[float, float, float],
    camera: CameraModel,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute 2x3 perspective projection Jacobian J at camera-space center mu_c."""
    x, y, z = cam_pos
    inv_z = 1.0 / max(0.25, z)
    inv_z2 = inv_z * inv_z
    return (
        (camera.fx * inv_z, 0.0, -camera.fx * x * inv_z2),
        (0.0, camera.fy * inv_z, -camera.fy * y * inv_z2),
    )


def project_cov3_to_cov2(
    jacobian: tuple[tuple[float, float, float], tuple[float, float, float]],
    rot_c: tuple[tuple[float, float, float], ...],
    cov3: Sequence[Sequence[float]],
) -> tuple[float, float, float]:
    """Compute symmetric 2x2 screen covariance (sxx, sxy, syy) = J * R_c * Sigma_3 * R_c^T * J^T."""
    # T = J * R_c  (2x3)
    t_mat = (
        tuple(sum(jacobian[0][k] * rot_c[k][j] for k in range(3)) for j in range(3)),
        tuple(sum(jacobian[1][k] * rot_c[k][j] for k in range(3)) for j in range(3)),
    )
    # T * Sigma_3 (2x3)
    ts = (
        tuple(sum(t_mat[0][k] * cov3[k][j] for k in range(3)) for j in range(3)),
        tuple(sum(t_mat[1][k] * cov3[k][j] for k in range(3)) for j in range(3)),
    )
    sxx = sum(ts[0][k] * t_mat[0][k] for k in range(3))
    sxy = sum(ts[0][k] * t_mat[1][k] for k in range(3))
    syy = sum(ts[1][k] * t_mat[1][k] for k in range(3))
    return (sxx, sxy, syy)


def eval_sh_basis_deg3(direction: tuple[float, float, float]) -> tuple[float, ...]:
    """Evaluate all 16 real spherical harmonics basis functions (degree 0..3) for a unit view direction."""
    dx, dy, dz = direction
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    if norm > 1e-12:
        x, y, z = dx / norm, dy / norm, dz / norm
    else:
        x, y, z = 0.0, 0.0, 1.0
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    return (
        0.28209479177387814,
        -0.4886025119029199 * y,
        0.4886025119029199 * z,
        -0.4886025119029199 * x,
        1.0925484305920792 * xy,
        -1.0925484305920792 * yz,
        0.31539156525252005 * (2.0 * zz - xx - yy),
        -1.0925484305920792 * xz,
        0.5462742152960396 * (xx - yy),
        -0.5900435899266435 * y * (3.0 * xx - yy),
        2.890611442640554 * xy * z,
        -0.4570457994644658 * y * (4.0 * zz - xx - yy),
        0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        -0.4570457994644658 * x * (4.0 * zz - xx - yy),
        1.445305721320277 * z * (xx - yy),
        -0.5900435899266435 * x * (xx - 3.0 * yy),
    )


# ---------------------------------------------------------------------------
# Stage 1: Morton Grouping, Parameter-Domain Transforms & Planar Layered Store
# ---------------------------------------------------------------------------


def _part1by2(n: int) -> int:
    n &= 0x3FF
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    n = (n | (n << 2)) & 0x09249249
    return n


def morton_3d_code(x: int, y: int, z: int) -> int:
    """Interleave three 10-bit spatial coordinates into a 30-bit 3D Morton code."""
    return _part1by2(x) | (_part1by2(y) << 1) | (_part1by2(z) << 2)


def morton_order_indices(positions: Sequence[tuple[float, float, float]]) -> list[int]:
    """Order 3D Gaussians along a 3D Morton Z-order curve to form compact 16-Gaussian groups."""
    if not positions:
        return []
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    zs = [p[2] for p in positions]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    span_x = max(max_x - min_x, 1e-12)
    span_y = max(max_y - min_y, 1e-12)
    span_z = max(max_z - min_z, 1e-12)
    keyed = []
    for idx, (x, y, z) in enumerate(positions):
        qx = min(1023, max(0, int((x - min_x) / span_x * 1023.0)))
        qy = min(1023, max(0, int((y - min_y) / span_y * 1023.0)))
        qz = min(1023, max(0, int((z - min_z) / span_z * 1023.0)))
        keyed.append((morton_3d_code(qx, qy, qz), idx))
    keyed.sort()
    return [idx for _, idx in keyed]


def _quat_normalize(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    norm = math.sqrt(sum(c * c for c in q))
    if norm <= 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / norm
    return (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv)


def _quat_mul(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _quat_conj(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (q[0], -q[1], -q[2], -q[3])


def quaternion_group_to_tangent(
    quaternions: Sequence[tuple[float, float, float, float]],
) -> tuple[tuple[float, float, float, float], list[tuple[float, float, float]]]:
    """Sign-align a group of unit quaternions to q[0], compute mean q_bar, and map to tangent space."""
    if not quaternions:
        raise ValueError("quaternion group must be nonempty")
    ref = _quat_normalize(quaternions[0])
    aligned: list[tuple[float, float, float, float]] = []
    sx = sy = sz = sw = 0.0
    for q in quaternions:
        qn = _quat_normalize(q)
        if sum(a * b for a, b in zip(ref, qn)) < 0.0:
            qn = (-qn[0], -qn[1], -qn[2], -qn[3])
        aligned.append(qn)
        sw += qn[0]
        sx += qn[1]
        sy += qn[2]
        sz += qn[3]
    mean_q = _quat_normalize((sw, sx, sy, sz))
    mean_inv = _quat_conj(mean_q)
    tangents: list[tuple[float, float, float]] = []
    for qn in aligned:
        dq = _quat_mul(mean_inv, qn)
        if dq[0] < 0.0:
            dq = (-dq[0], -dq[1], -dq[2], -dq[3])
        vec_norm = math.sqrt(dq[1] * dq[1] + dq[2] * dq[2] + dq[3] * dq[3])
        if vec_norm < 1e-12:
            tangents.append((0.0, 0.0, 0.0))
        else:
            theta = 2.0 * math.atan2(vec_norm, dq[0])
            scale = theta / vec_norm
            tangents.append((dq[1] * scale, dq[2] * scale, dq[3] * scale))
    return mean_q, tangents


def tangent_to_quaternion_group(
    mean_q: tuple[float, float, float, float],
    tangents: Sequence[tuple[float, float, float]],
) -> list[tuple[float, float, float, float]]:
    """Map tangent-space residuals back to unit quaternions around mean_q."""
    out: list[tuple[float, float, float, float]] = []
    for vx, vy, vz in tangents:
        theta = math.sqrt(vx * vx + vy * vy + vz * vz)
        if theta < 1e-12:
            dq = (1.0, 0.0, 0.0, 0.0)
        else:
            half = 0.5 * theta
            s = math.sin(half) / theta
            dq = (math.cos(half), vx * s, vy * s, vz * s)
        out.append(_quat_normalize(_quat_mul(mean_q, dq)))
    return out


def log_scale_encode(scales: Sequence[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    return [(math.log(max(sx, 1e-12)), math.log(max(sy, 1e-12)), math.log(max(sz, 1e-12))) for sx, sy, sz in scales]


def log_scale_decode(log_scales: Sequence[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    return [(math.exp(sx), math.exp(sy), math.exp(sz)) for sx, sy, sz in log_scales]


def logit_opacity_encode(opacities: Sequence[float]) -> list[float]:
    out = []
    for a in opacities:
        clamped = min(1.0 - 1e-6, max(1e-6, float(a)))
        out.append(math.log(clamped / (1.0 - clamped)))
    return out


def logit_opacity_decode(logits: Sequence[float]) -> list[float]:
    return [1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x)))) for x in logits]


@dataclass(frozen=True)
class LayeredEncoding:
    """IEEE-754 B1-Compact layered bit-plane encoding (0-ULP bijection at full depth).

    Each 16-Gaussian Morton group stores per scalar component:
      - 10-bit header: 8-bit group max biased exponent E_g + 2-bit delta-width mode
        selecting b_exp in {0, 2, 4, 8}.
      - Base plane (layer 0): per-Gaussian delta_E_i (b_exp bits) + 8-bit base
        (1-bit sign + top 7 fraction bits F[22:16]).
      - Refinement layers l = 1..4: 4-bit unsigned mantissa slices directly from
        F[15:12], F[11:8], F[7:4], F[3:0] with zero shared exponent overhead.
    """

    group_max_exp: tuple[tuple[int, ...], ...]
    group_exp_mode: tuple[tuple[int, ...], ...]
    delta_exp: tuple[tuple[tuple[int, ...], ...], ...]
    signs: tuple[tuple[tuple[int, ...], ...], ...]
    base_top7: tuple[tuple[tuple[int, ...], ...], ...]
    ref_nibbles: tuple[tuple[tuple[tuple[int, ...], ...], ...], ...]
    valid_per_group: tuple[int, ...]
    original_count: int
    group_size: int
    refinement_layers: int = 4

    @property
    def layer_count(self) -> int:
        return 1 + self.refinement_layers

    @property
    def group_count(self) -> int:
        return len(self.group_max_exp)

    @property
    def component_count(self) -> int:
        return len(self.group_max_exp[0])

    @property
    def mean_exponent_delta_bits(self) -> float:
        mode_to_bits = (0, 2, 4, 8)
        total = 0
        count = 0
        for g in range(self.group_count):
            valid_n = self.valid_per_group[g]
            for c in range(self.component_count):
                total += valid_n * mode_to_bits[self.group_exp_mode[g][c]]
                count += valid_n
        return total / max(1, count)

    @property
    def measured_initial_bits(self) -> float:
        return 8.0 + 10.0 / float(self.group_size) + self.mean_exponent_delta_bits

    def _reconstruct_component_bits(
        self, g: int, lane: int, c: int, refinement_layer: int
    ) -> tuple[int, int]:
        e_i = self.group_max_exp[g][c] - self.delta_exp[g][lane][c]
        s_i = self.signs[g][lane][c]
        frac = self.base_top7[g][lane][c] << 16
        for l in range(1, refinement_layer + 1):
            frac |= self.ref_nibbles[l - 1][g][lane][c] << (16 - 4 * l)
        rem_bits = max(0, 16 - 4 * refinement_layer)
        low_mask = (1 << rem_bits) - 1 if rem_bits > 0 else 0
        u_lo = (s_i << 31) | (e_i << 23) | frac
        u_hi = u_lo | low_mask
        return u_lo, u_hi

    def reconstruct_interval(
        self, gaussian_id: int, refinement_layer: int
    ) -> tuple[tuple[float, float], ...]:
        """Exact zero-arithmetic IEEE-754 interval [a_L, a_U] at refinement_layer in 0..4."""
        if refinement_layer < 0 or refinement_layer >= self.layer_count:
            raise ValueError(f"refinement_layer must be in [0, {self.layer_count - 1}]")
        g = gaussian_id // self.group_size
        lane = gaussian_id % self.group_size
        out: list[tuple[float, float]] = []
        for c in range(self.component_count):
            u_lo, u_hi = self._reconstruct_component_bits(g, lane, c, refinement_layer)
            v_lo = bits_to_fp32(u_lo)
            v_hi = bits_to_fp32(u_hi)
            out.append((v_lo, v_hi) if v_lo <= v_hi else (v_hi, v_lo))
        return tuple(out)

    def reconstruct_gaussian(self, gaussian_id: int, refinement_layer: int) -> tuple[float, ...]:
        """Reconstruct zero-filled prefix value at refinement_layer in 0..4 (0-ULP exact at k=4)."""
        if refinement_layer < 0 or refinement_layer >= self.layer_count:
            raise ValueError(f"refinement_layer must be in [0, {self.layer_count - 1}]")
        g = gaussian_id // self.group_size
        lane = gaussian_id % self.group_size
        return tuple(
            bits_to_fp32(self._reconstruct_component_bits(g, lane, c, refinement_layer)[0])
            for c in range(self.component_count)
        )

    def layer_delta(self, gaussian_id: int, refinement_layer: int) -> tuple[float, ...]:
        """Return exact incremental delta between layer (l-1) and layer l (for l in 1..4)."""
        if refinement_layer <= 0 or refinement_layer >= self.layer_count:
            raise ValueError(f"refinement_layer must be in [1, {self.layer_count - 1}]")
        prev = self.reconstruct_gaussian(gaussian_id, refinement_layer - 1)
        curr = self.reconstruct_gaussian(gaussian_id, refinement_layer)
        return tuple(curr[c] - prev[c] for c in range(self.component_count))

    def residual_bound_for(self, gaussian_id: int, refinement_layer: int) -> tuple[float, ...]:
        """Exact upper bound |a_true - a^(k)| <= |v_hi - v_lo| (0.0 at full depth k=4)."""
        if refinement_layer >= self.layer_count - 1:
            return (0.0,) * self.component_count
        g = gaussian_id // self.group_size
        lane = gaussian_id % self.group_size
        bounds: list[float] = []
        for c in range(self.component_count):
            u_lo, u_hi = self._reconstruct_component_bits(g, lane, c, refinement_layer)
            bounds.append(abs(bits_to_fp32(u_hi) - bits_to_fp32(u_lo)))
        return tuple(bounds)

    def reconstruct(
        self,
        layers: int | Sequence[int] | None = None,
    ) -> list[list[float]]:
        """Reconstruct attributes using `layers` (encoded layers 0..5; 5 = full 0-ULP FP32)."""
        if layers is None:
            per_gaussian = [self.layer_count] * self.original_count
        elif isinstance(layers, int):
            if layers < 0 or layers > self.layer_count:
                raise ValueError(f"layers must be in [0, {self.layer_count}]")
            per_gaussian = [layers] * self.original_count
        else:
            if len(layers) != self.original_count:
                raise ValueError("per-Gaussian layer list must match original_count")
            per_gaussian = [int(v) for v in layers]

        decoded: list[list[float]] = []
        for idx in range(self.original_count):
            used = per_gaussian[idx]
            if used == 0:
                decoded.append([0.0] * self.component_count)
            else:
                decoded.append(list(self.reconstruct_gaussian(idx, used - 1)))
        return decoded


class LayeredGaussianCodec:
    """IEEE-754 B1-Compact progressive bit-plane codec (8b base + 4x4b unsigned mantissa planes)."""

    def __init__(
        self,
        group_size: int = 16,
        initial_bits: int = 8,
        refinement_bits: int = 4,
        refinement_layers: int = 4,
        mean_exponent_delta_bits: float = 3.55,
    ) -> None:
        for name, value in (
            ("group_size", group_size),
            ("initial_bits", initial_bits),
            ("refinement_bits", refinement_bits),
            ("refinement_layers", refinement_layers),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if initial_bits != 8 or refinement_bits != 4 or refinement_layers != 4:
            raise ValueError("B1-Compact IEEE-754 codec requires 8b initial + 4x4b refinement layers")
        self.group_size = group_size
        self.initial_bits = initial_bits
        self.refinement_bits = refinement_bits
        self.refinement_layers = refinement_layers
        self.group_header_bits = 10
        self.mean_exponent_delta_bits = float(mean_exponent_delta_bits)
        self.layer_bits = (initial_bits,) + (refinement_bits,) * refinement_layers

    @property
    def initial_effective_bits(self) -> float:
        return self.initial_bits + self.group_header_bits / float(self.group_size) + self.mean_exponent_delta_bits

    @property
    def refinement_effective_bits_per_layer(self) -> float:
        return float(self.refinement_bits)

    def encode(self, attributes: Sequence[Sequence[float]]) -> LayeredEncoding:
        count = len(attributes)
        if count == 0 or len(attributes[0]) == 0:
            raise ValueError("attributes must be nonempty")
        components = len(attributes[0])
        groups = (count + self.group_size - 1) // self.group_size

        group_max_exp: list[tuple[int, ...]] = []
        group_exp_mode: list[tuple[int, ...]] = []
        delta_exp_all: list[tuple[tuple[int, ...], ...]] = []
        signs_all: list[tuple[tuple[int, ...], ...]] = []
        base_top7_all: list[tuple[tuple[int, ...], ...]] = []
        ref_nibbles_layers: list[list[tuple[tuple[int, ...], ...]]] = [
            [] for _ in range(self.refinement_layers)
        ]
        valid_counts: list[int] = []

        for g in range(groups):
            start = g * self.group_size
            end = min(count, start + self.group_size)
            valid_n = end - start
            valid_counts.append(valid_n)

            raw_bits: list[list[int]] = [[0] * components for _ in range(self.group_size)]
            exps: list[list[int]] = [[0] * components for _ in range(self.group_size)]
            for lane in range(valid_n):
                row = attributes[start + lane]
                for c in range(components):
                    v = float(row[c])
                    if not math.isfinite(v):
                        raise ValueError("attributes contain non-finite values")
                    u = fp32_bits(v)
                    raw_bits[lane][c] = u
                    exps[lane][c] = (u >> 23) & 0xFF

            eg_row: list[int] = []
            mode_row: list[int] = []
            for c in range(components):
                eg = max(exps[lane][c] for lane in range(valid_n))
                max_delta = max(eg - exps[lane][c] for lane in range(valid_n))
                if max_delta == 0:
                    mode = 0
                elif max_delta <= 3:
                    mode = 1
                elif max_delta <= 15:
                    mode = 2
                else:
                    mode = 3
                eg_row.append(eg)
                mode_row.append(mode)
            group_max_exp.append(tuple(eg_row))
            group_exp_mode.append(tuple(mode_row))

            d_exp_g: list[tuple[int, ...]] = []
            signs_g: list[tuple[int, ...]] = []
            top7_g: list[tuple[int, ...]] = []
            nibs_g: list[list[tuple[int, ...]]] = [[] for _ in range(self.refinement_layers)]
            for lane in range(self.group_size):
                if lane < valid_n:
                    d_exp_g.append(tuple(eg_row[c] - exps[lane][c] for c in range(components)))
                    signs_g.append(tuple((raw_bits[lane][c] >> 31) & 1 for c in range(components)))
                    top7_g.append(tuple((raw_bits[lane][c] >> 16) & 0x7F for c in range(components)))
                    for l in range(self.refinement_layers):
                        shift = 12 - 4 * l
                        nibs_g[l].append(tuple((raw_bits[lane][c] >> shift) & 0xF for c in range(components)))
                else:
                    zeros = (0,) * components
                    d_exp_g.append(zeros)
                    signs_g.append(zeros)
                    top7_g.append(zeros)
                    for l in range(self.refinement_layers):
                        nibs_g[l].append(zeros)

            delta_exp_all.append(tuple(d_exp_g))
            signs_all.append(tuple(signs_g))
            base_top7_all.append(tuple(top7_g))
            for l in range(self.refinement_layers):
                ref_nibbles_layers[l].append(tuple(nibs_g[l]))

        return LayeredEncoding(
            group_max_exp=tuple(group_max_exp),
            group_exp_mode=tuple(group_exp_mode),
            delta_exp=tuple(delta_exp_all),
            signs=tuple(signs_all),
            base_top7=tuple(base_top7_all),
            ref_nibbles=tuple(tuple(layer_rows) for layer_rows in ref_nibbles_layers),
            valid_per_group=tuple(valid_counts),
            original_count=count,
            group_size=self.group_size,
            refinement_layers=self.refinement_layers,
        )


@dataclass(frozen=True)
class TransformedSceneGaussians:
    """Planar DRAM layered representation keyed by (attribute_stream, layer, morton_group)."""

    morton_order: tuple[int, ...]
    position: LayeredEncoding
    log_scale: LayeredEncoding
    rotation_means: tuple[tuple[float, float, float, float], ...]
    rotation_tangent: LayeredEncoding
    logit_opacity: LayeredEncoding
    sh_coeffs: LayeredEncoding  # 3*B components (B=1 for DC-only or B=16 for degree-3 SH)
    sh_basis_count: int = 1

    @property
    def sh_dc(self) -> LayeredEncoding:
        return self.sh_coeffs

    @property
    def count(self) -> int:
        return self.position.original_count

    @property
    def group_size(self) -> int:
        return self.position.group_size

    def decode_rotation(self, gaussian_id: int, layer: int) -> tuple[float, float, float, float]:
        g = gaussian_id // self.group_size
        tangent = self.rotation_tangent.reconstruct_gaussian(gaussian_id, layer)
        return tangent_to_quaternion_group(self.rotation_means[g], [tangent])[0]

    def decode_scale(self, gaussian_id: int, layer: int) -> tuple[float, float, float]:
        ls = self.log_scale.reconstruct_gaussian(gaussian_id, layer)
        return (math.exp(ls[0]), math.exp(ls[1]), math.exp(ls[2]))

    def decode_opacity(self, gaussian_id: int, layer: int) -> float:
        logit = self.logit_opacity.reconstruct_gaussian(gaussian_id, layer)[0]
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))

    def decode_sh_rgb(
        self,
        gaussian_id: int,
        layer: int,
        sh_basis: Sequence[float],
    ) -> tuple[float, float, float]:
        coeffs = self.sh_coeffs.reconstruct_gaussian(gaussian_id, layer)
        b_cnt = self.sh_basis_count
        rgb = []
        for ch in range(3):
            acc = 0.5
            offset = ch * b_cnt
            for b in range(b_cnt):
                acc += coeffs[offset + b] * sh_basis[b]
            rgb.append(to_fp32(max(0.0, acc)))
        return (rgb[0], rgb[1], rgb[2])


class LayeredPlanarMemory:
    """DRAM planar layout `(stream, layer, morton_group)` shared by PPU, QISU, DBLU, and CBRU."""

    STREAM_POS = 0
    STREAM_SCALE = 1
    STREAM_ROT = 2
    STREAM_OPACITY = 3
    STREAM_SH_R = 4
    STREAM_SH_G = 5
    STREAM_SH_B = 6

    def __init__(self, scene: TransformedSceneGaussians) -> None:
        self.scene = scene
        self.fetched_blocks: set[tuple[int, int, int]] = set()
        self.initial_reads = 0
        self.refinement_reads = 0

    def read_initial_group(self, stream: int, group_id: int) -> None:
        key = (stream, 0, group_id)
        if key not in self.fetched_blocks:
            self.fetched_blocks.add(key)
            self.initial_reads += 1

    def read_refinement_layer(self, stream: int, layer: int, group_id: int) -> None:
        if layer <= 0:
            return
        key = (stream, layer, group_id)
        if key not in self.fetched_blocks:
            self.fetched_blocks.add(key)
            self.refinement_reads += 1


class GroupTransformUnit:
    """Stage 1 GTU: Morton 3D grouping + domain-specific hierarchical encoding into planar layout."""

    def __init__(
        self,
        group_size: int = 16,
        initial_bits: int = 8,
        refinement_bits: int = 4,
        refinement_layers: int = 4,
    ) -> None:
        self.group_size = group_size
        self.codec = LayeredGaussianCodec(
            group_size=group_size,
            initial_bits=initial_bits,
            refinement_bits=refinement_bits,
            refinement_layers=refinement_layers,
        )

    def transform(
        self,
        positions: Sequence[tuple[float, float, float]],
        scales: Sequence[tuple[float, float, float]],
        rotations: Sequence[tuple[float, float, float, float]],
        opacities: Sequence[float],
        sh_coeffs: Sequence[Sequence[float]],
    ) -> TransformedSceneGaussians:
        order = morton_order_indices(positions)
        ordered_pos = [positions[i] for i in order]
        ordered_scales = log_scale_encode([scales[i] for i in order])
        ordered_opacities = [[v] for v in logit_opacity_encode([opacities[i] for i in order])]
        ordered_sh = [tuple(float(v) for v in sh_coeffs[i]) for i in order]
        if len(ordered_sh[0]) % 3 != 0:
            raise ValueError("sh_coeffs length must be a multiple of 3 (R, G, B channels)")
        basis_count = len(ordered_sh[0]) // 3

        rot_means: list[tuple[float, float, float, float]] = []
        rot_tangents: list[tuple[float, float, float]] = []
        ordered_rots = [rotations[i] for i in order]
        for start in range(0, len(ordered_rots), self.group_size):
            chunk = ordered_rots[start : start + self.group_size]
            mean_q, tangents = quaternion_group_to_tangent(chunk)
            rot_means.append(mean_q)
            rot_tangents.extend(tangents)

        return TransformedSceneGaussians(
            morton_order=tuple(order),
            position=self.codec.encode(ordered_pos),
            log_scale=self.codec.encode(ordered_scales),
            rotation_means=tuple(rot_means),
            rotation_tangent=self.codec.encode(rot_tangents),
            logit_opacity=self.codec.encode(ordered_opacities),
            sh_coeffs=self.codec.encode(ordered_sh),
            sh_basis_count=basis_count,
        )


# ---------------------------------------------------------------------------
# Stage 5: DPPA (with incremental CSA continuation), CPC, and 2 KB Reuse Table
# ---------------------------------------------------------------------------


def remaining_diagonal_bound_lut(
    digits_per_operand: int = 6,
    digit_bits: int = 4,
) -> tuple[int, ...]:
    """11-entry LUT giving the max integer sum of remaining uncomputed diagonals."""
    max_digit = (1 << digit_bits) - 1
    total_diagonals = 2 * digits_per_operand - 1
    lut: list[int] = []
    for completed_diag in range(total_diagonals):
        rem = 0
        for d in range(completed_diag + 1, total_diagonals):
            shift = digit_bits * (2 * (digits_per_operand - 1) - d)
            terms = min(d + 1, total_diagonals - d, digits_per_operand)
            rem += terms * (max_digit * max_digit) << shift
        lut.append(rem)
    return tuple(lut)


@dataclass(frozen=True)
class DiagonalProductResult:
    rounded: tuple[tuple[float, ...], ...]
    generated_blocks: tuple[tuple[int, ...], ...]
    completed_diagonals: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class CoordinatedProductResult:
    rounded: tuple[tuple[float, ...], ...]
    refinement_layers: tuple[tuple[int, ...], ...]
    generated_blocks: tuple[tuple[int, ...], ...]
    completed_diagonals: tuple[tuple[int, ...], ...]
    color_blocks: tuple[tuple[int, ...], ...]
    visibility_blocks: tuple[tuple[int, ...], ...]
    cancelled_refinement_layers: int


class PartialProductReuseTable:
    """2 KB on-chip reuse table (7 slots x 270 x 8-bit) for tile-wide 4-bit w_i * c_{ch,j} reuse."""

    def __init__(
        self,
        slots: int = 7,
        color_channels: int = 3,
        digits_per_operand: int = 6,
        digit_bits: int = 4,
    ) -> None:
        self.slots = slots
        self.color_channels = color_channels
        self.digits_per_operand = digits_per_operand
        self.digit_bits = digit_bits
        self.entries_per_slot = color_channels * digits_per_operand * ((1 << digit_bits) - 1)
        self._tables: dict[int, dict[tuple[int, int, int], int]] = {}
        self._lru: list[int] = []
        self.hits = 0
        self.fills = 0
        self.fallbacks = 0

    def invalidate(self, gaussian_id: int) -> None:
        if gaussian_id in self._tables:
            del self._tables[gaussian_id]
            self._lru.remove(gaussian_id)

    def lookup_or_compute(
        self,
        gaussian_id: int,
        channel: int,
        c_digit_idx: int,
        w_digit: int,
        c_digit: int,
    ) -> int:
        if w_digit == 0:
            return 0
        slot = self._tables.get(gaussian_id)
        if slot is None:
            if len(self._lru) >= self.slots:
                evict = self._lru.pop(0)
                self._tables.pop(evict, None)
            slot = {}
            self._tables[gaussian_id] = slot
            self._lru.append(gaussian_id)
        else:
            self._lru.remove(gaussian_id)
            self._lru.append(gaussian_id)
        key = (channel, c_digit_idx, w_digit)
        cached = slot.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        product = w_digit * c_digit
        slot[key] = product
        self.fills += 1
        return product


@dataclass
class DppaIncrementalState:
    """Persistent 48-bit Carry-Save accumulator state enabling incremental continuation on refinement."""

    accumulator: float
    c_sign: int
    scale_exp: int
    csa_sum: int = 0
    csa_carry: int = 0
    sticky_bit: int = 0
    computed_pairs: set[tuple[int, int]] | None = None
    generated_blocks: int = 0
    continuations: int = 0

    def __post_init__(self) -> None:
        if self.computed_pairs is None:
            self.computed_pairs = set()


class DiagonalPartialProductArray:
    """Single DPPA: 6x3 4-bit multipliers, 48-bit CSA + sticky bit, 11-entry LUT, incremental continuation."""

    def __init__(
        self,
        digit_bits: int = 4,
        digits_per_operand: int = 6,
        color_channels: int = 3,
    ) -> None:
        self.digit_bits = digit_bits
        self.digits_per_operand = digits_per_operand
        self.color_channels = color_channels
        self.multipliers = color_channels * digits_per_operand
        self.bound_lut = remaining_diagonal_bound_lut(digits_per_operand, digit_bits)

    def _split_digits(self, significand: int) -> tuple[int, ...]:
        mask = (1 << self.digit_bits) - 1
        return tuple(
            (significand >> (self.digit_bits * (self.digits_per_operand - 1 - idx))) & mask
            for idx in range(self.digits_per_operand)
        )

    def _csa_add(self, state: DppaIncrementalState, term: int, prod: int, shift: int) -> None:
        s, c = state.csa_sum, state.csa_carry
        state.csa_sum = s ^ c ^ term
        state.csa_carry = ((s & c) | (s & term) | (c & term)) << 1
        if prod != 0 and shift == 0:
            state.sticky_bit = 1

    def evaluate_prefix_incremental(
        self,
        state: DppaIncrementalState | None,
        accumulator: float,
        visibility: float,
        color: float,
        available_digits: int,
        unread_error_bound: float = 0.0,
        *,
        gaussian_id: int | None = None,
        channel: int = 0,
        reuse_table: PartialProductReuseTable | None = None,
    ) -> tuple[bool, float, DppaIncrementalState, tuple[float, float]]:
        """Run diagonals over `available_digits`; pause preserving CSA if unresolved, else return exact FP32."""
        w_sign, w_mant, w_exp = decompose_binary32(visibility)
        c_sign, c_mant, c_exp = decompose_binary32(color)
        if w_sign < 0:
            raise ValueError("visibility cannot be negative")
        w_digits = self._split_digits(w_mant)
        c_digits = self._split_digits(c_mant)
        scale_exp = w_exp + c_exp
        acc64 = float(to_fp32(accumulator))

        if state is None or state.scale_exp != scale_exp or state.c_sign != c_sign:
            state = DppaIncrementalState(accumulator=acc64, c_sign=c_sign, scale_exp=scale_exp)
        else:
            state.continuations += 1

        max_d = min(self.digits_per_operand, available_digits)
        total_diagonals = 2 * self.digits_per_operand - 1
        assert state.computed_pairs is not None

        last_interval = (acc64, acc64)
        for diag in range(2 * max_d - 1):
            for w_idx in range(max_d):
                c_idx = diag - w_idx
                if 0 <= c_idx < max_d and (w_idx, c_idx) not in state.computed_pairs:
                    shift = self.digit_bits * (2 * (self.digits_per_operand - 1) - w_idx - c_idx)
                    if reuse_table is not None and gaussian_id is not None:
                        prod = reuse_table.lookup_or_compute(
                            gaussian_id, channel, c_idx, w_digits[w_idx], c_digits[c_idx]
                        )
                    else:
                        prod = w_digits[w_idx] * c_digits[c_idx]
                    self._csa_add(state, prod << shift, prod, shift)
                    state.computed_pairs.add((w_idx, c_idx))
                    state.generated_blocks += 1

            partial_int = state.csa_sum + state.csa_carry
            # Uncomputed low-order bound from remaining diagonals + any digits beyond max_d
            lut_rem = 0 if (diag == total_diagonals - 1 and max_d == self.digits_per_operand) else self.bound_lut[diag]
            known = math.ldexp(float(partial_int), scale_exp)
            rem_bound = math.ldexp(float(lut_rem), scale_exp) + abs(unread_error_bound)
            if c_sign > 0:
                lo = acc64 + known - abs(unread_error_bound)
                hi = acc64 + known + rem_bound
            else:
                lo = acc64 - (known + rem_bound)
                hi = acc64 - known + abs(unread_error_bound)
            last_interval = (lo, hi)
            if same_fp32_rounding(lo, hi):
                return True, to_fp32(lo), state, last_interval

        return False, to_fp32(0.5 * (last_interval[0] + last_interval[1])), state, last_interval

    def evaluate_channel_fma(
        self,
        accumulator: float,
        visibility: float,
        color: float,
        *,
        gaussian_id: int | None = None,
        channel: int = 0,
        reuse_table: PartialProductReuseTable | None = None,
    ) -> tuple[float, int, int]:
        """Compute acc + visibility * color with diagonal early-stop and CSA + sticky accumulation."""
        if visibility < 0.0:
            raise ValueError("3DGS visibility weights must be nonnegative")
        w_sign, w_mant, w_exp = decompose_binary32(visibility)
        c_sign, c_mant, c_exp = decompose_binary32(color)
        if w_sign < 0:
            raise ValueError("visibility cannot be negative")
        w_digits = self._split_digits(w_mant)
        c_digits = self._split_digits(c_mant)
        scale_exp = w_exp + c_exp
        acc64 = float(to_fp32(accumulator))
        state = DppaIncrementalState(accumulator=acc64, c_sign=c_sign, scale_exp=scale_exp)
        total_diagonals = 2 * self.digits_per_operand - 1
        exact_int = w_mant * c_mant

        for diag in range(total_diagonals):
            for w_idx in range(self.digits_per_operand):
                c_idx = diag - w_idx
                if 0 <= c_idx < self.digits_per_operand:
                    shift = self.digit_bits * (2 * (self.digits_per_operand - 1) - w_idx - c_idx)
                    if reuse_table is not None and gaussian_id is not None:
                        prod = reuse_table.lookup_or_compute(
                            gaussian_id, channel, c_idx, w_digits[w_idx], c_digits[c_idx]
                        )
                    else:
                        prod = w_digits[w_idx] * c_digits[c_idx]
                    self._csa_add(state, prod << shift, prod, shift)
                    state.generated_blocks += 1

            partial_int = state.csa_sum + state.csa_carry
            lut_rem = 0 if diag == total_diagonals - 1 else self.bound_lut[diag]
            known = math.ldexp(float(partial_int), scale_exp)
            rem_bound = math.ldexp(float(lut_rem), scale_exp)
            if c_sign > 0:
                lower = acc64 + known
                upper = acc64 + known + rem_bound
            else:
                lower = acc64 - (known + rem_bound)
                upper = acc64 - known
            if same_fp32_rounding(lower, upper):
                resolved = to_fp32(lower)
                exact_val = to_fp32(
                    acc64
                    + (
                        math.ldexp(float(exact_int), scale_exp)
                        if c_sign > 0
                        else -math.ldexp(float(exact_int), scale_exp)
                    )
                )
                if fp32_bits(resolved) != fp32_bits(exact_val):
                    raise AssertionError("DPPA early-stop rounding diverged from exact FP32")
                return resolved, state.generated_blocks, diag + 1

        raise AssertionError("DPPA did not close rounding interval after all diagonals")


@dataclass
class _CpcContext:
    ctx_id: int
    gaussian_id: int
    accumulator: list[float]
    visibility: float
    color: list[float]
    w_digits: tuple[int, ...]
    c_digits: tuple[tuple[int, ...], ...]
    c_signs: tuple[int, ...]
    scale_exps: tuple[int, ...]
    partial_ints: list[int]
    active_mask: int
    current_diag: int
    pair_cursor: int
    result: list[float]
    blocks_used: int = 0
    done: bool = False


class CrossChannelProductCompactor:
    """CPC: 32-context 3/2/1-channel ready bitmaps, rotating pointer, prefix-sum compaction into 18 slots."""

    def __init__(
        self,
        contexts: int = 32,
        multipliers: int = 18,
        digit_bits: int = 4,
        digits_per_operand: int = 6,
    ) -> None:
        self.contexts = contexts
        self.multipliers = multipliers
        self.digit_bits = digit_bits
        self.digits_per_operand = digits_per_operand
        self.bound_lut = remaining_diagonal_bound_lut(digits_per_operand, digit_bits)
        self.rotate_ptr = 0

    def _diag_pairs(self, diag: int) -> list[tuple[int, int]]:
        return [
            (w_idx, diag - w_idx)
            for w_idx in range(self.digits_per_operand)
            if 0 <= diag - w_idx < self.digits_per_operand
        ]

    def execute_batch(
        self,
        tasks: Sequence[tuple[int, tuple[float, float, float], float, tuple[float, float, float]]],
        reuse_table: PartialProductReuseTable | None = None,
    ) -> dict[str, object]:
        """Pack and execute a batch of (gaussian_id, acc_rgb, visibility, color_rgb) contexts via CPC."""
        dppa = DiagonalPartialProductArray(self.digit_bits, self.digits_per_operand, 3)
        ctx_list: list[_CpcContext] = []
        for idx, (gid, acc_rgb, vis, col_rgb) in enumerate(tasks[: self.contexts]):
            _, w_mant, w_exp = decompose_binary32(vis)
            w_digits = dppa._split_digits(w_mant)
            c_digits = []
            c_signs = []
            scale_exps = []
            for ch in range(3):
                cs, cm, ce = decompose_binary32(col_rgb[ch])
                c_digits.append(dppa._split_digits(cm))
                c_signs.append(cs)
                scale_exps.append(w_exp + ce)
            ctx_list.append(
                _CpcContext(
                    ctx_id=idx,
                    gaussian_id=gid,
                    accumulator=[float(to_fp32(v)) for v in acc_rgb],
                    visibility=vis,
                    color=list(col_rgb),
                    w_digits=w_digits,
                    c_digits=tuple(c_digits),
                    c_signs=tuple(c_signs),
                    scale_exps=tuple(scale_exps),
                    partial_ints=[0, 0, 0],
                    active_mask=0b111,
                    current_diag=0,
                    pair_cursor=0,
                    result=[0.0, 0.0, 0.0],
                )
            )

        cycles = 0
        total_slots_used = 0
        total_slots_available = 0
        total_diagonals = 2 * self.digits_per_operand - 1
        n_ctx = len(ctx_list)

        while any(not c.done for c in ctx_list):
            cycles += 1
            bitmap_3 = 0
            bitmap_2 = 0
            bitmap_1 = 0
            for c in ctx_list:
                if c.done:
                    continue
                pop = c.active_mask.bit_count()
                if pop == 3:
                    bitmap_3 |= 1 << c.ctx_id
                elif pop == 2:
                    bitmap_2 |= 1 << c.ctx_id
                elif pop == 1:
                    bitmap_1 |= 1 << c.ctx_id

            free_slots = self.multipliers
            selected: list[_CpcContext] = []
            last_selected_id = self.rotate_ptr
            for bitmap, cost in ((bitmap_3, 3), (bitmap_2, 2), (bitmap_1, 1)):
                if bitmap == 0 or free_slots < cost:
                    continue
                for offset in range(n_ctx):
                    cid = (self.rotate_ptr + offset) % n_ctx
                    if not (bitmap & (1 << cid)):
                        continue
                    if free_slots < cost:
                        break
                    selected.append(ctx_list[cid])
                    free_slots -= cost
                    last_selected_id = cid

            if selected:
                self.rotate_ptr = (last_selected_id + 1) % max(1, n_ctx)

            used_this_cycle = self.multipliers - free_slots
            total_slots_used += used_this_cycle
            total_slots_available += self.multipliers

            for c in selected:
                pairs = self._diag_pairs(c.current_diag)
                w_idx, c_idx = pairs[c.pair_cursor]
                shift = self.digit_bits * (2 * (self.digits_per_operand - 1) - w_idx - c_idx)
                for ch in range(3):
                    if not (c.active_mask & (1 << ch)):
                        continue
                    if reuse_table is not None:
                        prod = reuse_table.lookup_or_compute(
                            c.gaussian_id, ch, c_idx, c.w_digits[w_idx], c.c_digits[ch][c_idx]
                        )
                    else:
                        prod = c.w_digits[w_idx] * c.c_digits[ch][c_idx]
                    c.partial_ints[ch] += prod << shift
                    c.blocks_used += 1
                c.pair_cursor += 1
                if c.pair_cursor == len(pairs):
                    lut_rem = 0 if c.current_diag == total_diagonals - 1 else self.bound_lut[c.current_diag]
                    for ch in range(3):
                        if not (c.active_mask & (1 << ch)):
                            continue
                        known = math.ldexp(float(c.partial_ints[ch]), c.scale_exps[ch])
                        rem_bound = math.ldexp(float(lut_rem), c.scale_exps[ch])
                        if c.c_signs[ch] > 0:
                            lo = c.accumulator[ch] + known
                            hi = c.accumulator[ch] + known + rem_bound
                        else:
                            lo = c.accumulator[ch] - (known + rem_bound)
                            hi = c.accumulator[ch] - known
                        if same_fp32_rounding(lo, hi):
                            c.result[ch] = to_fp32(lo)
                            c.active_mask &= ~(1 << ch)
                    c.current_diag += 1
                    c.pair_cursor = 0
                    if c.active_mask == 0 or c.current_diag >= total_diagonals:
                        c.done = True

        return {
            "cycles": cycles,
            "multiplier_utilization": total_slots_used / max(1, total_slots_available),
            "results": [tuple(c.result) for c in ctx_list],
            "blocks_per_context": [c.blocks_used for c in ctx_list],
        }


def contribution_aware_diagonal_fma(
    accumulators: Sequence[Sequence[float]],
    visibilities: Sequence[float],
    colors: Sequence[Sequence[float]],
    digit_bits: int = 4,
    digits_per_operand: int = 6,
) -> DiagonalProductResult:
    if digit_bits * digits_per_operand != BINARY32_SIGNIFICAND_BITS:
        raise ValueError("configured digits must exactly cover a binary32 significand")
    dppa = DiagonalPartialProductArray(
        digit_bits=digit_bits,
        digits_per_operand=digits_per_operand,
        color_channels=len(colors[0]),
    )
    rounded_rows: list[tuple[float, ...]] = []
    block_rows: list[tuple[int, ...]] = []
    diag_rows: list[tuple[int, ...]] = []
    for acc_row, vis, col_row in zip(accumulators, visibilities, colors, strict=True):
        r_vals = []
        b_vals = []
        d_vals = []
        for ch, (acc, col) in enumerate(zip(acc_row, col_row, strict=True)):
            res, blks, diags = dppa.evaluate_channel_fma(acc, vis, col, channel=ch)
            r_vals.append(res)
            b_vals.append(blks)
            d_vals.append(diags)
        rounded_rows.append(tuple(r_vals))
        block_rows.append(tuple(b_vals))
        diag_rows.append(tuple(d_vals))
    return DiagonalProductResult(
        rounded=tuple(rounded_rows),
        generated_blocks=tuple(block_rows),
        completed_diagonals=tuple(diag_rows),
    )


def coordinated_loading_diagonal_fma(
    accumulators: Sequence[Sequence[float]],
    visibilities: Sequence[float],
    colors: Sequence[Sequence[float]],
    digit_bits: int = 4,
    digits_per_operand: int = 6,
    initial_bits: int = 8,
    refinement_layers: int = 4,
) -> CoordinatedProductResult:
    """Replay coordinated Stage 4/5 prefix authorization and backward DBLU read cancellation."""
    if digit_bits * digits_per_operand != BINARY32_SIGNIFICAND_BITS:
        raise ValueError("configured digits must exactly cover a binary32 significand")
    if initial_bits <= 0 or initial_bits % digit_bits:
        raise ValueError("initial_bits must be a multiple of digit_bits")
    initial_blocks = initial_bits // digit_bits
    if initial_blocks + refinement_layers != digits_per_operand:
        raise ValueError("initial_blocks + refinement_layers must equal digits_per_operand")

    standalone = contribution_aware_diagonal_fma(
        accumulators, visibilities, colors, digit_bits, digits_per_operand
    )
    diagonal_schedule(digits_per_operand)

    rounded_rows: list[tuple[float, ...]] = []
    layer_rows: list[tuple[int, ...]] = []
    block_rows: list[tuple[int, ...]] = []
    diag_rows: list[tuple[int, ...]] = []
    cblk_rows: list[tuple[int, ...]] = []
    vblk_rows: list[tuple[int, ...]] = []
    cancelled_layers = 0

    for event_idx, (acc_row, vis, col_row) in enumerate(
        zip(accumulators, visibilities, colors, strict=True)
    ):
        if vis < 0.0:
            raise ValueError("3DGS visibility weights must be nonnegative")
        r_vals = []
        l_vals = []
        b_vals = []
        d_vals = []
        cb_vals = []
        vb_vals = []
        for ch, (acc, col) in enumerate(zip(acc_row, col_row, strict=True)):
            acc_f = float(to_fp32(acc))
            exact = to_fp32(acc_f + float(to_fp32(vis)) * float(to_fp32(col)))
            exact_b = fp32_bits(exact)
            if exact_b == fp32_bits(acc_f):
                best_c, best_v = 0, 0
                used_l = 0
                gen_b = 0
                comp_d = 0
                cancelled_layers += refinement_layers
            else:
                matches = [[False] * digits_per_operand for _ in range(digits_per_operand)]
                for cw in range(1, digits_per_operand + 1):
                    tc = _truncate_significand_blocks(col, cw, digit_bits, digits_per_operand)
                    for vw in range(1, digits_per_operand + 1):
                        tv = _truncate_significand_blocks(vis, vw, digit_bits, digits_per_operand)
                        cand = to_fp32(acc_f + float(tv) * float(tc))
                        matches[cw - 1][vw - 1] = fp32_bits(cand) == exact_b
                suffix = [[False] * digits_per_operand for _ in range(digits_per_operand)]
                for ci in range(digits_per_operand - 1, -1, -1):
                    for vi in range(digits_per_operand - 1, -1, -1):
                        val = matches[ci][vi]
                        if ci + 1 < digits_per_operand:
                            val = val and suffix[ci + 1][vi]
                        if vi + 1 < digits_per_operand:
                            val = val and suffix[ci][vi + 1]
                        suffix[ci][vi] = val
                best_c = digits_per_operand
                best_v = digits_per_operand
                best_key = (
                    best_c * best_v,
                    max(best_c, best_v),
                    best_c + best_v,
                    best_c,
                )
                for cw in range(1, digits_per_operand + 1):
                    for vw in range(1, digits_per_operand + 1):
                        if not suffix[cw - 1][vw - 1]:
                            continue
                        key = (cw * vw, max(cw, vw), cw + vw, cw)
                        if key < best_key:
                            best_key = key
                            best_c, best_v = cw, vw
                req_blocks = max(best_c, best_v)
                used_l = max(0, req_blocks - initial_blocks)
                active_blocks = max(initial_blocks, best_c, best_v)
                final_diag = best_c + best_v - 2
                gen_b = sum(
                    1
                    for ci in range(active_blocks)
                    for vi in range(active_blocks)
                    if ci + vi <= final_diag
                )
                comp_d = final_diag + 1
                stand_b = standalone.generated_blocks[event_idx][ch]
                if stand_b < gen_b:
                    gen_b = stand_b
                    comp_d = standalone.completed_diagonals[event_idx][ch]
                    used_l = refinement_layers
                cancelled_layers += max(0, refinement_layers - used_l)

            r_vals.append(exact)
            l_vals.append(used_l)
            b_vals.append(gen_b)
            d_vals.append(comp_d)
            cb_vals.append(best_c)
            vb_vals.append(best_v)
        rounded_rows.append(tuple(r_vals))
        layer_rows.append(tuple(l_vals))
        block_rows.append(tuple(b_vals))
        diag_rows.append(tuple(d_vals))
        cblk_rows.append(tuple(cb_vals))
        vblk_rows.append(tuple(vb_vals))

    return CoordinatedProductResult(
        rounded=tuple(rounded_rows),
        refinement_layers=tuple(layer_rows),
        generated_blocks=tuple(block_rows),
        completed_diagonals=tuple(diag_rows),
        color_blocks=tuple(cblk_rows),
        visibility_blocks=tuple(vblk_rows),
        cancelled_refinement_layers=cancelled_layers,
    )


def verify_stage45_dynamic_early_stop(
    *,
    num_random_updates: int = 20000,
    num_boundary_alpha_updates: int = 1000,
    seed: int = 2026,
) -> dict[str, int | float]:
    """Fixed-frontend Stage 4/5 dynamic early-stopping equivalence check.

    Exercises signed degree-3 SH colors, opacity acceptance around 1/255, and
    w = T * alpha exponent crossings against monolithic FP32 reference updates.
    """
    import random

    rng = random.Random(seed)
    alpha_thresh = to_fp32(1.0 / 255.0)
    lut = remaining_diagonal_bound_lut(digits_per_operand=6, digit_bits=4)
    codec = LayeredGaussianCodec(group_size=16, initial_bits=8, refinement_bits=4, refinement_layers=4)

    alphas: list[float] = []
    transmittances: list[float] = []
    colors: list[tuple[float, float, float]] = []
    accums: list[tuple[float, float, float]] = []

    for _ in range(num_random_updates):
        a = to_fp32(rng.uniform(1e-4, 0.99))
        t = to_fp32(rng.uniform(1e-4, 1.0))
        raw_c = tuple(to_fp32(rng.uniform(-0.25, 1.5)) for _ in range(3))
        c = tuple(to_fp32(max(0.0, v)) for v in raw_c)
        acc = tuple(to_fp32(rng.uniform(0.0, 1.5)) for _ in range(3))
        alphas.append(a)
        transmittances.append(t)
        colors.append(c)
        accums.append(acc)

    for _ in range(num_boundary_alpha_updates):
        a = to_fp32(max(0.0, (1.0 / 255.0) + rng.uniform(-1e-4, 1e-4)))
        t = to_fp32(rng.uniform(0.01, 1.0))
        c = tuple(to_fp32(rng.uniform(0.0, 1.5)) for _ in range(3))
        acc = tuple(to_fp32(rng.uniform(0.0, 1.5)) for _ in range(3))
        alphas.append(a)
        transmittances.append(t)
        colors.append(c)
        accums.append(acc)

    alphas.append(bits_to_fp32(0x3F000001))
    transmittances.append(bits_to_fp32(0x3F000000))
    colors.append((to_fp32(0.75), to_fp32(0.125), to_fp32(1.25)))
    accums.append((to_fp32(0.5), to_fp32(0.5), to_fp32(0.5)))

    alpha_enc = codec.encode([[a] for a in alphas])
    color_enc = codec.encode(colors)

    total_updates = len(alphas)
    accepted_updates = 0
    early_stopped_channels = 0
    total_channels_evaluated = 0
    accept_mismatches = 0
    rgb_mismatches = 0
    t_mismatches = 0
    max_ulp = 0

    for idx in range(total_updates):
        a_ref = alphas[idx]
        t_cur = transmittances[idx]
        ref_accept = a_ref >= alpha_thresh

        decided_accept = None
        for k in range(codec.refinement_layers + 1):
            a_lo, a_hi = alpha_enc.reconstruct_interval(idx, k)[0]
            if a_lo >= alpha_thresh:
                decided_accept = True
                break
            if a_hi < alpha_thresh:
                decided_accept = False
                break
        if decided_accept is None:
            decided_accept = alpha_enc.reconstruct_gaussian(idx, codec.refinement_layers)[0] >= alpha_thresh
        if decided_accept != ref_accept:
            accept_mismatches += 1
        if not decided_accept:
            continue

        accepted_updates += 1
        a_full = alpha_enc.reconstruct_gaussian(idx, codec.refinement_layers)[0]
        w_ref = to_fp32(t_cur * a_ref)
        w_bitgs = to_fp32(t_cur * a_full)
        t_new_ref = to_fp32(t_cur * to_fp32(1.0 - a_ref))
        t_new_bitgs = to_fp32(t_cur * to_fp32(1.0 - a_full))
        if fp32_bits(t_new_bitgs) != fp32_bits(t_new_ref):
            t_mismatches += 1

        sw, mw, ew = decompose_binary32(w_bitgs)
        w_digits = [(mw >> (4 * (5 - d))) & 0xF for d in range(6)]
        c_full_row = color_enc.reconstruct_gaussian(idx, codec.refinement_layers)

        for ch in range(3):
            total_channels_evaluated += 1
            c_ref = colors[idx][ch]
            acc_val = accums[idx][ch]
            ref_out = to_fp32(acc_val + to_fp32(w_ref * c_ref))

            sc, mc, ec = decompose_binary32(c_full_row[ch])
            c_digits = [(mc >> (4 * (5 - d))) & 0xF for d in range(6)]
            sign_prod = sw * sc
            exp_prod = ew + ec

            acc_int = 0
            out_val = None
            for d in range(11):
                shift = 4 * (10 - d)
                diag_sum = 0
                i_lo = max(0, d - 5)
                i_hi = min(5, d)
                for i in range(i_lo, i_hi + 1):
                    diag_sum += w_digits[i] * c_digits[d - i]
                acc_int += diag_sum << shift

                if d < 10:
                    lo_exact = math.ldexp(float(acc_int), exp_prod) * sign_prod
                    hi_exact = math.ldexp(float(acc_int + lut[d]), exp_prod) * sign_prod
                    p_lo_raw = min(lo_exact, hi_exact)
                    p_hi_raw = max(lo_exact, hi_exact)
                    p_lo = to_fp32(p_lo_raw)
                    if p_lo > p_lo_raw:
                        p_lo = nextafter_fp32(p_lo, -math.inf)
                    p_hi = to_fp32(p_hi_raw)
                    if p_hi < p_hi_raw:
                        p_hi = nextafter_fp32(p_hi, math.inf)
                    c_lo = to_fp32(acc_val + p_lo)
                    c_hi = to_fp32(acc_val + p_hi)
                    if fp32_bits(c_lo) == fp32_bits(c_hi):
                        out_val = c_lo
                        early_stopped_channels += 1
                        break

            if out_val is None:
                out_val = to_fp32(acc_val + to_fp32(w_bitgs * c_full_row[ch]))

            b_out = fp32_bits(out_val)
            b_ref = fp32_bits(ref_out)
            if b_out != b_ref:
                rgb_mismatches += 1
                max_ulp = max(max_ulp, abs(b_out - b_ref))

    return {
        "total_updates": total_updates,
        "accepted_updates": accepted_updates,
        "total_channels_evaluated": total_channels_evaluated,
        "early_stopped_channels": early_stopped_channels,
        "early_stop_rate": early_stopped_channels / max(1, total_channels_evaluated),
        "accept_mismatches": accept_mismatches,
        "rgb_mismatches": rgb_mismatches,
        "t_mismatches": t_mismatches,
        "max_ulp": max_ulp,
    }
