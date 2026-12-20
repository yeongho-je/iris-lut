"""Mathematical core for 32-bit HDR 3D LUT color grading (Pure NumPy + OpenCV)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    pos = np.maximum(x, 0.0)
    return np.where(pos <= 0.04045, pos / 12.92, np.power((pos + 0.055) / 1.055, 2.4)).astype(np.float32)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    clamped = np.clip(x, 0.0, 1.0)
    return np.where(clamped <= 0.0031308, clamped * 12.92, 1.055 * np.power(clamped, 1.0 / 2.4) - 0.055).astype(np.float32)


def lin_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert linear Rec.709 / sRGB array (..., 3) to Oklab (..., 3)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l = np.cbrt(np.maximum(0.0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b))
    m = np.cbrt(np.maximum(0.0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b))
    s = np.cbrt(np.maximum(0.0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    b_ch = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


@dataclass(frozen=True)
class C1LinearToeShaper:
    """ACEScct-style C1-continuous Linear-Toe Log Shaper with unbounded >1.0 extension."""

    ev_min: float = -12.0
    ev_max: float = 4.0
    toe_ev: float = -10.5

    @property
    def span(self) -> float:
        return max(2.0, float(self.ev_max - self.ev_min))

    @property
    def x_toe(self) -> float:
        return float(2.0 ** self.toe_ev)

    @property
    def y_toe(self) -> float:
        return float((self.toe_ev - self.ev_min) / self.span)

    @property
    def slope(self) -> float:
        return float(1.0 / (self.span * self.x_toe * math.log(2.0)))

    @property
    def y_zero(self) -> float:
        return float(self.y_toe - self.slope * self.x_toe)

    @property
    def y_span(self) -> float:
        return max(1e-6, 1.0 - self.y_zero)

    def forward(self, lin: np.ndarray) -> np.ndarray:
        """Linear RGB -> Shaper domain (0 at linear 0, 1 at 2^ev_max, unbounded above)."""
        x = np.asarray(lin, dtype=np.float32)
        x_toe = self.x_toe
        y_toe = self.y_toe
        y_zero = self.y_zero
        y_span = self.y_span
        safe_x = np.maximum(x, x_toe)
        log_y = (np.log2(safe_x) - self.ev_min) / self.span
        lin_y = self.slope * x + y_zero
        y = np.where(x <= x_toe, lin_y, log_y)
        return ((y - y_zero) / y_span).astype(np.float32)

    def inverse(self, s: np.ndarray) -> np.ndarray:
        """Shaper domain -> Linear RGB (preserves >1.0 HDR values via exp2)."""
        sv = np.asarray(s, dtype=np.float32)
        y = sv * self.y_span + self.y_zero
        y_toe = self.y_toe
        lin_part = np.maximum(0.0, (y - self.y_zero) / self.slope)
        exp_part = np.exp2(np.clip(self.ev_min + y * self.span, -24.0, 16.0))
        return np.where(y <= y_toe, lin_part, exp_part).astype(np.float32)


def eval_trilinear(lut: np.ndarray, coords: np.ndarray, *, extrapolate: bool = True) -> np.ndarray:
    """Vectorized Trilinear 3D LUT evaluation with optional boundary Jacobian extrapolation."""
    n = int(lut.shape[0])
    max_idx = n - 1
    pts = np.asarray(coords, dtype=np.float32)
    orig_shape = pts.shape
    flat = pts.reshape(-1, 3)

    scaled = flat * float(max_idx)
    clamped = np.clip(scaled, 0.0, float(max_idx))
    base = np.minimum(np.floor(clamped).astype(np.int32), max_idx - 1)
    f = (scaled if extrapolate else clamped) - base.astype(np.float32)

    r0, g0, b0 = base[:, 0], base[:, 1], base[:, 2]
    r1, g1, b1 = r0 + 1, g0 + 1, b0 + 1
    fr, fg, fb = f[:, 0:1], f[:, 1:2], f[:, 2:3]

    c000 = lut[r0, g0, b0]
    c100 = lut[r1, g0, b0]
    c010 = lut[r0, g1, b0]
    c110 = lut[r1, g1, b0]
    c001 = lut[r0, g0, b1]
    c101 = lut[r1, g0, b1]
    c011 = lut[r0, g1, b1]
    c111 = lut[r1, g1, b1]

    c00 = c000 * (1.0 - fr) + c100 * fr
    c10 = c010 * (1.0 - fr) + c110 * fr
    c01 = c001 * (1.0 - fr) + c101 * fr
    c11 = c011 * (1.0 - fr) + c111 * fr

    c0 = c00 * (1.0 - fg) + c10 * fg
    c1 = c01 * (1.0 - fg) + c11 * fg
    out = c0 * (1.0 - fb) + c1 * fb
    return out.reshape(orig_shape).astype(np.float32)


def eval_tetrahedral(lut: np.ndarray, coords: np.ndarray, *, extrapolate: bool = True) -> np.ndarray:
    """Vectorized 6-Tetrahedral 3D LUT interpolation + boundary Jacobian linear extrapolation."""
    n = int(lut.shape[0])
    max_idx = n - 1
    pts = np.asarray(coords, dtype=np.float32)
    orig_shape = pts.shape
    flat = pts.reshape(-1, 3)

    scaled = flat * float(max_idx)
    clamped = np.clip(scaled, 0.0, float(max_idx))
    base = np.minimum(np.floor(clamped).astype(np.int32), max_idx - 1)
    f = (scaled if extrapolate else clamped) - base.astype(np.float32)

    r0, g0, b0 = base[:, 0], base[:, 1], base[:, 2]
    r1, g1, b1 = r0 + 1, g0 + 1, b0 + 1
    fr, fg, fb = f[:, 0], f[:, 1], f[:, 2]

    c000 = lut[r0, g0, b0]
    c111 = lut[r1, g1, b1]
    c100 = lut[r1, g0, b0]
    c110 = lut[r1, g1, b0]
    c101 = lut[r1, g0, b1]
    c001 = lut[r0, g0, b1]
    c011 = lut[r0, g1, b1]
    c010 = lut[r0, g1, b0]

    # 6 tetrahedral simplices sharing the neutral diagonal (0,0,0) -> (1,1,1)
    s1 = (fr >= fg) & (fg >= fb)
    s2 = (fr >= fb) & (fb > fg)
    s3 = (fb > fr) & (fr >= fg)
    s4 = (fb > fg) & (fg > fr)
    s5 = (fg >= fb) & (fb > fr)  # the tie fg == fb > fr belongs here: left to s6 its weights go negative (the g == b plane)
    # s6 = remaining (fg > fr >= fb)

    w0 = np.empty_like(fr)
    w1 = np.empty_like(fr)
    w2 = np.empty_like(fr)
    w3 = np.empty_like(fr)
    ca = np.empty_like(c000)
    cb = np.empty_like(c000)

    # s1: fr >= fg >= fb
    w0[s1] = 1.0 - fr[s1]
    w1[s1] = fr[s1] - fg[s1]
    w2[s1] = fg[s1] - fb[s1]
    w3[s1] = fb[s1]
    ca[s1] = c100[s1]
    cb[s1] = c110[s1]

    # s2: fr >= fb > fg
    w0[s2] = 1.0 - fr[s2]
    w1[s2] = fr[s2] - fb[s2]
    w2[s2] = fb[s2] - fg[s2]
    w3[s2] = fg[s2]
    ca[s2] = c100[s2]
    cb[s2] = c101[s2]

    # s3: fb > fr >= fg
    w0[s3] = 1.0 - fb[s3]
    w1[s3] = fb[s3] - fr[s3]
    w2[s3] = fr[s3] - fg[s3]
    w3[s3] = fg[s3]
    ca[s3] = c001[s3]
    cb[s3] = c101[s3]

    # s4: fb > fg > fr
    w0[s4] = 1.0 - fb[s4]
    w1[s4] = fb[s4] - fg[s4]
    w2[s4] = fg[s4] - fr[s4]
    w3[s4] = fr[s4]
    ca[s4] = c001[s4]
    cb[s4] = c011[s4]

    # s5: fg > fb > fr
    w0[s5] = 1.0 - fg[s5]
    w1[s5] = fg[s5] - fb[s5]
    w2[s5] = fb[s5] - fr[s5]
    w3[s5] = fr[s5]
    ca[s5] = c010[s5]
    cb[s5] = c011[s5]

    s6 = ~(s1 | s2 | s3 | s4 | s5)
    w0[s6] = 1.0 - fg[s6]
    w1[s6] = fg[s6] - fr[s6]
    w2[s6] = fr[s6] - fb[s6]
    w3[s6] = fb[s6]
    ca[s6] = c010[s6]
    cb[s6] = c110[s6]

    out = w0[:, None] * c000 + w1[:, None] * ca + w2[:, None] * cb + w3[:, None] * c111
    return out.reshape(orig_shape).astype(np.float32)


def oklab_to_lin(lab: np.ndarray) -> np.ndarray:
    """Oklab (..., 3) -> linear Rec.709 RGB (inverse of `lin_to_oklab`)."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return np.stack([
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ], axis=-1).astype(np.float32)


def monotone_clamp_lut(lut: np.ndarray) -> np.ndarray:
    """Running maximum of every channel along its own axis: guarantees 0.00% monotonicity violations."""
    out = np.asarray(lut, dtype=np.float32).copy()
    out[..., 0] = np.maximum.accumulate(out[..., 0], axis=0)
    out[..., 1] = np.maximum.accumulate(out[..., 1], axis=1)
    out[..., 2] = np.maximum.accumulate(out[..., 2], axis=2)
    return out


def resample_lut_3d(lut: np.ndarray, target_n: int, *, method: str = "tetra") -> np.ndarray:
    """Resample a (M, M, M, 3) 3D LUT to (target_n, target_n, target_n, 3)."""
    if lut.shape[0] == target_n:
        return np.ascontiguousarray(lut, dtype=np.float32)
    g = np.linspace(0.0, 1.0, target_n, dtype=np.float32)
    rr, gg, bb = np.meshgrid(g, g, g, indexing="ij")
    coords = np.stack([rr, gg, bb], axis=-1)
    fn = eval_tetrahedral if method == "tetra" else eval_trilinear
    return fn(lut, coords, extrapolate=True)


def eval_1d_spline(knots: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate 3-channel 1D spline of shape (3, K) on values (..., 3) with linear boundary extrapolation."""
    _, k = knots.shape
    max_i = k - 1
    scaled = np.asarray(x, dtype=np.float32) * float(max_i)
    clamped = np.clip(scaled, 0.0, float(max_i))
    idx = np.minimum(np.floor(clamped).astype(np.int32), max_i - 1)
    frac = scaled - idx.astype(np.float32)
    out = np.empty_like(scaled)
    for ch in range(3):
        v0 = knots[ch][idx[..., ch]]
        v1 = knots[ch][idx[..., ch] + 1]
        out[..., ch] = v0 + (v1 - v0) * frac[..., ch]
    return out.astype(np.float32)


def compose_lut_3d(
    spline_knots: np.ndarray,
    basis_weights: np.ndarray,
    basis_bank: np.ndarray,
    color_mat: np.ndarray,
    *,
    target_n: int = 33,
) -> np.ndarray:
    """Synthesize a (target_n, target_n, target_n, 3) Shaper-domain 3D LUT from predicted parameters."""
    b_n = int(basis_bank.shape[1])
    g = np.linspace(0.0, 1.0, b_n, dtype=np.float32)
    rr, gg, bb = np.meshgrid(g, g, g, indexing="ij")
    grid = np.stack([rr, gg, bb], axis=-1)

    curved = eval_1d_spline(spline_knots, grid)
    mixed = np.einsum("ij,...j->...i", color_mat.astype(np.float32), curved)
    residual = np.tensordot(basis_weights.astype(np.float32), basis_bank.astype(np.float32), axes=([0], [0]))
    lut_base = (mixed + residual).astype(np.float32)
    if target_n == b_n:
        return lut_base
    return resample_lut_3d(lut_base, target_n, method="tetra")


def derive_anchor_16bit(
    master_lut: np.ndarray,
    shaper: C1LinearToeShaper,
    *,
    target_n: int = 33,
    gamma: float = 2.2,
) -> np.ndarray:
    """Domain-Windowed 16-bit Gamma Anchor LUT derived from 32-bit Master LUT."""
    g = np.linspace(0.0, 1.0, target_n, dtype=np.float32)
    rr, gg, bb = np.meshgrid(g, g, g, indexing="ij")
    anchor = np.stack([rr, gg, bb], axis=-1)
    lin_in = np.power(anchor, gamma).astype(np.float32)
    sh_in = shaper.forward(lin_in)
    sh_out = eval_tetrahedral(master_lut, sh_in, extrapolate=True)
    lin_out = np.clip(shaper.inverse(sh_out), 0.0, 1.0)
    return np.power(lin_out, 1.0 / gamma).astype(np.float32)


def derive_anchor_8bit_srgb(
    master_lut: np.ndarray,
    shaper: C1LinearToeShaper,
    *,
    target_n: int = 17,
) -> np.ndarray:
    """Domain-Windowed 8-bit sRGB Anchor LUT derived from 32-bit Master LUT (no runtime shaper needed)."""
    g = np.linspace(0.0, 1.0, target_n, dtype=np.float32)
    rr, gg, bb = np.meshgrid(g, g, g, indexing="ij")
    anchor = np.stack([rr, gg, bb], axis=-1)
    lin_in = srgb_to_lin(anchor)
    sh_in = shaper.forward(lin_in)
    sh_out = eval_tetrahedral(master_lut, sh_in, extrapolate=True)
    lin_out = np.clip(shaper.inverse(sh_out), 0.0, 1.0)
    return lin_to_srgb(lin_out).astype(np.float32)


def apply_tpdf_dither_u8(float_srgb: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Quantize [0, 1] sRGB float array to uint8 with +-0.5 LSB TPDF dithering."""
    rng = np.random.default_rng(seed)
    u1 = rng.random(float_srgb.shape, dtype=np.float32)
    u2 = rng.random(float_srgb.shape, dtype=np.float32)
    tpdf = (u1 - u2) * (1.0 / 255.0)
    return np.clip(np.rint((float_srgb + tpdf) * 255.0), 0, 255).astype(np.uint8)


def guided_soft_mask(guide_gray: np.ndarray, raw_mask: np.ndarray, *, radius: int = 12, eps: float = 1e-3) -> np.ndarray:
    """Fast box-filter Guided Filter for edge-preserving matte feathering."""
    i_img = np.asarray(guide_gray, dtype=np.float32)
    p_img = np.asarray(raw_mask, dtype=np.float32)
    ksize = (max(3, radius * 2 + 1), max(3, radius * 2 + 1))
    mean_i = cv2.boxFilter(i_img, -1, ksize, normalize=True)
    mean_p = cv2.boxFilter(p_img, -1, ksize, normalize=True)
    corr_i = cv2.boxFilter(i_img * i_img, -1, ksize, normalize=True)
    corr_ip = cv2.boxFilter(i_img * p_img, -1, ksize, normalize=True)
    var_i = np.maximum(0.0, corr_i - mean_i * mean_i)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, -1, ksize, normalize=True)
    mean_b = cv2.boxFilter(b, -1, ksize, normalize=True)
    return np.clip(mean_a * i_img + mean_b, 0.0, 1.0).astype(np.float32)


def spatial_saliency_map(lin_rgb: np.ndarray, custom_map: np.ndarray | None = None) -> np.ndarray:
    """Compute a guided edge-preserving center-weighted spatial saliency map in [0, 1]."""
    h, w = lin_rgb.shape[:2]
    luma = 0.2126 * lin_rgb[..., 0] + 0.7152 * lin_rgb[..., 1] + 0.0722 * lin_rgb[..., 2]
    guide = np.clip(lin_to_srgb(luma), 0.0, 1.0)
    if custom_map is not None:
        raw = cv2.resize(custom_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return guided_soft_mask(guide, raw, radius=max(4, min(h, w) // 24), eps=1e-3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w - 1) - 0.5) / 0.28
    ny = (yy / max(1, h - 1) - 0.46) / 0.36
    center_prior = np.exp(-0.5 * (nx * nx + ny * ny))
    r, g, b = lin_rgb[..., 0], lin_rgb[..., 1], lin_rgb[..., 2]
    warm_chroma = np.clip((r - g) * 2.5, 0.0, 1.0) * np.clip((g - b) * 3.0, 0.0, 1.0)
    raw = np.clip(0.65 * center_prior + 0.35 * warm_chroma, 0.0, 1.0).astype(np.float32)
    return guided_soft_mask(guide, raw, radius=max(4, min(h, w) // 24), eps=2e-3)


def apply_lut_pipeline(
    lin_rgb: np.ndarray,
    lut: np.ndarray,
    shaper: C1LinearToeShaper,
    *,
    optical: tuple[float, float, float] = (0.0, 0.0, 0.0),
    method: str = "tetra",
) -> np.ndarray:
    """Full 32-bit float 3D LUT inference renderer with optional cos^4 vignetting and >1.0 HDR bloom."""
    sh_in = shaper.forward(lin_rgb)
    fn = eval_tetrahedral if method == "tetra" else eval_trilinear
    sh_out = fn(lut, sh_in, extrapolate=True)
    out = shaper.inverse(sh_out)

    vig, bloom, halation = float(optical[0]), float(optical[1]), float(optical[2])
    h, w = out.shape[:2]
    if vig > 1e-4:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = xx / max(1, w - 1) - 0.5
        ny = yy / max(1, h - 1) - 0.5
        theta = np.clip(np.hypot(nx, ny) * 0.95, 0.0, 1.2)
        cos4 = np.power(np.cos(theta), 4)
        out = out * (1.0 - vig * (1.0 - cos4))[..., None]
    if bloom > 1e-4 or halation > 1e-4:
        excess = np.maximum(0.0, out - 1.0)
        if float(excess.max()) > 1e-4:
            k = max(5, (min(h, w) // 16) | 1)
            glow = cv2.GaussianBlur(excess, (k, k), 0)
            out = out + glow * (bloom * 0.25)
            if halation > 1e-4:
                red_glow = np.stack([glow[..., 0], glow[..., 0] * 0.35, glow[..., 0] * 0.1], axis=-1)
                out = out + red_glow * (halation * 0.18)
    return out.astype(np.float32)


def format_cube(
    lut: np.ndarray,
    *,
    title: str = "Iris_HDR_LUT",
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0),
    domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> str:
    """Serialize a (N, N, N, 3) float32 3D LUT into standard .cube format (B-outer, G-mid, R-inner)."""
    n = int(lut.shape[0])
    # Transpose (R, G, B, 3) -> (B, G, R, 3) so B varies slowest as required by Adobe .cube spec
    ordered = np.transpose(np.asarray(lut, dtype=np.float32), (2, 1, 0, 3)).reshape(-1, 3)
    header = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {n}",
        f"DOMAIN_MIN {domain_min[0]:.6f} {domain_min[1]:.6f} {domain_min[2]:.6f}",
        f"DOMAIN_MAX {domain_max[0]:.6f} {domain_max[1]:.6f} {domain_max[2]:.6f}",
    ]
    rows = [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in ordered]
    return "\n".join(header + rows) + "\n"


def parse_cube(source: str | Path) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Parse a .cube file or text into (N, N, N, 3) array indexed by [R, G, B, 3]."""
    text = Path(source).read_text(encoding="utf-8", errors="ignore") if isinstance(source, Path) else str(source)
    size = None
    dmin = [0.0, 0.0, 0.0]
    dmax = [1.0, 1.0, 1.0]
    data: list[list[float]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith("TITLE") or upper.startswith("LUT_1D_SIZE"):
            if upper.startswith("LUT_1D_SIZE"):
                raise ValueError("1D-only .cube files are not 3D LUTs")
            continue
        if upper.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
            continue
        if upper.startswith("DOMAIN_MIN"):
            dmin = [float(v) for v in line.split()[1:4]]
            continue
        if upper.startswith("DOMAIN_MAX"):
            dmax = [float(v) for v in line.split()[1:4]]
            continue
        parts = line.split()
        if len(parts) >= 3:
            try:
                data.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                continue
    if size is None or len(data) != size ** 3:
        raise ValueError(f"Invalid .cube LUT: size={size}, rows={len(data)}")
    arr = np.asarray(data, dtype=np.float32).reshape(size, size, size, 3)
    # .cube stores (B, G, R, 3); transpose back to [R, G, B, 3]
    lut = np.transpose(arr, (2, 1, 0, 3)).copy()
    return lut, (dmin[0], dmin[1], dmin[2]), (dmax[0], dmax[1], dmax[2])
