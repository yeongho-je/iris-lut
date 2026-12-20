"""Deterministic 64x64x4 + 240D multi-zone color & optical feature extractor.

Designed so Python (PyTorch/NumPy) and Browser JS produce numerically identical inputs.
"""

from __future__ import annotations

import cv2
import numpy as np

from iris_lut.lut_math import C1LinearToeShaper, spatial_saliency_map

PROXY_SIZE = 64
STATS_DIM = 240

# Feature revisions of the 240D statistics vector:
#   1 — legacy models leaving reserved slots 187..191 at 0.0
#   2 — slots 187..191 carry zone tint statistics (Fusion v2 models)
FEATURE_REV_LEGACY = 1
FEATURE_REV_TINT = 2
TINT_SLOT_START = 187
TINT_SHADOW_LUMA = 0.15
TINT_HIGH_LUMA = 0.55


def zone_tint_stats(rgb_64: np.ndarray, sh_64: np.ndarray) -> np.ndarray:
    """Five zone tint statistics of the 64x64 proxy: shadow/high Oklab a,b and global G-M shaper tilt."""
    lin = np.maximum(np.asarray(rgb_64, dtype=np.float32), 0.0)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(np.maximum(0.0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b))
    m_ = np.cbrt(np.maximum(0.0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b))
    s_ = np.cbrt(np.maximum(0.0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
    ok_a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    ok_b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    raw = np.asarray(rgb_64, dtype=np.float32)
    luma = 0.2126 * raw[..., 0] + 0.7152 * raw[..., 1] + 0.0722 * raw[..., 2]
    shadow = (luma < TINT_SHADOW_LUMA).astype(np.float32)
    high = (luma > TINT_HIGH_LUMA).astype(np.float32)
    n_shadow = max(1.0, float(shadow.sum()))
    n_high = max(1.0, float(high.sum()))
    sh = np.asarray(sh_64, dtype=np.float32)
    gm_tilt = float((sh[..., 1] - 0.5 * (sh[..., 0] + sh[..., 2])).mean())
    return np.array([
        float((ok_a * shadow).sum()) / n_shadow,
        float((ok_b * shadow).sum()) / n_shadow,
        float((ok_a * high).sum()) / n_high,
        float((ok_b * high).sum()) / n_high,
        gm_tilt,
    ], dtype=np.float32)


def _soft_hist_64(rgb_sh: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted 4x4x4 soft-binned 3D color histogram in Shaper [0, 1]^3 -> 64D normalized vector."""
    flat = np.clip(rgb_sh.reshape(-1, 3), 0.0, 1.0)
    w = np.maximum(0.0, weights.reshape(-1))
    w_sum = float(w.sum()) + 1e-6

    scaled = flat * 3.0  # bins 0,1,2,3
    idx0 = np.minimum(np.floor(scaled).astype(np.int32), 2)
    f = np.clip(scaled - idx0.astype(np.float32), 0.0, 1.0)

    hist = np.zeros((4, 4, 4), dtype=np.float32)
    for dr in (0, 1):
        wr = f[:, 0] if dr else (1.0 - f[:, 0])
        for dg in (0, 1):
            wg = f[:, 1] if dg else (1.0 - f[:, 1])
            for db in (0, 1):
                wb = f[:, 2] if db else (1.0 - f[:, 2])
                contrib = w * wr * wg * wb
                np.add.at(hist, (idx0[:, 0] + dr, idx0[:, 1] + dg, idx0[:, 2] + db), contrib)
    return (hist.reshape(-1) / w_sum).astype(np.float32)


def _zone_moments(rgb_sh: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """24D deterministic weighted hinge moments: mean(3), std(3), 5 soft-hinges(15), chroma stats(3)."""
    flat = rgb_sh.reshape(-1, 3)
    w = np.maximum(0.0, weights.reshape(-1))
    w_sum = float(w.sum())
    if w_sum < 1e-4:
        w = np.ones(len(flat), dtype=np.float32)
        w_sum = float(len(flat))
    wn = (w / w_sum)[:, None]
    mean = (flat * wn).sum(axis=0)
    var = (((flat - mean[None, :]) ** 2) * wn).sum(axis=0)
    std = np.sqrt(np.maximum(0.0, var))

    h1 = (np.maximum(0.0, 0.25 - flat) * wn).sum(axis=0)
    h2 = (np.maximum(0.0, 0.50 - flat) * wn).sum(axis=0)
    h3 = (np.maximum(0.0, flat - 0.50) * wn).sum(axis=0)
    h4 = (np.maximum(0.0, flat - 0.75) * wn).sum(axis=0)
    h5 = (np.maximum(0.0, flat - 0.90) * wn).sum(axis=0)

    chroma = flat.max(axis=1) - flat.min(axis=1)
    wn1 = wn[:, 0]
    ch_mean = float((chroma * wn1).sum())
    ch_std = float(np.sqrt(max(0.0, (((chroma - ch_mean) ** 2) * wn1).sum())))
    sat_ratio = float(((chroma > 0.20) * wn1).sum())
    ch_stats = np.array([ch_mean, ch_std, sat_ratio], dtype=np.float32)
    return np.concatenate([mean, std, h1, h2, h3, h4, h5, ch_stats], axis=0).astype(np.float32)


def _ring_stats(rgb_sh: np.ndarray) -> np.ndarray:
    """32D spatial center-to-corner 4-ring statistics (detects cos^4 vignetting)."""
    h, w = rgb_sh.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(xx / max(1, w - 1) - 0.5, yy / max(1, h - 1) - 0.5)
    luma = 0.2126 * rgb_sh[..., 0] + 0.7152 * rgb_sh[..., 1] + 0.0722 * rgb_sh[..., 2]
    edges = (0.0, 0.18, 0.34, 0.50, 0.80)
    out = []
    for i in range(4):
        in_ring = (r >= edges[i]) & (r < edges[i + 1])
        if not np.any(in_ring):
            out.extend([0.0] * 8)
            continue
        sub = rgb_sh[in_ring]
        lum = luma[in_ring]
        m = sub.mean(axis=0)
        s = sub.std(axis=0)
        out.extend([float(m[0]), float(m[1]), float(m[2]), float(s[0]), float(s[1]), float(s[2]),
                    float(lum.mean()), float(lum.std())])
    return np.asarray(out, dtype=np.float32)


def prepare_model_inputs(
    lin_rgb: np.ndarray,
    saliency: np.ndarray | None = None,
    shaper: C1LinearToeShaper | None = None,
    *,
    feature_rev: int = FEATURE_REV_TINT,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic `(img_4x64x64, stats_240)` directly from linear RGB and spatial saliency."""
    sh = shaper or C1LinearToeShaper()
    lin_arr = np.asarray(lin_rgb, dtype=np.float32)
    sal_arr = spatial_saliency_map(lin_arr) if saliency is None else np.asarray(saliency, dtype=np.float32)
    rgb_64 = cv2.resize(lin_arr, (PROXY_SIZE, PROXY_SIZE), interpolation=cv2.INTER_AREA)
    s_64 = cv2.resize(sal_arr, (PROXY_SIZE, PROXY_SIZE), interpolation=cv2.INTER_AREA)
    s_64 = np.clip(s_64, 0.0, 1.0)

    sh_64 = sh.forward(rgb_64)
    img_4x64x64 = np.concatenate(
        [np.transpose(np.clip(sh_64, 0.0, 2.0), (2, 0, 1)), s_64[None, :, :]],
        axis=0,
    ).astype(np.float32)

    w_outer = 1.0 - s_64
    w_center = s_64

    hist_outer = _soft_hist_64(sh_64, w_outer)    # 64
    hist_center = _soft_hist_64(sh_64, w_center)  # 64
    mom_outer = _zone_moments(sh_64, w_outer)     # 24
    mom_center = _zone_moments(sh_64, w_center)   # 24

    # Warm-tone chromaticity & zone Oklab tint stats (16D)
    r, g, b = rgb_64[..., 0], rgb_64[..., 1], rgb_64[..., 2]
    warm_w = np.clip((r - g) * 4.0, 0.0, 1.0) * np.clip((g - b) * 4.0, 0.0, 1.0) * s_64
    warm_frac = float((warm_w > 0.05).mean())
    if float(warm_w.sum()) > 1e-3:
        sw = warm_w.reshape(-1) / float(warm_w.sum())
        sf = sh_64.reshape(-1, 3)
        smean = (sf * sw[:, None]).sum(axis=0)
        sstd = np.sqrt(np.maximum(0.0, (((sf - smean[None, :]) ** 2) * sw[:, None]).sum(axis=0)))
        rg_rat_arr = r.reshape(-1) / np.maximum(0.05, g.reshape(-1))
        gb_rat_arr = g.reshape(-1) / np.maximum(0.05, b.reshape(-1))
        rg_ratio = float((rg_rat_arr * sw).sum())
        gb_ratio = float((gb_rat_arr * sw).sum())
        tone_feat = np.array([
            smean[0], smean[1], smean[2], sstd[0], sstd[1], sstd[2],
            warm_frac, rg_ratio, gb_ratio,
            float(smean[0] - smean[1]), float(smean[1] - smean[2]),
            0.0, 0.0, 0.0, 0.0, 0.0,
        ], dtype=np.float32)
    else:
        tone_feat = np.zeros(16, dtype=np.float32)
    if int(feature_rev) >= FEATURE_REV_TINT:
        tone_feat[11:16] = zone_tint_stats(rgb_64, sh_64)

    # HDR (>1.0) Super-white & deterministic tone threshold stats (16D)
    max_ch = rgb_64.max(axis=-1)
    hdr_frac = float((max_ch > 1.0).mean())
    hdr_excess = np.maximum(0.0, max_ch - 1.0)
    luma_lin = 0.2126 * r + 0.7152 * g + 0.0722 * b
    hdr_feat = np.array([
        hdr_frac,
        float(hdr_excess.mean()),
        float(hdr_excess.max()),
        float((max_ch > 0.80).mean()),
        float((max_ch > 0.95).mean()),
        float((luma_lin < 0.02).mean()),
        float((luma_lin < 0.08).mean()),
        float(luma_lin.mean()),
        float((luma_lin > 0.60).mean()),
        float((luma_lin < 0.005).mean()),
        float(sh_64[..., 0].max()),
        float(sh_64[..., 1].max()),
        float(sh_64[..., 2].max()),
        float(s_64.mean()),
        float(s_64.std()),
        float((s_64 > 0.5).mean()),
    ], dtype=np.float32)

    rings = _ring_stats(sh_64)  # 32
    stats_240 = np.concatenate([hist_outer, hist_center, mom_outer, mom_center, tone_feat, hdr_feat, rings], axis=0).astype(np.float32)
    assert stats_240.shape == (STATS_DIM,)
    return img_4x64x64, stats_240
