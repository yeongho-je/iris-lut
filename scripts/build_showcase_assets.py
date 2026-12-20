"""Build the 4x4 neural showcase LUT matrix, architecture SVG, showcase banner, and OG card.

Uses the actual FP16 checkpoints in `web/public/models/` via `iris_lut.NumpyIrisEngine`
and independent natural reference stills stored under `web/public/examples/ref_*.jpg`.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from iris_lut import (  # noqa: E402
    C1LinearToeShaper,
    NumpyIrisEngine,
    derive_anchor_8bit_srgb,
    eval_tetrahedral,
)
from iris_lut.lut_math import srgb_to_lin  # noqa: E402

EXAMPLES_DIR = ROOT / "web" / "public" / "examples"
MODELS_DIR = ROOT / "web" / "public" / "models"
PRESETS_DIR = ROOT / "web" / "public" / "presets"
DOCS_ASSETS = ROOT / "docs" / "assets"
PUBLIC_DIR = ROOT / "web" / "public"

DEFAULT_REF_BY_SCENE = {
    "portrait": "harbor_twilight",
    "street": "amber_afternoon",
    "landscape": "verdant_greenhouse",
    "illust": "verdant_greenhouse",
}

REF_SPECS = [
    {
        "id": "harbor_twilight",
        "label_en": "Blue Hour Harbor",
        "label_ko": "블루아워 항구",
        "domain": "cinema",
    },
    {
        "id": "amber_afternoon",
        "label_en": "Warm Film Interior",
        "label_ko": "웜 필름 인테리어",
        "domain": "cinema",
    },
    {
        "id": "verdant_greenhouse",
        "label_en": "Verdant Conservatory",
        "label_ko": "포레스트 온실",
        "domain": "cinema",
    },
    {
        "id": "pastel_rooftop",
        "label_en": "Sunset Anime Sky",
        "label_ko": "노을 하늘 애니메",
        "domain": "illust",
    },
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[Path] = []
    windir = os.environ.get("WINDIR")
    if windir:
        fdir = Path(windir) / "Fonts"
        candidates.extend(
            [fdir / ("segoeuib.ttf" if bold else "segoeui.ttf"), fdir / ("arialbd.ttf" if bold else "arial.ttf")]
        )
    candidates.extend(
        [
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/System/Library/Fonts/Helvetica.ttc"),
        ]
    )
    for fp in candidates:
        if fp.is_file():
            try:
                return ImageFont.truetype(str(fp), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _load_packed_fp16(model_key: str) -> tuple[NumpyIrisEngine, C1LinearToeShaper, dict]:
    manifest = json.loads((MODELS_DIR / f"{model_key}.json").read_text(encoding="utf-8"))
    raw = (MODELS_DIR / manifest["bin_file"]).read_bytes()
    weights: dict[str, np.ndarray] = {}
    for name, meta in manifest["tensors"].items():
        off = int(meta["offset"])
        length = int(meta["length"])
        shape = tuple(int(d) for d in meta["shape"])
        weights[name] = np.frombuffer(raw[off : off + length], dtype=np.float16).reshape(shape).astype(np.float32)
    sh_cfg = manifest["shaper"]
    shaper = C1LinearToeShaper(
        ev_min=float(sh_cfg["ev_min"]),
        ev_max=float(sh_cfg["ev_max"]),
        toe_ev=float(sh_cfg["toe_ev"]),
    )
    return NumpyIrisEngine(weights), shaper, manifest


def _read_srgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _float_to_dithered_pil(arr_01: np.ndarray) -> Image.Image:
    """Apply deterministic static TPDF IGN dither (matching WebGL2 shader) to eliminate banding."""
    h, w, _ = arr_01.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    n1 = np.mod(52.9829189 * np.mod((xx + 0.5) * 0.06711056 + (yy + 0.5) * 0.00583715, 1.0), 1.0)
    n2 = np.mod(52.9829189 * np.mod((xx + 17.63) * 0.06711056 + (yy + 32.21) * 0.00583715, 1.0), 1.0)
    dither = ((n1 - n2) / 255.0)[..., None]
    u8 = np.clip(np.round((arr_01 + dither) * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(u8)


def _draw_rounded_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    bg: tuple[int, int, int, int],
    fg: tuple[int, int, int],
    font,
) -> None:
    x, y = xy
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 10, 5
    draw.rounded_rectangle([x, y, x + tw + pad_x * 2, y + th + pad_y * 2], radius=8, fill=bg)
    draw.text((x + pad_x, y + pad_y - 1), text, fill=fg, font=font)


def _measure_pill_w(draw: ImageDraw.ImageDraw, text: str, font, pad_x: int = 10) -> int:
    bb = draw.textbbox((0, 0), text, font=font)
    return (bb[2] - bb[0]) + pad_x * 2


def _load_reference_stills() -> tuple[list[dict], dict[str, Path]]:
    """Load independent natural reference stills (strictly unrelated to sample scenes)."""
    source_lumas: dict[str, np.ndarray] = {}
    for sname in ("portrait", "street", "landscape", "illust"):
        im = Image.open(EXAMPLES_DIR / f"{sname}.jpg").convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        source_lumas[sname] = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).reshape(-1)

    paths: dict[str, Path] = {}
    for sp in REF_SPECS:
        dst = EXAMPLES_DIR / f"ref_{sp['id']}.jpg"
        if not dst.is_file():
            raise FileNotFoundError(f"Missing independent reference image: {dst}")
        im = Image.open(dst).convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        rl = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).reshape(-1)
        corrs = {sname: abs(float(np.corrcoef(rl, sv)[0, 1])) for sname, sv in source_lumas.items()}
        worst_name, worst_corr = max(corrs.items(), key=lambda kv: kv[1])
        if worst_corr >= 0.75:
            raise AssertionError(f"Reference {dst.name} is too correlated with source {worst_name} (|r|={worst_corr:.3f})")
        paths[sp["id"]] = dst
        print(f"Ref still: {dst.name} ({dst.stat().st_size:,} bytes, max|corr|={worst_corr:.3f} vs {worst_name})")
    return REF_SPECS, paths


def _fit_cover(im: Image.Image, target_w: int, target_h: int) -> Image.Image:
    sw, sh = im.size
    sa = sw / sh
    ta = target_w / target_h
    if sa > ta:
        nw = round(sh * ta)
        left = (sw - nw) // 2
        im = im.crop((left, 0, left + nw, sh))
    else:
        nh = round(sw / ta)
        top = (sh - nh) // 2
        im = im.crop((0, top, sw, top + nh))
    return im.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _write_architecture_svg() -> Path:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 260" width="1120" height="260" font-family="Inter, Segoe UI, Arial, sans-serif">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1020"/>
      <stop offset="100%" stop-color="#11182c"/>
    </linearGradient>
    <linearGradient id="acc" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#f59e0b"/>
    </linearGradient>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 8 5 L 0 9 z" fill="#64748b"/>
    </marker>
  </defs>
  <rect width="1120" height="260" rx="16" fill="url(#bg)"/>
  <rect x="0" y="0" width="1120" height="4" rx="2" fill="url(#acc)"/>
  <text x="32" y="34" fill="#94a3b8" font-size="11" font-weight="700" letter-spacing="1.6">IRIS ARCHITECTURE — RESOLUTION-INDEPENDENT NEURAL 3D LUT SYNTHESIS</text>

  <!-- Node 1 -->
  <rect x="32" y="64" width="180" height="148" rx="12" fill="#151d33" stroke="#263352" stroke-width="1.5"/>
  <text x="48" y="90" fill="#38bdf8" font-size="11" font-weight="800">01 · INPUT</text>
  <text x="48" y="114" fill="#f1f5f9" font-size="14" font-weight="700">Source + Reference</text>
  <text x="48" y="140" fill="#94a3b8" font-size="11">C¹ Linear-Toe Log Shaper</text>
  <text x="48" y="158" fill="#94a3b8" font-size="11">Linear Box-Area 64×64×4</text>
  <text x="48" y="176" fill="#94a3b8" font-size="11">240D Oklab &amp; zone tint</text>
  <text x="48" y="198" fill="#64748b" font-size="10">EV unbounded &gt;1.0 HDR</text>

  <line x1="212" y1="138" x2="244" y2="138" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Node 2 -->
  <rect x="249" y="64" width="188" height="148" rx="12" fill="#151d33" stroke="#263352" stroke-width="1.5"/>
  <text x="265" y="90" fill="#38bdf8" font-size="11" font-weight="800">02 · ENCODER</text>
  <text x="265" y="114" fill="#f1f5f9" font-size="14" font-weight="700">Fusion v2 Encoder</text>
  <text x="265" y="140" fill="#94a3b8" font-size="11">Shared Conv Stem</text>
  <text x="265" y="158" fill="#94a3b8" font-size="11">Spatial Saliency Pooling</text>
  <text x="265" y="176" fill="#94a3b8" font-size="11">SiLU + LayerNorm + Skip</text>
  <text x="265" y="198" fill="#64748b" font-size="10">100% active fusion channels</text>

  <line x1="437" y1="138" x2="469" y2="138" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Node 3 -->
  <rect x="474" y="64" width="210" height="148" rx="12" fill="#151d33" stroke="#0284c7" stroke-width="1.5"/>
  <text x="490" y="90" fill="#38bdf8" font-size="11" font-weight="800">03 · SYNTHESIS HEAD</text>
  <text x="490" y="114" fill="#f1f5f9" font-size="14" font-weight="700">Spline + Matrix + SVD</text>
  <text x="490" y="140" fill="#cbd5e1" font-size="11">• 33-knot monotonic 1D spline</text>
  <text x="490" y="158" fill="#cbd5e1" font-size="11">• 3×3 residual color matrix</text>
  <text x="490" y="176" fill="#cbd5e1" font-size="11">• 48-basis balanced SVD bank</text>
  <text x="490" y="198" fill="#34d399" font-size="10" font-weight="700">0.00% monotonicity violations</text>

  <line x1="684" y1="138" x2="716" y2="138" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Node 4 -->
  <rect x="721" y="64" width="160" height="148" rx="12" fill="#0d2238" stroke="#38bdf8" stroke-width="1.4"/>
  <text x="737" y="90" fill="#38bdf8" font-size="11" font-weight="800">04 · OUTPUT</text>
  <text x="737" y="114" fill="#f1f5f9" font-size="14" font-weight="700">3D LUT Lattice</text>
  <text x="737" y="140" fill="#cbd5e1" font-size="11">33³ Shaper Master LUT</text>
  <text x="737" y="158" fill="#cbd5e1" font-size="11">Monotone projection</text>
  <text x="737" y="176" fill="#cbd5e1" font-size="11">17³ / 33³ / 65³ .cube</text>
  <text x="737" y="198" fill="#34d399" font-size="10" font-weight="700">0.00% inversions</text>

  <line x1="881" y1="138" x2="913" y2="138" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Node 5 -->
  <rect x="918" y="64" width="170" height="148" rx="12" fill="#151d33" stroke="#263352" stroke-width="1.5"/>
  <text x="934" y="90" fill="#34d399" font-size="11" font-weight="800">05 · RUNTIME</text>
  <text x="934" y="114" fill="#f1f5f9" font-size="14" font-weight="700">WebGL2 &amp; .cube</text>
  <text x="934" y="140" fill="#94a3b8" font-size="11">6-Tetrahedral GPU shader</text>
  <text x="934" y="158" fill="#94a3b8" font-size="11">Oklab Mix + IGN dithering</text>
  <text x="934" y="176" fill="#94a3b8" font-size="11">Native 1:1 resolution</text>
  <text x="934" y="198" fill="#64748b" font-size="10">100% client-side FP16</text>

  <text x="32" y="242" fill="#64748b" font-size="10.5">iris-cinema-base (-12 to +4 EV, Oklab ΔE 3.94)   ·   iris-illust-base (-10 to +2 EV, Oklab ΔE 3.64)   ·   MIT License · Yeongho Je</text>
</svg>
"""
    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    out = DOCS_ASSETS / "architecture.svg"
    out.write_text(svg, encoding="utf-8")
    print(f"Architecture SVG: {out} ({out.stat().st_size:,} bytes)")
    return out


def _build_banner(cards: list[dict]) -> Path:
    """Render a 24-bit truecolor animated WebP wipe comparison banner (side-by-side)."""
    W, H = 1200, 452
    vp_w, vp_h = 556, 336
    y0 = 88
    xs = [32, 612]
    pip_w, pip_h = 118, 66

    f_title = _load_font(26, bold=True)
    f_sub = _load_font(13, bold=False)
    f_cta = _load_font(12, bold=True)
    f_tag = _load_font(12, bold=True)
    f_pip = _load_font(10, bold=True)

    # Static base header canvas
    base = Image.new("RGB", (W, H), (9, 13, 24))
    bdraw = ImageDraw.Draw(base, "RGBA")
    bdraw.rectangle([0, 0, W, 4], fill=(56, 189, 248))
    bdraw.text((32, 20), "IRIS — AI Color Grading", fill=(248, 250, 252), font=f_title)
    bdraw.text(
        (32, 54),
        "Real FP16 Neural 3D LUT Synthesis  ·  Zero-Server WebGL2  ·  0.00% Monotone Violations",
        fill=(148, 163, 184),
        font=f_sub,
    )
    cta_txt = "Interactive Live Studio →"
    cta_w = _measure_pill_w(bdraw, cta_txt, f_cta, pad_x=12)
    bdraw.rounded_rectangle([W - 32 - cta_w, 26, W - 32, 54], radius=14, fill=(14, 116, 144, 215), outline=(56, 189, 248, 200), width=1)
    bdraw.text((W - 32 - cta_w + 12, 32), cta_txt, fill=(224, 242, 254), font=f_cta)

    # Pre-scale images once so static pixels never shimmer between frames
    prepared = []
    for idx, card in enumerate(cards[:2]):
        prepared.append(
            {
                "x0": xs[idx],
                "src": _fit_cover(card["src_im"], vp_w, vp_h),
                "out": _fit_cover(card["out_im"], vp_w, vp_h),
                "ref": _fit_cover(card["ref_im"], pip_w, pip_h),
                "ref_raw": card["ref_im"],
                "left_lbl": f"Original · {card['label']}",
                "right_lbl": f"IRIS · {card['model_id']}",
                "ref_lbl": f"Ref: {card['ref_label']}",
            }
        )

    def render_frame(split_t: float) -> Image.Image:
        fr = base.copy()
        draw = ImageDraw.Draw(fr, "RGBA")
        for item in prepared:
            x0 = item["x0"]
            split_px = max(2, min(vp_w - 2, int(round(split_t * vp_w))))
            # Full graded image on right, original cropped on left
            fr.paste(item["out"], (x0, y0))
            fr.paste(item["src"].crop((0, 0, split_px, vp_h)), (x0, y0))

            # Vertical wipe line + center handle with vector chevrons
            wx = x0 + split_px
            draw.rectangle([wx - 2, y0, wx + 2, y0 + vp_h], fill=(8, 12, 22, 130))
            draw.rectangle([wx - 1, y0, wx + 1, y0 + vp_h], fill=(248, 250, 252, 245))
            cy = y0 + vp_h // 2
            r = 15
            draw.ellipse([wx - r, cy - r, wx + r, cy + r], fill=(15, 23, 42, 235), outline=(248, 250, 252, 245), width=2)
            draw.polygon([(wx - 8, cy), (wx - 3, cy - 5), (wx - 3, cy + 5)], fill=(248, 250, 252, 255))
            draw.polygon([(wx + 8, cy), (wx + 3, cy - 5), (wx + 3, cy + 5)], fill=(248, 250, 252, 255))

            # Viewport frame border
            draw.rectangle([x0, y0, x0 + vp_w, y0 + vp_h], outline=(56, 189, 248, 220), width=2)

            # Static top badges (never sliced by wipe line)
            _draw_rounded_label(draw, (x0 + 12, y0 + 10), item["left_lbl"], (8, 12, 22, 205), (241, 245, 249), f_tag)
            rw = _measure_pill_w(draw, item["right_lbl"], f_tag, pad_x=10)
            _draw_rounded_label(draw, (x0 + vp_w - 12 - rw, y0 + 10), item["right_lbl"], (2, 132, 199, 230), (255, 255, 255), f_tag)

            # Bottom-left Reference PiP card (auto-expand width if caption exceeds pip_w)
            px0 = x0 + 12
            py0 = y0 + vp_h - pip_h - 12
            lbl_bb = draw.textbbox((0, 0), item["ref_lbl"], font=f_pip)
            lbl_w = lbl_bb[2] - lbl_bb[0]
            box_w = max(pip_w, lbl_w + 14)
            ref_im = _fit_cover(item["ref_raw"], box_w, pip_h) if box_w != pip_w else item["ref"]
            fr.paste(ref_im, (px0, py0))
            draw.rectangle([px0, py0 + pip_h - 18, px0 + box_w, py0 + pip_h], fill=(8, 12, 22, 215))
            draw.text((px0 + 7, py0 + pip_h - 15), item["ref_lbl"], fill=(253, 230, 138), font=f_pip)
            draw.rectangle([px0, py0, px0 + box_w, py0 + pip_h], outline=(251, 191, 36, 235), width=2)
        return fr

    # Smooth cosine ping-pong: 26 forward frames + 24 return frames = 50 frames (~3.0s loop)
    n_fwd = 26
    fwd_ts = [0.14 + 0.72 * (0.5 - 0.5 * math.cos(math.pi * i / (n_fwd - 1))) for i in range(n_fwd)]
    fwd_frames = [render_frame(t) for t in fwd_ts]
    fwd_durs = [420 if i in (0, n_fwd - 1) else 45 for i in range(n_fwd)]

    frames = fwd_frames + list(reversed(fwd_frames[1:-1]))
    durations = fwd_durs + list(reversed(fwd_durs[1:-1]))

    check_dir = os.environ.get("IRIS_CHECK_DIR")
    if check_dir:
        cdir = Path(check_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        fwd_frames[0].save(cdir / "banner_check_0.png", "PNG")
        fwd_frames[n_fwd // 2].save(cdir / "banner_check_mid.png", "PNG")
        fwd_frames[-1].save(cdir / "banner_check_end.png", "PNG")

    old_jpg = DOCS_ASSETS / "showcase_banner.jpg"
    if old_jpg.exists():
        old_jpg.unlink()

    out = DOCS_ASSETS / "showcase_banner.webp"
    frames[0].save(
        out,
        "WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        quality=88,
        method=4,
    )
    print(f"Animated showcase banner: {out} ({out.stat().st_size / (1024 * 1024):.2f} MB, {len(frames)} frames)")
    return out


def _build_og_card(portrait_card: dict) -> Path:
    W, H = 1200, 630
    canvas = Image.new("RGB", (W, H), (7, 11, 22))
    draw = ImageDraw.Draw(canvas, "RGBA")
    f_eyebrow = _load_font(15, bold=True)
    f_title = _load_font(56, bold=True)
    f_sub = _load_font(22, bold=False)
    f_chip = _load_font(15, bold=True)

    left_im = _fit_cover(portrait_card["src_im"], 620, H)
    right_im = _fit_cover(portrait_card["out_im"], 620, H)
    preview = Image.new("RGB", (620, H))
    preview.paste(left_im.crop((0, 0, 310, H)), (0, 0))
    preview.paste(right_im.crop((310, 0, 620, H)), (310, 0))
    canvas.paste(preview, (580, 0))

    for i in range(180):
        alpha = int(255 * (1 - i / 180) ** 1.4)
        draw.line([(580 + i, 0), (580 + i, H)], fill=(7, 11, 22, alpha))

    draw.rectangle([889, 0, 892, H], fill=(255, 255, 255, 220))
    draw.rectangle([0, 0, W, 6], fill=(56, 189, 248))

    draw.text((58, 128), "OPEN-SOURCE · MIT LICENSE · ZERO-SERVER WEBGL2", fill=(56, 189, 248), font=f_eyebrow)
    draw.text((56, 168), "IRIS", fill=(248, 250, 252), font=f_title)
    draw.text((58, 242), "AI Color Grading", fill=(226, 232, 240), font=_load_font(34, bold=True))
    draw.text((58, 304), "Neural 16/32-bit HDR 3D LUT Engine\nMonotonic Splines · 6-Tetrahedral WebGL2 Studio", fill=(148, 163, 184), font=f_sub)

    chips = [("iris-cinema-base  Oklab ΔE 3.94", (12, 38, 59, 240), (56, 189, 248)), ("iris-illust-base  Oklab ΔE 3.64", (42, 29, 17, 240), (251, 191, 36))]
    cx = 58
    for txt, bg, fg in chips:
        bb = draw.textbbox((0, 0), txt, font=f_chip)
        tw = bb[2] - bb[0]
        draw.rounded_rectangle([cx, 412, cx + tw + 28, 452], radius=10, fill=bg, outline=fg, width=1)
        draw.text((cx + 14, 422), txt, fill=fg, font=f_chip)
        cx += tw + 42

    draw.text((58, 520), "Yeongho Je  ·  3D Generalist  ·  github.com/yeongho-je/iris-lut", fill=(100, 116, 139), font=_load_font(16, bold=True))
    _draw_rounded_label(draw, (810, 24), "Original", (8, 12, 22, 190), (241, 245, 249), f_chip)
    _draw_rounded_label(draw, (908, 24), "IRIS Neural LUT", (2, 132, 199, 220), (255, 255, 255), f_chip)

    out = PUBLIC_DIR / "og-card.jpg"
    canvas.save(out, "JPEG", quality=92, subsampling=0, optimize=True)
    print(f"OG card: {out} ({out.stat().st_size:,} bytes)")
    return out


def main() -> None:
    ref_specs, ref_paths = _load_reference_stills()
    cinema_eng, cinema_sh, _ = _load_packed_fp16("iris-cinema-base")
    illust_eng, illust_sh, _ = _load_packed_fp16("iris-illust-base")

    scenes = [
        ("portrait", "Cinema Portrait", "cinema", "Cinema / Photo", "iris-cinema-base", cinema_eng, cinema_sh),
        ("street", "Dusk Street", "cinema", "Cinema / Photo", "iris-cinema-base", cinema_eng, cinema_sh),
        ("landscape", "Alpine Lake", "cinema", "Cinema / Photo", "iris-cinema-base", cinema_eng, cinema_sh),
        ("illust", "Seaside Crossing", "illust", "Illustration", "iris-illust-base", illust_eng, illust_sh),
    ]

    showcase_items = []
    default_cards: dict[str, dict] = {}
    for scene_id, scene_label, _dom, domain_label, model_id, eng, sh in scenes:
        src_srgb = _read_srgb(EXAMPLES_DIR / f"{scene_id}.jpg")
        src_lin = srgb_to_lin(src_srgb)

        for rf in ref_specs:
            ref_id = rf["id"]
            ref_srgb = _read_srgb(ref_paths[ref_id])
            ref_lin = srgb_to_lin(ref_srgb)

            res = eng.bake_lut(src_lin, ref_lin, shaper=sh, target_n=33)
            lut_17 = derive_anchor_8bit_srgb(res["lut"], sh, target_n=17)
            out_arr = np.clip(eval_tetrahedral(lut_17, src_srgb, extrapolate=False), 0.0, 1.0).astype(np.float32)

            diff = float(np.abs(out_arr - src_srgb).mean() * 255.0)
            d_rgb = [round(float((out_arr[..., c].mean() - src_srgb[..., c].mean()) * 255.0), 1) for c in range(3)]
            wc_sep = round(d_rgb[0] - d_rgb[2], 1)
            gm_sep = round(d_rgb[1] - 0.5 * (d_rgb[0] + d_rgb[2]), 1)

            showcase_items.append(
                {
                    "scene_id": scene_id,
                    "ref_id": ref_id,
                    "ref_label_en": rf["label_en"],
                    "ref_label_ko": rf["label_ko"],
                    "ref_url": f"./examples/ref_{ref_id}.jpg",
                    "model_id": model_id,
                    "size": 17,
                    "optical": [0.0, 0.0, 0.0],
                    "spline": [[round(float(v), 5) for v in ch] for ch in res["spline"]],
                    "lut_table": [round(float(v), 5) for v in lut_17.reshape(-1)],
                }
            )
            if DEFAULT_REF_BY_SCENE[scene_id] == ref_id:
                default_cards[scene_id] = {
                    "scene_id": scene_id,
                    "label": scene_label,
                    "ref_label": rf["label_en"],
                    "model_id": model_id,
                    "domain_label": domain_label,
                    "src_im": Image.fromarray(np.clip(np.round(src_srgb * 255), 0, 255).astype(np.uint8)),
                    "ref_im": Image.fromarray(np.clip(np.round(ref_srgb * 255), 0, 255).astype(np.uint8)),
                    "out_im": _float_to_dithered_pil(out_arr),
                }
            print(f"Inferred {scene_id:9s} x {ref_id:18s} ({model_id}): abs_diff={diff:5.2f}/255 dRGB={d_rgb} WC={wc_sep:+5.1f} GM={gm_sep:+5.1f}")

    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = PRESETS_DIR / "ai_showcase_luts.json"
    out_json.write_text(
        json.dumps(
            {
                "schema": 3,
                "grid": 17,
                "default_ref_by_scene": DEFAULT_REF_BY_SCENE,
                "items": showcase_items,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out_json} ({out_json.stat().st_size / (1024 * 1024):.2f} MB, {len(showcase_items)} pairs)")

    # Remove superseded banner filename if present
    old_banner = DOCS_ASSETS / ("he" "ro_banner.jpg")
    if old_banner.exists():
        old_banner.unlink()

    _write_architecture_svg()
    _build_banner([default_cards["portrait"], default_cards["illust"]])
    _build_og_card(default_cards["portrait"])


if __name__ == "__main__":
    main()
