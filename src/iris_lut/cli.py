"""Command-line interface for IRIS AI Color Grading (`iris analyze`, `iris bake`, `iris export-onnx`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from iris_lut.engine import NumpyIrisEngine, export_onnx_model
from iris_lut.lut_math import (
    C1LinearToeShaper,
    derive_anchor_8bit_srgb,
    derive_anchor_16bit,
    format_cube,
    lin_to_oklab,
    srgb_to_lin,
)


def _read_lin_rgb(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size else None
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.dtype == np.uint8:
        return srgb_to_lin(rgb.astype(np.float32) / 255.0)
    if img.dtype == np.uint16:
        return srgb_to_lin(rgb.astype(np.float32) / 65535.0)
    return np.maximum(rgb.astype(np.float32), 0.0)


def _shaper_for(domain: str) -> C1LinearToeShaper:
    if domain == "illust":
        return C1LinearToeShaper(ev_min=-10.0, ev_max=2.0, toe_ev=-8.5)
    return C1LinearToeShaper(ev_min=-12.0, ev_max=4.0, toe_ev=-10.5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="iris", description="IRIS — AI Color Grading 3D LUT CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Inspect EV exposure range and Oklab balance of an image")
    p_an.add_argument("image", type=Path)

    p_bk = sub.add_parser("bake", help="Predict a .cube 3D LUT from source and reference images")
    p_bk.add_argument("--source", type=Path, required=True)
    p_bk.add_argument("--ref", type=Path, required=True)
    p_bk.add_argument("--weights", type=Path, required=True, help="Path to weights_fp16.npz")
    p_bk.add_argument("--domain", choices=("cinema", "illust"), default="cinema")
    p_bk.add_argument("--size", type=int, default=33)
    p_bk.add_argument("--bit-depth", choices=("8i", "16i", "32f"), default="32f")
    p_bk.add_argument("--out-dir", type=Path, default=Path("."))
    p_bk.add_argument("--title", default="Iris_Grade")

    p_ox = sub.add_parser("export-onnx", help="Serialize weights_fp16.npz to standalone ONNX opset-17")
    p_ox.add_argument("--weights", type=Path, required=True)
    p_ox.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "analyze":
        lin = _read_lin_rgb(args.image)
        luma = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
        ev = np.log2(np.maximum(luma, 2.0 ** -12.0) / 0.18)
        p05, p50, p99 = [float(v) for v in np.percentile(ev, [5, 50, 99])]
        okl = lin_to_oklab(lin)
        report = {
            "image": str(args.image),
            "shape": [int(lin.shape[1]), int(lin.shape[0])],
            "ev_p05": round(p05, 2),
            "ev_p50": round(p50, 2),
            "ev_p99": round(p99, 2),
            "dynamic_range_stops": round(max(0.0, p99 - p05), 2),
            "oklab_l_mean": round(float(okl[..., 0].mean()), 4),
            "oklab_a_mean": round(float(okl[..., 1].mean()), 4),
            "oklab_b_mean": round(float(okl[..., 2].mean()), 4),
        }
        print(json.dumps(report, indent=2))
        return 0

    if args.cmd == "bake":
        engine = NumpyIrisEngine.from_npz(args.weights)
        shaper = _shaper_for(args.domain)
        src = _read_lin_rgb(args.source)
        ref = _read_lin_rgb(args.ref)
        res = engine.bake_lut(src, ref, shaper=shaper, target_n=args.size)
        lut = res["lut"]
        if args.bit_depth == "16i":
            lut = derive_anchor_16bit(lut, shaper, target_n=args.size)
        elif args.bit_depth == "8i":
            n8 = min(args.size, 33)
            lut = derive_anchor_8bit_srgb(lut, shaper, target_n=n8)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        cube_p = args.out_dir / f"{args.title}.cube"
        cube_p.write_text(format_cube(lut, title=args.title), encoding="utf-8")
        print(json.dumps({"cube": str(cube_p), "size": int(lut.shape[0])}, indent=2))
        return 0

    if args.cmd == "export-onnx":
        with np.load(args.weights, allow_pickle=False) as zf:
            weights = {k: zf[k] for k in zf.files}
        out = export_onnx_model(weights, args.out)
        print(f"Exported ONNX opset-17: {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
