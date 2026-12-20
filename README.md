<p align="center">
  <img src="./web/public/favicon.svg" width="84" height="84" alt="IRIS Logo" />
</p>

<h1 align="center">IRIS — AI Color Grading</h1>

<p align="center">
  <strong>Neural 16/32-bit HDR 3D LUT Engine · Zero-Server WebGL2 Studio</strong><br />
  <a href="./README.ko.md">한국어 문서 (Korean)</a> ·
  <a href="https://yeongho-je.github.io/iris-lut/">Live Demo</a> ·
  <a href="./MODEL_CARD.md">Model Card</a>
</p>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-0284c7" />
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776ab" />
  <img alt="WebGL2" src="https://img.shields.io/badge/WebGL2-6--Tetrahedral-38bdf8" />
  <img alt="Client-Side" src="https://img.shields.io/badge/inference-100%25%20local%20FP16-34d399" />
</p>

<p align="center">
  <a href="https://yeongho-je.github.io/iris-lut/">
    <img src="./docs/assets/showcase_banner.webp" alt="IRIS AI Color Grading — Interactive Neural 3D LUT Wipe Comparison" width="100%" />
  </a>
</p>

---

## Overview

**IRIS** reframes AI color grading as a **resolution-independent 3D LUT synthesis problem**.
Instead of pixel-by-pixel CNN decoders that break under HDR exposure shifts, a lightweight **Fusion v2** network operates inside an **ACEScct-style C¹ linear-toe log shaper** to predict a single camera-agnostic 3D color lookup table from any source and target reference pair.

The table is synthesized from a **strictly monotonic 33-knot 1D cumulative spline**, a **3×3 color matrix**, and a **48-basis balanced orthogonal SVD residual bank** with monotone lattice projection (`SiLU + LayerNorm + Residual Skip`, 100% active channels) and **zone Oklab tint statistics** — guaranteeing `0.00%` monotonicity violations and sub-millisecond **6-tetrahedral WebGL2** shading with **TPDF dithering** at full native resolution.

> **Interactive Research Paper & Live Studio**: [https://yeongho-je.github.io/iris-lut/](https://yeongho-je.github.io/iris-lut/)  
> All browser AI inference runs **100% locally in FP16**. No user images are ever uploaded to a server.

---

## Architecture

<p align="center">
  <img src="./docs/assets/architecture.svg" alt="IRIS 3D LUT Synthesis Architecture" width="100%" />
</p>

1. **C¹ Linear-Toe Log Shaper & 240D Stats** — maps unbounded linear HDR RGB into shaper space alongside a `64×64×4` proxy and Oklab/histogram/zone-tint descriptors.
2. **Fusion v2 Encoder** — encodes source and reference frames independently through a shared Conv stem + spatial saliency pooling, fusing `[z_s, z_r, z_r − z_s, z_s ⊙ z_r]` via `SiLU + LayerNorm + Residual Skip` (100% active channels).
3. **Spline + Matrix + SVD Synthesis Head** — outputs a monotonic 33-knot 1D tone spline, residual 3×3 matrix, and 48 bucket-balanced SVD weights.
4. **6-Tetrahedral Runtime & Exact `.cube` Export** — evaluates directly in WebGL2 (`RGBA32F` 3D texture + TPDF IGN dithering) and exports monotone-projected `17³` / `33³` / `65³` `.cube` tables.

---

## Benchmarks

| Model | Domain | Shaper EV Range | Baseline ΔE | Holdout ΔE | Monotone Viol. | ONNX CPU |
|---|---|---:|---:|---:|---:|---:|
| **`iris-cinema-base`** | Cinema / Photo | `-12.0 ~ +4.0 EV` | 8.43 | **3.94** | 0.00% | `1.05 ms` |
| **`iris-illust-base`** | Illustration | `-10.0 ~ +2.0 EV` | 7.54 | **3.64** | 0.00% | `1.16 ms` |

*Evaluated on **800 held-out unseen test scenes per domain** under stratified multi-style color-grading buckets using perceptual Oklab distance (`ΔE × 100`, lower is better), delivered `33³` lattice monotonicity checks, and ONNX Runtime CPU latency (browser WebGL2 6-tetrahedral shading runs in `< 1 ms`).*

---

## Quickstart (Python SDK & CLI)

```bash
pip install git+https://github.com/yeongho-je/iris-lut.git

# Analyze image exposure & Oklab balance
iris analyze scene.png

# Predict a 33^3 .cube file (using FP16 weights from GitHub Releases)
iris bake --source scene.png --ref target_still.jpg \
  --weights iris-cinema-base.fp16.npz --domain cinema --size 33 --bit-depth 16i

# Export zero-dependency ONNX opset-17 graph
iris export-onnx --weights iris-cinema-base.fp16.npz --out iris-cinema-base.onnx
```

Exported `.cube` files (`17³`, `33³`, `65³`) load directly in **DaVinci Resolve**, **Adobe Premiere Pro**, **Blender**, and **Unreal Engine 5**.

---

## Repository Layout

```text
iris-lut/
├── docs/assets/          # Showcase banner and architecture diagram
├── src/iris_lut/         # Pure Python/NumPy SDK & CLI (shaper, 6-tetrahedral LUT, ONNX exporter)
├── web/                  # Interactive research paper + Floating Glass HUD WebGL2 Studio (React + TS)
│   └── public/
│       ├── examples/     # 4 neutral sample scenes + 4 independent reference stills
│       ├── models/       # FP16 binary weights (iris-cinema-base, iris-illust-base)
│       └── presets/      # Precomputed FP16 neural showcase LUT cache
├── scripts/              # Reproducible showcase & model packing scripts
├── examples/             # Python SDK quickstart
├── tests/                # Numerical parity & .cube export verification suite
├── MODEL_CARD.md         # Detailed model specification & limitations
└── LICENSE               # MIT License (Copyright © 2026 Yeongho Je)
```

---

## Author

**Yeongho Je** — 3D Generalist  
GitHub: [@yeongho-je](https://github.com/yeongho-je)
