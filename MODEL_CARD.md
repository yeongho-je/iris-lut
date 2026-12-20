# IRIS Model Card

**Author**: Yeongho Je (`@yeongho-je`)  
**License**: MIT  
**Architecture**: Fusion v2 Dual-Branch CNN (`SiLU + LayerNorm + Residual Skip`) + Multi-Zone Statistical Encoder (incl. shadow/highlight Oklab tint & G–M tilt) → Monotonic 33-Knot 1D Spline + 3×3 Matrix + 48-Basis Balanced SVD 3D LUT Bank

## Model Variants

| Model ID | Domain | Shaper EV (`min / max / toe`) | Grid | SVD Basis | Baseline ΔE | Holdout ΔE | ONNX CPU |
|---|---|---|---:|---:|---:|---:|---:|
| `iris-cinema-base` | Live-action / Cinema | `-12.0 / +4.0 / -10.5` | `33³` | 48 | 8.43 | **3.94** | `1.05 ms` |
| `iris-illust-base` | Illustration / Anime | `-10.0 / +2.0 / -8.5` | `33³` | 48 | 7.54 | **3.64** | `1.16 ms` |

*Benchmarks measured on 800 held-out unseen test scenes per domain under stratified multi-style buckets (Oklab `ΔE × 100`, lower is better).*

## Inputs & Outputs

- **Inputs**:
  - Source proxy: `(4, 64, 64)` (`shaper RGB + spatial saliency`) + `240D` deterministic statistical vector (64D outer histogram, 64D center histogram, 24D outer moments, 24D center moments, 11D warm-tone chromaticity + 5D zone Oklab tint / G–M tilt, 16D HDR tone stats, 32D spatial 4-ring stats).
  - Reference proxy: same `(4, 64, 64)` + `240D` format.
- **Outputs**:
  - `lut`: `(33, 33, 33, 3)` monotone-projected Shaper-domain 3D LUT.
  - `spline`: `(3, 33)` strictly monotonic cumulative curves.
  - `optical`: `[vignette, bloom, halation]` scalars in `[0, 1]`.

## Intended Use & Limitations

- **Intended Use**: Reference-based cinema/illustration look transfer, `.cube` generation for DCC tools (DaVinci Resolve, Premiere Pro, Blender, UE5), and real-time browser WebGL2 previewing.
- **Dataset Policy**: Original training datasets and commercial third-party LUT packs are strictly excluded from public distribution.
- **Limitations**: Highly localized spatial edits (sky replacement, relighting individual objects) are outside the expressiveness of global 3D LUTs.
