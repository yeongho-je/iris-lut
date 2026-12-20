"""Core numerical verification tests for IRIS AI Color Grading."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from iris_lut import (
    C1LinearToeShaper,
    FEATURE_REV_LEGACY,
    FEATURE_REV_TINT,
    NumpyIrisEngine,
    PROXY_SIZE,
    STATS_DIM,
    apply_lut_pipeline,
    apply_tpdf_dither_u8,
    derive_anchor_8bit_srgb,
    derive_anchor_16bit,
    eval_tetrahedral,
    export_onnx_model,
    format_cube,
    is_fusion_v2,
    monotone_clamp_lut,
    parse_cube,
    prepare_model_inputs,
    spatial_saliency_map,
    srgb_to_lin,
)
from iris_lut.engine import MODEL_GRID, N_BASIS, SPLINE_KNOTS


def _dummy_weights(seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "stem_c1_w": rng.normal(0, 0.04, (32, 4, 3, 3)).astype(np.float32),
        "stem_c1_b": np.zeros(32, dtype=np.float32),
        "stem_c2_w": rng.normal(0, 0.04, (64, 32, 3, 3)).astype(np.float32),
        "stem_c2_b": np.zeros(64, dtype=np.float32),
        "stem_c3_w": rng.normal(0, 0.04, (128, 64, 3, 3)).astype(np.float32),
        "stem_c3_b": np.zeros(128, dtype=np.float32),
        "enc_fc_w": rng.normal(0, 0.03, (256, 496)).astype(np.float32),
        "enc_fc_b": np.zeros(256, dtype=np.float32),
        "enc_ln_g": np.ones(256, dtype=np.float32),
        "enc_ln_b": np.zeros(256, dtype=np.float32),
        "fus_1_w": rng.normal(0, 0.03, (384, 1024)).astype(np.float32),
        "fus_1_b": np.zeros(384, dtype=np.float32),
        "fus_ln_g": np.ones(384, dtype=np.float32),
        "fus_ln_b": np.zeros(384, dtype=np.float32),
        "fus_2_w": rng.normal(0, 0.03, (256, 384)).astype(np.float32),
        "fus_2_b": np.zeros(256, dtype=np.float32),
        "head_sp_w": rng.normal(0, 0.02, (102, 256)).astype(np.float32),
        "head_sp_b": np.zeros(102, dtype=np.float32),
        "head_bw_w": rng.normal(0, 0.02, (N_BASIS, 256)).astype(np.float32),
        "head_bw_b": np.zeros(N_BASIS, dtype=np.float32),
        "head_mt_w": rng.normal(0, 0.02, (9, 256)).astype(np.float32),
        "head_mt_b": np.zeros(9, dtype=np.float32),
        "head_opt_w": rng.normal(0, 0.02, (3, 256)).astype(np.float32),
        "head_opt_b": np.zeros(3, dtype=np.float32),
        "basis_bank": rng.normal(0, 0.01, (N_BASIS, MODEL_GRID, MODEL_GRID, MODEL_GRID, 3)).astype(np.float32),
    }


def _mono_violations(lut: np.ndarray) -> int:
    v0 = int(np.sum(np.diff(lut[..., 0], axis=0) < -1e-6))
    v1 = int(np.sum(np.diff(lut[..., 1], axis=1) < -1e-6))
    v2 = int(np.sum(np.diff(lut[..., 2], axis=2) < -1e-6))
    return v0 + v1 + v2


def test_shaper_roundtrip_and_hdr_preservation():
    sh = C1LinearToeShaper(-12.0, 4.0, -10.5)
    vals = np.array([0.0, 1e-5, 2**-10.5, 0.18, 1.0, 4.0, 16.0, 24.0], dtype=np.float32)
    encoded = sh.forward(vals)
    assert encoded[0] == pytest.approx(0.0, abs=1e-6)
    assert encoded[6] == pytest.approx(1.0, abs=1e-5)
    assert encoded[7] > 1.0
    assert np.allclose(vals, sh.inverse(encoded), rtol=1e-4, atol=1e-6)


def test_tetrahedral_neutral_axis_and_anchors():
    sh = C1LinearToeShaper(-12.0, 4.0, -10.5)
    g = np.linspace(0.0, 1.0, 17, dtype=np.float32)
    rr, gg, bb = np.meshgrid(g, g, g, indexing="ij")
    ident = np.stack([rr, gg, bb], axis=-1)
    gray = np.tile(np.linspace(0.0, 1.2, 33, dtype=np.float32)[:, None], (1, 3))
    out = eval_tetrahedral(ident, gray, extrapolate=True)
    assert np.max(np.abs(out[:, 0] - out[:, 1])) < 1e-6
    assert np.max(np.abs(out - gray)) < 1e-5

    a16 = derive_anchor_16bit(ident, sh, target_n=17)
    a8 = derive_anchor_8bit_srgb(ident, sh, target_n=17)
    assert a16.shape == (17, 17, 17, 3) and a8.shape == (17, 17, 17, 3)
    dithered = apply_tpdf_dither_u8(np.linspace(0, 1, 12, dtype=np.float32).reshape(2, 2, 3))
    assert dithered.dtype == np.uint8


def test_cube_roundtrip_and_pipeline(tmp_path):
    g = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    rr, gg, bb = np.meshgrid(g, g, g, indexing="ij")
    lut = np.stack([rr * 0.92, gg, np.clip(bb * 1.04, 0, 1)], axis=-1).astype(np.float32)
    f = tmp_path / "sample.cube"
    f.write_text(format_cube(lut, title="Sample"), encoding="utf-8")
    parsed, dmin, dmax = parse_cube(f)
    assert (dmin, dmax) == ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert np.max(np.abs(parsed - lut)) < 1e-5

    lin = np.full((24, 24, 3), 0.25, dtype=np.float32)
    out = apply_lut_pipeline(lin, lut, C1LinearToeShaper())
    assert out.shape == lin.shape and np.all(np.isfinite(out))


def test_engine_features_and_onnx_export(tmp_path):
    sh = C1LinearToeShaper(-12.0, 4.0, -10.5)
    img = srgb_to_lin(np.full((80, 96, 3), 0.5, dtype=np.float32))
    sal = np.full((80, 96), 0.5, dtype=np.float32)
    x_img, x_st = prepare_model_inputs(img, sal, sh)
    assert x_img.shape == (4, PROXY_SIZE, PROXY_SIZE) and x_st.shape == (STATS_DIM,)

    weights = _dummy_weights()
    engine = NumpyIrisEngine(weights)
    pred = engine.forward(x_img[None], x_st[None], x_img[None], x_st[None])
    assert pred["spline"].shape == (1, 3, SPLINE_KNOTS)
    assert pred["lut"].shape == (1, MODEL_GRID, MODEL_GRID, MODEL_GRID, 3)

    onnx_path = export_onnx_model(weights, tmp_path / "iris_test.onnx")
    assert onnx_path.is_file() and onnx_path.stat().st_size > 1000


def test_cube_exact_sizes_17_and_33(tmp_path):
    for n in (17, 33):
        g = np.linspace(0.0, 1.0, n, dtype=np.float32)
        rr, gg, bb = np.meshgrid(g, g, g, indexing="ij")
        lut = np.stack([rr, gg, bb], axis=-1)
        out_txt = format_cube(lut, title=f"Size_{n}")
        assert f"LUT_3D_SIZE {n}" in out_txt
        data_rows = [ln for ln in out_txt.splitlines() if ln and not ln[0].isalpha()]
        assert len(data_rows) == n ** 3
        p = tmp_path / f"exact_{n}.cube"
        p.write_text(out_txt, encoding="utf-8")
        parsed, _, _ = parse_cube(p)
        assert parsed.shape == (n, n, n, 3)


def test_tetrahedral_g_eq_b_tie_plane_monotonicity():
    g = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    rr, gg, bb = np.meshgrid(g, g, g, indexing="ij")
    lut = np.stack([rr, gg, bb], axis=-1)
    coords = np.array([
        [0.10, 0.55, 0.55],
        [0.25, 0.75, 0.75],
        [0.00, 0.625, 0.625],
        [0.375, 0.875, 0.875],
    ], dtype=np.float32)
    out = eval_tetrahedral(lut, coords, extrapolate=False)
    assert np.max(np.abs(out - coords)) < 1e-6


def test_feature_revisions_and_zone_tint_slots():
    sh = C1LinearToeShaper(-12.0, 4.0, -10.5)
    img = np.full((64, 64, 3), [0.15, 0.35, 0.15], dtype=np.float32)
    sal = np.zeros((64, 64), dtype=np.float32)
    _, st_v1 = prepare_model_inputs(img, sal, sh, feature_rev=FEATURE_REV_LEGACY)
    _, st_v2 = prepare_model_inputs(img, sal, sh, feature_rev=FEATURE_REV_TINT)
    assert np.allclose(st_v1[187:192], 0.0)
    assert st_v2[191] > 0.05


def test_fusion_v2_monotone_and_onnx(tmp_path):
    rng = np.random.default_rng(23)
    w = _dummy_weights(seed=23)
    w["fus_2_ln_g"] = np.ones(256, dtype=np.float32)
    w["fus_2_ln_b"] = np.zeros(256, dtype=np.float32)
    w["fus_skip_w"] = rng.normal(0, 0.02, (256, 384)).astype(np.float32)
    assert is_fusion_v2(w)

    eng = NumpyIrisEngine(w)
    assert eng.fusion_v2 and eng.feature_rev == 2
    sh = C1LinearToeShaper(-12.0, 4.0, -10.5)
    src = srgb_to_lin(np.full((64, 64, 3), [0.75, 0.55, 0.42], dtype=np.float32))
    ref = srgb_to_lin(np.full((64, 64, 3), [0.22, 0.48, 0.36], dtype=np.float32))
    res = eng.bake_lut(src, ref, src_saliency=spatial_saliency_map(src), shaper=sh, target_n=17)
    assert _mono_violations(res["lut"]) == 0

    clamped = monotone_clamp_lut(np.array([[[[0.5, 0.2, 0.3], [0.5, 0.2, 0.1]]]], dtype=np.float32))
    assert _mono_violations(clamped) == 0

    ox = export_onnx_model(w, tmp_path / "iris_v2_test.onnx")
    assert ox.is_file() and ox.stat().st_size > 1000


def test_packed_public_web_models_integrity():
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "web" / "public" / "models"
    ex_dir = root / "web" / "public" / "examples"

    for key, src_name, ref_name in (
        ("iris-cinema-base", "portrait.jpg", "ref_verdant_greenhouse.jpg"),
        ("iris-illust-base", "illust.jpg", "ref_pastel_rooftop.jpg"),
    ):
        manifest = json.loads((models_dir / f"{key}.json").read_text(encoding="utf-8"))
        assert manifest["model_id"] == key
        assert "v00" not in manifest["model_id"]
        assert len(manifest["tensors"]) == 29
        for tname in manifest["tensors"]:
            low = tname.lower()
            assert "hr" not in low and "bg" not in low and "lock" not in low
        raw = (models_dir / manifest["bin_file"]).read_bytes()
        weights = {}
        for name, meta in manifest["tensors"].items():
            off, length = int(meta["offset"]), int(meta["length"])
            shape = tuple(int(d) for d in meta["shape"])
            weights[name] = np.frombuffer(raw[off : off + length], dtype=np.float16).reshape(shape).astype(np.float32)
        eng = NumpyIrisEngine(weights)
        assert eng.fusion_v2 is True
        sh_cfg = manifest["shaper"]
        sh = C1LinearToeShaper(float(sh_cfg["ev_min"]), float(sh_cfg["ev_max"]), float(sh_cfg["toe_ev"]))
        src = srgb_to_lin(np.asarray(Image.open(ex_dir / src_name).convert("RGB"), dtype=np.float32) / 255.0)
        ref = srgb_to_lin(np.asarray(Image.open(ex_dir / ref_name).convert("RGB"), dtype=np.float32) / 255.0)
        res = eng.bake_lut(src, ref, shaper=sh, target_n=17)
        assert _mono_violations(res["lut"]) == 0
