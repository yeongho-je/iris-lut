"""Pure-NumPy inference engine & zero-dependency ONNX opset-17 exporter for `IrisColorNet`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from iris_lut.features import FEATURE_REV_LEGACY, FEATURE_REV_TINT, PROXY_SIZE, STATS_DIM
from iris_lut.lut_math import C1LinearToeShaper, monotone_clamp_lut, resample_lut_3d
from iris_lut.onnx_proto import FLOAT, INT64, model_proto, node_proto, value_info_proto

SPLINE_KNOTS = 33
SPLINE_SEGMENTS = 32
N_BASIS = 16
MODEL_GRID = 17
LEGACY_ARCH_SCALES = (0.12, 0.35, 0.35, 0.25)  # (lift_s, gain_s, bw_s, mat_s)
V2_ARCH_SCALES = (0.22, 0.55, 0.50, 0.35)
FUSION_V2_ARCH_SCALES = (0.24, 0.60, 0.65, 0.45)
LN_EPS = 1e-5
FUSION_V2_KEYS = ("fus_2_ln_g", "fus_skip_w")


def is_fusion_v2(weights: dict[str, Any]) -> bool:
    """True when weights use Fusion v2 (SiLU + LayerNorm on `fus_2` + residual linear skip)."""
    return all(k in weights for k in FUSION_V2_KEYS)


def feature_rev_for(weights: dict[str, Any]) -> int:
    """240D feature revision required by the given checkpoint weights."""
    return FEATURE_REV_TINT if is_fusion_v2(weights) else FEATURE_REV_LEGACY


def _normalize_weights(weights: dict[str, Any]) -> dict[str, np.ndarray]:
    """Keep single-LUT weights and normalize optional legacy head prefixes."""
    w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
    for prefix in ("head_sp", "head_bw", "head_mt"):
        for suffix in ("w", "b"):
            dst = f"{prefix}_{suffix}"
            src = f"{prefix}_bg_{suffix}"
            if dst not in w and src in w:
                w[dst] = w[src]
    return w


def make_cumsum_matrix() -> np.ndarray:
    """(32, 33) matrix mapping segment deltas -> [0, c_1, ..., c_32] monotonic knots."""
    m = np.zeros((SPLINE_SEGMENTS, SPLINE_KNOTS), dtype=np.float32)
    for i in range(SPLINE_SEGMENTS):
        for j in range(i + 1, SPLINE_KNOTS):
            m[i, j] = 1.0
    return m


def make_even_sample_matrix() -> np.ndarray:
    """(33, 17) matrix extracting even knots 0, 2, ..., 32."""
    m = np.zeros((SPLINE_KNOTS, MODEL_GRID), dtype=np.float32)
    for j in range(MODEL_GRID):
        m[2 * j, j] = 1.0
    return m


def make_spline_sample_matrix(model_grid: int) -> np.ndarray:
    """(33, G) matrix sampling/interpolating 33-knot spline onto model_grid."""
    g = int(model_grid)
    if g == SPLINE_KNOTS:
        return np.eye(SPLINE_KNOTS, dtype=np.float32)
    if g == MODEL_GRID:
        return make_even_sample_matrix()
    m = np.zeros((SPLINE_KNOTS, g), dtype=np.float32)
    pos = np.linspace(0.0, float(SPLINE_KNOTS - 1), g, dtype=np.float32)
    for j, p in enumerate(pos):
        i0 = min(int(np.floor(p)), SPLINE_KNOTS - 2)
        f = float(p - i0)
        m[i0, j] = 1.0 - f
        m[i0 + 1, j] = f
    return m


def resolve_arch_scales(weights: dict[str, np.ndarray]) -> tuple[float, float, float, float]:
    raw = weights.get("arch_scales")
    if raw is None:
        return LEGACY_ARCH_SCALES
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size < 4:
        return LEGACY_ARCH_SCALES
    return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -30.0, 20.0))))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _silu(x: np.ndarray) -> np.ndarray:
    """SiLU(x) = x * sigmoid(x): matches PyTorch, ONNX (Sigmoid + Mul), and Browser JS."""
    return x * _sigmoid(x)


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True)
    return (diff / np.sqrt(var + LN_EPS)) * gamma + beta


def _conv2d_s2_p1(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Exact Conv2d(k=3, stride=2, pad=1) in NCHW layout."""
    b, c_in, h, w = x.shape
    c_out, _, kh, kw = weight.shape
    h_out = (h + 2 - kh) // 2 + 1
    w_out = (w + 2 - kw) // 2 + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    cols = np.empty((b, c_in, kh, kw, h_out, w_out), dtype=np.float32)
    for ky in range(kh):
        for kx in range(kw):
            cols[:, :, ky, kx, :, :] = x_pad[:, :, ky : ky + h_out * 2 : 2, kx : kx + w_out * 2 : 2]
    cols_2d = cols.transpose(0, 4, 5, 1, 2, 3).reshape(b * h_out * w_out, c_in * kh * kw)
    w_2d = weight.reshape(c_out, c_in * kh * kw)
    out = (cols_2d @ w_2d.T) + bias[None, :]
    return out.reshape(b, h_out, w_out, c_out).transpose(0, 3, 1, 2).astype(np.float32)


def _avg_pool_8x8(m: np.ndarray) -> np.ndarray:
    b, c, h, w = m.shape
    return m.reshape(b, c, h // 8, 8, w // 8, 8).mean(axis=(3, 5)).astype(np.float32)


class NumpyIrisEngine:
    """Fast CPU runtime for IRIS 3D LUT synthesis without PyTorch or ONNXRuntime dependency."""

    def __init__(self, weights: dict[str, np.ndarray], meta: dict[str, Any] | None = None):
        self.w = _normalize_weights(weights)
        self.meta = dict(meta or {})
        self.n_basis = int(self.w["basis_bank"].shape[0])
        self.model_grid = int(self.w["basis_bank"].shape[1])
        self.lift_s, self.gain_s, self.bw_s, self.mat_s = resolve_arch_scales(self.w)
        self.fusion_v2 = is_fusion_v2(self.w)
        self.feature_rev = feature_rev_for(self.w)
        self._act = _silu if self.fusion_v2 else _relu
        self.cumsum_m = make_cumsum_matrix()
        self.even_m = make_spline_sample_matrix(self.model_grid)

    @classmethod
    def from_npz(cls, path: Path) -> NumpyIrisEngine:
        with np.load(path, allow_pickle=False) as zf:
            weights = {k: zf[k] for k in zf.files}
        return cls(weights)

    def _encode_image_branch(self, img: np.ndarray, stats: np.ndarray) -> np.ndarray:
        c1 = _relu(_conv2d_s2_p1(img, self.w["stem_c1_w"], self.w["stem_c1_b"]))
        c2 = _relu(_conv2d_s2_p1(c1, self.w["stem_c2_w"], self.w["stem_c2_b"]))
        c3 = _relu(_conv2d_s2_p1(c2, self.w["stem_c3_w"], self.w["stem_c3_b"]))
        s8 = _avg_pool_8x8(img[:, 3:4, :, :])
        outer_w = 1.0 - s8
        f_outer = (c3 * outer_w).sum(axis=(2, 3)) / (outer_w.sum(axis=(2, 3)) + 1e-4)
        f_center = (c3 * s8).sum(axis=(2, 3)) / (s8.sum(axis=(2, 3)) + 1e-4)
        u = np.concatenate([f_outer, f_center, stats], axis=-1)
        z = u @ self.w["enc_fc_w"].T + self.w["enc_fc_b"]
        return self._act(_layer_norm(z, self.w["enc_ln_g"], self.w["enc_ln_b"])).astype(np.float32)

    def fuse(self, z_src: np.ndarray, z_ref: np.ndarray) -> np.ndarray:
        """Fusion hidden state `h [B, 256]` (v1: ReLU; v2: SiLU + LayerNorm + residual skip)."""
        joint = np.concatenate([z_src, z_ref, z_ref - z_src, z_src * z_ref], axis=-1)
        h1 = self._act(_layer_norm(joint @ self.w["fus_1_w"].T + self.w["fus_1_b"],
                                   self.w["fus_ln_g"], self.w["fus_ln_b"]))
        f2 = h1 @ self.w["fus_2_w"].T + self.w["fus_2_b"]
        if not self.fusion_v2:
            return _relu(f2).astype(np.float32)
        h = _silu(_layer_norm(f2, self.w["fus_2_ln_g"], self.w["fus_2_ln_b"])) + h1 @ self.w["fus_skip_w"].T
        return h.astype(np.float32)

    def _decode_spline(self, raw: np.ndarray) -> np.ndarray:
        b = raw.shape[0]
        r3 = raw.reshape(b, 3, SPLINE_SEGMENTS + 2)
        deltas = _softplus(r3[:, :, :SPLINE_SEGMENTS]) + 0.02
        cum = deltas @ self.cumsum_m  # [B, 3, 33]
        norm = cum / (cum[:, :, -1:] + 1e-6)
        lift = self.lift_s * np.tanh(r3[:, :, SPLINE_SEGMENTS : SPLINE_SEGMENTS + 1])
        gain = 1.0 + self.gain_s * np.tanh(r3[:, :, SPLINE_SEGMENTS + 1 : SPLINE_SEGMENTS + 2])
        return (lift + gain * norm).astype(np.float32)

    def _compose_lut(self, spline: np.ndarray, basis_w: np.ndarray, mat: np.ndarray) -> np.ndarray:
        b = spline.shape[0]
        g = self.model_grid
        sp_g = spline @ self.even_m  # [B, 3, G]
        sr = np.broadcast_to(sp_g[:, 0, :, None, None], (b, g, g, g))
        sg = np.broadcast_to(sp_g[:, 1, None, :, None], (b, g, g, g))
        sb = np.broadcast_to(sp_g[:, 2, None, None, :], (b, g, g, g))
        curved = np.stack([sr, sg, sb], axis=-1).reshape(b, g ** 3, 3)
        mixed = np.einsum("bnc,bdc->bnd", curved, mat)
        bank_flat = self.w["basis_bank"].reshape(self.n_basis, g ** 3 * 3)
        residual = (basis_w @ bank_flat).reshape(b, g ** 3, 3)
        return (mixed + residual).reshape(b, g, g, g, 3).astype(np.float32)

    def forward(
        self,
        src_img: np.ndarray,
        src_stats: np.ndarray,
        ref_img: np.ndarray,
        ref_stats: np.ndarray,
    ) -> dict[str, np.ndarray]:
        z_src = self._encode_image_branch(src_img, src_stats)
        z_ref = self._encode_image_branch(ref_img, ref_stats)
        h = self.fuse(z_src, z_ref)

        spline = self._decode_spline(h @ self.w["head_sp_w"].T + self.w["head_sp_b"])
        basis_w = self.bw_s * np.tanh(h @ self.w["head_bw_w"].T + self.w["head_bw_b"])

        eye3 = np.eye(3, dtype=np.float32)[None, :, :]
        mat = eye3 + self.mat_s * np.tanh(h @ self.w["head_mt_w"].T + self.w["head_mt_b"]).reshape(-1, 3, 3)
        optical = _sigmoid(z_ref @ self.w["head_opt_w"].T + self.w["head_opt_b"])

        lut = self._compose_lut(spline, basis_w, mat)
        return {
            "spline": spline,
            "basis_w": basis_w,
            "mat": mat,
            "optical": optical,
            "lut": lut,
        }

    def bake_lut(
        self,
        src_lin: np.ndarray,
        ref_lin: np.ndarray,
        *,
        src_saliency: np.ndarray | None = None,
        ref_saliency: np.ndarray | None = None,
        shaper: C1LinearToeShaper | None = None,
        target_n: int = 33,
    ) -> dict[str, Any]:
        from iris_lut.features import prepare_model_inputs

        sh = shaper or C1LinearToeShaper()
        s_img, s_st = prepare_model_inputs(src_lin, src_saliency, sh, feature_rev=self.feature_rev)
        r_img, r_st = prepare_model_inputs(ref_lin, ref_saliency, sh, feature_rev=self.feature_rev)
        pred = self.forward(s_img[None], s_st[None], r_img[None], r_st[None])
        lut = resample_lut_3d(pred["lut"][0], target_n, method="tetra")
        if self.fusion_v2:
            lut = monotone_clamp_lut(lut)
        return {
            "lut": lut,
            "optical": pred["optical"][0],
            "spline": pred["spline"][0],
            "basis_w": pred["basis_w"][0],
            "mat": pred["mat"][0],
        }


def export_onnx_model(weights: dict[str, np.ndarray], out_path: Path) -> Path:
    """Serialize IRIS weights into a standard ONNX opset-17 graph without the `onnx` package."""
    w = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in _normalize_weights(weights).items()}
    n_basis = int(w["basis_bank"].shape[0])
    model_grid = int(w["basis_bank"].shape[1])
    lift_s, gain_s, bw_s, mat_s = resolve_arch_scales(w)
    fusion_v2 = is_fusion_v2(w)
    keep_inits = (
        "stem_c1_w", "stem_c1_b", "stem_c2_w", "stem_c2_b", "stem_c3_w", "stem_c3_b",
        "enc_fc_b", "enc_ln_g", "enc_ln_b",
        "fus_1_b", "fus_ln_g", "fus_ln_b", "fus_2_b",
        "head_sp_b", "head_bw_b", "head_mt_b", "head_opt_b",
    )
    inits_map: dict[str, np.ndarray] = {k: w[k] for k in keep_inits if k in w}
    if fusion_v2:
        for k in ("fus_2_ln_g", "fus_2_ln_b"):
            inits_map[k] = w[k]

    nodes: list[bytes] = []
    cid = 0

    def add_init(name: str, arr: np.ndarray) -> str:
        if name not in inits_map:
            inits_map[name] = np.ascontiguousarray(arr)
        return name

    def const_f(val: float | list[float], suffix: str) -> str:
        nonlocal cid
        cid += 1
        return add_init(f"_c_{suffix}_{cid}", np.asarray(val, dtype=np.float32))

    def const_i64(val: list[int], suffix: str) -> str:
        nonlocal cid
        cid += 1
        return add_init(f"_i_{suffix}_{cid}", np.asarray(val, dtype=np.int64))

    def linear(inp: str, w_name: str, b_name: str, tag: str) -> str:
        w_t = add_init(f"{w_name}_T", w[w_name].T)
        mm = f"{tag}_mm"
        out = f"{tag}_out"
        nodes.append(node_proto("MatMul", [inp, w_t], [mm]))
        nodes.append(node_proto("Add", [mm, b_name], [out]))
        return out

    def layernorm(inp: str, g_name: str, b_name: str, tag: str) -> str:
        eps = const_f(LN_EPS, f"{tag}_eps")
        mean = f"{tag}_mean"
        diff = f"{tag}_diff"
        sq = f"{tag}_sq"
        var = f"{tag}_var"
        ve = f"{tag}_ve"
        std = f"{tag}_std"
        norm = f"{tag}_norm"
        sc = f"{tag}_sc"
        out = f"{tag}_ln"
        nodes.append(node_proto("ReduceMean", [inp], [mean], axes=[-1], keepdims=1))
        nodes.append(node_proto("Sub", [inp, mean], [diff]))
        nodes.append(node_proto("Mul", [diff, diff], [sq]))
        nodes.append(node_proto("ReduceMean", [sq], [var], axes=[-1], keepdims=1))
        nodes.append(node_proto("Add", [var, eps], [ve]))
        nodes.append(node_proto("Sqrt", [ve], [std]))
        nodes.append(node_proto("Div", [diff, std], [norm]))
        nodes.append(node_proto("Mul", [norm, g_name], [sc]))
        nodes.append(node_proto("Add", [sc, b_name], [out]))
        return out

    def act(inp: str, out: str) -> str:
        if fusion_v2:
            sg = f"{out}_sg"
            nodes.append(node_proto("Sigmoid", [inp], [sg]))
            nodes.append(node_proto("Mul", [inp, sg], [out]))
        else:
            nodes.append(node_proto("Relu", [inp], [out]))
        return out

    cumsum_name = add_init("_cumsum_m", make_cumsum_matrix())
    even_name = add_init("_even_m", make_spline_sample_matrix(model_grid))
    bank_flat_name = add_init("_bank_flat", w["basis_bank"].reshape(n_basis, model_grid ** 3 * 3))
    eye3_name = add_init("_eye3", np.eye(3, dtype=np.float32).reshape(1, 3, 3))

    def encode_branch(img_in: str, st_in: str, tag: str) -> str:
        c1, r1 = f"{tag}_c1", f"{tag}_r1"
        c2, r2 = f"{tag}_c2", f"{tag}_r2"
        c3, r3 = f"{tag}_c3", f"{tag}_r3"
        nodes.append(node_proto("Conv", [img_in, "stem_c1_w", "stem_c1_b"], [c1],
                                kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
        nodes.append(node_proto("Relu", [c1], [r1]))
        nodes.append(node_proto("Conv", [r1, "stem_c2_w", "stem_c2_b"], [c2],
                                kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
        nodes.append(node_proto("Relu", [c2], [r2]))
        nodes.append(node_proto("Conv", [r2, "stem_c3_w", "stem_c3_b"], [c3],
                                kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
        nodes.append(node_proto("Relu", [c3], [r3]))

        s_slice, s8 = f"{tag}_sslice", f"{tag}_s8"
        nodes.append(node_proto("Slice", [img_in, const_i64([3], f"{tag}_s0"),
                                          const_i64([4], f"{tag}_s1"),
                                          const_i64([1], f"{tag}_sax")], [s_slice]))
        nodes.append(node_proto("AveragePool", [s_slice], [s8], kernel_shape=[8, 8], strides=[8, 8]))

        one = const_f(1.0, f"{tag}_one")
        eps = const_f(1e-4, f"{tag}_peps")
        outer_w = f"{tag}_outerw"
        nodes.append(node_proto("Sub", [one, s8], [outer_w]))

        hw_axes = const_i64([2, 3], f"{tag}_hw")
        out_num, out_sum, out_den, f_out = f"{tag}_onum", f"{tag}_osum", f"{tag}_oden", f"{tag}_fout"
        nodes.append(node_proto("Mul", [r3, outer_w], [f"{tag}_omul"]))
        nodes.append(node_proto("ReduceSum", [f"{tag}_omul", hw_axes], [out_num], keepdims=0))
        nodes.append(node_proto("ReduceSum", [outer_w, hw_axes], [out_sum], keepdims=0))
        nodes.append(node_proto("Add", [out_sum, eps], [out_den]))
        nodes.append(node_proto("Div", [out_num, out_den], [f_out]))

        ctr_num, ctr_sum, ctr_den, f_ctr = f"{tag}_cnum", f"{tag}_csum", f"{tag}_cden", f"{tag}_fctr"
        nodes.append(node_proto("Mul", [r3, s8], [f"{tag}_cmul"]))
        nodes.append(node_proto("ReduceSum", [f"{tag}_cmul", hw_axes], [ctr_num], keepdims=0))
        nodes.append(node_proto("ReduceSum", [s8, hw_axes], [ctr_sum], keepdims=0))
        nodes.append(node_proto("Add", [ctr_sum, eps], [ctr_den]))
        nodes.append(node_proto("Div", [ctr_num, ctr_den], [f_ctr]))

        u = f"{tag}_u"
        nodes.append(node_proto("Concat", [f_out, f_ctr, st_in], [u], axis=-1))
        fc = linear(u, "enc_fc_w", "enc_fc_b", f"{tag}_enc")
        ln = layernorm(fc, "enc_ln_g", "enc_ln_b", f"{tag}_eln")
        return act(ln, f"{tag}_z")

    z_src = encode_branch("src_img", "src_stats", "src")
    z_ref = encode_branch("ref_img", "ref_stats", "ref")

    diff_z, prod_z, joint = "joint_diff", "joint_prod", "joint_cat"
    nodes.append(node_proto("Sub", [z_ref, z_src], [diff_z]))
    nodes.append(node_proto("Mul", [z_src, z_ref], [prod_z]))
    nodes.append(node_proto("Concat", [z_src, z_ref, diff_z, prod_z], [joint], axis=-1))

    f1 = linear(joint, "fus_1_w", "fus_1_b", "fus1")
    f1_ln = layernorm(f1, "fus_ln_g", "fus_ln_b", "fus1ln")
    h1 = act(f1_ln, "h1")
    f2 = linear(h1, "fus_2_w", "fus_2_b", "fus2")
    h = "h"
    if fusion_v2:
        f2_ln = layernorm(f2, "fus_2_ln_g", "fus_2_ln_b", "fus2ln")
        f2_act = act(f2_ln, "fus2_act")
        skip_t = add_init("fus_skip_w_T", w["fus_skip_w"].T)
        nodes.append(node_proto("MatMul", [h1, skip_t], ["fus_skip_mm"]))
        nodes.append(node_proto("Add", [f2_act, "fus_skip_mm"], [h]))
    else:
        nodes.append(node_proto("Relu", [f2], [h]))

    sp_raw = linear(h, "head_sp_w", "head_sp_b", "sp")
    r3 = "sp_r3"
    nodes.append(node_proto("Reshape", [sp_raw, const_i64([-1, 3, SPLINE_SEGMENTS + 2], "sp_sh")], [r3]))
    ax2 = const_i64([2], "sp_ax2")
    nodes.append(node_proto("Slice", [r3, const_i64([0], "sp_s0"), const_i64([SPLINE_SEGMENTS], "sp_e0"), ax2], ["sp_rawd"]))
    nodes.append(node_proto("Slice", [r3, const_i64([SPLINE_SEGMENTS], "sp_s1"), const_i64([SPLINE_SEGMENTS + 1], "sp_e1"), ax2], ["sp_rawl"]))
    nodes.append(node_proto("Slice", [r3, const_i64([SPLINE_SEGMENTS + 1], "sp_s2"), const_i64([SPLINE_SEGMENTS + 2], "sp_e2"), ax2], ["sp_rawg"]))

    nodes.append(node_proto("Softplus", ["sp_rawd"], ["sp_sp"]))
    nodes.append(node_proto("Add", ["sp_sp", const_f(0.02, "sp_dmin")], ["sp_deltas"]))
    nodes.append(node_proto("MatMul", ["sp_deltas", cumsum_name], ["sp_cum"]))
    nodes.append(node_proto("Slice", ["sp_cum", const_i64([SPLINE_SEGMENTS], "sp_ls"), const_i64([SPLINE_KNOTS], "sp_le"), ax2], ["sp_last"]))
    nodes.append(node_proto("Add", ["sp_last", const_f(1e-6, "sp_ceps")], ["sp_den"]))
    nodes.append(node_proto("Div", ["sp_cum", "sp_den"], ["sp_norm"]))

    nodes.append(node_proto("Tanh", ["sp_rawl"], ["sp_lt"]))
    nodes.append(node_proto("Mul", ["sp_lt", const_f(lift_s, "sp_lsc")], ["sp_lift"]))
    nodes.append(node_proto("Tanh", ["sp_rawg"], ["sp_gt"]))
    nodes.append(node_proto("Mul", ["sp_gt", const_f(gain_s, "sp_gmul")], ["sp_gsc"]))
    nodes.append(node_proto("Add", [const_f(1.0, "sp_g1"), "sp_gsc"], ["sp_gain"]))
    nodes.append(node_proto("Mul", ["sp_norm", "sp_gain"], ["sp_scaled"]))
    nodes.append(node_proto("Add", ["sp_lift", "sp_scaled"], ["spline"]))

    bw_lin = linear(h, "head_bw_w", "head_bw_b", "bw")
    nodes.append(node_proto("Tanh", [bw_lin], ["bw_th"]))
    nodes.append(node_proto("Mul", ["bw_th", const_f(bw_s, "bw_sc")], ["basis_w"]))

    mt_lin = linear(h, "head_mt_w", "head_mt_b", "mt")
    nodes.append(node_proto("Tanh", [mt_lin], ["mt_th"]))
    nodes.append(node_proto("Mul", ["mt_th", const_f(mat_s, "mt_msc")], ["mt_sc"]))
    nodes.append(node_proto("Reshape", ["mt_sc", const_i64([-1, 3, 3], "mt_msh")], ["mt_r33"]))
    nodes.append(node_proto("Add", [eye3_name, "mt_r33"], ["mat"]))

    opt_lin = linear(z_ref, "head_opt_w", "head_opt_b", "opt")
    nodes.append(node_proto("Sigmoid", [opt_lin], ["optical"]))

    nodes.append(node_proto("MatMul", ["spline", even_name], ["lut_sp"]))
    ax1 = const_i64([1], "lut_ax1")
    nodes.append(node_proto("Slice", ["lut_sp", const_i64([0], "lut_s0"), const_i64([1], "lut_e0"), ax1], ["lut_sr0"]))
    nodes.append(node_proto("Slice", ["lut_sp", const_i64([1], "lut_s1"), const_i64([2], "lut_e1"), ax1], ["lut_sg0"]))
    nodes.append(node_proto("Slice", ["lut_sp", const_i64([2], "lut_s2"), const_i64([3], "lut_e2"), ax1], ["lut_sb0"]))
    nodes.append(node_proto("Reshape", ["lut_sr0", const_i64([-1, model_grid, 1, 1, 1], "lut_rsh")], ["lut_srr"]))
    nodes.append(node_proto("Reshape", ["lut_sg0", const_i64([-1, 1, model_grid, 1, 1], "lut_gsh")], ["lut_sgr"]))
    nodes.append(node_proto("Reshape", ["lut_sb0", const_i64([-1, 1, 1, model_grid, 1], "lut_bsh")], ["lut_sbr"]))

    zero_grid = add_init("_lut_zgrid", np.zeros((1, model_grid, model_grid, model_grid, 1), dtype=np.float32))
    nodes.append(node_proto("Add", ["lut_srr", zero_grid], ["lut_srb"]))
    nodes.append(node_proto("Add", ["lut_sgr", zero_grid], ["lut_sgb"]))
    nodes.append(node_proto("Add", ["lut_sbr", zero_grid], ["lut_sbb"]))
    nodes.append(node_proto("Concat", ["lut_srb", "lut_sgb", "lut_sbb"], ["lut_cat3"], axis=-1))
    nodes.append(node_proto("Reshape", ["lut_cat3", const_i64([-1, model_grid ** 3, 3], "lut_cflat")], ["lut_curved"]))
    nodes.append(node_proto("Transpose", ["mat"], ["lut_matt"], perm=[0, 2, 1]))
    nodes.append(node_proto("MatMul", ["lut_curved", "lut_matt"], ["lut_mixed"]))
    nodes.append(node_proto("MatMul", ["basis_w", bank_flat_name], ["lut_resflat"]))
    nodes.append(node_proto("Reshape", ["lut_resflat", const_i64([-1, model_grid ** 3, 3], "lut_rflat")], ["lut_res"]))
    nodes.append(node_proto("Add", ["lut_mixed", "lut_res"], ["lut_flat"]))
    nodes.append(node_proto("Reshape", ["lut_flat", const_i64([-1, model_grid, model_grid, model_grid, 3], "lut_lsh")], ["lut"]))

    inputs = [
        value_info_proto("src_img", FLOAT, ["B", 4, PROXY_SIZE, PROXY_SIZE]),
        value_info_proto("src_stats", FLOAT, ["B", STATS_DIM]),
        value_info_proto("ref_img", FLOAT, ["B", 4, PROXY_SIZE, PROXY_SIZE]),
        value_info_proto("ref_stats", FLOAT, ["B", STATS_DIM]),
    ]
    outputs = [
        value_info_proto("spline", FLOAT, ["B", 3, SPLINE_KNOTS]),
        value_info_proto("basis_w", FLOAT, ["B", n_basis]),
        value_info_proto("mat", FLOAT, ["B", 3, 3]),
        value_info_proto("optical", FLOAT, ["B", 3]),
        value_info_proto("lut", FLOAT, ["B", model_grid, model_grid, model_grid, 3]),
    ]

    payload = model_proto("IrisColorNet", inputs=inputs, outputs=outputs, nodes=nodes, initializers=inits_map.items())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)
    return out_path
