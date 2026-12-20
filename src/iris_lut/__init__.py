"""IRIS — Neural 16/32-bit HDR AI Color Grading Engine."""

from iris_lut.engine import FUSION_V2_KEYS, NumpyIrisEngine, export_onnx_model, feature_rev_for, is_fusion_v2
from iris_lut.features import FEATURE_REV_LEGACY, FEATURE_REV_TINT, PROXY_SIZE, STATS_DIM, prepare_model_inputs, zone_tint_stats
from iris_lut.lut_math import (
    C1LinearToeShaper,
    apply_lut_pipeline,
    apply_tpdf_dither_u8,
    compose_lut_3d,
    derive_anchor_8bit_srgb,
    derive_anchor_16bit,
    eval_tetrahedral,
    eval_trilinear,
    format_cube,
    lin_to_oklab,
    lin_to_srgb,
    monotone_clamp_lut,
    oklab_to_lin,
    parse_cube,
    resample_lut_3d,
    spatial_saliency_map,
    srgb_to_lin,
)

__version__ = "2.0.0"

__all__ = [
    "C1LinearToeShaper",
    "FEATURE_REV_LEGACY",
    "FEATURE_REV_TINT",
    "FUSION_V2_KEYS",
    "NumpyIrisEngine",
    "PROXY_SIZE",
    "STATS_DIM",
    "__version__",
    "apply_lut_pipeline",
    "apply_tpdf_dither_u8",
    "compose_lut_3d",
    "derive_anchor_8bit_srgb",
    "derive_anchor_16bit",
    "eval_tetrahedral",
    "eval_trilinear",
    "export_onnx_model",
    "feature_rev_for",
    "format_cube",
    "is_fusion_v2",
    "lin_to_oklab",
    "lin_to_srgb",
    "monotone_clamp_lut",
    "oklab_to_lin",
    "parse_cube",
    "prepare_model_inputs",
    "resample_lut_3d",
    "spatial_saliency_map",
    "srgb_to_lin",
    "zone_tint_stats",
]
