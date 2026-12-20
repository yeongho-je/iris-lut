"""Pack trained FP16 numpy model archives into single-LUT browser-ready flat binary + JSON manifests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# Explicit allowlist of tensors used by the single-LUT synthesis runtime.
KEEP_MAP: list[tuple[str, str]] = [
    ("stem_c1_w", "stem_c1_w"),
    ("stem_c1_b", "stem_c1_b"),
    ("stem_c2_w", "stem_c2_w"),
    ("stem_c2_b", "stem_c2_b"),
    ("stem_c3_w", "stem_c3_w"),
    ("stem_c3_b", "stem_c3_b"),
    ("enc_fc_w", "enc_fc_w"),
    ("enc_fc_b", "enc_fc_b"),
    ("enc_ln_g", "enc_ln_g"),
    ("enc_ln_b", "enc_ln_b"),
    ("fus_1_w", "fus_1_w"),
    ("fus_1_b", "fus_1_b"),
    ("fus_ln_g", "fus_ln_g"),
    ("fus_ln_b", "fus_ln_b"),
    ("fus_2_w", "fus_2_w"),
    ("fus_2_b", "fus_2_b"),
    ("fus_2_ln_g", "fus_2_ln_g"),
    ("fus_2_ln_b", "fus_2_ln_b"),
    ("fus_skip_w", "fus_skip_w"),
    ("head_sp_bg_w", "head_sp_w"),
    ("head_sp_bg_b", "head_sp_b"),
    ("head_bw_bg_w", "head_bw_w"),
    ("head_bw_bg_b", "head_bw_b"),
    ("head_mt_bg_w", "head_mt_w"),
    ("head_mt_bg_b", "head_mt_b"),
    ("head_opt_w", "head_opt_w"),
    ("head_opt_b", "head_opt_b"),
    ("basis_bank", "basis_bank"),
    ("arch_scales", "arch_scales"),
]


def pack_model(npz_path: Path, metrics_path: Path, out_dir: Path, model_key: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{model_key}.fp16.bin"
    meta_path = out_dir / f"{model_key}.json"

    tensors: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    with np.load(npz_path, allow_pickle=False) as zf:
        available = set(zf.files)
        for src_name, dst_name in KEEP_MAP:
            pick = dst_name if dst_name in available else (src_name if src_name in available else None)
            if pick is None:
                continue
            arr = np.ascontiguousarray(zf[pick].astype(np.float16))
            raw = arr.tobytes()
            tensors[dst_name] = {
                "shape": [int(d) for d in arr.shape],
                "dtype": "float16",
                "offset": offset,
                "length": len(raw),
                "count": int(arr.size),
            }
            chunks.append(raw)
            offset += len(raw)

    bin_path.write_bytes(b"".join(chunks))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    summary = {
        "model_id": model_key,
        "domain": metrics.get("domain", "cinema"),
        "shaper": metrics.get("shaper", {"ev_min": -12.0, "ev_max": 4.0, "toe_ev": -10.5}),
        "model_grid": int(metrics.get("model_grid", 33)),
        "n_basis": int(metrics.get("n_basis", 48)),
        "best_holdout_de": metrics.get("best_holdout_de"),
        "baseline_holdout_de": metrics.get("baseline_holdout_de"),
        "byte_length": offset,
        "bin_file": f"{model_key}.fp16.bin",
        "tensors": tensors,
    }
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Packed {model_key}: {offset / 1048576:.2f} MB ({len(tensors)} tensors)")


def main() -> None:
    if len(sys.argv) != 5:
        print("Usage: pack_web_model.py <weights_fp16.npz> <eval_metrics.json> <out_dir> <model_key>")
        raise SystemExit(1)
    pack_model(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])


if __name__ == "__main__":
    main()
