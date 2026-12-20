"""Quickstart example: synthesize a 3D LUT (.cube) from a source and reference image with IRIS."""

from pathlib import Path

from iris_lut import C1LinearToeShaper, NumpyIrisEngine, format_cube, srgb_to_lin
import numpy as np


def main() -> None:
    # Load FP16 weights downloaded from GitHub Releases
    weights_path = Path("iris-cinema-base.fp16.npz")
    if not weights_path.is_file():
        print("Download iris-cinema-base.fp16.npz from GitHub Releases first.")
        return

    engine = NumpyIrisEngine.from_npz(weights_path)
    shaper = C1LinearToeShaper(ev_min=-12.0, ev_max=4.0, toe_ev=-10.5)

    # Synthetic demo frames (replace with real linear RGB arrays)
    src = srgb_to_lin(np.full((128, 128, 3), 0.45, dtype=np.float32))
    ref = srgb_to_lin(np.full((128, 128, 3), [0.62, 0.48, 0.36], dtype=np.float32))

    result = engine.bake_lut(src, ref, shaper=shaper, target_n=33)
    Path("iris_output.cube").write_text(format_cube(result["lut"], title="Iris_Grade"), encoding="utf-8")
    print(f"Saved 33^3 .cube LUT: iris_output.cube")


if __name__ == "__main__":
    main()
