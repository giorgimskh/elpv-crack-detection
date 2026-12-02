"""
Draws docs/images/examples.png, the picture at the top of the README:
four of the bundled sample cells (two defective, two healthy; mono and poly),
each as the EL image and as the crack-detect overlay.

    python make_readme_figure.py

Needs matplotlib. Uses only data/elpv_samples.npz and the bundled model.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from elpv_crack import Detector
from elpv_crack.viz import overlay_image

ROOT = Path(__file__).resolve().parent.parent
CELLS = [1, 4, 5, 9]          # indices in elpv_samples.npz: mono/poly defective, mono/poly healthy


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    z = np.load(ROOT / "data" / "elpv_samples.npz")
    detector = Detector()
    fig, ax = plt.subplots(2, len(CELLS), figsize=(10, 5.3), dpi=100)
    for k, i in enumerate(CELLS):
        cell_type = str(z["types"][i])
        result = detector.check(z["images"][i], cell_type)
        ax[0, k].imshow(z["images"][i], cmap="gray", vmin=0, vmax=255)
        ax[1, k].imshow(overlay_image(result, scale=1, frame=6))
        verdict = "DEFECTIVE" if result.defective else "OK"
        ax[0, k].set_title(f"{cell_type} cell", fontsize=11, color="#333")
        ax[1, k].set_title(f"{verdict}  (p = {result.score:.2f})", fontsize=11, fontweight="bold",
                           color="#c62828" if result.defective else "#1b7f5a")
        for a in ax[:, k]:
            a.axis("off")
    fig.text(0.008, 0.72, "EL image", rotation=90, va="center", fontsize=11, color="#555")
    fig.text(0.008, 0.27, "crack-detect", rotation=90, va="center", fontsize=11, color="#555")
    fig.tight_layout(rect=(0.02, 0, 1, 1), h_pad=1.2)
    out = ROOT / "docs" / "images" / "examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
