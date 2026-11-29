"""
Check ONE solar cell and explain every step of the decision.

    cd code
    python detect.py 385                        # cell #385 of the ELPV dataset
    python detect.py --image my_cell.png --type mono

The cell goes through exactly the same pipeline as in run_all.py. Its two
features are turned into percentiles among the healthy TRAINING cells of the
same type, and the combined score is compared with the threshold chosen on
TRAIN. The reference values are read from results/tables/features_all_cells.npz
(written by run_all.py); if that file is missing they are recomputed (~20 s).
A figure of all stages is saved to detect_output/.
"""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import ROOT, TAB_DIR, SEED
from data import load_elpv, binary_labels
from pipeline import params, stage_mask, FEATURES, run_dataset
from busbar import bands_from_rows
from clustering import cluster_pixels, keep_elongated, crack_features, dark_area_fraction
from edges import log_response
from evaluate import ecdf, youden_threshold, train_test_masks, anomaly_scores, SCORE_FEATURES

OUT_DIR = ROOT / "detect_output"
REFERENCE_FILE = TAB_DIR / "features_all_cells.npz"
WIDTH = 62


@dataclass
class Cell:
    """The image to check and what we know about it."""
    raw: np.ndarray            # 300x300 uint8 grey values
    type: str                  # "mono" or "poly"
    name: str                  # for printing, e.g. "cell #385"
    index: int | None = None   # ELPV index, None for a user image
    label: float | None = None  # expert defect probability, None for a user image


@dataclass
class Reference:
    """Features of all ELPV cells plus the TRAIN split and the decision threshold."""
    features: dict
    y: np.ndarray              # True = defective
    types: np.ndarray
    train: np.ndarray
    threshold: float


# ------------------------------------------------------------------ input
def parse_args():
    """Command-line options: an ELPV index, or --image FILE with --type."""
    ap = argparse.ArgumentParser(
        description="Check one solar cell for cracks and explain each step of the decision.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n  python detect.py 385\n  python detect.py --image cell.png --type poly")
    ap.add_argument("cell", nargs="?", type=int, help="index of an ELPV cell (0-2623)")
    ap.add_argument("--image", help="path to your own cell image instead of an ELPV index")
    ap.add_argument("--type", choices=["mono", "poly"],
                    help="module type of --image (needed to compare with the right healthy cells)")
    ap.add_argument("--no-figure", action="store_true", help="do not save the stage figure")
    args = ap.parse_args()
    if (args.cell is None) == (args.image is None):
        ap.error("give either a cell index (e.g. 385) or --image FILE")
    if args.image and not args.type:
        ap.error("--image needs --type mono or --type poly")
    return args


def read_image(path):
    """Read an image file as a 300x300 uint8 grey-value array (like the ELPV cells)."""
    from skimage import io, color, transform
    img = io.imread(path)
    if img.ndim == 3:
        img = color.rgb2gray(img[..., :3])
    img = img.astype(float)
    if img.shape != (300, 300):
        img = transform.resize(img, (300, 300), anti_aliasing=True, preserve_range=True)
    img = (img - img.min()) / max(np.ptp(img), 1e-12) * 255
    return img.astype(np.uint8)


def load_cell(args):
    """The cell to check: from ELPV by index (with its expert label) or from an image file."""
    if args.image:
        return Cell(read_image(args.image), args.type, Path(args.image).name)
    images, proba, types = load_elpv()
    if not 0 <= args.cell < len(images):
        sys.exit(f"cell index must be between 0 and {len(images) - 1}")
    i = args.cell
    return Cell(images[i], types[i], f"cell #{i}", i, float(proba[i]))


def load_reference():
    """Same features, TRAIN split and threshold as experiment E3 of run_all.py."""
    if REFERENCE_FILE.exists():
        z = np.load(REFERENCE_FILE)
        F = {k: z[k] for k in FEATURES}
        proba, types, train = z["proba"], z["types"].astype(str), z["train"]
    else:
        print(f"  {REFERENCE_FILE.relative_to(ROOT)} not found -> computing "
              "the reference on all cells (about 20 s) ...")
        images, proba, types = load_elpv()
        F = run_dataset(images, params())
        train, _ = train_test_masks(proba, types, SEED)
    y, _ = binary_labels(proba)
    S = anomaly_scores(F, y, types, train)
    return Reference(F, y, types, train, youden_threshold(S["combined"][train], y[train]))


# ------------------------------------------------------------------ pipeline and score
def analyse(raw, p):
    """Run the pipeline step by step and keep every intermediate result."""
    filled, valid, mask, rows = stage_mask(raw, p)
    pts, clusters = cluster_pixels(mask, p["eps"], p["min_samples"], p["metric"],
                                   p["min_cluster_size"])
    cracks = keep_elongated(pts, clusters, p["min_elongation"])
    f = crack_features(pts, cracks, mask.shape)
    f["dark_area"] = dark_area_fraction(filled, valid, p["dark_alpha"])
    return dict(filled=filled, valid=valid, mask=mask, bands=bands_from_rows(rows),
                pts=pts, n_clusters=len(set(clusters[clusters >= 0])), cracks=cracks,
                features=f)


def percentiles(features, cell_type, ref):
    """Percentile of each score feature among the healthy TRAIN cells of the same type."""
    healthy = ref.train & ~ref.y & (ref.types == cell_type)
    pct = {k: float(ecdf(np.array([features[k]]), ref.features[k][healthy])[0])
           for k in SCORE_FEATURES}
    return pct, int(healthy.sum())


# ------------------------------------------------------------------ output
def print_steps(a, p, pct, n_healthy, cell_type, score, threshold):
    """Explain each pipeline step with its parameters and intermediate result."""
    f = a["features"]
    fill = "interpolation" if p["fill_method"] == "linear" else "spline"
    bands = ", ".join(f"{s}-{e - 1}" for s, e in a["bands"]) or "-"
    print(f"Step 1    : normalised to [0, 1] (percentiles {p['norm_lo']:g}-{p['norm_hi']:g})")
    print(f"Step 2    : {len(a['bands'])} busbar band(s) found in rows {bands}; "
          f"filled by {p['fill_method']} {fill}")
    print(f"Step 3    : Laplacian of Gaussian (sigma = {p['sigma']:g}) thresholded at "
          f"{p['log_thr']:g} -> {int(a['mask'].sum()):,} candidate crack pixels")
    print(f"Step 4    : DBSCAN (eps = {p['eps']:g}, min_samples = {p['min_samples']}) -> "
          f"{a['n_clusters']} cluster(s); {int(f['n_cracks'])} line-like "
          f"(elongation >= {p['min_elongation']:g}) kept as cracks")
    print(f"Step 5    : features  crack length = {f['crack_length']:.0f} px, "
          f"dark area = {100 * f['dark_area']:.1f} % of the cell")
    print(f"Step 6    : percentile among {n_healthy} healthy TRAIN {cell_type} cells "
          "(100 = above all of them, ties count half):")
    print(f"              crack length percentile = {100 * pct['crack_length']:.1f}")
    print(f"              dark area    percentile = {100 * pct['dark_area']:.1f}")
    print(f"            score = max of the two = {score:.3f}   (threshold from TRAIN: {threshold:.3f})")


def print_verdict(cell, defective, ref):
    """Print the decision and, for ELPV cells, compare it with the expert label."""
    print("-" * WIDTH)
    print(f"RESULT    : {'DEFECTIVE (crack suspected)' if defective else 'OK (no crack found)'}")
    if cell.label is None:
        return
    if np.isclose(cell.label, 1 / 3):
        print("Expert    : p = 1/3, experts were unsure -> not used in the evaluation")
    else:
        truth = cell.label >= 0.5
        verdict = "correct" if truth == defective else "WRONG"
        print(f"Expert    : {'defective' if truth else 'healthy'} -> our decision is {verdict}")
    if ref.train[cell.index]:
        print("Note      : this cell is in the TRAIN half (it helped choose the threshold);"
              " TEST cells give a fair check.")


def save_figure(cell, a, p, title):
    """Save the five stages side by side to detect_output/ and return the path."""
    from plotstyle import plt, save, crack_overlay
    R = log_response(a["filled"], p["sigma"])
    panels = [(cell.raw, "gray", "1. input"),
              (a["filled"], "gray", "2. busbars filled"),
              (np.where(a["valid"], R, 0), "RdBu_r", "3. LoG response"),
              (a["mask"], "gray", "4. candidates"),
              (crack_overlay(a["filled"], a["pts"], a["cracks"]), None, "5. DBSCAN cracks")]
    fig, axes = plt.subplots(1, 5, figsize=(9, 2.3))
    for ax, (im, cmap, t) in zip(axes, panels):
        kw = dict(vmin=-0.08, vmax=0.08) if cmap == "RdBu_r" else {}
        ax.imshow(im, cmap=cmap, **kw)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    stem = f"cell_{cell.index}" if cell.index is not None else Path(cell.name).stem
    out = OUT_DIR / f"{stem}.png"
    save(fig, out)
    return out


# ------------------------------------------------------------------ main
def main():
    """Read the cell, run the pipeline, score it, print the explanation and save the figure."""
    args = parse_args()
    p = params()
    print("=" * WIDTH)
    print(" Crack detection in one solar cell - NP Project 1")
    print("=" * WIDTH)

    cell = load_cell(args)
    if cell.label is not None:
        print(f"Input     : ELPV {cell.name}, {cell.type}-crystalline, "
              f"expert defect probability p = {cell.label:.2f}")
    else:
        print(f"Input     : {args.image} ({cell.type}), resized to 300x300 grey values")
    ref = load_reference()

    a = analyse(cell.raw, p)
    pct, n_healthy = percentiles(a["features"], cell.type, ref)
    score = max(pct.values())
    defective = score >= ref.threshold
    print_steps(a, p, pct, n_healthy, cell.type, score, ref.threshold)
    print_verdict(cell, defective, ref)

    if not args.no_figure:
        title = f"{cell.name} ({cell.type}): {'DEFECTIVE' if defective else 'OK'}, score {score:.3f}"
        out = save_figure(cell, a, p, title)
        print(f"Figure    : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
