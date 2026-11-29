"""
Build the model file bundled with the package (src/elpv_crack/model.json).

    cd code
    python build_model.py

The model holds the pipeline parameters, the two score features (crack length,
dark area) of every healthy cell in the ELPV TRAIN half, per cell type, and
the decision threshold chosen on TRAIN (Youden's J). With it, `crack-detect`
gives exactly the score and decision of experiment E3 without the dataset.

The features are read from results/tables/features_all_cells.npz (written by
run_all.py); if that file is missing they are recomputed (~20 s).
"""
import argparse

import numpy as np

from elpv_crack.pipeline import FEATURES, params, run_dataset
from elpv_crack.scoring import Model, SCORE_FEATURES, CELL_TYPES

from config import ROOT, TAB_DIR, SEED
from data import load_elpv, binary_labels
from evaluate import anomaly_scores, train_test_masks, youden_threshold

FEATURE_FILE = TAB_DIR / "features_all_cells.npz"
MODEL_FILE = ROOT / "src" / "elpv_crack" / "model.json"


def load_features():
    """Features of all ELPV cells, their labels, types and the TRAIN mask."""
    if FEATURE_FILE.exists():
        z = np.load(FEATURE_FILE)
        F = {k: z[k] for k in FEATURES}
        proba, types, train = z["proba"], z["types"].astype(str), z["train"]
    else:
        print(f"{FEATURE_FILE.relative_to(ROOT)} not found -> computing the features (about 20 s) ...")
        images, proba, types = load_elpv()
        F = run_dataset(images, params())
        train, _ = train_test_masks(proba, types, SEED)
    return F, proba, types, train


def build():
    """Reference features of the healthy TRAIN cells + the TRAIN threshold."""
    F, proba, types, train = load_features()
    y, _ = binary_labels(proba)
    S = anomaly_scores(F, y, types, train)
    threshold = youden_threshold(S["combined"][train], y[train])
    reference = {t: {k: F[k][train & ~y & (types == t)] for k in SCORE_FEATURES}
                 for t in CELL_TYPES}
    description = (f"ELPV healthy TRAIN cells (50/50 split, seed {SEED}); "
                   "threshold = Youden's J on TRAIN")
    return Model(params(), reference, threshold, description)


def main():
    """Build the model and write it next to the package code."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--out", default=str(MODEL_FILE), help="where to write the model (JSON)")
    args = ap.parse_args()
    model = build()
    model.save(args.out)
    counts = ", ".join(f"{model.n_healthy(t)} {t}" for t in CELL_TYPES)
    print(f"wrote {args.out}: threshold {model.threshold:.4f}, healthy reference cells: {counts}")


if __name__ == "__main__":
    main()
