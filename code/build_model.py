"""
Build the model file bundled with the package (src/elpv_crack/model.json).

    cd code
    python build_model.py              # build and write the model (about 1 min)
    python build_model.py --evaluate   # also compare both rules on the TEST half

Everything is fitted on the ELPV TRAIN half only (50/50 split, seed 0):

percentile rule  the rule of the report (experiment E3): percentiles of crack
                 length and dark area among healthy TRAIN cells, threshold =
                 Youden's J on TRAIN.
logistic rule    logistic regression on six measurements (chosen on TRAIN by
                 select_features.py), threshold = Youden's J on out-of-fold
                 TRAIN predictions (5-fold cross-validation), so the threshold
                 is not set on predictions for cells the model was fitted on.

The model also stores the measurements of every healthy TRAIN cell per type, so
`crack-detect` gives the same scores without the dataset.
The measurements of all cells are cached in results/tables/model_features.npz.
"""
import argparse

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from elpv_crack.detector import analyse
from elpv_crack.measures import MEASURE_DEFAULTS
from elpv_crack.pipeline import params
from elpv_crack.scoring import Model, SCORE_FEATURES, CELL_TYPES, design_matrix

from config import ROOT, TAB_DIR, SEED
from data import load_elpv, binary_labels
from evaluate import (anomaly_scores, train_test_masks, youden_threshold, bootstrap_auc_ci,
                      classification_metrics)

CACHE = TAB_DIR / "model_features.npz"
MODEL_FILE = ROOT / "src" / "elpv_crack" / "model.json"

# chosen by select_features.py (forward selection, 5-fold CV on TRAIN), in that order
LOGISTIC_FEATURES = ["dark_area_high", "line_fine", "dark_area_low", "crack_area",
                     "line_coarse", "candidate_pixels"]
LOGISTIC_C = 0.3      # inverse L2 penalty, as in select_features.py


def _features(images, p):
    return [analyse(im, p, MEASURE_DEFAULTS)["features"] for im in images]


def load():
    """All cells: features (dict of arrays), proba, types, TRAIN mask, TEST mask."""
    images, proba, types = load_elpv()
    train, test = train_test_masks(proba, types, SEED)
    if CACHE.exists():
        z = np.load(CACHE)
        F = {k: z[k] for k in z.files}
    else:
        print(f"computing the measurements of all {len(images)} cells (about 1 min) ...")
        p = params()
        chunks = np.array_split(np.arange(len(images)), 64)
        rows = [r for part in Parallel(n_jobs=-1)(delayed(_features)(images[c], p) for c in chunks)
                for r in part]
        F = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE, **F)
    return F, proba, types, train, test


def fit_logistic(F, y, poly, rows):
    """Scaler + logistic regression on the given rows, and the out-of-fold threshold."""
    X = design_matrix({k: F[k][rows] for k in LOGISTIC_FEATURES}, poly[rows], LOGISTIC_FEATURES)
    make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=LOGISTIC_C, max_iter=5000))
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y[rows] * 2 + poly[rows])
    oof = cross_val_predict(make(), X, y[rows], cv=folds, method="predict_proba")[:, 1]
    pipe = make().fit(X, y[rows])
    sc, lr = pipe[0], pipe[1]
    rule = dict(features=LOGISTIC_FEATURES, transform="sign(x) * log(1 + 100 |x|)",
                mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]),
                C=LOGISTIC_C, threshold=float(youden_threshold(oof, y[rows])))
    return rule


def build(F, proba, types, train):
    """Model with both rules, from TRAIN only."""
    y, _ = binary_labels(proba)
    poly = types == "poly"
    S = anomaly_scores({k: F[k] for k in SCORE_FEATURES}, y, types, train)
    rules = dict(percentile=dict(features=list(SCORE_FEATURES),
                                 threshold=float(youden_threshold(S["combined"][train], y[train]))),
                 logistic=fit_logistic(F, y, poly, np.where(train)[0]))
    keys = sorted(set(SCORE_FEATURES) | set(LOGISTIC_FEATURES))
    reference = {t: {k: F[k][train & ~y & (types == t)] for k in keys} for t in CELL_TYPES}
    description = (f"ELPV healthy TRAIN cells (50/50 split, seed {SEED}); logistic rule fitted "
                   "on TRAIN; thresholds = Youden's J on TRAIN")
    return Model(params(), reference, rules, "logistic", dict(MEASURE_DEFAULTS), description)


def evaluate(model, F, proba, types, test):
    """Both rules on the TEST half (without the uncertain p = 1/3 cells, as in the report)."""
    y, keep = binary_labels(proba)
    rows = np.where(test & keep)[0]
    print(f"\nTEST half, {len(rows)} cells ({int(y[rows].sum())} defective):")
    print(f"{'rule':12s} {'AUC (95% CI)':>20s} {'accuracy':>9s} {'sensitivity':>12s} "
          f"{'specificity':>12s} {'mono AUC':>9s} {'poly AUC':>9s}")
    scores = {}
    for method in ("percentile", "logistic"):
        m = model.using(method)
        s = scores[method] = np.array([m.score({k: F[k][i] for k in F}, types[i])[0] for i in rows])
        yt, poly = y[rows], types[rows] == "poly"
        r = classification_metrics(yt, s >= m.threshold)
        lo, hi = bootstrap_auc_ci(yt, s)
        print(f"{method:12s} {roc_auc_score(yt, s):8.3f} ({lo:.3f}-{hi:.3f}) {r['accuracy']:9.3f} "
              f"{r['recall']:12.3f} {r['specificity']:12.3f} "
              f"{roc_auc_score(yt[~poly], s[~poly]):9.3f} {roc_auc_score(yt[poly], s[poly]):9.3f}")
    # paired bootstrap: the same resampled cells for both rules
    rng, gains = np.random.default_rng(SEED), []
    for _ in range(1000):
        i = rng.integers(0, len(yt), len(yt))
        if yt[i].all() or (~yt[i]).all():
            continue
        gains.append(roc_auc_score(yt[i], scores["logistic"][i])
                     - roc_auc_score(yt[i], scores["percentile"][i]))
    gain = roc_auc_score(yt, scores["logistic"]) - roc_auc_score(yt, scores["percentile"])
    lo, hi = np.quantile(gains, [0.025, 0.975])
    print(f"AUC gain logistic - percentile: {gain:+.3f} (paired bootstrap 95% CI {lo:+.3f} to {hi:+.3f})")


def main():
    """Build the model, write it next to the package code, optionally evaluate it."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--out", default=str(MODEL_FILE), help="where to write the model (JSON)")
    ap.add_argument("--evaluate", action="store_true", help="compare both rules on the TEST half")
    args = ap.parse_args()
    F, proba, types, train, test = load()
    model = build(F, proba, types, train)
    model.save(args.out)
    counts = ", ".join(f"{model.n_healthy(t)} {t}" for t in CELL_TYPES)
    print(f"wrote {args.out}")
    print(f"  thresholds: percentile {model.rules['percentile']['threshold']:.4f}, "
          f"logistic {model.rules['logistic']['threshold']:.4f}; healthy reference cells: {counts}")
    if args.evaluate:
        evaluate(model, F, proba, types, test)


if __name__ == "__main__":
    main()
