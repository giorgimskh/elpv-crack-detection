"""
How the six measurements of the logistic rule were chosen (TRAIN half only).

    cd code
    python select_features.py          # about 2 min

1. Compute 25 candidate measurements for every cell: the four features of the
   report plus dark area at several levels, size of the largest dark region,
   brightness spread, LoG responses at several scales, longest crack, ...
2. Forward selection: start with no measurement; at each step add the one that
   gives the highest mean AUC in 5-fold cross-validation on the TRAIN half
   (logistic regression, measurements transformed with log(1 + 100 x),
   standardised, with separate weights for mono and poly).
The TEST half is not used here at all; build_model.py evaluates the final rule
on it once. The candidates of the package are named as in elpv_crack.measures:

    dark_0.8 = dark_area_high   dark_0.3 = dark_area_low     mask_px = candidate_pixels
    log1.5_frac = line_fine     log5.0_frac = line_coarse
"""
import numpy as np
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from elpv_crack.clustering import crack_features
from elpv_crack.edges import log_response
from elpv_crack.pipeline import params, stage_mask, find_cracks
from elpv_crack.scoring import design_matrix

from config import SEED, TAB_DIR
from data import load_elpv, binary_labels
from evaluate import train_test_masks

CACHE = TAB_DIR / "candidate_measurements.npz"
N_STEPS = 10


def candidates(raw, p):
    """All candidate measurements of one cell."""
    filled, valid, mask, _ = stage_mask(raw, p)
    pts, labels = find_cracks(mask, p)
    f = crack_features(pts, labels, mask.shape)
    v = filled[valid]
    med = np.median(v)
    for a in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        f[f"dark_{a}"] = float(np.mean(v < a * med))
    f["dark_area"] = f.pop("dark_0.5")
    for name, a in (("dark_largest", 0.5), ("dark07_largest", 0.7)):
        lab, n = ndi.label(valid & (filled < a * med))
        f[name] = float(np.bincount(lab.ravel())[1:].max() / valid.sum()) if n else 0.0
    q = np.percentile(v, [5, 25, 50, 75])
    f["iqr_rel"] = float((q[3] - q[1]) / max(q[2], 1e-9))
    f["p5_rel"] = float(q[0] / max(q[2], 1e-9))
    f["std_rel"] = float(v.std() / max(med, 1e-9))
    H = filled.shape[0] // 4                     # darkest of the 4 x 4 blocks
    blocks = [np.median(filled[i * H:(i + 1) * H, j * H:(j + 1) * H][m])
              for i in range(4) for j in range(4)
              if (m := valid[i * H:(i + 1) * H, j * H:(j + 1) * H]).sum() > 100]
    f["min_block_rel"] = float(min(blocks) / max(med, 1e-9))
    f["mask_px"] = float(mask.sum())
    lengths = []
    for c in range(labels.max() + 1 if len(labels) else 0):
        m = np.zeros(mask.shape, bool)
        m[pts[labels == c, 0], pts[labels == c, 1]] = True
        lengths.append(skeletonize(m).sum())
    f["longest_crack"] = float(max(lengths)) if lengths else 0.0
    for sigma in (1.5, 2.0, 5.0):
        r = log_response(filled, sigma)[valid]
        f[f"log{sigma}_p99"] = float(np.percentile(r, 99))
        f[f"log{sigma}_frac"] = float(np.mean(r > 0.035))
    r = log_response(filled, 3.0)[valid]
    f["log3_p99"], f["log3_p999"] = float(np.percentile(r, 99)), float(np.percentile(r, 99.9))
    return f


def load():
    """Candidate measurements of all cells (cached), labels, types, TRAIN mask."""
    images, proba, types = load_elpv()
    train, _ = train_test_masks(proba, types, SEED)
    if CACHE.exists():
        z = np.load(CACHE)
        F = {k: z[k] for k in z.files}
    else:
        print(f"computing 25 candidate measurements of {len(images)} cells (about 1 min) ...")
        p = params()
        chunks = np.array_split(np.arange(len(images)), 64)
        parts = Parallel(n_jobs=-1)(delayed(lambda ims: [candidates(im, p) for im in ims])(images[c])
                                    for c in chunks)
        rows = [r for part in parts for r in part]
        F = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE, **F)
    y, _ = binary_labels(proba)
    return F, y, types == "poly", train


def cv_auc(F, y, poly, rows, keys, folds):
    """Mean AUC of the logistic rule on `keys` over the folds."""
    aucs = []
    for a, b in folds:
        a, b = rows[a], rows[b]
        X = lambda r: design_matrix({k: F[k][r] for k in keys}, poly[r], keys)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000))
        aucs.append(roc_auc_score(y[b], m.fit(X(a), y[a]).predict_proba(X(b))[:, 1]))
    return float(np.mean(aucs))


def main():
    F, y, poly, train = load()
    rows = np.where(train)[0]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED)
                 .split(rows, y[rows] * 2 + poly[rows]))
    print(f"TRAIN half: {len(rows)} cells, {len(F)} candidate measurements")
    print(f"baseline (report rule's two features): "
          f"{cv_auc(F, y, poly, rows, ['crack_length', 'dark_area'], folds):.3f}")
    chosen = []
    for _ in range(N_STEPS):
        score, best = max((cv_auc(F, y, poly, rows, chosen + [k], folds), k)
                          for k in F if k not in chosen)
        chosen.append(best)
        print(f"{len(chosen):2d}. + {best:16s} CV AUC {score:.3f}")
    print("\nThe package uses the first six (gain after six < 0.005).")


if __name__ == "__main__":
    main()
