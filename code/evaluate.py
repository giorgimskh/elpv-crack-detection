"""
Step 5 - from features to a defect decision, and the evaluation metrics.

Score.  Mono and poly cells look very different (poly has grain texture), so
a raw feature value means different things for the two types. We therefore
turn each feature into a *percentile among defect-free TRAINING cells of the
same module type*:

    s_k(cell) = F_k,type( x_k(cell) ),   F = empirical CDF of the clean cells

s = 0.95 means "more cracked than 95% of healthy cells of this type".
The final score is the larger of the crack-length and dark-area percentiles:

    s(cell) = max( s_length, s_dark )

Thresholding s at t is exactly the rule
    "defective if crack length OR dark area is unusually large".
The threshold t is chosen on the training split (Youden's J = TPR - FPR).
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.model_selection import train_test_split

from config import SEED
from data import binary_labels

SCORE_FEATURES = ("crack_length", "dark_area")


def train_test_masks(proba, types, seed=SEED):
    """50/50 split of the labelled (non-1/3) cells, stratified by label and type."""
    y, keep = binary_labels(proba)
    idx = np.where(keep)[0]
    strata = y[idx].astype(int) * 2 + (types[idx] == "poly")
    tr, te = train_test_split(idx, test_size=0.5, random_state=seed, stratify=strata)
    train = np.zeros(len(proba), bool)
    test = np.zeros(len(proba), bool)
    train[tr], test[te] = True, True
    return train, test


def ecdf(x, ref):
    """Empirical CDF of `ref` evaluated at x (ties count one half)."""
    ref = np.sort(ref)
    return (np.searchsorted(ref, x, "left") + np.searchsorted(ref, x, "right")) / (2.0 * len(ref))


def anomaly_scores(F, y, types, ref_mask):
    """Per-feature percentile scores + the combined score.

    ref_mask selects the cells whose clean members define "normal"
    (always a subset of the training cells).
    """
    S = {}
    for k in list(F):
        s = np.zeros(len(y))
        for ty in ("mono", "poly"):
            m = types == ty
            ref = F[k][ref_mask & m & ~y]
            s[m] = ecdf(F[k][m], ref)
        S[k] = s
    S["combined"] = np.maximum.reduce([S[k] for k in SCORE_FEATURES])
    return S


def youden_threshold(score, y):
    """Threshold maximising TPR - FPR on the given (training) cells."""
    fpr, tpr, thr = roc_curve(y, score)
    return float(thr[np.argmax(tpr - fpr)])


def classification_metrics(y, pred):
    """Confusion-matrix metrics of a hard decision (True = predicted defective).

    accuracy    = (TP + TN) / N
    precision   = TP / (TP + FP)    of the cells we flag, how many are defective
    recall      = TP / (TP + FN)    of the defective cells, how many we find (TPR)
    specificity = TN / (TN + FP)    of the healthy cells, how many we pass (1 - FPR)
    F1          = 2 P R / (P + R)   harmonic mean of precision and recall
    A ratio with an empty denominator is reported as 0.
    """
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[False, True]).ravel()
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(accuracy=acc, precision=prec, recall=rec, specificity=spec, f1=f1,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def bootstrap_auc_ci(y, s, n_boot=1000, seed=SEED, level=0.95):
    """Percentile bootstrap confidence interval of the AUC.

    Resample the test cells with replacement n_boot times, recompute the AUC,
    and take the 2.5% / 97.5% quantiles. Shows how much of an AUC difference
    could be explained by the finite test set alone.
    """
    rng = np.random.default_rng(seed)
    n, aucs = len(y), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].all() or (~y[i]).all():
            continue
        aucs.append(roc_auc_score(y[i], s[i]))
    a = (1 - level) / 2
    return float(np.quantile(aucs, a)), float(np.quantile(aucs, 1 - a))


def auc_on(S, y, mask, key="combined"):
    """Area under the ROC curve of score S[key] on the cells selected by `mask`.

    AUC = P(score of a random defective cell > score of a random healthy cell),
    so 0.5 is guessing and 1.0 is a perfect ranking; it needs no threshold.
    """
    return float(roc_auc_score(y[mask], S[key][mask]))


def evaluate(F, proba, types, train, test):
    """Full evaluation: threshold on TRAIN, every metric on TEST."""
    y, _ = binary_labels(proba)
    S = anomaly_scores(F, y, types, train)
    t = youden_threshold(S["combined"][train], y[train])
    rows = []
    for name, m in (("all", test), ("mono", test & (types == "mono")),
                    ("poly", test & (types == "poly"))):
        r = classification_metrics(y[m], S["combined"][m] >= t)
        r.update(subset=name, n=int(m.sum()), auc=auc_on(S, y, m),
                 auc_ci=bootstrap_auc_ci(y[m], S["combined"][m]))
        rows.append(r)
    feat_auc = {k: auc_on(S, y, test, k) for k in S}
    third = np.isclose(proba, 1 / 3)
    return dict(threshold=t, scores=S, rows=rows, feature_auc=feat_auc,
                third_flagged=float(np.mean(S["combined"][third] >= t)),
                train_auc=auc_on(S, y, train))
