"""
Does module mode (crack-detect --module) find the cells and give the same
verdicts as checking the cells one by one?

    cd code
    python module_check.py      # a few minutes

Uses only the TEST half. Its cells are shuffled and tiled into synthetic
6x10 modules (one cell type per module; see synth_module.py), seen

  straight   : no perspective, no rotation, same size, no noise
  camera     : perspective (tilt 6 %), rotated 4 degrees, 90 % size, noise

For each, it reports how often the 6x10 grid is counted correctly, how often
the crack detector's verdict of a cell is the same as when it is checked on
its own, the AUC of the module-mode scores against the labels, and the
accuracy, defects found and healthy cells passed of the module verdicts
(crack detector OR dark cell) next to those of the cells checked one by one.
"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from elpv_crack import Detector, Model
from elpv_crack.module import check_module

from config import SEED
from data import load_elpv, binary_labels
from evaluate import train_test_masks
from synth_module import make_module

ROWS, COLS = 6, 10
VIEWS = {"straight": dict(tilt=0.0, rot=0.0, scale=1.0, noise=0.0),
         "camera": dict(tilt=0.06, rot=4.0, scale=0.9, noise=2.0)}


def run_module(cells, cell_type, view, seed, model):
    img, _ = make_module(cells, ROWS, COLS, seed=seed, **VIEWS[view])
    m = check_module(img, cell_type, model, n_jobs=1)
    if m.grid != (ROWS, COLS):
        return None
    return [(r.score, m.is_defective(i, j)) for _, i, j, r in m.items()]


def main():
    images, proba, types = load_elpv()
    y, _ = binary_labels(proba)
    _, test = train_test_masks(proba, types)
    model = Model.load()
    det = Detector(model)
    rng = np.random.default_rng(SEED)
    modules = []                                     # (cell indices, type)
    for t in ("mono", "poly"):
        idx = rng.permutation(np.where(test & (types == t))[0])
        n = len(idx) // (ROWS * COLS)
        modules += [(idx[k * ROWS * COLS:(k + 1) * ROWS * COLS], t) for k in range(n)]
    used = np.concatenate([m for m, _ in modules])
    single = dict(zip(used, Parallel(n_jobs=-1)(
        delayed(lambda i: det.check(images[i], types[i]).score)(i) for i in used)))
    thr = model.threshold
    print(f"{len(modules)} modules of {ROWS}x{COLS} cells from {len(used)} TEST cells "
          f"(threshold {thr:.3f})")
    s1 = np.array([single[i] for i in used])

    def rates(ids, verdict):
        yy = y[ids]
        return (f"accuracy {np.mean(verdict == yy):.3f}, defects found {100 * verdict[yy].mean():.1f} %, "
                f"healthy passed {100 * (~verdict[~yy]).mean():.1f} %")
    print(f"  {'cells one by one':22s} AUC {roc_auc_score(y[used], s1):.3f}")
    print(f"  {'':22s} {rates(used, s1 >= thr)}")
    for view in VIEWS:
        out = Parallel(n_jobs=-1)(delayed(run_module)(images[ix], t, view, k, model)
                                  for k, (ix, t) in enumerate(modules))
        ok = [(ix, s) for (ix, _), s in zip(modules, out) if s is not None]
        ids = np.concatenate([ix for ix, _ in ok])
        sm = np.array([score for _, s in ok for score, _ in s])
        verdict = np.array([bad for _, s in ok for _, bad in s])
        ss = np.array([single[i] for i in ids])
        agree = np.mean((sm >= thr) == (ss >= thr))
        print(f"  {view:22s} grid right {len(ok)}/{len(modules)}, same verdict "
              f"{100 * agree:.1f} %, AUC {roc_auc_score(y[ids], sm):.3f}, "
              f"median |score change| {np.median(np.abs(sm - ss)):.3f}")
        print(f"  {'':22s} {rates(ids, verdict)} (with dark cells: "
              f"{int((verdict & (sm < thr)).sum())} more flagged)")


if __name__ == "__main__":
    main()
