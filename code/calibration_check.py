"""
Does calibration (crack-calibrate) help with images from another camera?

    cd code
    python calibration_check.py      # about 1 min

Uses only the TEST half (never used to fit the model). Each TEST cell is
passed through a simulated camera; then 100 healthy cells per type are used to
calibrate, and all other TEST cells are scored with and without calibration:

  none                 the ELPV images as they are
  blur+gamma+noise     half resolution, gamma 1.6, noise (std 3 % of the range)
  low contrast+noise   intensities squeezed into 30-70 %, noise (std 4 %)
"""
import numpy as np
from joblib import Parallel, delayed
from skimage.transform import resize
from sklearn.metrics import roc_auc_score

from elpv_crack import Model
from elpv_crack.calibrate import calibrate
from elpv_crack.detector import analyse, to_cell_image

from config import SEED
from data import load_elpv, binary_labels
from evaluate import train_test_masks

CAMERAS = ["none", "blur+gamma+noise", "low contrast+noise"]
N_CALIBRATION = 100          # healthy cells per type used to calibrate


def camera(im, kind, seed):
    """The cell as a simulated other camera would see it."""
    if kind == "none":
        return im
    rng = np.random.default_rng([SEED, seed])
    x = im.astype(float) / 255
    if kind == "blur+gamma+noise":
        x = resize(resize(x, (150, 150), anti_aliasing=True), (300, 300)) ** 1.6
        x = x + rng.normal(0, 0.03, x.shape)
    elif kind == "low contrast+noise":
        x = 0.3 + 0.4 * x + rng.normal(0, 0.04, x.shape)
    return to_cell_image(np.clip(x, 0, 1) * 255)


def measure(images, ids, kind, model):
    return [analyse(camera(im, kind, int(i)), model.params, model.measures)["features"]
            for im, i in zip(images, ids)]


def main():
    images, proba, types = load_elpv()
    _, test = train_test_masks(proba, types, SEED)
    y, _ = binary_labels(proba)
    base = Model.load()
    idx = np.where(test)[0]
    rng = np.random.default_rng(SEED)
    cal_ids = {t: rng.permutation(idx[~y[idx] & (types[idx] == t)])[:N_CALIBRATION]
               for t in ("mono", "poly")}
    used = set(np.concatenate(list(cal_ids.values())).tolist())
    ev = np.array([i for i in idx if i not in used])
    print(f"calibration: {N_CALIBRATION} healthy TEST cells per type; evaluation: the other "
          f"{len(ev)} TEST cells ({int(y[ev].sum())} defective)")
    for kind in CAMERAS:
        chunks = np.array_split(idx, 48)
        parts = Parallel(n_jobs=-1)(delayed(measure)(images[c], c, kind, base) for c in chunks)
        F = dict(zip(idx.tolist(), [f for part in parts for f in part]))
        cal = base
        for t in ("mono", "poly"):
            cal = calibrate(cal, [F[i] for i in cal_ids[t]], t)
        print(f"\ncamera: {kind}")
        print(f"   {'model':10s} {'rule':10s} {'AUC':>6s} {'accuracy':>9s} {'defects found':>14s} "
              f"{'healthy flagged':>16s}")
        for name, m0 in (("base", base), ("calibrated", cal)):
            for method in ("logistic", "percentile"):
                m = m0.using(method)
                s = np.array([m.score(F[i], types[i])[0] for i in ev])
                pred, yt = s >= m.threshold, y[ev]
                print(f"   {name:10s} {method:10s} {roc_auc_score(yt, s):6.3f} "
                      f"{np.mean(pred == yt):9.3f} {pred[yt].mean():14.3f} {pred[~yt].mean():16.3f}")


if __name__ == "__main__":
    main()
