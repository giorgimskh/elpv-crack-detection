"""
Full per-cell pipeline and dataset-level driver.

    raw uint8 image
      -> normalise to [0,1]                       (preprocess.py)
      -> detect busbars, fill the rows (spline)   (busbar.py)
      -> LoG crack-candidate mask                 (edges.py)
      -> DBSCAN clusters = individual cracks      (clustering.py)
      -> features: n_cracks, crack_length, crack_area, dark_area

stage_mask() and find_cracks() are separate so that the figures and the detector
can show the intermediate results; process_cell() chains everything.
"""
import numpy as np
from joblib import Parallel, delayed

from .params import DEFAULTS, N_JOBS, SEED
from .preprocess import normalize, valid_mask, add_gaussian_noise
from .busbar import remove_busbars
from .edges import log_mask, sobel_mask, canny_mask
from .clustering import cluster_pixels, keep_elongated, crack_features, dark_area_fraction

FEATURES = ["n_cracks", "crack_length", "crack_area", "dark_area"]


def params(**overrides):
    """Default parameters with some values replaced."""
    p = dict(DEFAULTS)
    unknown = set(overrides) - set(p)
    if unknown:
        raise KeyError(f"unknown parameters {unknown}")
    p.update(overrides)
    return p


def stage_mask(raw, p, cell_seed=0):
    """Everything up to (and including) the crack-candidate mask.

    Returns filled image, valid-region mask, crack-candidate mask, busbar rows.
    `cell_seed` makes the optional added noise deterministic per cell.
    """
    dtype = np.dtype(p["dtype"]).type
    img = normalize(raw, p["norm_lo"], p["norm_hi"], dtype)
    if p["noise_std"] > 0:
        rng = np.random.default_rng([SEED, cell_seed])
        img = add_gaussian_noise(img, p["noise_std"], rng)
    filled, rows, _ = remove_busbars(img, p)
    valid = valid_mask(img.shape, p["border"], p["corner"])
    if p["ignore_filled"]:
        valid = valid & ~rows[:, None]

    if p["detector"] == "log":
        mask = log_mask(filled, p["sigma"], p["log_thr"], valid, p["fd_step"], dtype)
    elif p["detector"] == "sobel":
        mask = sobel_mask(filled, p["sigma"], p["sobel_thr"], valid)
    elif p["detector"] == "canny":
        mask = canny_mask(filled, p["sigma"], p["canny_low"], p["canny_high"], valid)
    else:
        raise ValueError(p["detector"])
    return filled, valid, mask, rows


def find_cracks(mask, p):
    """Candidate pixels -> individual cracks.

    DBSCAN groups the pixels into clusters; round clusters (grain spots) are
    then dropped by the elongation filter. Returns the pixel coordinates and
    their crack id (-1 = not part of a crack).
    """
    pts, labels = cluster_pixels(mask, p["eps"], p["min_samples"], p["metric"],
                                 p["min_cluster_size"])
    return pts, keep_elongated(pts, labels, p["min_elongation"])


def stage_features(filled, valid, mask, p):
    """Cracks from the mask + the four cell-level features."""
    pts, labels = find_cracks(mask, p)
    f = crack_features(pts, labels, mask.shape)
    f["dark_area"] = dark_area_fraction(filled, valid, p["dark_alpha"])
    return f


def process_cell(raw, p, cell_seed=0):
    """Whole pipeline for one raw cell image -> dict of the four features."""
    filled, valid, mask, _ = stage_mask(raw, p, cell_seed)
    return stage_features(filled, valid, mask, p)


def _batch(raws, seeds, p):
    """Process a chunk of cells in one worker (fewer, larger jobs = less overhead)."""
    return [process_cell(r, p, s) for r, s in zip(raws, seeds)]


def run_dataset(images, p, idx=None, n_jobs=N_JOBS):
    """Process many cells in parallel; returns dict feature -> (N,) array.

    Cells are split into fixed chunks; the result is independent of n_jobs.
    """
    idx = np.arange(len(images)) if idx is None else np.asarray(idx)
    chunks = np.array_split(idx, max(1, min(len(idx), 64)))
    out = Parallel(n_jobs=n_jobs)(delayed(_batch)(images[c], c, p) for c in chunks)
    rows = [r for chunk in out for r in chunk]
    return {k: np.array([r[k] for r in rows], dtype=float) for k in FEATURES}
