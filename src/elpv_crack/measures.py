"""
Extra cell measurements used by the logistic decision rule (model format 2).

They were chosen by forward selection with 5-fold cross-validation on the
ELPV TRAIN half only (code/select_features.py):

    dark_area_low    fraction of the cell darker than 0.3 x median  (dead, cut-off parts)
    dark_area_high   fraction of the cell darker than 0.8 x median  (dimmed parts)
    line_fine        fraction of pixels with a fine-scale line response,
                     sigma^2 LoG(sigma = 1.5) > 0.035                 (thin cracks)
    line_coarse      the same at sigma = 5                           (wide dark bands)
    candidate_pixels number of crack-candidate pixels before DBSCAN
    crack_area       pixels assigned to a crack (from crack_features)
"""
import numpy as np

from .edges import log_response

MEASURE_DEFAULTS = dict(
    dark_alpha_low=0.3,
    dark_alpha_high=0.8,
    sigma_fine=1.5,
    sigma_coarse=5.0,
    line_thr=0.035,
)

MEASURES = ["dark_area_low", "dark_area_high", "line_fine", "line_coarse", "candidate_pixels"]


def extra_measures(filled, valid, mask, m=None):
    """The measurements above for one cell (busbar-filled image, valid region, candidate mask)."""
    m = MEASURE_DEFAULTS if m is None else m
    v = filled[valid]
    med = np.median(v)
    out = dict(dark_area_low=float(np.mean(v < m["dark_alpha_low"] * med)),
               dark_area_high=float(np.mean(v < m["dark_alpha_high"] * med)))
    for name, sigma in (("line_fine", m["sigma_fine"]), ("line_coarse", m["sigma_coarse"])):
        r = log_response(filled, sigma)[valid]
        out[name] = float(np.mean(r > m["line_thr"]))
    out["candidate_pixels"] = float(mask.sum())
    return out
