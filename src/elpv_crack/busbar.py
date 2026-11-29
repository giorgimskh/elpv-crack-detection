"""
Step 2 - busbar detection and removal by interpolation.

Busbars are 2-3 horizontal dark bands. To an edge detector they look exactly
like cracks, so we (1) find them from the row-mean intensity profile and
(2) replace those rows by values reconstructed from the rows above and below,
column by column. Three fill methods are implemented and compared in E2:
linear interpolation, the interpolating cubic spline and the smoothing spline
(the method used is set by `fill_method` in config.py).
"""
import inspect

import numpy as np
from scipy.interpolate import CubicSpline, make_smoothing_spline
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

try:                                    # make_smoothing_spline has `axis` only in newer SciPy
    _AXIS_OK = "axis" in inspect.signature(make_smoothing_spline).parameters
except (TypeError, ValueError):
    _AXIS_OK = False


def _smoothing_fill(support, values, hidden, lam):
    """Smoothing spline through the known rows, evaluated at the hidden rows.
    Every column is fitted on its own; older SciPy has no `axis`, so loop there."""
    if _AXIS_OK:
        return make_smoothing_spline(support, values, lam=lam, axis=0)(hidden)
    return np.stack([make_smoothing_spline(support, values[:, j], lam=lam)(hidden)
                     for j in range(values.shape[1])], axis=1)


def row_profile_dip(img, smooth=31):
    """Relative dip of the row-mean profile below its smooth baseline.

        r_i  = (1/m) sum_j I_ij               (row mean)
        b_i  = median(r_{i-w..i+w})            (baseline, ignores narrow dips)
        d_i  = (b_i - r_i) / b_i               (relative depth, >0 at a dark row)

    A median filter is used for the baseline because it is not pulled down by a
    narrow dip (a moving average would be).
    """
    r = img.mean(axis=1)
    b = median_filter(r, size=smooth, mode="nearest")
    return r, b, (b - r) / np.maximum(b, 1e-12)


def detect_busbars(img, smooth=31, min_depth=0.10, margin=4, frac=0.25, edge=15, max_bars=4):
    """Find busbar row bands.

    Returns
    -------
    bands : list of (start, stop) row ranges, stop exclusive
    rows  : bool array (n_rows,), True for rows inside a band
    """
    n = img.shape[0]
    _, _, d = row_profile_dip(img, smooth)
    peaks, props = find_peaks(d, height=min_depth, distance=30)
    # ignore the dark cell border and keep the deepest `max_bars` dips
    ok = (peaks >= edge) & (peaks < n - edge)
    peaks, heights = peaks[ok], props["peak_heights"][ok]
    peaks = peaks[np.argsort(heights)[::-1][:max_bars]]

    rows = np.zeros(n, dtype=bool)
    for p in peaks:
        # band = rows where the dip is deeper than `frac` of the peak depth.
        # The images are blurred, so the busbar darkens a few more rows than
        # that; `margin` extra rows on each side cover this halo.
        level = frac * d[p]
        lo = p
        while lo > 0 and d[lo - 1] > level:
            lo -= 1
        hi = p
        while hi < n - 1 and d[hi + 1] > level:
            hi += 1
        rows[max(lo - margin, 0):min(hi + margin + 1, n)] = True
    return bands_from_rows(rows), rows


def bands_from_rows(rows):
    """Contiguous True runs of a boolean vector -> list of (start, stop)."""
    padded = np.concatenate([[False], rows, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[0::2], edges[1::2]))


def fill_rows(img, rows, method="cubic", window=8, lam=10.0):
    """Replace the masked rows of `img` by interpolation along each column.

    For a band [s, e) the known support is the `window` unmasked rows directly
    above and below.  For every column j we interpolate the function
    i -> I[i, j] from the known rows to the hidden rows:

      linear : I(i) = (1-t) I(a) + t I(b),  t = (i-a)/(b-a), a = s-1, b = e
      cubic  : not-a-knot cubic spline through all support rows (C^2 smooth)
      smoothing : cubic smoothing spline g minimising
                     sum_i (I(i) - g(i))^2 + lam * integral g''(x)^2 dx
                  i.e. an APPROXIMATION that need not pass through the noisy
                  support values. lam -> 0 gives the interpolating spline,
                  lam -> inf the least-squares straight line. lam is chosen
                  by hold-out validation on clean cells (experiments.py, E2).

    All columns are handled at once (CubicSpline accepts a matrix of y-values).
    If a band touches the image edge (one side unknown) we copy the nearest
    known row (constant extrapolation).
    """
    out = img.copy()
    n = img.shape[0]
    for s, e in bands_from_rows(rows):
        above = [i for i in range(s - window, s) if i >= 0 and not rows[i]]
        below = [i for i in range(e, e + window) if i < n and not rows[i]]
        hidden = np.arange(s, e)
        if not above or not below:              # one-sided: constant extrapolation
            src = above[-1] if above else below[0]
            out[s:e] = img[src]
            continue
        if method == "linear":
            a, b = above[-1], below[0]
            t = ((hidden - a) / (b - a)).astype(img.dtype)[:, None]
            out[s:e] = (1 - t) * img[a] + t * img[b]
        elif method == "cubic":
            support = np.array(above + below)
            spline = CubicSpline(support, img[support], axis=0, bc_type="not-a-knot")
            out[s:e] = spline(hidden).astype(img.dtype)
        elif method == "smoothing":
            support = np.array(above + below)
            filled = _smoothing_fill(support, img[support].astype(np.float64), hidden, lam)
            out[s:e] = filled.astype(img.dtype)
        else:
            raise ValueError(f"unknown method {method!r}")
    return out


def remove_busbars(img, p):
    """Convenience wrapper: detect + fill with the parameters in dict `p`."""
    bands, rows = detect_busbars(img, smooth=p["bb_smooth"],
                                 min_depth=p["bb_min_depth"], margin=p["bb_margin"])
    filled = fill_rows(img, rows, method=p["fill_method"], window=p["fill_window"],
                       lam=p["fill_lam"])
    return filled, rows, bands
