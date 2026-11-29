"""
Step 1 - preprocessing: intensity normalisation, region-of-interest mask, noise.
"""
import numpy as np


def normalize(img, lo=1.0, hi=99.0, dtype=np.float64):
    """Robust contrast stretch to [0, 1].

        x_norm = clip( (x - P_lo) / (P_hi - P_lo), 0, 1 )

    P_lo, P_hi are percentiles of the cell's own intensities. Using percentiles
    instead of min/max makes the stretch insensitive to a few extreme pixels, and
    it removes the brightness differences between modules (exposure, cell
    efficiency), so that one edge threshold works for all cells.
    """
    x = np.asarray(img, dtype=dtype)
    a, b = np.percentile(x, [lo, hi])
    scale = b - a if b > a else 1.0
    return np.clip((x - a) / scale, 0.0, 1.0).astype(dtype, copy=False)


def valid_mask(shape, border=10, corner=45):
    """Boolean mask of pixels that may contain cracks.

    Removes (a) a frame of `border` pixels - the cell edge itself is a strong
    intensity step - and (b) the four corner triangles  d_i + d_j < corner,
    where d_i, d_j are the distances to the nearest horizontal / vertical image
    edge (an L1 distance!). Mono cells are pseudo-square, so their corners are
    black background which would otherwise be detected as a huge "defect".
    """
    n, m = shape
    i = np.arange(n)[:, None]
    j = np.arange(m)[None, :]
    di = np.minimum(i, n - 1 - i)
    dj = np.minimum(j, m - 1 - j)
    return (di >= border) & (dj >= border) & (di + dj >= corner)


def add_gaussian_noise(img, std, rng):
    """Additive white Gaussian noise N(0, std^2), clipped back to [0, 1]."""
    if std <= 0:
        return img
    noisy = img + rng.normal(0.0, std, size=img.shape).astype(img.dtype)
    return np.clip(noisy, 0.0, 1.0)
