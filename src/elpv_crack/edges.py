"""
Step 3 - edge / crack-line detection.

Main method: Laplacian of Gaussian (LoG), implemented from scratch with
  * a separable, truncated Gaussian convolution, and
  * the 5-point finite-difference Laplacian stencil.
All arithmetic is done in the requested dtype (float32 or float64), which is
what allows the floating-point comparison in the experiments.

Baselines: Sobel gradient magnitude and Canny (scikit-image).
"""
import numpy as np
from scipy.ndimage import sobel
from skimage.feature import canny


# ------------------------------------------------------------------ Gaussian smoothing
def gaussian_kernel1d(sigma, dtype=np.float64):
    """Sampled 1-D Gaussian g_k = exp(-k^2 / (2 sigma^2)), |k| <= ceil(3 sigma),
    normalised to sum 1 (so smoothing keeps the mean intensity)."""
    dt = np.dtype(dtype).type
    r = int(np.ceil(3 * sigma))
    k = np.arange(-r, r + 1, dtype=dt)
    g = np.exp(-(k * k) / dt(2 * sigma * sigma))
    return (g / g.sum()).astype(dt)


def gaussian_smooth(u, sigma, dtype=np.float64):
    """2-D Gaussian blur as two 1-D convolutions (rows, then columns).

    G_sigma(x, y) = g(x) g(y) is separable, so the cost is O(r) per pixel
    instead of O(r^2). Borders are handled by edge replication.
    """
    u = np.asarray(u, dtype=dtype)
    g = gaussian_kernel1d(sigma, dtype)
    r = len(g) // 2
    # convolve along axis 1
    p = np.pad(u, ((0, 0), (r, r)), mode="edge")
    tmp = np.zeros_like(u)
    for k, w in enumerate(g):
        tmp += w * p[:, k:k + u.shape[1]]
    # convolve along axis 0
    p = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(u)
    for k, w in enumerate(g):
        out += w * p[k:k + u.shape[0], :]
    return out


# ------------------------------------------------------------------ finite differences
def laplacian_5pt(u, h=1):
    """5-point stencil  (u_{i+h,j} + u_{i-h,j} + u_{i,j+h} + u_{i,j-h} - 4 u_{ij}) / h^2.

    Taylor expansion gives  Lap_h u = Lap u + (h^2/12)(u_xxxx + u_yyyy) + O(h^4),
    i.e. the truncation error is O(h^2). `h` is an integer step in pixels.
    """
    p = np.pad(u, h, mode="edge")
    n, m = u.shape
    c = p[h:h + n, h:h + m]
    lap = (p[2 * h:, h:h + m] + p[:n, h:h + m]
           + p[h:h + n, 2 * h:] + p[h:h + n, :m] - 4 * c)
    return lap / u.dtype.type(h * h)


def log_response(img, sigma=2.0, h=1, dtype=np.float64):
    """Scale-normalised LoG response  R = sigma^2 * Lap_h( G_sigma * I ).

    A thin DARK line is a local intensity minimum, so its second derivative
    across the line is positive: cracks give R > 0. Multiplying by sigma^2
    makes responses comparable between different sigma values.
    """
    dt = np.dtype(dtype).type
    smoothed = gaussian_smooth(img, sigma, dtype)
    return dt(sigma * sigma) * laplacian_5pt(smoothed, h)


def log_mask(img, sigma, thr, valid, h=1, dtype=np.float64):
    """Crack candidate pixels: R > thr inside the valid region."""
    return (log_response(img, sigma, h, dtype) > thr) & valid


# ------------------------------------------------------------------ baselines
def sobel_magnitude(img, sigma=2.0):
    """|grad(G_sigma * I)| with the Sobel stencils (central difference + smoothing).
    Divided by 8 so it estimates the true derivative in intensity/pixel."""
    s = gaussian_smooth(img, sigma)
    gx, gy = sobel(s, axis=1) / 8.0, sobel(s, axis=0) / 8.0
    return np.hypot(gx, gy)


def sobel_mask(img, sigma, thr, valid):
    """Candidate pixels of the Sobel baseline: gradient magnitude > thr inside the valid region."""
    return (sobel_magnitude(img, sigma) > thr) & valid


def canny_mask(img, sigma, low, high, valid):
    """Canny = Gaussian gradient + non-maximum suppression + hysteresis."""
    return canny(img, sigma=sigma, low_threshold=low, high_threshold=high) & valid
