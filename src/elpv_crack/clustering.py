"""
Step 4 - group crack pixels into individual cracks with DBSCAN and compute
cell-level damage features.
"""
import numpy as np
from sklearn.cluster import DBSCAN
from skimage.morphology import skeletonize


def cluster_pixels(mask, eps=3.0, min_samples=8, metric="euclidean", min_cluster_size=30):
    """DBSCAN on the (row, col) coordinates of the True pixels of `mask`.

    A point is a *core* point if at least `min_samples` points (itself included)
    lie within distance `eps`, where the distance is a vector norm of the
    coordinate difference:
        euclidean  ||x-y||_2,   manhattan ||x-y||_1,   chebyshev ||x-y||_inf.
    Clusters = connected chains of core points (+ their border points).
    Points reachable from no core point get label -1 (noise).

    Clusters with fewer than `min_cluster_size` pixels are also turned into
    noise: short specks (finger interruptions, grain dots) are not cracks.

    Returns
    -------
    pts    : (n, 2) int array of pixel coordinates
    labels : (n,) int array, -1 = noise, 0..k-1 = crack id
    """
    pts = np.argwhere(mask)
    if len(pts) < min_samples:
        return pts, -np.ones(len(pts), dtype=int)
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit_predict(pts)
    # drop small clusters and renumber the survivors 0..k-1
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    keep = ids[counts >= min_cluster_size]
    remap = -np.ones(labels.max() + 2, dtype=int)
    remap[keep] = np.arange(len(keep))
    return pts, remap[labels]          # labels == -1 indexes remap[-1] == -1


def elongation(points):
    """Shape of one cluster from the eigenvalues of its coordinate covariance.

        C = cov(points),  eigenvalues lambda_1 >= lambda_2 >= 0
        elongation = sqrt(lambda_1 / lambda_2)

    sqrt(lambda) is the standard deviation along a principal axis, so this is
    the length/width ratio: ~1 for a round blob (grain spot), large for a line
    (crack). For a straight segment of length L, lambda_1 = L^2 / 12.
    """
    if len(points) < 3:
        return 1.0
    lam = np.linalg.eigvalsh(np.cov(points.T.astype(float)))   # ascending order
    return float(np.sqrt(lam[1] / max(lam[0], 0.25)))          # 0.25: >= 1/2 pixel width


def keep_elongated(pts, labels, min_elongation):
    """Turn non-elongated clusters (blobs) into noise and renumber the rest."""
    if min_elongation <= 1 or len(labels) == 0 or labels.max() < 0:
        return labels
    out = -np.ones_like(labels)
    k = 0
    for c in range(labels.max() + 1):
        sel = labels == c
        if elongation(pts[sel]) >= min_elongation:
            out[sel] = k
            k += 1
    return out


def crack_features(pts, labels, shape):
    """Features of the detected cracks in one cell.

    n_cracks     : number of DBSCAN clusters
    crack_length : total length in pixels, estimated as the number of pixels of
                   the morphological skeleton (1-pixel-wide centre line) of the
                   clustered pixels
    crack_area   : number of pixels assigned to a crack (not noise)
    """
    on = labels >= 0
    if not on.any():
        return dict(n_cracks=0, crack_length=0.0, crack_area=0.0)
    m = np.zeros(shape, dtype=bool)
    m[pts[on, 0], pts[on, 1]] = True
    return dict(n_cracks=int(labels.max() + 1),
                crack_length=float(skeletonize(m).sum()),
                crack_area=float(on.sum()))


def dark_area_fraction(img, valid, alpha=0.5):
    """Fraction of valid pixels darker than alpha * median intensity.

    Cracks often isolate part of the cell electrically; that part emits no
    light and appears as a large dark region, which a line detector does not
    capture. This is our 'damaged area' measure.
    """
    vals = img[valid]
    return float(np.mean(vals < alpha * np.median(vals)))


def dark_pixels(img, valid, alpha=0.5):
    """Boolean mask of the pixels counted by dark_area_fraction (for pictures)."""
    return valid & (img < alpha * np.median(img[valid]))
