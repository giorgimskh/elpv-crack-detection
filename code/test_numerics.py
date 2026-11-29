"""
Unit tests of the numerical building blocks, on synthetic data with known answers.

    cd code && python test_numerics.py      # plain Python, no extra package needed
    cd code && python -m pytest test_numerics.py   # also works if pytest is installed

Each test checks one mathematical property that the report relies on.
"""
import numpy as np
from scipy.ndimage import gaussian_laplace

from elpv_crack.preprocess import normalize, valid_mask
from elpv_crack.busbar import bands_from_rows, detect_busbars, fill_rows
from elpv_crack.edges import gaussian_kernel1d, gaussian_smooth, laplacian_5pt, log_response
from elpv_crack.clustering import cluster_pixels, elongation, crack_features
from evaluate import ecdf, youden_threshold

N = 120
I, J = np.mgrid[0:N, 0:N].astype(float)


# ------------------------------------------------------------------ preprocessing
def test_normalize_maps_to_unit_interval():
    x = normalize(np.random.default_rng(0).normal(100, 20, (50, 50)))
    assert x.min() == 0.0 and x.max() == 1.0


def test_valid_mask_removes_border_and_corners():
    m = valid_mask((300, 300), border=10, corner=45)
    assert not m[5, 150] and not m[15, 15] and m[150, 150]


# ------------------------------------------------------------------ finite differences / LoG
def test_laplacian_exact_for_quadratics():
    # u = x^2 + 3 y^2  ->  Lap u = 2 + 6 = 8; the 5-point stencil has no error
    # because the error term (h^2/12)(u_xxxx + u_yyyy) vanishes for quadratics.
    lap = laplacian_5pt(I ** 2 + 3 * J ** 2)
    assert np.allclose(lap[2:-2, 2:-2], 8.0)


def test_laplacian_error_is_second_order():
    # Truncation error O(h^2): doubling h must multiply the error by about 4.
    a, b = 0.05, 0.03
    u = np.sin(a * I) * np.cos(b * J)
    exact = -(a * a + b * b) * u
    inner = (slice(10, -10), slice(10, -10))
    err = [np.abs(laplacian_5pt(u, h) - exact)[inner].max() for h in (1, 2)]
    assert 3.8 < err[1] / err[0] < 4.2


def test_gaussian_kernel_is_normalised_and_symmetric():
    g = gaussian_kernel1d(3.0)
    assert np.isclose(g.sum(), 1.0) and np.allclose(g, g[::-1]) and len(g) == 2 * 9 + 1


def test_gaussian_smoothing_keeps_constants():
    assert np.allclose(gaussian_smooth(np.full((40, 40), 0.3), 2.0), 0.3)


def test_log_positive_on_dark_line_and_close_to_scipy():
    img = np.ones((N, N))
    img[:, 58:62] = 0.2                                # dark vertical line = "crack"
    R = log_response(img, sigma=3.0)
    assert R[60, 60] > 0.05                            # cracks give R > 0
    ref = 9.0 * gaussian_laplace(img, 3.0, mode="nearest")
    assert np.abs(R - ref).max() / np.abs(ref).max() < 0.05


def test_float32_close_to_float64():
    img = np.random.default_rng(1).random((80, 80))
    r64 = log_response(img, 3.0, dtype=np.float64)
    r32 = log_response(img.astype(np.float32), 3.0, dtype=np.float32)
    assert r32.dtype == np.float32
    assert np.abs(r32 - r64).max() / np.abs(r64).max() < 1e-4


# ------------------------------------------------------------------ busbars
def test_bands_from_rows():
    rows = np.zeros(20, bool)
    rows[3:6] = rows[10:12] = True
    assert bands_from_rows(rows) == [(3, 6), (10, 12)]


def test_detect_busbars_finds_synthetic_bands():
    img = np.full((300, 300), 0.8)
    for c in (50, 150, 250):
        img[c - 3:c + 4] = 0.2
    bands, _ = detect_busbars(img)
    centres = [(s + e - 1) / 2 for s, e in bands]
    assert np.allclose(centres, [50, 150, 250], atol=1)


def test_linear_fill_exact_for_linear_rows():
    img = np.tile(np.linspace(0, 1, 60)[:, None], (1, 30))   # I(i, j) linear in i
    rows = np.zeros(60, bool)
    rows[25:35] = True
    assert np.allclose(fill_rows(img, rows, "linear")[25:35], img[25:35])


def test_cubic_spline_exact_for_cubic_rows():
    # The not-a-knot spline reproduces any cubic polynomial exactly.
    t = np.linspace(-1, 1, 60)
    img = np.tile((t ** 3 - t)[:, None], (1, 5))
    rows = np.zeros(60, bool)
    rows[25:35] = True
    assert np.allclose(fill_rows(img, rows, "cubic")[25:35], img[25:35])


# ------------------------------------------------------------------ clustering
def test_elongation_line_vs_blob():
    line = np.c_[np.arange(60), np.zeros(60)]
    blob = np.argwhere(np.hypot(I[:21, :21] - 10, J[:21, :21] - 10) <= 8)
    assert elongation(line) > 6 and elongation(blob) < 1.5


def test_dbscan_separates_two_cracks():
    mask = np.zeros((100, 100), bool)
    mask[20, 10:60] = True                           # crack 1
    mask[70, 30:90] = True                           # crack 2, far away
    pts, labels = cluster_pixels(mask, eps=3, min_samples=3, min_cluster_size=10)
    assert labels.max() + 1 == 2 and (labels >= 0).all()
    f = crack_features(pts, labels, mask.shape)
    assert f["n_cracks"] == 2 and f["crack_length"] == 50 + 60


# ------------------------------------------------------------------ evaluation
def test_ecdf_counts_ties_half():
    ref = np.array([0, 0, 0, 1])
    assert ecdf(np.array([0.0]), ref)[0] == 3 / 8      # 3 ties -> 1.5 of 4
    assert ecdf(np.array([2.0]), ref)[0] == 1.0


def test_youden_threshold_separates_clean_data():
    score = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    y = np.array([False, False, False, True, True])
    t = youden_threshold(score, y)
    assert ((score >= t) == y).all()


# ------------------------------------------------------------------ runner
if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except AssertionError:
            failed += 1
            print(f"  FAIL  {name}")
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    raise SystemExit(1 if failed else 0)
