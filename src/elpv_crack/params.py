"""
Default pipeline parameters, the random seed and the number of workers.

Parameters marked "(tuned on TRAIN)" were chosen by looking only at the
training half of the ELPV data.
"""

SEED = 0          # single global seed; every RNG is derived from it
N_JOBS = -1       # joblib workers (-1 = all cores). Results do not depend on it.

DEFAULTS = dict(
    # preprocessing
    norm_lo=1.0, norm_hi=99.0,      # percentile stretch to [0, 1]
    border=10,                      # ignore this many pixels at the image border
    corner=45,                      # ignore corner triangles (cut corners of mono cells)
    dtype="float64",                # arithmetic precision of the whole pipeline
    noise_std=0.0,                  # std of added Gaussian noise (sensitivity study)
    # busbar removal
    bb_smooth=31,                   # median-filter window for the row-profile baseline
    bb_min_depth=0.10,              # minimal relative dip depth to call a row band a busbar
    bb_margin=4,                    # rows added on each side of a detected busbar
    fill_method="smoothing",        # "smoothing" spline, "cubic" (interpolating) or "linear"
    fill_window=8,                  # known rows used on each side for the spline
    fill_lam=10.0,                  # smoothing-spline penalty lambda (chosen in E2 on separate cells)
    ignore_filled=True,             # True: no crack candidates inside filled busbar rows
    # edge detection
    detector="log",                 # "log", "sobel" or "canny"
    sigma=3.0,                      # Gaussian scale (pixels)  (tuned on TRAIN)
    fd_step=1,                      # finite-difference step h (pixels) of the Laplacian stencil
    log_thr=0.035,                  # threshold on sigma^2 * LoG  (tuned on TRAIN)
    sobel_thr=0.06,                 # threshold on gradient magnitude (tuned on TRAIN)
    canny_low=0.03, canny_high=0.08,
    # clustering
    eps=3.0,                        # DBSCAN neighbourhood radius (pixels)
    min_samples=8,                  # DBSCAN core-point threshold
    metric="euclidean",             # distance used by DBSCAN
    min_cluster_size=30,            # clusters smaller than this are treated as noise
    min_elongation=6.0,             # keep only line-like clusters (length/width >= this)
    # features
    dark_alpha=0.5,                 # "dark" pixel: intensity < dark_alpha * median
)
