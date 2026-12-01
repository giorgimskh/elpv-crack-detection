"""
Check one solar cell: run the pipeline, score the features, decide.

    from elpv_crack import Detector
    result = Detector().check("cell.png", "mono")
    print(result.defective, result.score)
"""
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np

from .busbar import bands_from_rows
from .clustering import (cluster_pixels, keep_elongated, crack_features, dark_area_fraction,
                         dark_pixels)
from .measures import extra_measures
from .pipeline import stage_mask
from .scoring import Model

CELL_SIZE = (300, 300)


def to_grey(img):
    """Any grey or colour image -> 2-D float array of grey values (bit depth kept,
    e.g. 16-bit camera images keep their full range)."""
    img = np.asarray(img)
    if img.ndim == 3:
        from skimage import color
        img = img[..., :3] if img.shape[2] >= 3 else img[..., 0]
        img = color.rgb2gray(img) if img.ndim == 3 else img
    if img.ndim != 2:
        raise ValueError(f"expected a 2-D grey or 3-D colour image, got shape {img.shape}")
    return img.astype(float)


def to_cell_image(img):
    """Any grey or colour image -> 300x300 uint8 grey values, like the ELPV cells.

    A 300x300 uint8 grey image is returned unchanged; anything else is converted
    to grey, resized and stretched to the full 0-255 range.
    """
    img = np.asarray(img)
    if img.shape == CELL_SIZE and img.dtype == np.uint8:
        return img
    img = to_grey(img)
    if img.shape != CELL_SIZE:
        from skimage import transform
        img = transform.resize(img, CELL_SIZE, anti_aliasing=True, preserve_range=True)
    img = (img - img.min()) / max(np.ptp(img), 1e-12) * 255
    return img.astype(np.uint8)


def load_image(path):
    """Read an image file as it is stored (any size, bit depth and colour)."""
    from skimage import io
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    with open(path, "rb") as fh:        # read ourselves, so the file is always closed again
        data = fh.read()                # (Windows cannot delete a file that is still open)
    try:
        return io.imread(BytesIO(data))
    except Exception:  # the image libraries raise many different errors
        raise ValueError(f"cannot read {path} as an image") from None


def read_image(path):
    """Read an image file as a 300x300 uint8 grey-value array."""
    return to_cell_image(load_image(path))


def analyse(raw, p, measures=None):
    """Run the pipeline step by step and keep every intermediate result.
    measures: settings of the extra measurements (None = defaults)."""
    filled, valid, mask, rows = stage_mask(raw, p)
    pts, clusters = cluster_pixels(mask, p["eps"], p["min_samples"], p["metric"],
                                   p["min_cluster_size"])
    cracks = keep_elongated(pts, clusters, p["min_elongation"])
    f = crack_features(pts, cracks, mask.shape)
    f["dark_area"] = dark_area_fraction(filled, valid, p["dark_alpha"])
    f.update(extra_measures(filled, valid, mask, measures))
    return dict(params=p, raw=raw, filled=filled, valid=valid, mask=mask, bands=bands_from_rows(rows),
                dark=dark_pixels(filled, valid, p["dark_alpha"]),
                pts=pts, n_clusters=len(set(clusters[clusters >= 0])), cracks=cracks,
                features={k: float(v) for k, v in f.items()})


@dataclass
class Result:
    """Outcome of checking one cell."""
    cell_type: str
    features: dict             # n_cracks, crack_length (px), crack_area (px), dark_area (fraction), ...
    percentiles: dict          # crack_length, dark_area among healthy reference cells (0-1)
    score: float               # logistic: probability of a defect; percentile: max of the percentiles
    threshold: float
    n_healthy: int             # number of healthy reference cells of this type
    stages: dict = field(repr=False, default_factory=dict)   # intermediate images
    method: str = "logistic"   # decision rule that gave the score
    contributions: dict = field(default_factory=dict)        # logistic: log-odds added per measurement
    calibrated: bool = False   # True if the healthy reference cells came from crack-calibrate

    @property
    def defective(self):
        """True if a crack is suspected."""
        return self.score >= self.threshold

    def to_dict(self):
        """Plain numbers only (for JSON output)."""
        out = dict(cell_type=self.cell_type, defective=bool(self.defective), method=self.method,
                   score=self.score, threshold=self.threshold, calibrated=self.calibrated,
                   percentiles=self.percentiles, features=self.features)
        if self.contributions:
            out["contributions"] = self.contributions
        return out


class Detector:
    """Crack detector with a fixed model (by default the one bundled with the package)."""

    def __init__(self, model=None, method=None):
        """model : Model, model file, or None for the bundled model
        method   : "logistic" or "percentile" (None = the model's own rule)"""
        self.model = model if isinstance(model, Model) else Model.load(model)
        if method is not None:
            self.model = self.model.using(method)

    @property
    def params(self):
        """The pipeline parameters the model was built with."""
        return self.model.params

    def check(self, image, cell_type):
        """Check one cell.

        image     : file path, or an array (300x300 uint8 is used as is,
                    anything else is converted like an image file)
        cell_type : "mono" or "poly"
        """
        raw = read_image(image) if isinstance(image, (str, Path)) else to_cell_image(image)
        m = self.model
        m.healthy(cell_type)                    # unknown cell type -> ValueError before any work
        a = analyse(raw, self.params, m.measures)
        score, d = m.score(a["features"], cell_type)
        if "logit" in d:
            a["intercept"] = m.rules["logistic"]["intercept"]
        return Result(cell_type, a["features"], d["percentiles"], score, m.threshold,
                      m.n_healthy(cell_type), a, m.method, d.get("contributions", {}),
                      m.calibrated(cell_type))
