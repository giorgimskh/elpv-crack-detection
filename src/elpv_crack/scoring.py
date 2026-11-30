"""
From features to a defect decision, and the model file that makes it possible.

Two decision rules are stored in every model:

percentile (the rule of the report)
    Mono and poly cells look very different (poly has grain texture), so a raw
    feature value means different things for the two types. Crack length and
    dark area are each turned into a *percentile among healthy reference cells
    of the same type*,  s_k = F_k,type(x_k),  and the score is the larger one.
    s = 0.95 means "more cracked than 95% of healthy cells of this type".

logistic (default, more accurate)
    Six measurements are transformed with  t(x) = log(1 + 100 x),  standardised,
    extended by their product with a poly indicator (so mono and poly get their
    own weights), and combined by logistic regression:

        P(defective) = 1 / (1 + exp(-(b + sum_j w_j z_j)))

    Fitted on the ELPV TRAIN half; the threshold is Youden's J on out-of-fold
    TRAIN predictions (code/build_model.py).

A `Model` holds the pipeline parameters, the measurement settings, the feature
values of the healthy reference cells (ELPV TRAIN), both rules and optionally a
*calibration*: the features of healthy cells from your own camera
(`crack-calibrate`). With a calibration, percentiles are taken among your
healthy cells, and the logistic rule first maps each of your measurements to
the ELPV value at the same healthy-cell percentile (quantile mapping), so the
rule sees values on the scale it was trained on. Values beyond all of your
healthy cells (clear defects) are not clipped but extended linearly.
"""
import json
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path

import numpy as np

from .measures import MEASURE_DEFAULTS

SCORE_FEATURES = ("crack_length", "dark_area")     # features of the percentile rule
CELL_TYPES = ("mono", "poly")
METHODS = ("logistic", "percentile")
MODEL_FORMAT = 2


def ecdf(x, ref):
    """Empirical CDF of `ref` evaluated at x (ties count one half)."""
    ref = np.sort(ref)
    return (np.searchsorted(ref, x, "left") + np.searchsorted(ref, x, "right")) / (2.0 * len(ref))


def log_transform(x):
    """t(x) = sign(x) log(1 + 100 |x|): spreads out the many small values."""
    x = np.asarray(x, float)
    return np.sign(x) * np.log1p(np.abs(x) * 100)


def design_matrix(F, is_poly, features):
    """Rows of the logistic rule: t(features), poly indicator, t(features) * poly."""
    X = np.column_stack([log_transform(F[k]) for k in features] + [np.asarray(is_poly, float)])
    return np.column_stack([X, X[:, :-1] * X[:, -1:]])


@dataclass
class Model:
    """Pipeline parameters, healthy reference features, decision rules, optional calibration."""
    params: dict
    reference: dict            # {"mono": {feature: sorted array}, "poly": {...}}  healthy ELPV TRAIN
    rules: dict                # {"percentile": {...}, "logistic": {...}}
    method: str = "logistic"   # rule used by score()
    measures: dict = field(default_factory=lambda: dict(MEASURE_DEFAULTS))
    description: str = ""
    calibration: dict | None = None   # {"description": str, "reference": {type: {feature: array}}}

    # ---------------------------------------------------------- basics
    @property
    def threshold(self):
        """Threshold of the rule in use."""
        return self.rules[self.method]["threshold"]

    def using(self, method):
        """The same model with another decision rule ("logistic" or "percentile")."""
        if method not in self.rules:
            raise ValueError(f"this model has no {method!r} rule (it has {sorted(self.rules)})")
        return replace(self, method=method)

    def calibrated(self, cell_type):
        """True if healthy cells of this type from another camera were given (crack-calibrate)."""
        return bool(self.calibration) and cell_type in self.calibration["reference"]

    def healthy(self, cell_type):
        """Feature values of the healthy cells percentiles are taken among."""
        self._check_type(cell_type)
        if self.calibrated(cell_type):
            return self.calibration["reference"][cell_type]
        return self.reference[cell_type]

    def n_healthy(self, cell_type):
        """Number of healthy reference cells of this type."""
        return len(self.healthy(cell_type)[SCORE_FEATURES[0]])

    def _check_type(self, cell_type):
        if cell_type not in self.reference:
            raise ValueError(f"cell type must be one of {sorted(self.reference)}, got {cell_type!r}")

    # ---------------------------------------------------------- scoring
    def percentiles(self, features, cell_type, keys=SCORE_FEATURES):
        """Percentile of each feature among the healthy reference cells of the same type."""
        ref = self.healthy(cell_type)
        return {k: float(ecdf(np.array([features[k]]), ref[k])[0]) for k in keys}

    def to_reference_scale(self, features, cell_type, keys):
        """With a calibration: each value -> the ELPV healthy value at the same percentile."""
        if not self.calibrated(cell_type):
            return {k: float(features[k]) for k in keys}
        local, src = self.calibration["reference"][cell_type], self.reference[cell_type]
        u = self.percentiles(features, cell_type, keys)
        out = {}
        for k in keys:
            x, lo, hi = float(features[k]), float(local[k][0]), float(local[k][-1])
            if lo <= x <= hi:
                out[k] = float(np.quantile(src[k], u[k]))
                continue
            # beyond all healthy cells (e.g. a big defect): do not clip, extend linearly,
            # with the ratio of the spreads (median to the end) of the two healthy sets
            end, s_end = (hi, src[k][-1]) if x > hi else (lo, src[k][0])
            spread, s_spread = end - np.median(local[k]), s_end - np.median(src[k])
            ratio = s_spread / spread if spread != 0 and s_spread / spread > 0 else 1.0
            out[k] = float(s_end + (x - end) * ratio)
        return out

    def score(self, features, cell_type):
        """Score of one cell -> (score, details). Defective if score >= threshold.

        details: "percentiles" (always) and, for the logistic rule, "contributions":
        how much each measurement adds to the log-odds b + sum_j w_j z_j.
        """
        pct = self.percentiles(features, cell_type)
        if self.method == "percentile":
            return max(pct[k] for k in self.rules["percentile"]["features"]), dict(percentiles=pct)
        r = self.rules["logistic"]
        keys = r["features"]
        x = self.to_reference_scale(features, cell_type, keys)
        X = design_matrix({k: [x[k]] for k in keys}, [cell_type == "poly"], keys)[0]
        terms = np.asarray(r["coef"]) * (X - np.asarray(r["mean"])) / np.asarray(r["scale"])
        n = len(keys)
        contrib = {k: float(terms[j] + terms[n + 1 + j]) for j, k in enumerate(keys)}
        contrib["cell type"] = float(terms[n])
        logit = float(r["intercept"] + terms.sum())
        return float(1.0 / (1.0 + np.exp(-logit))), dict(percentiles=pct, contributions=contrib,
                                                          logit=logit)

    # ---------------------------------------------------------- file format
    def save(self, path):
        """Write the model as JSON (floats are stored exactly)."""
        def ref_json(ref):
            return {t: {k: np.sort(np.asarray(v, float)).tolist() for k, v in r.items()}
                    for t, r in ref.items()}
        data = dict(format=MODEL_FORMAT, description=self.description, method=self.method,
                    params=self.params, measures=self.measures, rules=self.rules,
                    reference=ref_json(self.reference),
                    calibration=None if not self.calibration else
                    dict(description=self.calibration.get("description", ""),
                         reference=ref_json(self.calibration["reference"])))
        Path(path).write_text(json.dumps(data, indent=1) + "\n")
        return Path(path)

    @classmethod
    def load(cls, path=None):
        """Read a model file; without a path, the model bundled with the package."""
        if path is None:
            text = resources.files("elpv_crack").joinpath("model.json").read_text()
        else:
            text = Path(path).read_text()
        data = json.loads(text)

        def ref_np(ref):
            return {t: {k: np.asarray(v, float) for k, v in r.items()} for t, r in ref.items()}
        fmt = data.get("format")
        if fmt == 1:        # first version: percentile rule only
            rules = dict(percentile=dict(features=list(SCORE_FEATURES),
                                         threshold=float(data["threshold"])))
            return cls(data["params"], ref_np(data["reference"]), rules, "percentile",
                       description=data.get("description", ""))
        if fmt != MODEL_FORMAT:
            raise ValueError(f"unsupported model format {fmt!r}")
        cal = data.get("calibration")
        if cal:
            cal = dict(description=cal.get("description", ""), reference=ref_np(cal["reference"]))
        return cls(data["params"], ref_np(data["reference"]), data["rules"], data["method"],
                   data["measures"], data.get("description", ""), cal)
