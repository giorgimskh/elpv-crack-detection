"""
From features to a defect decision, and the model file that makes it possible.

Mono and poly cells look very different (poly has grain texture), so a raw
feature value means different things for the two types. Each feature is turned
into a *percentile among defect-free reference cells of the same type*:

    s_k(cell) = F_k,type( x_k(cell) ),   F = empirical CDF of the healthy cells

s = 0.95 means "more cracked than 95% of healthy cells of this type". The
score is the larger of the crack-length and dark-area percentiles, and the
cell is flagged as defective when the score reaches the threshold.

A `Model` holds everything needed for this decision: the pipeline parameters,
the feature values of the healthy reference cells and the threshold. The
bundled model (model.json) was built from the healthy cells of the ELPV
TRAIN half, so checking a cell does not need the dataset.
"""
import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

SCORE_FEATURES = ("crack_length", "dark_area")
CELL_TYPES = ("mono", "poly")
MODEL_FORMAT = 1


def ecdf(x, ref):
    """Empirical CDF of `ref` evaluated at x (ties count one half)."""
    ref = np.sort(ref)
    return (np.searchsorted(ref, x, "left") + np.searchsorted(ref, x, "right")) / (2.0 * len(ref))


@dataclass
class Model:
    """Pipeline parameters + healthy reference features per cell type + threshold."""
    params: dict
    reference: dict            # {"mono": {"crack_length": array, "dark_area": array}, "poly": {...}}
    threshold: float
    description: str = ""

    def n_healthy(self, cell_type):
        """Number of healthy reference cells of this type."""
        return len(self.reference[cell_type][SCORE_FEATURES[0]])

    def percentiles(self, features, cell_type):
        """Percentile of each score feature among the healthy reference cells of the same type."""
        if cell_type not in self.reference:
            raise ValueError(f"cell type must be one of {sorted(self.reference)}, got {cell_type!r}")
        ref = self.reference[cell_type]
        return {k: float(ecdf(np.array([features[k]]), ref[k])[0]) for k in SCORE_FEATURES}

    # ---------------------------------------------------------- file format
    def save(self, path):
        """Write the model as JSON (floats are stored exactly)."""
        data = dict(format=MODEL_FORMAT, description=self.description, params=self.params,
                    threshold=float(self.threshold),
                    reference={t: {k: np.sort(np.asarray(v, float)).tolist() for k, v in r.items()}
                               for t, r in self.reference.items()})
        Path(path).write_text(json.dumps(data, indent=1) + "\n")

    @classmethod
    def load(cls, path=None):
        """Read a model file; without a path, the model bundled with the package."""
        if path is None:
            text = resources.files("elpv_crack").joinpath("model.json").read_text()
        else:
            text = Path(path).read_text()
        data = json.loads(text)
        if data.get("format") != MODEL_FORMAT:
            raise ValueError(f"unsupported model format {data.get('format')!r}")
        reference = {t: {k: np.asarray(v, float) for k, v in r.items()}
                     for t, r in data["reference"].items()}
        return cls(data["params"], reference, float(data["threshold"]), data.get("description", ""))
