"""
Research configuration: paths, label definition, subset size.
The random seed and all pipeline parameters are in src/elpv_crack/params.py.

Every experiment reads its parameters through this file, so the numbers in the
report can be traced back to a single place.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"

# ---------------------------------------------------------------- parameters
# The seed, worker count and pipeline defaults live in the installable package.
from elpv_crack.params import SEED, N_JOBS, DEFAULTS  # noqa: E402,F401

# ---------------------------------------------------------------- labels
# ELPV gives a defect probability in {0, 1/3, 2/3, 1}.
# Positive class (defective): p >= 2/3.  Negative: p = 0.
# The uncertain p = 1/3 cells are excluded from the main metrics and reported apart.
POSITIVE_MIN_PROBA = 0.5

# Size of the fixed, stratified subset used for the (expensive) sensitivity sweeps.
SENS_SUBSET = 800
