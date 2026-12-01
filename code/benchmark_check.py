"""
How well does the detector work on EL cells that are not from ELPV?

    cd code
    python benchmark_data.py        # once: download the benchmark (about 130 MB)
    python benchmark_check.py       # about 15 s

The cells come from four other sources (two module test labs, a module maker and
a research centre; see benchmark_data.py) with hand-drawn defect masks. A cell
counts as defective if its mask marks a crack or an inactive (dark) area, the
two things this tool looks for. The masks also mark other defects (finger
interruptions, material faults, ...); cells with only those count as healthy,
and the share of them flagged is listed separately.

Each cell is cut out of its benchmark image first (the images show parts of the
neighbouring cells too; see benchmark_data.py). The detector expects busbars
running across the cell, as in ELPV; most cells here have them running down, so
those cells are turned by 90 degrees first, with the same test that
crack-detect --module uses. The cell type (mono / poly) is taken from the mask,
as a user would know it.

Calibration ("calibrated" rows): for each source and cell type, the cells
without a crack or inactive area are split by module into two halves; the
detector is calibrated with one half and scores the cells of the modules in the
other half, and the other way round, so no cell is scored by a calibration that
used it. Sources with fewer than 20 such cells of a type per half keep the ELPV
reference for that type.
"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from elpv_crack import Model
from elpv_crack.calibrate import calibrate, MIN_CELLS
from elpv_crack.detector import analyse, to_cell_image
from elpv_crack.module import busbars_vertical

from benchmark_data import load_benchmark, SOURCES


def _measure(cell, model):
    raw = to_cell_image(cell["image"])
    if busbars_vertical([raw]):         # the same test module mode uses
        raw = np.ascontiguousarray(np.rot90(raw))
    return analyse(raw, model.params, model.measures)["features"]


def _measure_chunk(chunk, model):
    return [_measure(cell, model) for cell in chunk]


def module_of(name):
    return "_".join(name.split("_")[:2])


def calibrated_scores(base, cells, F, method):
    """Scores with 2-fold calibration per source and cell type (see the docstring)."""
    scores = np.full(len(cells), np.nan)
    rng = np.random.default_rng(0)
    for src in SOURCES:
        idx = [k for k, c in enumerate(cells) if c["source"] == src]
        modules = sorted({module_of(cells[k]["name"]) for k in idx})
        half = {m: h for m, h in zip(rng.permutation(modules), np.arange(len(modules)) % 2)}
        for fold in (0, 1):
            model = base
            for t in ("mono", "poly"):
                healthy = [F[k] for k in idx if half[module_of(cells[k]["name"])] != fold
                           and cells[k]["type"] == t and not cells[k]["labels"]["defective"]]
                if len(healthy) >= MIN_CELLS:
                    model = calibrate(model, healthy, t)
            model = model.using(method)
            for k in idx:
                if half[module_of(cells[k]["name"])] == fold:
                    scores[k] = model.score(F[k], cells[k]["type"])[0]
    return scores


def report(name, s, thr, cells, sel):
    """One table row for the cells in `sel` (bool array)."""
    lab = [c["labels"] for c in cells]
    y = np.array([l["defective"] for l in lab])
    other = np.array([bool(l["other"]) for l in lab])
    crack = np.array([l["crack"] for l in lab])
    inact = np.array([l["inactive"] for l in lab])
    pred = s >= thr
    auc = roc_auc_score(y[sel], s[sel]) if 0 < y[sel].sum() < sel.sum() else np.nan

    def rate(m):
        return f"{pred[m].mean():6.1%}" if m.any() else "     -"
    print(f"   {name:24s} {auc:6.3f} {np.mean(pred[sel] == y[sel]):8.1%} {rate(sel & y):>8s} "
          f"{rate(sel & crack & ~inact):>8s} {rate(sel & inact):>8s} {rate(sel & ~y):>8s} "
          f"{rate(sel & ~y & ~other):>8s} {rate(sel & ~y & other):>8s}")


def main():
    cells = load_benchmark()
    base = Model.load()
    chunks = np.array_split(np.arange(len(cells)), 32)
    # each job gets only its own cells: a closure over `cells` would copy all
    # images into every job and fill the memory
    parts = Parallel(n_jobs=-1)(delayed(_measure_chunk)([cells[k] for k in ks], base)
                                for ks in chunks)
    F = [f for part in parts for f in part]
    y = np.array([c["labels"]["defective"] for c in cells])
    print(f"{len(cells)} cells from {len(SOURCES)} sources, {y.sum()} with a crack or "
          f"inactive area\n")
    head = (f"   {'':24s} {'AUC':>6s} {'accuracy':>8s} {'defects':>8s} {'crack':>8s} "
            f"{'inactive':>8s} {'healthy':>8s} {'clean':>8s} {'other':>8s}")
    sub = (f"   {'':24s} {'':>6s} {'':>8s} {'---- found ----':>26s} "
           f"{'------ flagged ------':>26s}")
    rows = {}
    for method in ("logistic", "percentile"):
        m = base.using(method)
        rows[("ELPV model", method)] = (np.array([m.score(f, c["type"])[0]
                                                  for f, c in zip(F, cells)]), m.threshold)
        rows[("calibrated", method)] = (calibrated_scores(base, cells, F, method), m.threshold)
    for src in ("all",) + SOURCES:
        sel = np.array([src in ("all", c["source"]) for c in cells])
        print(f"{src}: {sel.sum()} cells, {y[sel].sum()} defective")
        print(head)
        print(sub)
        for (model, method), (s, thr) in rows.items():
            report(f"{model}, {method}", s, thr, cells, sel)
        print()
    print("defects found: share of cells with a crack or inactive area that are flagged;")
    print("crack: cells with a crack but no inactive area; inactive: cells with an inactive area;")
    print("healthy: cells with neither, split into clean (no defect marked at all) and")
    print("other (only defects this tool is not built for, e.g. finger interruptions).")

    # bigger cracks are easier: found share by crack size (pixels in the cell's mask)
    s, thr = rows[("ELPV model", "logistic")]
    px = np.array([c["labels"]["pixels"].get("crack", 0) for c in cells])
    only = np.array([c["labels"]["crack"] and not c["labels"]["inactive"] for c in cells])
    edges = np.percentile(px[only], [0, 33.3, 66.7, 100])
    print("\ncracks without inactive area, by size (ELPV model, logistic):")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = only & (px >= lo) & (px <= hi)
        print(f"   {int(lo):6d}-{int(hi):6d} crack pixels: {m.sum():4d} cells, "
              f"{np.mean(s[m] >= thr):.1%} found")


if __name__ == "__main__":
    main()
