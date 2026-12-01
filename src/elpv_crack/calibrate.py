"""
Calibrate the detector to another camera with healthy cells from that camera.

    crack-calibrate healthy_mono/ --type mono --out my_camera.json
    crack-detect photos/ --type mono --model my_camera.json

Images from another EL camera differ in resolution, contrast and noise, so a
measurement value that is normal there may look unusual against the ELPV
cells. A calibration stores the measurements of healthy cells from your
camera. Then

- the percentile rule compares a cell with *your* healthy cells, and
- the logistic rule maps every measurement to the ELPV value at the same
  healthy-cell percentile before applying the weights (quantile mapping).

No defective cells are needed. Use cells you know are healthy, at least 20
per cell type (100 or more is better: with n cells, percentiles come in steps
of 1/n). Mono and poly are calibrated separately; run the command once per
type, giving the file of the first run as --model to the second.
"""
import argparse
import sys
from dataclasses import replace

import numpy as np
from joblib import Parallel, delayed

from . import __version__, LICENSE_NOTE
from .batch import find_images, IMAGE_SUFFIXES
from .detector import analyse, read_image
from .scoring import Model

MIN_CELLS = 20
GOOD_CELLS = 100


def _measure(path, params, measures):
    """Worker: all measurements of one image, or the error message."""
    try:
        return analyse(read_image(path), params, measures)["features"], ""
    except Exception as e:  # noqa: BLE001 - report the file, go on with the others
        return None, f"{type(e).__name__}: {e}"


def measure_all(files, model, n_jobs=-1):
    """Measurements of every image -> (list of feature dicts, list of (file, error))."""
    out = Parallel(n_jobs=n_jobs)(delayed(_measure)(f, model.params, model.measures) for f in files)
    feats = [f for f, _ in out if f is not None]
    errors = [(str(p), e) for p, (f, e) in zip(files, out) if f is None]
    return feats, errors


def calibrate(model, features, cell_type, description="", min_cells=MIN_CELLS):
    """New model whose healthy reference for `cell_type` is the given cells.

    features : list of feature dicts of healthy cells (from measure_all)
    The other cell type keeps its current reference (or calibration).
    """
    model.healthy(cell_type)                    # unknown type -> ValueError
    if len(features) < min_cells:
        raise ValueError(f"need at least {min_cells} healthy {cell_type} cells, got {len(features)}")
    keys = sorted(model.reference[cell_type])
    ref = {k: np.sort(np.array([f[k] for f in features], float)) for k in keys}
    cal = dict(description=description, reference={})
    if model.calibration:
        cal["reference"].update(model.calibration["reference"])
        cal["description"] = "; ".join(x for x in (model.calibration["description"], description) if x)
    cal["reference"][cell_type] = ref
    return replace(model, calibration=cal)


def flagged_share(model, features, cell_type):
    """Fraction of the given cells the model would call DEFECTIVE."""
    return float(np.mean([model.score(f, cell_type)[0] >= model.threshold for f in features]))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog="crack-calibrate",
        description="Calibrate crack-detect to your camera with images of HEALTHY cells "
                    f"(at least {MIN_CELLS}, better {GOOD_CELLS}+ per cell type).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n"
               "  crack-calibrate healthy_mono/ --type mono --out my_camera.json\n"
               "  crack-calibrate healthy_poly/ --type poly --model my_camera.json --out my_camera.json\n"
               "  crack-detect photos/ --type mono --model my_camera.json")
    ap.add_argument("images", nargs="+", metavar="IMAGE_OR_FOLDER",
                    help="images of healthy cells (one cell per image), or folders of them")
    ap.add_argument("--type", required=True, choices=["mono", "poly"], help="cell type of all images")
    ap.add_argument("--out", required=True, metavar="FILE", help="where to write the calibrated model")
    ap.add_argument("--model", metavar="FILE",
                    help="start from this model (e.g. one calibrated for the other cell type)")
    ap.add_argument("--recursive", action="store_true", help="also look for images in subfolders")
    ap.add_argument("--jobs", type=int, default=-1, metavar="N", help="parallel workers")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}\n{LICENSE_NOTE}")
    return ap.parse_args(argv)


def main(argv=None):
    """Entry point of `crack-calibrate`; returns the exit code (0 = written, 2 = error)."""
    args = parse_args(argv)

    def error(msg):
        print(f"crack-calibrate: error: {msg}", file=sys.stderr)
        return 2
    try:
        files = find_images(args.images, args.recursive)
        model = Model.load(args.model)
    except (OSError, ValueError) as e:
        return error(e)
    if not files:
        return error("no images found (looked for " + ", ".join(sorted(IMAGE_SUFFIXES)) + ")")
    print(f"Measuring {len(files)} healthy {args.type} cell image(s) ...")
    feats, errors = measure_all(files, model, args.jobs)
    for f, e in errors:
        print(f"  skipped {f}: {e}")
    try:
        new = calibrate(model, feats, args.type,
                        f"{len(feats)} healthy {args.type} cells from {', '.join(args.images)}")
    except ValueError as e:
        return error(e)
    new.save(args.out)

    before = {m: flagged_share(model.using(m), feats, args.type) for m in model.rules}
    after = {m: flagged_share(new.using(m), feats, args.type) for m in new.rules}
    print(f"Calibrated {args.type} with {len(feats)} healthy cells -> {args.out}")
    print("Share of YOUR healthy cells flagged as DEFECTIVE (should be small):")
    for m in new.rules:
        print(f"  {m:10s} rule: {100 * before[m]:5.1f} % before calibration, "
              f"{100 * after[m]:5.1f} % after")
    print("  (the 'after' numbers are measured on the same cells that were used to calibrate,")
    print("   so they are optimistic; check some known cells of your own to be sure)")
    if len(feats) < GOOD_CELLS:
        print(f"Note: {len(feats)} cells is few; {GOOD_CELLS} or more give steadier percentiles.")
    print(f"Use it with: crack-detect IMAGES --type {args.type} --model {args.out}")
    print("Note: the calibrated file still contains the ELPV-derived model, so it is for")
    print("non-commercial use only (CC BY-NC-SA 4.0; see the NOTICE file).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
