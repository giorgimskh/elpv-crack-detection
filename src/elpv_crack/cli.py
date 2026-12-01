"""
The `crack-detect` command.

    crack-detect cell.png --type mono                     # one image, every step explained
    crack-detect cell.png --type poly --figure stages.png
    crack-detect photos/ --type mono --csv report.csv --overlay overlays/   # many images
"""
import argparse
import json
import sys
from pathlib import Path

from . import __version__, LICENSE_NOTE
from .batch import IMAGE_SUFFIXES, find_images
from .detector import Detector
from .scoring import Model

WIDTH = 62


MEASURE_TEXT = {        # how each measurement of the logistic rule is shown
    "dark_area_high": ("dim area (< 80 % of median)", lambda v: f"{100 * v:.1f} %"),
    "dark_area_low": ("dead area (< 30 % of median)", lambda v: f"{100 * v:.1f} %"),
    "line_fine": ("fine line response", lambda v: f"{100 * v:.2f} % of pixels"),
    "line_coarse": ("wide dark bands", lambda v: f"{100 * v:.2f} % of pixels"),
    "crack_area": ("crack area", lambda v: f"{v:.0f} px"),
    "candidate_pixels": ("candidate pixels", lambda v: f"{v:.0f} px"),
}


def explain(result):
    """One line per pipeline step, with its parameters and intermediate result."""
    a, p, f, pct = result.stages, result.stages["params"], result.features, result.percentiles
    fill = "interpolation" if p["fill_method"] == "linear" else "spline"
    bands = ", ".join(f"{s}-{e - 1}" for s, e in a["bands"]) or "-"
    ref = (f"{result.n_healthy} healthy {result.cell_type} cells"
           + (" from your camera (calibrated)" if result.calibrated else " of the ELPV reference"))
    lines = [
        f"Step 1    : normalised to [0, 1] (percentiles {p['norm_lo']:g}-{p['norm_hi']:g})",
        f"Step 2    : {len(a['bands'])} busbar band(s) found in rows {bands}; "
        f"filled by {p['fill_method']} {fill}",
        f"Step 3    : Laplacian of Gaussian (sigma = {p['sigma']:g}) thresholded at "
        f"{p['log_thr']:g} -> {int(a['mask'].sum()):,} candidate crack pixels",
        f"Step 4    : DBSCAN (eps = {p['eps']:g}, min_samples = {p['min_samples']}) -> "
        f"{a['n_clusters']} cluster(s); {int(f['n_cracks'])} line-like "
        f"(elongation >= {p['min_elongation']:g}) kept as cracks",
        f"Step 5    : features  crack length = {f['crack_length']:.0f} px, "
        f"dark area = {100 * f['dark_area']:.1f} % of the cell",
    ]
    if result.method == "percentile":
        lines += [
            f"Step 6    : percentile among {ref} (100 = above all of them, ties count half):",
            f"              crack length percentile = {100 * pct['crack_length']:.1f}",
            f"              dark area    percentile = {100 * pct['dark_area']:.1f}",
            f"            score = max of the two = {result.score:.3f}   "
            f"(threshold: {result.threshold:.3f})",
        ]
        return lines
    c = result.contributions
    lines.append("Step 6    : logistic rule; what each measurement adds to the evidence "
                 "(+ = towards defective):")
    for k in sorted((k for k in c if k in MEASURE_TEXT), key=lambda k: -abs(c[k])):
        name, fmt = MEASURE_TEXT[k]
        lines.append(f"              {name:30s} {fmt(f[k]):>16s}   {c[k]:+6.2f}")
    base = result.stages.get("intercept", 0.0) + c.get("cell type", 0.0)
    lines.append(f"              {'starting point for a ' + result.cell_type + ' cell':30s} "
                 f"{'':>16s}   {base:+6.2f}")
    lines.append(f"              {'total (log-odds)':30s} {'':>16s}   {base + sum(c[k] for k in c if k != 'cell type'):+6.2f}")
    if result.calibrated:
        lines.append(f"            (values first mapped to the ELPV scale via {ref})")
    lines.append(f"            probability of a defect = {result.score:.3f}   "
                 f"(threshold: {result.threshold:.3f})")
    return lines


def verdict(result):
    """The decision in words."""
    return "DEFECTIVE (crack suspected)" if result.defective else "OK (no crack found)"


def parse_args(argv=None):
    """Command-line options."""
    ap = argparse.ArgumentParser(
        prog="crack-detect",
        description="Check solar-cell electroluminescence (EL) images for cracks. "
                    "One image: every step of the decision is explained. Several images "
                    "or a folder: one line per image and a summary.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n"
               "  crack-detect cell.png --type mono\n"
               "  crack-detect cell.png --type poly --figure stages.png\n"
               "  crack-detect photos/ --type mono --csv report.csv --overlay overlays/\n"
               "  crack-detect a.png b.png --type poly --json")
    ap.add_argument("images", nargs="+", metavar="IMAGE_OR_FOLDER",
                    help="image(s) of ONE cell each (png, jpg, tif, bmp), or folders of them; "
                         "every image is resized to 300x300")
    ap.add_argument("--type", required=True, choices=["mono", "poly"],
                    help="cell type of all images: mono- or polycrystalline silicon")
    ap.add_argument("--csv", metavar="FILE", help="write a CSV report with one line per image")
    ap.add_argument("--overlay", metavar="FOLDER",
                    help="save each image with its cracks in red (frame: green = OK, red = DEFECTIVE)")
    ap.add_argument("--figure", metavar="PNG",
                    help="single image only: save a picture of all pipeline stages (needs matplotlib)")
    ap.add_argument("--json", action="store_true", help="print the result(s) as JSON only")
    ap.add_argument("--recursive", action="store_true", help="also look for images in subfolders")
    ap.add_argument("--jobs", type=int, default=-1, metavar="N",
                    help="parallel workers for several images (default: all cores)")
    ap.add_argument("--model", metavar="FILE",
                    help="use another model file, e.g. one made by crack-calibrate")
    ap.add_argument("--method", choices=["logistic", "percentile"],
                    help="decision rule: logistic (default, more accurate) or percentile "
                         "(the simpler rule of the report)")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}\n{LICENSE_NOTE}")
    return ap.parse_args(argv)


def error(msg):
    """Print an error message; returns the error exit code."""
    print(f"crack-detect: error: {msg}", file=sys.stderr)
    return 2


def check_single(args, path):
    """One image: explain every step; optional overlay and stage figure."""
    try:
        result = Detector(args.model, args.method).check(path, args.type)
    except (OSError, ValueError) as e:
        return error(e)
    extra = {}
    if args.overlay:
        from .batch import overlay_names
        from .viz import save_overlay
        extra["overlay"] = str(save_overlay(result, Path(args.overlay) / overlay_names([path])[0]))
    if args.figure:
        from .viz import save_stage_figure
        title = (f"{path.name} ({args.type}): {'DEFECTIVE' if result.defective else 'OK'}, "
                 f"score {result.score:.3f}")
        try:
            extra["figure"] = str(save_stage_figure(result, args.figure, title))
        except ImportError as e:
            return error(e)

    if args.json:
        print(json.dumps(dict(file=str(path), **result.to_dict(), **extra), indent=2))
        return 0
    print("=" * WIDTH)
    print(f" Crack check: {path} ({args.type})")
    print("=" * WIDTH)
    print("\n".join(explain(result)))
    print("-" * WIDTH)
    print(f"RESULT    : {verdict(result)}")
    if "overlay" in extra:
        print(f"Overlay   : {extra['overlay']}")
    if "figure" in extra:
        print(f"Figure    : {extra['figure']}")
    return 0


def check_batch(args, files):
    """Several images: one line each (in input order), a summary, optional CSV."""
    from .batch import check_many, write_csv
    try:
        model = Model.load(args.model)
        if args.method:
            model = model.using(args.method)
    except (OSError, ValueError) as e:
        return error(e)
    show_progress = not args.json and sys.stderr.isatty()
    if not args.json:
        print(f"Checking {len(files)} image(s) as {args.type} cells ...")
        print(f"{'verdict':10s} {'score':>6s}  file")
    rows = []
    for k, row in enumerate(check_many(files, args.type, model, args.overlay, args.jobs), 1):
        rows.append(row)
        if show_progress:
            print("\r" + " " * 30 + "\r", end="", file=sys.stderr)
        if not args.json:
            score = f"{row.score:6.3f}" if row.score is not None else "     -"
            line = f"{row.verdict:10s} {score}  {row.file}"
            print(line + (f"   ({row.error})" if row.error else ""), flush=True)
        if show_progress and k < len(files):
            print(f"\r  {k}/{len(files)} done ...", end="", file=sys.stderr, flush=True)

    counts = {v: sum(r.verdict == v for r in rows) for v in ("DEFECTIVE", "OK", "ERROR")}
    if args.csv:
        write_csv(rows, args.csv)
    if args.json:
        print(json.dumps([r.to_dict() for r in rows], indent=2))
    else:
        print("-" * WIDTH)
        print(f"{len(rows)} image(s): {counts['DEFECTIVE']} DEFECTIVE, {counts['OK']} OK, "
              f"{counts['ERROR']} error(s)")
        if args.csv:
            print(f"Report    : {args.csv}")
        if args.overlay:
            print(f"Overlays  : {args.overlay}")
    return 2 if counts["ERROR"] else 0


def main(argv=None):
    """Entry point of `crack-detect`; returns the exit code (0 = all images checked, 2 = error)."""
    args = parse_args(argv)
    try:
        files = find_images(args.images, args.recursive)
    except FileNotFoundError as e:
        return error(e)
    if not files:
        return error("no images found (looked for " + ", ".join(sorted(IMAGE_SUFFIXES)) + ")")
    single = len(args.images) == 1 and Path(args.images[0]).is_file()
    if args.figure and not single:
        return error("--figure works for a single image only")
    if single and not args.csv:
        return check_single(args, files[0])
    return check_batch(args, files)


if __name__ == "__main__":
    sys.exit(main())
