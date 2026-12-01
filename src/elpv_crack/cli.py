"""
The `crack-detect` command.

    crack-detect cell.png --type mono                     # one image, every step explained
    crack-detect cell.png --type poly --figure stages.png
    crack-detect photos/ --type mono --csv report.csv --overlay overlays/   # many images
    crack-detect module.png --type mono --module          # a whole module, cell by cell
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
               "  crack-detect a.png b.png --type poly --json\n"
               "  crack-detect module.png --type mono --module --overlay overlays/\n"
               "  crack-detect modules/ --type poly --module --grid 6x10 --csv cells.csv")
    ap.add_argument("images", nargs="+", metavar="IMAGE_OR_FOLDER",
                    help="image(s) of ONE cell each (png, jpg, tif, bmp), or folders of them; "
                         "every image is resized to 300x300. With --module: images of whole modules")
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
    mod = ap.add_argument_group("whole modules")
    mod.add_argument("--module", action="store_true",
                     help="each image shows a whole module: find it, straighten it, find the "
                          "cell grid and check every cell (CSV: one line per cell)")
    mod.add_argument("--grid", metavar="ROWSxCOLS",
                     help="cells of the module, e.g. 6x10 (default: counted from the image)")
    mod.add_argument("--save-cells", metavar="FOLDER",
                     help="save every cell as <image>_<cell>.png, e.g. for crack-calibrate")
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


MAP = {False: ".", True: "X"}


def cell_map(mres):
    """The module as a grid of . (OK) and X (DEFECTIVE), rows A, B, ..., columns 1, 2, ..."""
    from .module import cell_label
    rows, cols = mres.grid
    w = max(2, len(str(cols)))
    lines = ["            " + "    " + " ".join(f"{j + 1:>{w}d}" for j in range(cols))]
    for i in range(rows):
        lab = cell_label(i, 0)[:-1]
        lines.append(f"            {lab:>3s} "
                     + " ".join(f"{MAP[mres.is_defective(i, j)]:>{w}s}" for j in range(cols)))
    return lines


def check_modules(args, files):
    """--module: each image is a whole module; every cell is checked."""
    from .module import check_module, csv_rows, parse_grid, save_cells
    from .batch import MODULE_CSV_COLUMNS, overlay_names, write_csv
    if args.figure:
        return error("--figure works for single cells only, not with --module")
    try:
        grid = parse_grid(args.grid) if args.grid else None
        model = Model.load(args.model)
        if args.method:
            model = model.using(args.method)
        model.healthy(args.type)
    except (OSError, ValueError) as e:
        return error(e)
    single = len(files) == 1
    stems = [n[:-len("_overlay.png")] for n in overlay_names(files)]
    rows, results, n_bad = [], [], 0
    if not args.json and not single:
        print(f"Checking {len(files)} module image(s) as {args.type} cells ...")
        print(f"{'verdict':10s} {'cells':>7s}  file")
    for path, stem in zip(files, stems):
        try:
            m = check_module(path, args.type, model, grid=grid, n_jobs=args.jobs)
        except (OSError, ValueError) as e:
            n_bad += 1
            msg = f"{type(e).__name__}: {e}" if not single else str(e)
            rows += csv_rows(path, error=msg)
            results.append(dict(file=str(path), error=msg))
            if single:
                return error(f"{path}: {e}")
            if not args.json:
                print(f"{'ERROR':10s} {'-':>7s}  {path}   ({msg})", flush=True)
            continue
        extra = {}
        if args.overlay:
            from .viz import save_module_overlays
            extra["overlay"] = [str(p) for p in save_module_overlays(m, args.overlay, stem)]
        if args.save_cells:
            extra["cells_saved"] = len(save_cells(m, args.save_cells, stem))
        rows += csv_rows(path, m, overlay=extra.get("overlay", [""])[0])
        results.append(dict(file=str(path), **m.to_dict(), **extra))
        bad = m.defective_labels()
        n = m.grid[0] * m.grid[1]
        if args.json:
            continue
        if single:
            print_module(args, path, m, extra)
        else:
            verdict_ = "DEFECTIVE" if bad else "OK"
            more = f"   ({', '.join(bad)})" if bad else ""
            print(f"{verdict_:10s} {len(bad):>3d}/{n:<3d}  {path}{more}", flush=True)
    if args.csv:
        write_csv(rows, args.csv, MODULE_CSV_COLUMNS)
    if args.json:
        print(json.dumps(results[0] if single else results, indent=2))
    elif not single:
        ok = [r for r in results if "error" not in r]
        print("-" * WIDTH)
        print(f"{len(results)} module(s): {sum(r['defective'] for r in ok)} with defective cells, "
              f"{sum(not r['defective'] for r in ok)} OK, {n_bad} error(s)")
        if args.csv:
            print(f"Report    : {args.csv}")
        if args.overlay:
            print(f"Overlays  : {args.overlay}")
        if args.save_cells:
            print(f"Cells     : {args.save_cells}")
    elif args.csv:
        print(f"Report    : {args.csv}")
    return 2 if n_bad else 0


def print_module(args, path, m, extra):
    """Explain the result of one module."""
    from .module import DARK_CELL
    rows, cols = m.grid
    first = next(r for row in m.cells for r in row)
    bad = [(lab, i, j, r) for lab, i, j, r in m.items() if m.is_defective(i, j)]
    corners = "  ".join(f"({x:.0f}, {y:.0f})" for x, y in m.corners)
    print("=" * WIDTH)
    print(f" Module check: {path} ({args.type})")
    print("=" * WIDTH)
    print(f"Outline   : corners (x, y) {corners}")
    print(f"Grid      : {rows} x {cols} cells "
          + ("(given with --grid)" if m.grid_given else "(counted; set it with --grid if wrong)"))
    if m.rotated:
        print("Busbars   : vertical, so every cell was turned 90 degrees before checking")
    rule = "probability of a defect" if first.method == "logistic" else "percentile score"
    print(f"Cells     : . = OK, X = DEFECTIVE: {first.method} rule ({rule} "
          f">= {first.threshold:.3f}),")
    print(f"            or a dark cell (less than {100 * DARK_CELL:.0f} % as bright as the "
          "typical cell)")
    print("\n".join(cell_map(m)))
    if bad:
        print("Defective :")
        for lab, i, j, r in bad:
            f = r.features
            if m.is_dark(i, j):
                print(f"            {lab:>5s}  dark cell: {100 * m.brightness[i][j]:.0f} % as bright "
                      "as the typical cell")
                continue
            print(f"            {lab:>5s}  score {r.score:.3f}   {int(f['n_cracks'])} crack(s), "
                  f"crack length {f['crack_length']:.0f} px, dark area {100 * f['dark_area']:.1f} %")
    print("-" * WIDTH)
    n = rows * cols
    if bad:
        print(f"RESULT    : DEFECTIVE: {len(bad)} of {n} cells ({', '.join(b[0] for b in bad)})")
    else:
        print(f"RESULT    : OK: no crack found in any of the {n} cells")
    if "overlay" in extra:
        print(f"Overlay   : {extra['overlay'][0]} (module), {extra['overlay'][1]} (cells)")
    if "cells_saved" in extra:
        print(f"Cells     : {extra['cells_saved']} cell images saved in {args.save_cells}")


def main(argv=None):
    """Entry point of `crack-detect`; returns the exit code (0 = all images checked, 2 = error)."""
    args = parse_args(argv)
    try:
        files = find_images(args.images, args.recursive)
    except FileNotFoundError as e:
        return error(e)
    if not files:
        return error("no images found (looked for " + ", ".join(sorted(IMAGE_SUFFIXES)) + ")")
    if args.module:
        return check_modules(args, files)
    if args.grid or args.save_cells:
        return error("--grid and --save-cells need --module")
    single = len(args.images) == 1 and Path(args.images[0]).is_file()
    if args.figure and not single:
        return error("--figure works for a single image only")
    if single and not args.csv:
        return check_single(args, files[0])
    return check_batch(args, files)


if __name__ == "__main__":
    sys.exit(main())
