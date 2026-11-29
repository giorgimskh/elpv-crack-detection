"""
The `crack-detect` command: check one solar-cell image and explain the decision.

    crack-detect cell.png --type mono
    crack-detect cell.png --type poly --figure stages.png
    crack-detect cell.png --type mono --json
"""
import argparse
import json
import sys

from . import __version__
from .detector import Detector

WIDTH = 62


def explain(result):
    """One line per pipeline step, with its parameters and intermediate result."""
    a, p, f, pct = result.stages, result.stages["params"], result.features, result.percentiles
    fill = "interpolation" if p["fill_method"] == "linear" else "spline"
    bands = ", ".join(f"{s}-{e - 1}" for s, e in a["bands"]) or "-"
    return [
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
        f"Step 6    : percentile among {result.n_healthy} healthy reference {result.cell_type} cells "
        "(100 = above all of them, ties count half):",
        f"              crack length percentile = {100 * pct['crack_length']:.1f}",
        f"              dark area    percentile = {100 * pct['dark_area']:.1f}",
        f"            score = max of the two = {result.score:.3f}   (threshold: {result.threshold:.3f})",
    ]


def verdict(result):
    """The decision in words."""
    return "DEFECTIVE (crack suspected)" if result.defective else "OK (no crack found)"


def parse_args(argv=None):
    """Command-line options."""
    ap = argparse.ArgumentParser(
        prog="crack-detect",
        description="Check one solar-cell electroluminescence (EL) image for cracks "
                    "and explain each step of the decision.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n"
               "  crack-detect cell.png --type mono\n"
               "  crack-detect cell.png --type poly --figure stages.png\n"
               "  crack-detect cell.png --type mono --json")
    ap.add_argument("image", help="image of ONE cell (png, jpg, tif, ...); resized to 300x300")
    ap.add_argument("--type", required=True, choices=["mono", "poly"],
                    help="cell type: mono- or polycrystalline silicon")
    ap.add_argument("--figure", metavar="PNG",
                    help="also save a picture of the pipeline stages (needs matplotlib)")
    ap.add_argument("--json", action="store_true", help="print the result as JSON only")
    ap.add_argument("--model", metavar="FILE", help="use another model file instead of the bundled one")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return ap.parse_args(argv)


def main(argv=None):
    """Entry point of `crack-detect`; returns the exit code (0 = ran, 2 = error)."""
    args = parse_args(argv)
    try:
        result = Detector(args.model).check(args.image, args.type)
    except (OSError, ValueError) as e:
        print(f"crack-detect: error: {e}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print("=" * WIDTH)
        print(f" Crack check: {args.image} ({args.type})")
        print("=" * WIDTH)
        print("\n".join(explain(result)))
        print("-" * WIDTH)
        print(f"RESULT    : {verdict(result)}")

    if args.figure:
        from .viz import save_stage_figure
        try:
            out = save_stage_figure(result, args.figure,
                                    f"{args.image} ({args.type}): "
                                    f"{'DEFECTIVE' if result.defective else 'OK'}, "
                                    f"score {result.score:.3f}")
        except ImportError as e:
            print(f"crack-detect: error: {e}", file=sys.stderr)
            return 2
        if not args.json:
            print(f"Figure    : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
