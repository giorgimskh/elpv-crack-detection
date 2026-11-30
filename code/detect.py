"""
Check ONE cell of the ELPV dataset and compare the decision with the expert label.

    cd code
    python detect.py 385                        # cell #385 of the ELPV dataset
    python detect.py --image my_cell.png --type mono

This uses the installed package (the same code as the `crack-detect` command)
with its bundled model (fitted on the TRAIN half). By default the logistic
rule decides; --method percentile gives the rule of experiment E3 in the
report. For an ELPV cell it also prints the expert label and whether
the cell was in the TRAIN half. A figure of all stages is saved to detect_output/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from elpv_crack import Detector
from elpv_crack.cli import explain, verdict, WIDTH

from config import ROOT, SEED
from data import load_elpv
from evaluate import train_test_masks

OUT_DIR = ROOT / "detect_output"


def parse_args():
    """Command-line options: an ELPV index, or --image FILE with --type."""
    ap = argparse.ArgumentParser(
        description="Check one solar cell for cracks and explain each step of the decision.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n  python detect.py 385\n  python detect.py --image cell.png --type poly")
    ap.add_argument("cell", nargs="?", type=int, help="index of an ELPV cell (0-2623)")
    ap.add_argument("--image", help="path to your own cell image instead of an ELPV index")
    ap.add_argument("--type", choices=["mono", "poly"],
                    help="module type of --image (needed to compare with the right healthy cells)")
    ap.add_argument("--method", choices=["logistic", "percentile"],
                    help="decision rule (default logistic; percentile = experiment E3 of the report)")
    ap.add_argument("--no-figure", action="store_true", help="do not save the stage figure")
    args = ap.parse_args()
    if (args.cell is None) == (args.image is None):
        ap.error("give either a cell index (e.g. 385) or --image FILE")
    if args.image and not args.type:
        ap.error("--image needs --type mono or --type poly")
    return args


def print_expert(i, label, defective, in_train):
    """Compare the decision with the expert label of ELPV cell i."""
    if np.isclose(label, 1 / 3):
        print("Expert    : p = 1/3, experts were unsure -> not used in the evaluation")
    else:
        truth = label >= 0.5
        print(f"Expert    : {'defective' if truth else 'healthy'} -> our decision is "
              f"{'correct' if truth == defective else 'WRONG'}")
    if in_train:
        print("Note      : this cell is in the TRAIN half (it was used to fit the model);"
              " TEST cells give a fair check.")


def main():
    """Read the cell, check it, print the explanation and save the figure."""
    args = parse_args()
    print("=" * WIDTH)
    print(" Crack detection in one solar cell")
    print("=" * WIDTH)

    if args.image:
        image, cell_type, name, stem = args.image, args.type, Path(args.image).name, Path(args.image).stem
        print(f"Input     : {args.image} ({cell_type}), resized to 300x300 grey values")
    else:
        images, proba, types = load_elpv()
        i = args.cell
        if not 0 <= i < len(images):
            sys.exit(f"cell index must be between 0 and {len(images) - 1}")
        image, cell_type, name, stem = images[i], str(types[i]), f"cell #{i}", f"cell_{i}"
        print(f"Input     : ELPV {name}, {cell_type}-crystalline, "
              f"expert defect probability p = {proba[i]:.2f}")

    result = Detector(method=args.method).check(image, cell_type)
    print("\n".join(explain(result)))
    print("-" * WIDTH)
    print(f"RESULT    : {verdict(result)}")
    if not args.image:
        train, _ = train_test_masks(proba, types, SEED)
        print_expert(i, proba[i], result.defective, train[i])

    if not args.no_figure:
        from elpv_crack.viz import save_stage_figure
        title = (f"{name} ({cell_type}): {'DEFECTIVE' if result.defective else 'OK'}, "
                 f"score {result.score:.3f}")
        out = save_stage_figure(result, OUT_DIR / f"{stem}.png", title)
        print(f"Figure    : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
