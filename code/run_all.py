"""
Reproduce every figure, table and number of the report:

    cd code && python run_all.py            # full run, about 3-5 minutes
    cd code && python run_all.py --quick    # skip the E6 sensitivity sweeps (~1 minute)

Writes results/figures/*.png, results/tables/*.{csv,tex}, results/summary.json
and results/run_log.txt. Deterministic (fixed seed). To check a single cell,
use detect.py instead.
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from config import RESULTS_DIR, SEED, DEFAULTS, SENS_SUBSET
from data import load_elpv, save_samples
from pipeline import params
from evaluate import train_test_masks
import experiments as E

LINE = "=" * 66


def to_json(o):
    """Convert NumPy scalars (and dict keys) recursively so json.dumps can write them."""
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


class Log:
    """Print to the screen and keep a copy for results/run_log.txt."""

    def __init__(self):
        """Start with an empty copy of the printed lines."""
        self.lines = []

    def __call__(self, text=""):
        """Print one line and remember it."""
        print(text, flush=True)
        self.lines.append(text)


# --------------------------------------------------------- one-line result of each step
def res_e1(r):
    """E1: optimal step h* of the central second difference in both precisions."""
    h64, h32 = r["float64_central f''"]["h_opt"], r["float32_central f''"]["h_opt"]
    return f"optimal step for f'' (central): h* = {h64:.0e} (float64) vs {h32:.0e} (float32)"


def res_e2(r):
    """E2: L2 fill error of the three methods for a busbar-sized 16-row gap."""
    best = min(("cubic", "linear", "smoothing"), key=lambda m: r[f"{m}_h16"]["L2"])
    l2 = ", ".join(f"{m} {r[f'{m}_h16']['L2']:.3f}" for m in ("cubic", "linear", "smoothing"))
    return f"L2 error for a 16-row gap: {l2}  ->  best: {best}"


def res_e3(r):
    """E3: the main result on the TEST half."""
    a = r["rows"][0]
    lo, hi = a["auc_ci"]
    return (f"TEST cells: AUC {a['auc']:.3f} [95% CI {lo:.3f}-{hi:.3f}], "
            f"accuracy {100 * a['accuracy']:.1f} %, recall {100 * a['recall']:.1f} %")


def res_e4(r):
    """E4: test AUC of each edge detector."""
    return "test AUC: " + ", ".join(f"{'LoG' if k == 'log' else k.capitalize()} "
                                    f"{v['test_auc']:.3f}" for k, v in r.items())


def res_e5(r):
    """E5: how much float32 changes the LoG response and the AUC."""
    return (f"max rel. LoG difference {r['max_rel_err_32']:.1e}; AUC float64 "
            f"{r['auc_float64']:.4f} vs float32 {r['auc_float32']:.4f}")


def res_e6(r):
    """E6: default AUC and its range over the sigma sweep."""
    s = [v[1] for v in r["sigma"]]
    return (f"default AUC {r['default_auc']:.3f}; over sigma 1.5-5 the AUC stays in "
            f"{min(s):.3f}-{max(s):.3f}")


@dataclass
class Step:
    """One unit of work: an experiment (E1-E6) or a figure."""
    code: str                       # "E1" ... "E6" or "fig"
    description: str                # printed before the step runs
    run: Callable[[], Any]          # does the work, returns the numbers (or None)
    result_line: Callable[[Any], str] | None = None   # key result, printed after
    summary_key: str | None = None  # where the numbers go in summary.json


def parse_args():
    """Command-line options (--quick, --help)."""
    ap = argparse.ArgumentParser(
        description="Crack detection in solar cells (ELPV). "
                    "Runs all experiments E1-E6 and writes every figure, table and number "
                    "of the report to results/.",
        epilog="To check one cell instead, run:  python detect.py 385")
    ap.add_argument("--quick", action="store_true",
                    help="skip E6 (sensitivity sweeps): about 1 minute instead of 3-5")
    return ap.parse_args()


def print_header(log):
    """Project title and a one-screen summary of the pipeline."""
    log(LINE)
    log(" Crack detection in solar cells from electroluminescence images")
    log(" Crack detection in EL solar-cell images")
    log("")
    log(" Pipeline per cell:  normalise -> remove busbars (spline fill)")
    log("   -> Laplacian of Gaussian -> threshold -> DBSCAN clusters")
    log("   -> features (crack length, dark area) -> score -> decision")
    log(LINE)


def show_progress(k, n):
    """Live counter for long sweeps; only on a terminal, so logs stay clean."""
    if sys.stdout.isatty():
        print(f"\r      pipeline run {k}/{n} ...", end="", flush=True)
        if k == n:
            print("\r" + " " * 40 + "\r", end="", flush=True)


def build_steps(images, proba, types, train, test, sub, p, quick):
    """The ordered list of experiments and figures (E6 is left out with --quick)."""
    steps = [
        Step("E1", "Finite differences: truncation vs round-off error, float32 vs float64",
             E.exp_finite_differences, res_e1, "E1_finite_differences"),
        Step("fig", "Figure: busbar detection and the three fill methods (cell #1306)",
             lambda: E.fig_busbar_example(images, 1306, p)),
        Step("E2", "Busbar interpolation error: hide real rows, fill them, compare",
             lambda: E.exp_interpolation(images, proba, types, p), res_e2, "E2_interpolation"),
        Step("fig", "Figure: all pipeline stages for four example cells",
             lambda: E.fig_pipeline(images, [385, 666, 244, 1306], p, proba, types)),
        Step("E3", "Main result: full pipeline on all 2,624 cells, metrics on TEST",
             lambda: E.exp_main(images, proba, types, p, train, test), res_e3, "E3_main"),
        Step("E4", f"Edge detectors LoG vs Sobel vs Canny ({SENS_SUBSET}-cell subset)",
             lambda: E.exp_detectors(images, proba, types, sub, p), res_e4, "E4_detectors"),
        Step("E5", "Floating point: whole pipeline in float32 vs float64",
             lambda: E.exp_precision(images, sub, p), res_e5, "E5_precision"),
        Step("E6", "Sensitivity: noise, sigma, FD step, norms, fill, eps x min_samples",
             lambda: E.exp_sensitivity(sub, progress=show_progress), res_e6, "E6_sensitivity"),
    ]
    return [s for s in steps if not (quick and s.code == "E6")]


def main():
    """Load the data, split it, run every step, write summary.json and run_log.txt."""
    args = parse_args()
    log = Log()
    t_start = time.time()
    print_header(log)

    # ---- data and the TRAIN / TEST split
    log("Loading the ELPV dataset (from the elpv-dataset pip package) ...")
    images, proba, types = load_elpv()
    save_samples(images, proba, types)
    train, test = train_test_masks(proba, types, SEED)
    sub = E.SubsetEval(images, proba, types, train, test)   # fixed subset for E4-E6
    log(f"  {len(images):,} cells of {images.shape[1]}x{images.shape[2]} px: "
        f"{np.sum(types == 'mono'):,} mono, {np.sum(types == 'poly'):,} poly")
    log(f"  labelled cells split 50/50 (seed {SEED}): TRAIN {train.sum():,} / TEST {test.sum():,}"
        f"   (the {np.isclose(proba, 1 / 3).sum()} uncertain p=1/3 cells are kept aside)")
    log("")

    # ---- experiments
    summary = dict(seed=SEED, params=DEFAULTS, n_cells=len(images),
                   n_train=int(train.sum()), n_test=int(test.sum()), subset_size=len(sub.idx))
    timings = {}
    steps = build_steps(images, proba, types, train, test, sub, params(), args.quick)
    for k, step in enumerate(steps, 1):
        log(f"[{k}/{len(steps)}] {step.code:3s} {step.description}")
        t0 = time.time()
        result = step.run()
        seconds = round(time.time() - t0, 1)
        timings[f"{step.code} {step.description}"] = seconds
        if step.result_line:
            log(f"      {step.result_line(result)}")
        log(f"      done in {seconds:.1f} s")
        if step.summary_key:
            summary[step.summary_key] = result

    # ---- summary
    summary["timings_s"] = timings
    summary["total_runtime_s"] = round(time.time() - t_start, 1)
    minutes, seconds = divmod(summary["total_runtime_s"], 60)
    log("-" * len(LINE))
    log(f"Finished in {int(minutes)} min {seconds:.0f} s.")
    log("  figures : results/figures/   tables : results/tables/")
    if args.quick:
        log("  --quick: E6 was skipped, so results/summary.json was NOT updated.")
    else:
        log("  numbers : results/summary.json   this log : results/run_log.txt")
    log("Check a single cell with:  python detect.py 385")
    if not args.quick:
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "summary.json").write_text(json.dumps(to_json(summary), indent=2))
        (RESULTS_DIR / "run_log.txt").write_text("\n".join(log.lines) + "\n")


if __name__ == "__main__":
    main()
