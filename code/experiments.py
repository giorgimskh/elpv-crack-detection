"""
All experiments of the report. Each function writes its figure(s) to
results/figures and its table(s) to results/tables (CSV + LaTeX) and returns
the key numbers (collected in results/summary.json by run_all.py).

E1  finite differences: truncation vs round-off, float32 vs float64
E2  busbar fill error (cubic spline vs linear vs smoothing spline) in L1, L2, Linf
E3  main detection result on the held-out test split
E4  edge detectors: LoG vs Sobel gradient vs Canny
E5  floating point: LoG in float32 vs float64 (+ stencil vs analytic kernel)
E6  sensitivity: noise, sigma, eps x min_samples, DBSCAN norm, FD step, fill
"""
import csv
import time

import numpy as np
from scipy.ndimage import gaussian_laplace

from config import FIG_DIR, TAB_DIR, SEED, SENS_SUBSET
from data import binary_labels, stratified_subset
from elpv_crack.pipeline import params, run_dataset, stage_mask, find_cracks
from elpv_crack.busbar import row_profile_dip, detect_busbars, fill_rows, remove_busbars
from elpv_crack.preprocess import normalize, valid_mask
from elpv_crack.edges import log_response, sobel_magnitude, canny_mask
from evaluate import evaluate, anomaly_scores, auc_on, bootstrap_auc_ci
from plotstyle import plt, C, INK2, save, crack_overlay


# ------------------------------------------------------------------ table helpers
def write_table(name, header, rows, fmt=None):
    """Save rows as CSV and as a LaTeX booktabs tabular (results/tables/name.*)."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    with open(TAB_DIR / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    fmt = fmt or ["{}"] * len(header)
    lines = [r"\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(f.format(v) for f, v in zip(fmt, r)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ E1
def exp_finite_differences():
    """Error of FD derivatives of f(x)=exp(-x^2/2) at x0=0.7 versus step h.

    Total error ~ C1 h^p (truncation) + C2 eps / h^q (round-off):
      forward  f'  : p=1, q=1     central f' : p=2, q=1     central f'': p=2, q=2
    float32 has eps ~ 6e-8, float64 eps ~ 1e-16, so the optimum h and the best
    reachable error differ by orders of magnitude.
    """
    x0 = 0.7
    f = lambda x: np.exp(-x * x / 2)                       # noqa: E731
    d1 = -x0 * np.exp(-x0 ** 2 / 2)
    d2 = (x0 ** 2 - 1) * np.exp(-x0 ** 2 / 2)
    hs = np.logspace(-8, 0, 81)
    res = {}
    for dt in (np.float32, np.float64):
        x = dt(x0)
        e = {"fwd1": [], "cen1": [], "cen2": []}
        for h in hs:
            h = dt(h)
            e["fwd1"].append(abs(float((f(x + h) - f(x)) / h) - d1))
            e["cen1"].append(abs(float((f(x + h) - f(x - h)) / (dt(2) * h)) - d1))
            e["cen2"].append(abs(float((f(x + h) - dt(2) * f(x) + f(x - h)) / (h * h)) - d2))
        res[dt.__name__] = {k: np.array(v) for k, v in e.items()}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    names = {"fwd1": "forward $f'$  $O(h)$", "cen1": "central $f'$  $O(h^2)$",
             "cen2": "central $f''$  $O(h^2)$"}
    rows = []
    for ax, dtn in zip(axes, ("float64", "float32")):
        for c, k in zip(C, names):
            err = np.maximum(res[dtn][k], 1e-17)
            ax.loglog(hs, err, color=c, label=names[k])
            i = np.argmin(err)
            rows.append([dtn, names[k].split("  ")[0].replace("$", ""), f"{hs[i]:.1e}", f"{err[i]:.1e}"])
        ax.set_title(dtn)
        ax.set_xlabel("step $h$")
        ax.set_ylim(1e-13, 1e2)
    axes[0].set_ylabel("absolute error")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(bottom=0.25)
    save(fig, FIG_DIR / "fd_error.png")
    write_table("fd_optimal_step", ["dtype", "formula", "best h", "min error"], rows)
    return {f"{r[0]}_{r[1]}": {"h_opt": float(r[2]), "err": float(r[3])} for r in rows}


# ------------------------------------------------------------------ E2
METHODS = ("cubic", "linear", "smoothing")
METHOD_NAMES = {"cubic": "cubic spline", "linear": "linear", "smoothing": "smoothing spline"}


def _hidden_band_errors(images, cells, gaps, p, rng, fills):
    """For every cell and gap height h: hide h rows (away from busbars),
    reconstruct them with every fill in `fills` = {name: (method, lam)},
    and return {(name, h): [(L1, L2, Linf), ...]}."""
    w, b = p["fill_window"], p["border"]
    err = {(f, h): [] for f in fills for h in gaps}
    for i in cells:
        img = normalize(images[i])
        _, bars = detect_busbars(img, p["bb_smooth"], p["bb_min_depth"], p["bb_margin"])
        n = img.shape[0]
        for h in gaps:
            # admissible starts: band + support rows inside the cell, no busbar nearby
            starts = [s for s in range(b + w, n - b - w - h) if not bars[s - w:s + h + w].any()]
            if not starts:
                continue
            s = rng.choice(starts)
            rows = np.zeros(n, bool)
            rows[s:s + h] = True
            truth = img[s:s + h, b:-b]
            for f, (m, lam) in fills.items():
                e = (fill_rows(img, rows, m, w, lam)[s:s + h, b:-b] - truth).ravel()
                err[(f, h)].append((np.abs(e).mean(), np.sqrt((e ** 2).mean()), np.abs(e).max()))
    return err


def exp_interpolation(images, proba, types, p, n_cells=300, n_val=100, gaps=(4, 8, 12, 16, 20)):
    """Hide h known rows of defect-free cells, reconstruct, measure the error.

    For the hidden pixels' error vector e in R^N (N = h * columns):
        L1   = ||e||_1 / N           (mean absolute error)
        L2   = ||e||_2 / sqrt(N)     (root-mean-square error)
        Linf = ||e||_inf             (worst pixel)
    The normalisation by N makes errors comparable across gap sizes.

    Step 1 (validation cells): choose the smoothing parameter lambda.
    Step 2 (different test cells): compare cubic / linear / smoothing spline.
    """
    rng = np.random.default_rng(SEED)
    clean = rng.permutation(np.where(np.isclose(proba, 0.0))[0])
    val_cells, test_cells = clean[:n_val], clean[n_val:n_val + n_cells]

    # --- step 1: lambda sweep at a busbar-like gap (h = 16 rows)
    lams = np.logspace(-2, 4, 13)
    fills = {f"lam{l:g}": ("smoothing", l) for l in lams}
    ev = _hidden_band_errors(images, val_cells, (16,), p, rng, fills)
    lam_l2 = np.array([np.mean([r[1] for r in ev[(f"lam{l:g}", 16)]]) for l in lams])
    lam_best = float(lams[np.argmin(lam_l2)])

    # --- step 2: compare methods on the test cells
    fills = {"cubic": ("cubic", 0), "linear": ("linear", 0), "smoothing": ("smoothing", lam_best)}
    err = _hidden_band_errors(images, test_cells, gaps, p, rng, fills)
    b = p["border"]
    # pixel noise level for reference: std of (I_i - I_{i+1}) / sqrt(2)
    noise = float(np.median([np.std(np.diff(normalize(images[i])[b:-b, b:-b], axis=0)) / np.sqrt(2)
                             for i in test_cells]))

    rows, summary = [], {}
    for h in gaps:
        for m in METHODS:
            a = np.array(err[(m, h)])
            mu = a.mean(axis=0)
            rows.append([h, METHOD_NAMES[m], len(a), *[f"{v:.4f}" for v in mu]])
            summary[f"{m}_h{h}"] = dict(L1=mu[0], L2=mu[1], Linf=mu[2], n=len(a))
    write_table("interp_error", ["gap h", "method", "cells", "L1", "L2", "Linf"], rows)
    # compact version for the report: rows = gap height, columns = norm x method
    write_table("interp_error_compact",
                ["$h$"] + [f"{n} {a}" for n in ("$L_2$", r"$L_\infty$") for a in ("cub.", "lin.", "smo.")],
                [[h] + [f"{summary[f'{m}_h{h}'][k]:.3f}" for k in ("L2", "Linf") for m in METHODS]
                 for h in gaps])
    write_table("lambda_sweep", ["lambda", "L2 (validation, h=16)"],
                [[f"{l:g}", f"{v:.4f}"] for l, v in zip(lams, lam_l2)])

    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.3))
    fig.subplots_adjust(wspace=0.45)
    ax = axes[0]
    ax.semilogx(lams, lam_l2, "o-", color=C[2])
    ax.axvline(lam_best, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel(r"smoothing $\lambda$")
    ax.set_ylabel("$L_2$ error (validation)")
    ax.set_title(r"choice of $\lambda$ ($h=16$)")
    for j, (ax, nm) in enumerate(zip(axes[1:], ("$L_1$ (mean abs.)", "$L_2$ (RMS)",
                                                 r"$L_\infty$ (max)"))):
        for c, m in zip(C, METHODS):
            ax.plot(gaps, [summary[f"{m}_h{h}"][["L1", "L2", "Linf"][j]] for h in gaps],
                    "o-", color=c, label=METHOD_NAMES[m])
        if j < 2:
            ax.axhline(noise, color=INK2, lw=0.8, ls="--")
            ax.text(gaps[0], noise, " pixel noise", va="bottom", fontsize=7, color=INK2)
        ax.set_title(nm)
        ax.set_xlabel("hidden rows $h$")
    axes[1].legend(fontsize=6.5)
    save(fig, FIG_DIR / "interp_error.png")
    summary.update(noise_level=noise, lambda_best=lam_best,
                   lambda_sweep=dict(zip([float(l) for l in lams], lam_l2.tolist())))
    return summary


def fig_busbar_example(images, idx, p):
    """Row-mean profile with detected busbar bands + the cell filled by cubic, linear and smoothing spline."""
    img = normalize(images[idx])
    r, base, _ = row_profile_dip(img, p["bb_smooth"])
    bands, rows = detect_busbars(img, p["bb_smooth"], p["bb_min_depth"], p["bb_margin"])
    fig, axes = plt.subplots(1, 5, figsize=(7.6, 2.0),
                             gridspec_kw={"width_ratios": [1.2, 1, 1, 1, 1]})
    ax = axes[0]
    ax.plot(r, np.arange(len(r)), color=C[0], label="row mean $\\bar r_i$")
    ax.plot(base, np.arange(len(r)), color=C[1], lw=1, label="median baseline $b_i$")
    for s, e in bands:
        ax.axhspan(s, e, color=C[3], alpha=0.25, lw=0)
    ax.invert_yaxis()
    ax.set_xlabel("intensity")
    ax.set_ylabel("row $i$")
    ax.legend(loc="lower left", fontsize=6)
    ax.set_title("busbar detection")
    w, lam = p["fill_window"], p["fill_lam"]
    for ax, im, t in zip(axes[1:], (img, fill_rows(img, rows, "cubic", w),
                                     fill_rows(img, rows, "linear", w),
                                     fill_rows(img, rows, "smoothing", w, lam)),
                         ("normalised", "cubic spline", "linear", "smoothing spline")):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(t)
        ax.axis("off")
    save(fig, FIG_DIR / "busbar_example.png")


# ------------------------------------------------------------------ E3
def fig_pipeline(images, ids, p, proba, types):
    """Stages for a few example cells: input, filled, LoG, candidates, cracks."""
    fig, axes = plt.subplots(len(ids), 5, figsize=(7.4, 1.6 * len(ids)))
    for r, i in enumerate(ids):
        filled, valid, mask, _ = stage_mask(images[i], p)
        R = log_response(filled, p["sigma"])
        pts, lab = find_cracks(mask, p)
        panels = [(images[i], "gray"), (filled, "gray"),
                  (np.where(valid, R, 0), "RdBu_r"), (mask, "gray"),
                  (crack_overlay(filled, pts, lab), None)]
        for c, (im, cm) in enumerate(panels):
            ax = axes[r, c]
            kw = dict(vmin=-0.08, vmax=0.08) if cm == "RdBu_r" else {}
            ax.imshow(im, cmap=cm, **kw)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        axes[r, 0].set_ylabel(f"#{i} {types[i]}\np={proba[i]:.2f}", fontsize=7)
    for c, t in enumerate(["input", "busbars filled", r"$\sigma^2\nabla^2 G_\sigma*I$",
                           "candidates", "DBSCAN cracks"]):
        axes[0, c].set_title(t, fontsize=8)
    save(fig, FIG_DIR / "pipeline.png")


def exp_main(images, proba, types, p, train, test):
    """Main result on all 2,624 cells; metrics on the held-out test split."""
    t0 = time.time()
    F = run_dataset(images, p)
    runtime = time.time() - t0
    ev = evaluate(F, proba, types, train, test)
    y, _ = binary_labels(proba)
    S = ev["scores"]

    rows = [[r["subset"], r["n"], f"{r['auc']:.3f} [{r['auc_ci'][0]:.2f}, {r['auc_ci'][1]:.2f}]",
             f"{r['accuracy']:.3f}",
             f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['specificity']:.3f}",
             f"{r['f1']:.3f}"] for r in ev["rows"]]
    write_table("classification", ["test cells", "n", "AUC [95\\% CI]", "accuracy", "precision",
                                   "recall", "specificity", "F1"], rows)
    names = {"n_cracks": "number of cracks", "crack_length": "crack length",
             "crack_area": "crack area", "dark_area": "dark area", "combined": "combined (max)"}
    write_table("feature_auc", ["score", "test AUC"],
                [[names[k], f"{v:.3f}"] for k, v in ev["feature_auc"].items()])

    # ROC curves + score distribution per label value
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    for c, k in zip(C, ("combined", "crack_length", "dark_area", "n_cracks")):
        fpr, tpr, _ = roc_curve(y[test], S[k][test])
        ax.plot(fpr, tpr, color=c, label=f"{names[k]} (AUC {ev['feature_auc'][k]:.2f})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC on test split")
    ax.legend(loc="lower right", fontsize=7)
    ax = axes[1]
    groups = [(0.0, "0"), (1 / 3, "1/3"), (2 / 3, "2/3"), (1.0, "1")]
    data = [S["combined"][np.isclose(proba, v) & ~train] for v, _ in groups]
    bp = ax.boxplot(data, tick_labels=[g for _, g in groups], widths=0.5, patch_artist=True,
                    medianprops=dict(color=INK2), flierprops=dict(markersize=2))
    for patch in bp["boxes"]:
        patch.set_facecolor(C[0] + "55")
        patch.set_edgecolor(C[0])
    ax.axhline(ev["threshold"], color=C[1], lw=1, ls="--")
    ax.text(4.45, ev["threshold"], "threshold", color=C[1], fontsize=7, va="bottom", ha="right")
    ax.set_xlabel("ELPV defect probability (label)")
    ax.set_ylabel("combined score $s$")
    ax.set_title("score by label (non-training cells)")
    save(fig, FIG_DIR / "roc.png")

    np.savez_compressed(TAB_DIR / "features_all_cells.npz", **F, combined=S["combined"],
                        proba=proba, types=types, train=train, test=test)
    return dict(runtime_s=runtime, threshold=ev["threshold"], rows=ev["rows"],
                feature_auc=ev["feature_auc"], third_flagged=ev["third_flagged"],
                train_auc=ev["train_auc"])


# ------------------------------------------------------------------ helpers for sweeps
class SubsetEval:
    """Fixed stratified subset; AUC of the combined score on its TEST part,
    with the 'normal' reference taken from its TRAIN part."""

    def __init__(self, images, proba, types, train, test, n=SENS_SUBSET):
        """Pick the stratified subset once; keep its labels, types and split."""
        self.idx = stratified_subset(proba, types, n)
        self.images = images
        self.y = binary_labels(proba)[0][self.idx]
        self.types = types[self.idx]
        self.train, self.test = train[self.idx], test[self.idx]

    def features(self, p):
        """Features of all subset cells for the parameters `p`."""
        return run_dataset(self.images, p, self.idx)

    def auc(self, F, subset="all"):
        """Test AUC of the combined score; `subset` = "all", "mono" or "poly"."""
        S = anomaly_scores(F, self.y, self.types, self.train)
        m = self.test if subset == "all" else self.test & (self.types == subset)
        return auc_on(S, self.y, m)

    def run(self, **kw):
        """Run the pipeline with some parameters changed -> (test AUC, features)."""
        F = self.features(params(**kw))
        return self.auc(F), F


# ------------------------------------------------------------------ E4
def exp_detectors(images, proba, types, sub, p):
    """Same pipeline with three different edge detectors (thresholds tuned on TRAIN)."""
    out, rows = {}, []
    grids = {"log": [dict(log_thr=t) for t in (0.025, 0.035, 0.05)],
             "sobel": [dict(sobel_thr=t) for t in (0.02, 0.03, 0.045)],
             "canny": [dict(canny_low=0.4 * t, canny_high=t) for t in (0.02, 0.04, 0.08)]}
    for det, grid in grids.items():
        best = None
        for g in grid:
            F = sub.features(params(detector=det, **g))
            S = anomaly_scores(F, sub.y, sub.types, sub.train)
            tr_auc = auc_on(S, sub.y, sub.train)
            if best is None or tr_auc > best[0]:
                best = (tr_auc, g, F)
        te = sub.auc(best[2])
        out[det] = dict(params=best[1], train_auc=best[0], test_auc=te,
                        mono=sub.auc(best[2], "mono"), poly=sub.auc(best[2], "poly"))
        rows.append([det, ", ".join(f"{k}={v:g}" for k, v in best[1].items()),
                     f"{te:.3f}", f"{out[det]['mono']:.3f}", f"{out[det]['poly']:.3f}"])
    write_table("detectors", ["detector", "threshold (TRAIN)", "AUC", "AUC mono", "AUC poly"], rows)

    # visual comparison on one cracked mono cell
    i = 385
    img = normalize(images[i])
    filled, _, _ = remove_busbars(img, p)
    valid = valid_mask(img.shape, p["border"], p["corner"])
    maps = [(log_response(filled, p["sigma"]) * valid, "LoG response", "RdBu_r"),
            (sobel_magnitude(filled, p["sigma"]) * valid, "gradient magnitude", "gray"),
            (canny_mask(filled, p["sigma"], out["canny"]["params"]["canny_low"],
                        out["canny"]["params"]["canny_high"], valid),
             "Canny edges", "gray")]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.0))
    axes[0].imshow(filled, cmap="gray")
    axes[0].set_title(f"cell #{i} (filled)")
    for ax, (m, t, cm) in zip(axes[1:], maps):
        kw = dict(vmin=-0.08, vmax=0.08) if cm == "RdBu_r" else {}
        ax.imshow(m, cmap=cm, **kw)
        ax.set_title(t)
    for ax in axes:
        ax.axis("off")
    save(fig, FIG_DIR / "detectors.png")
    return out


# ------------------------------------------------------------------ E5
def exp_precision(images, sub, p):
    """float32 vs float64 LoG, and FD-stencil LoG vs scipy's analytic-kernel LoG."""
    rel, flip, stencil = [], [], []
    for i in sub.idx[:200]:
        filled, valid, _, _ = stage_mask(images[i], params(dtype="float64"))
        R64 = log_response(filled, p["sigma"], dtype=np.float64)
        R32 = log_response(filled.astype(np.float32), p["sigma"], dtype=np.float32)
        scale = np.abs(R64[valid]).max()
        rel.append(np.abs(R32.astype(np.float64) - R64)[valid].max() / scale)
        flip.append(np.mean((R32 > p["log_thr"]) != (R64 > p["log_thr"])))
        Rs = p["sigma"] ** 2 * gaussian_laplace(filled, p["sigma"], mode="nearest")
        stencil.append(np.abs(Rs - R64)[valid].max() / scale)
    t = {}
    aucs = {}
    for dt in ("float64", "float32"):
        t0 = time.time()
        F = sub.features(params(dtype=dt))
        t[dt] = time.time() - t0
        aucs[dt] = sub.auc(F)
    out = dict(max_rel_err_32=float(np.max(rel)), mean_rel_err_32=float(np.mean(rel)),
               flipped_pixel_frac=float(np.mean(flip)), max_flipped=float(np.max(flip)),
               stencil_vs_analytic=float(np.mean(stencil)),
               auc_float64=aucs["float64"], auc_float32=aucs["float32"],
               time_float64=t["float64"], time_float32=t["float32"],
               eps32=float(np.finfo(np.float32).eps), eps64=float(np.finfo(np.float64).eps))
    write_table("precision", ["quantity", "value"], [
        ["machine epsilon float32", f"{out['eps32']:.2e}"],
        ["machine epsilon float64", f"{out['eps64']:.2e}"],
        ["max rel. LoG difference 32 vs 64", f"{out['max_rel_err_32']:.2e}"],
        ["mean rel. LoG difference 32 vs 64", f"{out['mean_rel_err_32']:.2e}"],
        ["pixels changing class (mean)", f"{out['flipped_pixel_frac']:.2e}"],
        ["AUC float64 / float32", f"{out['auc_float64']:.4f} / {out['auc_float32']:.4f}"],
        ["5-pt stencil vs analytic LoG (rel.)", f"{out['stencil_vs_analytic']:.2e}"],
    ])
    return out


# ------------------------------------------------------------------ E6
def exp_sensitivity(sub, progress=None):
    """One-at-a-time parameter sweeps around the defaults (+ eps x min_samples grid).

    `progress(k, n)` is called after each of the n pipeline runs (only for printing)."""
    n_runs = 1 + 5 + 6 + 3 + 3 + 3 + 2 + 25
    done = [0]

    def run(**kw):
        """sub.run plus the progress counter."""
        r = sub.run(**kw)
        done[0] += 1
        if progress:
            progress(done[0], n_runs)
        return r

    a0, F0 = run()
    S0 = anomaly_scores(F0, sub.y, sub.types, sub.train)
    out = {"default_auc": a0, "default_ci": bootstrap_auc_ci(sub.y[sub.test], S0["combined"][sub.test]),
           "n_test_cells": int(sub.test.sum())}

    def sweep(name, values, key=None):
        """Vary one parameter over `values`, all others at their defaults; store (value, AUC, mean #cracks)."""
        key = key or name
        res = []
        for v in values:
            a, F = run(**{key: v})
            res.append((v, a, float(np.mean(F["n_cracks"]))))
        out[name] = res
        return res

    sweep("noise_std", [0.0, 0.01, 0.02, 0.05, 0.1])
    sweep("sigma", [1.5, 2.0, 2.5, 3.0, 4.0, 5.0])
    sweep("fd_step", [1, 2, 3])
    sweep("metric", ["euclidean", "manhattan", "chebyshev"])
    sweep("fill_method", ["cubic", "linear", "smoothing"])
    sweep("ignore_filled", [True, False])
    eps_vals, ms_vals = [1.5, 2.0, 3.0, 5.0, 8.0], [3, 5, 8, 12, 20]
    grid = np.zeros((len(ms_vals), len(eps_vals)))
    for a, ms in enumerate(ms_vals):
        for b, e in enumerate(eps_vals):
            grid[a, b] = run(eps=e, min_samples=ms)[0]
    out["eps_minsamples"] = dict(eps=eps_vals, min_samples=ms_vals, auc=grid.tolist())

    rows = []
    for name in ("noise_std", "sigma", "fd_step", "metric", "fill_method", "ignore_filled"):
        for v, a, nc in out[name]:
            rows.append([name.replace("_", " "), v, f"{a:.3f}", f"{nc:.2f}"])
    write_table("sensitivity", ["parameter", "value", "AUC", "mean #cracks"], rows)

    # figure: 4 panels
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.2), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    fig.subplots_adjust(wspace=0.55)
    for ax, name, xl in zip(axes, ("noise_std", "sigma", "fd_step"),
                            ("added noise std", r"LoG $\sigma$", "FD step $h$ (px)")):
        v = [r[0] for r in out[name]]
        ax.plot(v, [r[1] for r in out[name]], "o-", color=C[0])
        ax.set_xlabel(xl)
        ax.set_ylim(0.5, 0.9)
    axes[0].set_ylabel("AUC (subset test)")
    ax = axes[3]
    lo = 0.75
    ax.imshow(grid, cmap="Blues", vmin=lo, vmax=grid.max(), origin="lower")
    ax.set_xticks(range(len(eps_vals)), [f"{e:g}" for e in eps_vals])
    ax.set_yticks(range(len(ms_vals)), ms_vals)
    ax.set_xlabel("DBSCAN eps")
    ax.set_title("AUC")
    ax.set_ylabel("min_samples")
    ax.grid(False)
    for a in range(len(ms_vals)):
        for b in range(len(eps_vals)):
            ax.text(b, a, f"{grid[a, b]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if grid[a, b] > lo + 0.6 * (grid.max() - lo) else "black")
    save(fig, FIG_DIR / "sensitivity.png")
    return out
