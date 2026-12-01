# AI usage log

This file expands on the "AI Usage and Transparency" section of the report.

## Tool
Claude Code (Anthropic), model Claude Opus, used as a terminal agent on a local machine. It could create files, run Python and look at the generated figures.

## What I provided
- the project title
- the problem statement and dataset choice (ELPV)
- the planned method: busbar removal by spline interpolation vs linear, LoG vs gradient/Canny, DBSCAN, and a threshold classifier
- the required numerical concepts and analyses

## What the AI did, in order
1. Set up a Python virtual environment and checked that the dataset loads (2,624 cells, label counts).
2. Checked the busbar orientation on all cells: the row-profile dip has a median of 0.42, the column-profile dip 0.02. Conclusion: busbars are horizontal.
3. Wrote `config.py`, `data.py`, `preprocess.py`, `busbar.py`, `edges.py`, `clustering.py` and `pipeline.py`.
4. Inspected intermediate images and found two problems:
   - **The busbar masks were too narrow** (half-depth width), leaving dark residual lines that the LoG detected. It widened them to 25% depth plus a 4-row margin.
   - **The crack features had AUC < 0.5 on poly cells**, because grain spots dominated. It added the elongation filter (eigenvalues of the coordinate covariance).
5. Chose σ, the elongation threshold and the LoG threshold with a small grid search on the **training half only**.
6. Proposed the percentile ("compared with healthy cells of the same type") score and the max-combination of crack length and dark area.
7. Found in experiment E2 that the interpolating cubic spline has the largest reconstruction error. It added the smoothing spline, with λ chosen on separate validation cells, and made it the default. Linear interpolation is reported honestly as having the lowest reconstruction error.
8. Wrote `evaluate.py`, `experiments.py` and `run_all.py`, and checked that two complete runs give identical results.
9. Drafted the README, the LaTeX report and the Beamer slides.
10. Added a readable command-line interface: `run_all.py` now explains each step and its key result (`--help`, `--quick`), and the new `detect.py` checks one cell step by step. Checked that all numbers and tables stayed identical, and that `detect.py` reproduces the saved score of 40 random cells exactly.
11. Refactored for readability without changing the method: one shared function for "mask -> cracks" (`pipeline.find_cracks`) and for the crack overlay, small single-purpose functions in `run_all.py` and `detect.py`, corrected outdated docstrings, removed an unused import and parameter, and added `test_numerics.py` (16 unit tests with known answers). After the refactor all figures and tables were byte-identical and every number in `summary.json` was unchanged.
12. (2026-11-25) Checked the submission against the course requirements sheet. It expanded the AI section of the report and the AI slide (equations checked by tests or by hand), referenced this log from the report, added a reproducibility note and a requirements checklist to the README, and updated the run times. The code and results did not change, and all 16 tests still pass.
13. (2026-12-01) Updated the report (new Section 5, abstract, discussion, AI section) and the slides (two new slides, conclusion) with the package extensions: logistic rule, camera calibration, module mode and the check on cells from other sources. Re-ran `build_model.py --evaluate`, `calibration_check.py`, `module_check.py` and `benchmark_check.py`; all numbers matched the README, and the rebuilt `model.json` was unchanged. The paired-bootstrap CI of the AUC gain, until then only stated in the README, is now printed by `build_model.py --evaluate` (same value, +0.034 to +0.078). A drafted claim about *why* poly cells gain most was removed because it was not tested.

## Bugs found during development
- `keep_elongated` crashed on cells with no candidate pixels (`max()` of an empty array). Fixed.
- `make_smoothing_spline` with automatic λ (GCV) took about 0.8 s per busbar, which is too slow. Replaced with a fixed, validated λ.
- Figure layout problems (overlapping labels) were fixed after looking at the rendered PNGs.

## Verification performed
- Our own LoG implementation is compared with SciPy's `gaussian_laplace` (built-in check).
- `code/test_numerics.py`: 16 unit tests on synthetic data with known answers (stencil exact on quadratics, error ratio ≈ 4 when h doubles, splines exact on polynomials, DBSCAN separates two cracks, ...); all pass.
- All parameters were tuned on the TRAIN half only; the TEST half was used once for the final numbers.
- Two complete runs of `run_all.py` (2026-11-22) gave identical `summary.json` and byte-identical result tables; only wall-clock timings differed.
- The report's numbers are read from `run_all.py` output (tables are `\input` directly), so they match the code.

## Risks
- Code written by AI can be subtly wrong and still produce plausible numbers.
- Many settings were tried during development. This makes the results optimistic unless the TEST half is used only once at the end, which is how the final numbers were produced.
