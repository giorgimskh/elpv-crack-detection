# Reproducing the report

[← back to the README](https://github.com/giorgimskh/elpv-crack-detection#readme)

- [Environment](#environment)
- [How to run](#how-to-run)
- [Checking a single ELPV cell: `detect.py`](#checking-a-single-elpv-cell-detectpy)
- [Expected output and run time](#expected-output-and-run-time)
- [Rebuilding the PDFs](#rebuilding-the-pdfs)
- [Reproducibility](#reproducibility)
- [Tests](#tests)
- [Project structure](#project-structure)

The research scripts in `code/` need the ELPV dataset. It is included in the `elpv-dataset` pip package (Buerhop-Lutz et al., 2018), so there is nothing to download by hand.

## Environment

- Python 3.14.10, Fedora Linux 44, AMD Ryzen 7 250 (8 cores / 16 threads), 16 GB RAM
- Packages: see `requirements.txt`

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # also installs the ELPV images and this package

cd code
python run_all.py          # reproduces every figure, table and number of the report (about 4-5 min)
python run_all.py --quick  # same without the E6 sensitivity sweeps (about 1 min)
python detect.py 385       # check one cell and explain every step (a few seconds)
python test_numerics.py    # unit tests, e.g. stencil exact on quadratics, error O(h^2) (2 s)
python test_package.py     # tests of the installed package and the crack-detect command (about 15 s)
python test_module.py      # tests of module mode (about 10 s)
python module_check.py     # module mode on synthetic modules of TEST cells (about 1 min)
python select_features.py  # how the measurements of the logistic rule were chosen (about 1 min)
python build_model.py --evaluate   # rebuild the bundled model and compare both rules on TEST (about 1 min)
python calibration_check.py        # calibration with simulated cameras
python benchmark_data.py   # once: download the second benchmark (about 130 MB)
python benchmark_check.py  # the detector on cells from four other sources (about 15 s)
```

Every script explains itself with `--help`. Optional: `python data.py` prints dataset statistics and writes `data/elpv_samples.npz`.

The benchmark of Pratt et al. states no license, so its images are only downloaded for local use (to `data/benchmark_el/`) and never stored in git. Each benchmark image shows a cell with parts of its neighbours, so each cell is cut out from the mask first, and only the mask inside the cell counts for its label. Cells with vertical busbars are turned 90 degrees with the same test that `crack-detect --module` uses.

## Checking a single ELPV cell: `detect.py`

`detect.py` uses the same code and model as `crack-detect`. It runs the pipeline on one cell and prints each step: busbars found, LoG candidate pixels, DBSCAN clusters, the two features, their percentiles among the healthy TRAIN cells of the same type, the score, the threshold, the decision and, for ELPV cells, the expert label. A figure of the five stages is saved to `detect_output/`. Because it uses the bundled model, its scores are exactly those of experiment E3.

```bash
python detect.py 385                               # cracked mono cell (TEST half)  -> DEFECTIVE
python detect.py 59                                # healthy mono cell (TEST half)  -> OK
python detect.py --image my_cell.png --type poly   # your own image (resized to 300x300)
```

## Expected output and run time

`run_all.py` first prints what the program does and the dataset split. Then, for each step, it prints one line saying what is computed, one line with the key result and the time taken. At the end it lists where everything was written. The printed text is also saved to `results/run_log.txt`. On the laptop above a full run takes about 4–5 minutes (last run: 4 min 31 s; it varies with machine load), well under the 10-minute limit:

| step | time |
|---|---|
| E1 finite differences, E2 interpolation, figures | ≈ 4 s |
| E3 main evaluation (all 2,624 cells) | ≈ 13–16 s |
| E4 detector comparison | ≈ 25–35 s |
| E5 float32 vs float64 | ≈ 7–8 s |
| E6 sensitivity sweeps (800-cell subset, 48 pipeline runs, with a progress counter) | ≈ 140–210 s |

The pipeline uses all cores through joblib. To change that, set `N_JOBS` in `src/elpv_crack/params.py`.

Outputs are written to `results/`, which is not stored in git. Run `run_all.py` to create it; it is also needed before rebuilding the report PDF.

- `results/figures/`: `pipeline.png`, `busbar_example.png`, `interp_error.png`, `fd_error.png`, `roc.png`, `detectors.png`, `sensitivity.png`
- `results/tables/`: one `.csv` and one `.tex` file per table (the report `\input`s the `.tex` files directly), plus `features_all_cells.npz` with the features and score of every cell
- `results/summary.json`: every number quoted in the report

Key expected numbers (held-out test half, 1,165 cells, percentile rule):

- **AUC = 0.797** (95% CI 0.77–0.82)
- accuracy 0.782, precision 0.743, recall 0.584

## Rebuilding the PDFs

The report uses the figures and tables in `results/`, so run `python run_all.py` first. Then, with TeX Live and `latexmk`, from the project root:

```bash
(cd report       && latexmk -pdf report.tex)
(cd presentation && latexmk -pdf presentation.tex)
```

## Reproducibility

- A single seed (`SEED = 0` in `src/elpv_crack/params.py`) drives the train/test split, the subsets, the hidden rows in E2, the added noise and the bootstrap.
- DBSCAN, the LoG and the splines are deterministic.
- Results do not depend on the number of parallel workers: cells are processed independently, and noise is seeded per cell.
- Parameters marked "(tuned on TRAIN)" in `src/elpv_crack/params.py` were chosen using only the training half.

## Tests

The test files run on GitHub for every push and pull request (`.github/workflows/tests.yml`): Python 3.10, 3.12 and 3.14 on Linux, 3.14 on Windows, and once with the oldest package versions `pyproject.toml` allows. They always run from a normal `pip install .` without matplotlib. The same tests on macOS (`.github/workflows/macos.yml`) are started by hand, because GitHub often has no free macOS runner.

## Project structure

```
README.md, LICENSE   overview, license (MIT, for the code)
NOTICE               non-commercial terms of the ELPV-derived model and data
CITATION.cff         how to cite this project
.github/workflows/   automatic tests on GitHub (tests.yml; macos.yml by hand)
pyproject.toml       package definition and the crack-detect / crack-calibrate commands
requirements.txt     pinned Python packages for reproducing the report
src/elpv_crack/      the installable package: the method itself
code/                research scripts: experiments, figures, tests
data/                elpv_samples.npz: 12 example cells (the full data comes from pip)
docs/                usage, results, this page; images/ for the README and the GitHub preview
results/             created by run_all.py (figures, tables, numbers); not stored in git
report/              report.tex / .pdf
presentation/        presentation.tex / .pdf
supplementary/       ai_usage_log.md: detailed AI-usage log (referenced in report Sec. 6)
```

**The package** (`src/elpv_crack/`, what `pip install` installs):

| file | role |
|---|---|
| `params.py` | every pipeline parameter and the random seed |
| `preprocess.py` | percentile normalisation, valid-region mask, noise |
| `busbar.py` | busbar detection (row-mean profile) and filling (cubic, linear, smoothing spline) |
| `edges.py` | own Gaussian convolution, 5-point Laplacian, LoG; Sobel and Canny baselines |
| `clustering.py` | DBSCAN, elongation filter (covariance eigenvalues), features |
| `measures.py` | the extra measurements of the logistic rule (dim/dead area, line responses) |
| `pipeline.py` | per-cell pipeline and parallel driver |
| `scoring.py` | both decision rules (percentile, logistic) and the model file |
| `detector.py` | `Detector`: reads an image, runs the pipeline, scores it, decides |
| `batch.py` | many images: finds them, checks them in parallel, writes the CSV report |
| `viz.py` | overlay picture (cracks + dark area + verdict frame); module pictures; figure of all stages (needs matplotlib) |
| `module.py` | whole modules: outline, straightening, cell grid, dark cells, checking every cell |
| `cli.py` | the `crack-detect` command |
| `calibrate.py` | the `crack-calibrate` command: calibration with healthy cells from another camera |
| `model.json` | the bundled model, built by `code/build_model.py` |

**The research scripts** (`code/`, need the ELPV dataset):

| file | role |
|---|---|
| `config.py` | paths, label definition, subset size |
| `data.py` | loads ELPV, label definition, stratified subsets, saves samples |
| `evaluate.py` | percentile scores, threshold, metrics, bootstrap CI |
| `experiments.py` | experiments E1–E6 (figures and tables) |
| `run_all.py` | runs everything and writes `results/` (`--quick`, `--help`) |
| `select_features.py` | chooses the measurements of the logistic rule (forward selection, CV on TRAIN) |
| `build_model.py` | writes `src/elpv_crack/model.json` from the TRAIN half; `--evaluate` compares both rules on TEST |
| `calibration_check.py` | tests calibration with simulated cameras on the TEST half |
| `synth_module.py` | synthetic module images built from cells (for module mode) |
| `module_check.py` | tests module mode on synthetic modules of TEST cells |
| `benchmark_data.py` | downloads a second, independent benchmark of labelled EL cells (not stored in git) |
| `benchmark_check.py` | tests the detector on those cells, with the ELPV model and calibrated per source |
| `detect.py` | checks one ELPV cell by index and compares with the expert label (`--method`) |
| `make_readme_figure.py` | draws `docs/images/examples.png` for the README |
| `test_numerics.py` | 16 unit tests of the numerical building blocks on synthetic data with known answers |
| `test_package.py` | 20 tests of the package: bundled model, scores of the sample cells (both rules), calibration, image input, batch mode, CSV, overlays, command line |
| `test_module.py` | 12 tests of module mode on synthetic modules: grid, perspective, 16-bit, vertical busbars, dead cells, command line |
