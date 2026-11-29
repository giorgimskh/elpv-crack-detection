# Crack Detection in Solar Cells from Electroluminescence Images

Finds cracks in solar-cell electroluminescence (EL) images with **classical numerical methods only** (no deep learning) and flags defective cells. Evaluated on the public [ELPV dataset](https://github.com/zae-bayern/elpv-dataset) (2,624 cells).

![pipeline](results/figures/pipeline.png)

**How it works**
1. **Busbar removal**: the bright horizontal busbars are detected from the row-mean profile and filled by **spline interpolation** (smoothing, cubic or linear).
2. **Crack-line detection**: a **Laplacian of Gaussian** with a 5-point finite-difference stencil, then a threshold.
3. **Grouping**: candidate pixels are clustered into individual cracks with **DBSCAN**, and line-like clusters are kept with a covariance-eigenvalue elongation filter.
4. **Scoring**: crack length and dark-area features are turned into a percentile score against healthy training cells.

**Result on the held-out test half (1,165 cells):** AUC = 0.797 (95% CI 0.77–0.82), accuracy 0.782.

The full write-up (8-page report and slides) is in [`report/report.pdf`](report/report.pdf) and [`presentation/presentation.pdf`](presentation/presentation.pdf).

## Folder structure

```
README.md, LICENSE   this file, license
requirements.txt     pinned Python packages
code/                all source code (see table below)
data/                elpv_samples.npz: 12 example cells (the full data comes from pip)
results/             figures/*.png, tables/*.csv|*.tex, summary.json, run_log.txt
report/              report.tex / .pdf
presentation/        presentation.tex / .pdf
supplementary/       ai_usage_log.md: detailed AI-usage log (referenced in report Sec. 6)
```

| file | role |
|---|---|
| `code/config.py` | every parameter, the random seed, and paths |
| `code/data.py` | loads ELPV, label definition, stratified subsets, saves samples |
| `code/preprocess.py` | percentile normalisation, valid-region mask, noise |
| `code/busbar.py` | busbar detection (row-mean profile) and filling (cubic, linear, smoothing spline) |
| `code/edges.py` | own Gaussian convolution, 5-point Laplacian, LoG; Sobel and Canny baselines |
| `code/clustering.py` | DBSCAN, elongation filter (covariance eigenvalues), features |
| `code/pipeline.py` | per-cell pipeline and parallel driver |
| `code/evaluate.py` | percentile scores, threshold, metrics, bootstrap CI |
| `code/experiments.py` | experiments E1–E6 (figures and tables) |
| `code/run_all.py` | runs everything and writes `results/` (`--quick`, `--help`) |
| `code/detect.py` | checks one cell and explains every step of the decision |
| `code/test_numerics.py` | 16 unit tests of the numerical building blocks on synthetic data with known answers |

## Environment

- Python 3.14.10, Fedora Linux 44, AMD Ryzen 7 250 (8 cores / 16 threads), 16 GB RAM
- Packages: see `requirements.txt`. The ELPV images are included in the `elpv-dataset` pip package (Buerhop-Lutz et al., 2018), so no separate download is needed.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # also installs the ELPV images

cd code
python run_all.py          # reproduces every figure, table and number of the report (about 4-5 min)
python run_all.py --quick  # same without the E6 sensitivity sweeps (about 1 min)
python detect.py 385       # check one cell and explain every step (a few seconds)
python test_numerics.py    # unit tests, e.g. stencil exact on quadratics, error O(h^2) (2 s)
```

Every script explains itself with `--help`. Optional: `python data.py` prints dataset statistics and writes `data/elpv_samples.npz`.

### Checking a single cell: `detect.py`

`detect.py` runs the same pipeline on one cell and prints each step: busbars found, LoG candidate pixels, DBSCAN clusters, the two features, their percentiles among the healthy TRAIN cells of the same type, the score, the threshold, the decision and, for ELPV cells, the expert label. A figure of the five stages is saved to `detect_output/`.

```bash
python detect.py 385                           # cracked mono cell (TEST half)  -> DEFECTIVE
python detect.py 59                            # healthy mono cell (TEST half)  -> OK
python detect.py --image my_cell.png --type poly   # your own image (resized to 300x300)
```

It takes its reference values from `results/tables/features_all_cells.npz`, which `run_all.py` writes (it is included in this repository). If that file is missing, they are recomputed in about 20 s.

### Rebuilding the PDFs

With TeX Live and `latexmk`, from the project root:

```bash
(cd report       && latexmk -pdf report.tex)
(cd presentation && latexmk -pdf presentation.tex)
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

The pipeline uses all cores through joblib; to change that, set `N_JOBS` in `config.py`.

Outputs:
- `results/figures/`: `pipeline.png`, `busbar_example.png`, `interp_error.png`, `fd_error.png`, `roc.png`, `detectors.png`, `sensitivity.png`
- `results/tables/`: one `.csv` and one `.tex` file per table (the report `\input`s the `.tex` files directly), plus `features_all_cells.npz` with the features and score of every cell
- `results/summary.json`: every number quoted in the report

Key expected numbers (held-out test half, 1,165 cells):
- **AUC = 0.797** (95% CI 0.77–0.82)
- accuracy 0.782, precision 0.743, recall 0.584

## Reproducibility

- A single seed (`SEED = 0` in `config.py`) drives the train/test split, the subsets, the hidden rows in E2, the added noise and the bootstrap.
- DBSCAN, the LoG and the splines are deterministic.
- Results do not depend on the number of parallel workers: cells are processed independently, and noise is seeded per cell.
- Parameters marked "(tuned on TRAIN)" in `config.py` were chosen using only the training half.

## License

- **Code** (`code/`), report and slides: [MIT License](LICENSE).
- **ELPV images** (`data/elpv_samples.npz`, and the images shown in `results/figures/`) come from the ELPV dataset by Buerhop-Lutz et al. and Deitsch et al. and stay under its own license, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The full dataset is installed through the `elpv-dataset` pip package.

If you use the dataset, please cite:

- C. Buerhop-Lutz et al., "A benchmark for visual identification of defective solar cells in electroluminescence imagery," 35th EU PVSEC, 2018.
- S. Deitsch et al., "Automatic classification of defective photovoltaic module cells in electroluminescence images," Solar Energy 185:455–468, 2019.
