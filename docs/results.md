# Results

[← back to the README](https://github.com/giorgimskh/elpv-crack-detection#readme)

- [ELPV, held-out test half](#elpv-held-out-test-half)
- [Module mode](#module-mode)
- [Calibration](#calibration)
- [Cells from other cameras](#cells-from-other-cameras)
- [Limitations](#limitations)

Everything was chosen and fitted on the TRAIN half of ELPV only. Every number here is printed by a script in `code/` (see [reproducing](https://github.com/giorgimskh/elpv-crack-detection/blob/main/docs/reproducing.md)).

## ELPV, held-out test half

1,165 cells.

| rule | AUC (95% CI) | accuracy | defects found | healthy passed | mono AUC | poly AUC |
|---|---|---|---|---|---|---|
| percentile (report) | 0.797 (0.77–0.82) | 0.782 | 58.4 % | 89.0 % | 0.836 | 0.759 |
| **logistic (default)** | **0.854** (0.83–0.88) | **0.791** | **63.5 %** | 87.5 % | **0.875** | **0.836** |

The logistic rule combines six measurements of the same pipeline (dim area, dead area, fine and coarse line response, crack area, candidate pixels); they were chosen by forward selection with cross-validation on TRAIN (`code/select_features.py`). The AUC gain is +0.057 (paired bootstrap 95% CI +0.034 to +0.078, printed by `build_model.py --evaluate`). `--method percentile` gives the report's rule exactly.

## Module mode

There are no labelled whole-module images in ELPV, so `code/module_check.py` tiles the TEST cells into 18 synthetic 6x10 modules (`code/synth_module.py`) and checks them:

| | grid found | same verdict as cell alone | AUC | accuracy | defects found | healthy passed |
|---|---|---|---|---|---|---|
| cells one by one | | | 0.853 | 0.790 | 63.4 % | 87.3 % |
| modules, straight | 18/18 | 93.5 % | 0.844 | 0.797 | 62.8 % | 88.7 % |
| modules, in perspective + rotated 4° + noise | 18/18 | 91.8 % | 0.842 | 0.791 | 63.4 % | 87.4 % |

The module steps cost little. The changed verdicts are cells near the threshold: the single-cell detector itself changes about 3 % of its verdicts when a cell is moved by one pixel. The two threshold settings of the grid step were chosen on TRAIN modules.

## Calibration

`code/calibration_check.py` views the TEST half through simulated cameras. It calibrates with 100 healthy cells per type and evaluates on the other 965 cells:

| simulated camera | rule | accuracy before → after | defects found before → after | healthy flagged before → after |
|---|---|---|---|---|
| same as ELPV | logistic | 0.764 → 0.764 | 63.5 % → 63.3 % | 14.1 % → 13.9 % |
| blur + gamma + noise | logistic | 0.748 → 0.758 | 64.7 % → 57.7 % | 17.7 % → 10.8 % |
| low contrast + noise | logistic | 0.695 → **0.739** | 29.0 % → 47.9 % | 0.4 % → 6.9 % |
| low contrast + noise | percentile | 0.651 → **0.712** | 74.2 % → 53.5 % | 41.7 % → 15.7 % |

Calibration changes little when the camera is similar, and corrects a badly shifted balance when it is not. It cannot recover detail a camera does not capture: the AUC stays lower than on ELPV images.

## Cells from other cameras

`code/benchmark_check.py` uses the EL benchmark of Pratt et al. (2023): 527 cells from four sources that are not ELPV, with hand-drawn defect masks. A cell counts as defective if its mask marks a crack or an inactive area.

| all 527 cells (99 defective) | AUC | defects found | healthy cells flagged |
|---|---|---|---|
| ELPV model, logistic | 0.64 | 72% | 50% |
| ELPV model, percentile | 0.68 | 88% | 55% |
| calibrated per source, logistic | 0.69 | 42% | 18% |
| calibrated per source, percentile | 0.72 | 45% | 20% |

"Calibrated" means `crack-calibrate` with healthy cells of the same source. Each half of a source's modules is scored by a calibration made from the other half, so no cell is scored by a calibration that used it.

- **The ELPV model does not carry over to other cameras.** On these cells it flags half of the healthy cells, so calibrating with healthy cells from the same camera is needed.
- **Results depend strongly on the cells.** After calibration the AUC is 0.81 on CFVS (mostly mono cells) and up to 0.71 on CSIR. On ARTS it is no better than chance (0.47–0.56): those poly cells have 5–6 busbars and dark grain patterns, which the detector takes for cracks. SDLE has only 18 cells, too few to judge.
- **Small cracks are often missed.** With the ELPV model, 89% of the largest third of cracks are found, but only about 56% of the smaller two thirds.
- **The busbar test of module mode misses some single cells.** It needs clear evidence before turning a cell. Turning every cell whose busbars run vertically would raise the calibrated AUC from 0.72 to 0.75 (percentile rule) on these cells.

## Limitations

- **Built for ELPV-like cells:** 2–4 busbars and an even surface. On modern cells with many busbars, or on poly cells with strong grain, treat the results with care, even after calibration.
- **Other cameras need calibration** with healthy cells from that camera.
- **Module mode has been tested on synthetic modules only**, not yet on real module photographs.
