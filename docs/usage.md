# Usage

[← back to the README](https://github.com/giorgimskh/elpv-crack-detection#readme)

- [Cell images](#cell-images)
- [Whole modules: `--module`](#whole-modules---module)
- [Your own camera: `crack-calibrate`](#your-own-camera-crack-calibrate)
- [Python](#python)

## Cell images

```bash
crack-detect cell.png --type mono                       # one image: every step explained, then OK / DEFECTIVE
crack-detect cell.png --type poly --figure stages.png   # also save a picture of all stages
crack-detect cell.png --type mono --json                # machine-readable result
crack-detect cell.png --type mono --method percentile   # the simpler rule of the report

crack-detect photos/ --type mono --csv report.csv --overlay overlays/   # a folder (--recursive for subfolders)
```

Each image should show **one cell** (it is resized to 300x300 grey values). `--type` (`mono` or `poly`) applies to all images. `python -m elpv_crack ...` works too.

With several images, `crack-detect` checks them in parallel (`--jobs N` to limit the cores) and prints one line per image (verdict, score, file) and a summary. A file that cannot be read is reported as `ERROR` and the others are still checked. The exit code is 2 if any image failed, and 0 otherwise.

| option | output |
|---|---|
| `--csv FILE` | one row per image: verdict, score (logistic rule: probability of a defect), threshold, rule, crack-length and dark-area percentiles, number of cracks, crack length and area in pixels, dark-area fraction, overlay path, error message |
| `--overlay FOLDER` | `<name>_overlay.png` (600x600) per image: cracks in **red**, dark (inactive) areas tinted **orange**, and a frame that is **green** for OK and **red** for DEFECTIVE. No matplotlib needed |
| `--json` | the results as JSON only |
| `--figure FILE` | a picture of all pipeline stages (needs matplotlib: `pip install "elpv-crack[plot]"`) |
| `--method` | `logistic` (default) or `percentile` (the rule of the report) |
| `--model FILE` | another model file, e.g. one made by `crack-calibrate` |

## Whole modules: `--module`

EL images usually show a whole module, not one cell. With `--module`, `crack-detect` finds the module in the image, straightens it (perspective and tilt), counts the cell grid, cuts out every cell and checks each one:

```bash
crack-detect module.png --type mono --module                      # grid of OK / DEFECTIVE cells
crack-detect module.png --type mono --module --overlay overlays/  # + pictures
crack-detect modules/ --type poly --module --csv cells.csv        # many modules, one CSV row per cell
crack-detect module.tif --type mono --module --grid 6x10          # set the grid if it is counted wrong
crack-detect healthy_modules/ --type mono --module --save-cells cells/   # cut out cells, e.g. for crack-calibrate
```

```
Grid      : 6 x 10 cells (counted; set it with --grid if wrong)
Cells     : . = OK, X = DEFECTIVE (...)
                 1  2  3  4  5  6  7  8  9 10
              A  .  .  X  .  .  .  .  .  .  .
              B  .  .  .  .  .  .  .  X  .  .
              ...
RESULT    : DEFECTIVE: 2 of 60 cells (A3, B8)
```

- Cells are named by row letter and column number (A1 is top left).
- `--overlay` writes `<name>_module.png`, the image with every cell tinted green or red and the found outline in blue, so you can check that the module and grid were found correctly. It also writes `<name>_cells.png`, every cell's overlay in the module's layout.
- 16-bit images are read with their full range. If the busbars run vertically, the cells are turned 90 degrees before checking.
- **Dark cells.** Cells are stretched to full contrast before checking (as the ELPV cells are), so a cell that gives no light at all would look normal on its own. A module shows how bright each cell is compared with the others. A cell less than 50 % as bright as the typical cell of its module is DEFECTIVE as a **dark cell** (CSV columns `dark_cell`, `brightness`). The 50 % is a plain choice, not a fitted one.

Limits: the module must be completely in the image, turned by less than about 30 degrees, and seen roughly from the front (opposite sides differ by less than about 20 %). All cells must be of one type. Half-cut (non-square) cells are squeezed to 300x300, which the model was not built for. Module mode has been tested on synthetic modules only, not yet on real module photographs ([results](https://github.com/giorgimskh/elpv-crack-detection/blob/main/docs/results.md#module-mode)).

## Your own camera: `crack-calibrate`

The model was built from ELPV images. Images from another EL camera differ in resolution, contrast and noise, and the balance between missed cracks and false alarms can then be far off. With **images of healthy cells from your camera** you can calibrate it. No defective cells are needed. Use at least 20 per cell type; 100 or more is better.

```bash
crack-calibrate healthy_mono/ --type mono --out my_camera.json
crack-calibrate healthy_poly/ --type poly --model my_camera.json --out my_camera.json   # optional: poly too
crack-detect photos/ --type mono --model my_camera.json
```

The percentile rule then compares cells with *your* healthy cells. The logistic rule first maps each measurement to the ELPV value at the same healthy-cell percentile. How much this helps: [calibration results](https://github.com/giorgimskh/elpv-crack-detection/blob/main/docs/results.md#calibration).

## Python

```python
from elpv_crack import Detector, find_images, check_many, write_csv

result = Detector().check("cell.png", "mono")   # a path or a NumPy array
print(result.defective, result.score, result.features)

rows = list(check_many(find_images(["photos/"]), "mono", overlay_dir="overlays"))
write_csv(rows, "report.csv")
```
