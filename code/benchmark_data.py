"""
A second, independent set of labelled EL cells: the benchmark of Pratt et al.

    cd code
    python benchmark_data.py        # downloads about 130 MB once, to data/benchmark_el/

Source: https://github.com/TheMakiran/BenchmarkELimages (folder dataset_20221008),
pinned to one commit so the numbers can be repeated. Please cite
  L. Pratt, J. Mattheus, R. Klein, "A benchmark dataset for defect detection and
  classification in electroluminescence images of PV modules using semantic
  segmentation", Systems and Soft Computing 5:200048, 2023.
The repository states no license, so the images are only downloaded for local
evaluation and are never committed here (data/benchmark_el/ is in .gitignore).

Every cell has a hand-drawn mask with one class per pixel. Kept are the original
cells (not the flipped, mirrored and rotated copies in the train folder) from the four
sources that are NOT ELPV:
  ARTS  ARTsolar, a module maker in South Africa
  CFVS  CFV Labs, a module test lab in the USA
  CSIR  CSIR Energy Centre, a module test lab in South Africa
  SDLE  CWRU SDLE Research Center
The fifth source, BMRK, is cells from ELPV itself and is left out.

A benchmark image is NOT one cell: it is a 512x512 cut-out of the module around
one cell, showing parts of the neighbouring cells and the gaps between them (the
"sp ..." mask classes are this spacing between cells). So each image is cut down
to the cell the spacing encloses around the image centre, and the labels are
taken from the mask inside that cell only; a crack in a neighbour does not count.
Cells cut off by the image edge (the cut-out is not roughly square) are left out.
"""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from config import DATA_DIR

REPO = "TheMakiran/BenchmarkELimages"
COMMIT = "768b5e78596b429829b6b7aceb0ce4ac7b07788d"     # 2024-03-10
FOLDER = "dataset_20221008"
SOURCES = ("ARTS", "CFVS", "CSIR", "SDLE")
SPLITS = ("train", "val", "test")
OUT = Path(DATA_DIR) / "benchmark_el"

# mask classes (from ListOfClassesAndColorCodes_20221008.csv): label -> name
CLASSES = {0: "background", 1: "sp multi", 2: "sp mono", 3: "sp dogbone", 4: "ribbons",
           5: "border", 6: "text", 7: "padding", 8: "clamp", 9: "busbars",
           10: "crack rbn edge", 11: "inactive", 12: "rings", 13: "material", 14: "crack",
           15: "gridline", 16: "splice", 17: "dead cell", 18: "corrosion rbn",
           19: "belt mark", 20: "edge dark", 21: "frame edge", 22: "jbox",
           23: "meas artifact", 24: "sp mono halfcut", 25: "scuff", 26: "corrosion cell",
           27: "brightening", 28: "star"}
DEFECT_CLASSES = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 25, 26, 27, 28}
# what this tool is built to find (the ELPV "defective" cells are mostly these)
TARGET = {"crack": (14, 10), "inactive": (11, 17)}
MIN_PIXELS = 20         # smaller marks are ignored (a few stray pixels in some masks)
CELL_TYPES = {1: "poly", 2: "mono", 24: "mono", 3: "mono"}    # spacing class -> cell type
NOT_CELL = set(CELL_TYPES) | {5, 7, 21}     # spacing, module border, padding, frame edge
SQUARE = (0.8, 1.25)    # height / width of a whole cell; anything else was cut off


def _get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if k == tries - 1:
                raise


def _listing(path):
    """File names in one folder of the pinned commit (GitHub API, no login needed)."""
    url = f"https://api.github.com/repos/{REPO}/contents/{FOLDER}?ref={COMMIT}"
    sha = {e["name"]: e["sha"] for e in json.loads(_get(url))}[path]
    tree = json.loads(_get(f"https://api.github.com/repos/{REPO}/git/trees/{sha}"))
    return [e["path"] for e in tree["tree"]]


def download():
    """Fetch the kept images and masks into data/benchmark_el/{images,masks}/."""
    jobs = []
    for split in SPLITS:
        names = [n for n in _listing(f"el_images_{split}") if n.split("_")[0] in SOURCES]
        for kind, sub in (("images", f"el_images_{split}"), ("masks", f"el_masks_{split}")):
            jobs += [(f"{sub}/{n}", OUT / kind / n) for n in names]
    todo = [(src, dst) for src, dst in jobs if not dst.exists()]
    print(f"{len(jobs) // 2} cells, {len(todo)} files to download")
    for d in ("images", "masks"):
        (OUT / d).mkdir(parents=True, exist_ok=True)

    def fetch(job):
        src, dst = job
        data = _get(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{FOLDER}/{src}")
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dst)

    with ThreadPoolExecutor(16) as pool:
        for k, _ in enumerate(pool.map(fetch, todo), 1):
            if k % 200 == 0:
                print(f"  {k}/{len(todo)}")


def cell_box(mask):
    """(r0, r1, c0, c1) of the cell around the image centre: the region the
    spacing between cells (and the module border / padding) encloses."""
    from scipy import ndimage as ndi
    inside = ndi.binary_opening(~np.isin(mask, list(NOT_CELL)), iterations=2)  # cut thin leaks
    lab, n = ndi.label(inside)
    h, w = mask.shape
    c = lab[h // 2, w // 2]
    if c == 0:                          # centre on a gap: take the biggest region
        c = 1 + int(np.argmax(ndi.sum(inside, lab, range(1, n + 1))))
    rows, cols = np.nonzero(lab == c)
    return rows.min(), rows.max() + 1, cols.min(), cols.max() + 1


def _labels(mask):
    counts = np.bincount(mask.ravel(), minlength=len(CLASSES))
    present = set(np.nonzero(counts >= MIN_PIXELS)[0])
    labels = {k: bool(present & set(v)) for k, v in TARGET.items()}
    labels["defective"] = labels["crack"] or labels["inactive"]
    target = {c for v in TARGET.values() for c in v}
    labels["other"] = {CLASSES[c] for c in present & DEFECT_CLASSES - target}
    labels["pixels"] = {CLASSES[c]: int(counts[c]) for c in present}
    return labels


def load_benchmark():
    """All kept cells -> list of dicts: name, source, image (the cell cut out, as
    stored), type, labels.

    labels (from the mask inside the cell): {"crack": bool, "inactive": bool,
        "defective": bool (crack or inactive), "other": set of other defect class
        names, "pixels": {class: count}}
    """
    from skimage import io
    if not (OUT / "images").is_dir():
        raise SystemExit("benchmark not downloaded yet: cd code && python benchmark_data.py")
    cells = []
    for path in sorted((OUT / "images").glob("*.png")):
        mask = io.imread(OUT / "masks" / path.name)
        mask = mask[..., 0] if mask.ndim == 3 else mask
        r0, r1, c0, c1 = cell_box(mask)
        if not SQUARE[0] < (r1 - r0) / (c1 - c0) < SQUARE[1]:
            continue
        image = io.imread(path)
        counts = np.bincount(mask.ravel(), minlength=len(CLASSES))
        spacing = max(CELL_TYPES, key=lambda c: counts[c])
        cells.append(dict(name=path.stem, source=path.stem.split("_")[0],
                          image=image[r0:r1, c0:c1], type=CELL_TYPES[spacing],
                          labels=_labels(mask[r0:r1, c0:c1])))
    return cells


def main():
    download()
    cells = load_benchmark()
    print(f"\n{'source':6s} {'cells':>6s} {'mono':>5s} {'poly':>5s} {'crack':>6s} "
          f"{'inactive':>9s} {'defective':>10s} {'other defect only':>18s} {'clean':>6s}")
    for src in SOURCES + ("all",):
        sub = [c for c in cells if src in ("all", c["source"])]
        lab = [c["labels"] for c in sub]
        print(f"{src:6s} {len(sub):6d} {sum(c['type'] == 'mono' for c in sub):5d} "
              f"{sum(c['type'] == 'poly' for c in sub):5d} {sum(l['crack'] for l in lab):6d} "
              f"{sum(l['inactive'] for l in lab):9d} {sum(l['defective'] for l in lab):10d} "
              f"{sum(not l['defective'] and bool(l['other']) for l in lab):18d} "
              f"{sum(not l['defective'] and not l['other'] for l in lab):6d}")
    n = len(list((OUT / "images").glob("*.png")))
    print(f"\n{n - len(cells)} of {n} cells left out: cut off by the image edge")


if __name__ == "__main__":
    sys.exit(main())
