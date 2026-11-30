"""
Check many cell images at once: find the images, check them in parallel,
optionally save an overlay picture of each, and write a CSV report.

    from elpv_crack.batch import find_images, check_many, write_csv
    rows = list(check_many(find_images(["photos/"]), "mono", overlay_dir="overlays"))
    write_csv(rows, "report.csv")
"""
import csv
from dataclasses import dataclass, asdict
from pathlib import Path

from joblib import Parallel, delayed

from .detector import Detector
from .scoring import Model

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
CSV_COLUMNS = ["file", "cell_type", "verdict", "score", "threshold", "method",
               "crack_length_percentile", "dark_area_percentile",
               "n_cracks", "crack_length_px", "crack_area_px", "dark_area_fraction",
               "overlay", "error"]


@dataclass
class Row:
    """Outcome for one image; `verdict` is "OK", "DEFECTIVE" or "ERROR"."""
    file: str
    cell_type: str
    verdict: str
    score: float | None = None
    threshold: float | None = None
    method: str = ""
    crack_length_percentile: float | None = None
    dark_area_percentile: float | None = None
    n_cracks: int | None = None
    crack_length_px: float | None = None
    crack_area_px: float | None = None
    dark_area_fraction: float | None = None
    overlay: str = ""
    error: str = ""

    def to_dict(self):
        return asdict(self)


def find_images(paths, recursive=False):
    """Image files given directly or found in the given folders (sorted, no duplicates).

    Raises FileNotFoundError for a path that does not exist.
    """
    found = []
    for p in map(Path, paths):
        if p.is_dir():
            pattern = "**/*" if recursive else "*"
            found += sorted(f for f in p.glob(pattern)
                            if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
        elif p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(f"not found: {p}")
    seen, unique = set(), []
    for f in found:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def overlay_names(files):
    """One overlay file name per image: <stem>_overlay.png, numbered if stems repeat."""
    names, used = [], {}
    for f in files:
        n = used.get(f.stem, 0)
        used[f.stem] = n + 1
        names.append(f"{f.stem}_overlay.png" if n == 0 else f"{f.stem}_{n + 1}_overlay.png")
    return names


def _check_one(path, cell_type, model, overlay_path):
    """Worker: check one image; any failure becomes an ERROR row instead of stopping the batch."""
    try:
        r = Detector(model).check(path, cell_type)
        if overlay_path is not None:
            from .viz import save_overlay
            save_overlay(r, overlay_path)
    except Exception as e:  # noqa: BLE001 - one bad file must not stop the batch
        return Row(str(path), cell_type, "ERROR", error=f"{type(e).__name__}: {e}")
    f, pct = r.features, r.percentiles
    return Row(str(path), cell_type, "DEFECTIVE" if r.defective else "OK",
               r.score, r.threshold, r.method, pct["crack_length"], pct["dark_area"],
               int(f["n_cracks"]), f["crack_length"], f["crack_area"], f["dark_area"],
               str(overlay_path) if overlay_path is not None else "")


def check_many(files, cell_type, model=None, overlay_dir=None, n_jobs=-1):
    """Check every image; yields one Row per image, in input order, as they finish.

    model       : Model, model file path, or None for the bundled model
    overlay_dir : folder for the overlay pictures (None = no pictures)
    n_jobs      : parallel workers (-1 = all cores); the results do not depend on it
    """
    files = [Path(f) for f in files]
    model = model if isinstance(model, Model) else Model.load(model)
    if overlay_dir is not None:
        overlay_dir = Path(overlay_dir)
        overlay_dir.mkdir(parents=True, exist_ok=True)
        targets = [overlay_dir / n for n in overlay_names(files)]
    else:
        targets = [None] * len(files)
    jobs = (delayed(_check_one)(f, cell_type, model, t) for f, t in zip(files, targets))
    yield from Parallel(n_jobs=n_jobs, return_as="generator")(jobs)


def write_csv(rows, path):
    """Write the rows as a CSV report (one line per image)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.to_dict().items()})
    return path
