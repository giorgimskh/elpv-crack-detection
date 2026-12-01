"""
Check a whole solar module: find it in the image, straighten it, find the
cell grid, cut out every cell and check each one like a single cell image.

    from elpv_crack.module import check_module
    m = check_module("module.png", "mono")
    print(m.grid, m.defective_labels())

How it works
1. Outline : the module is the large region brighter than the background
   (threshold at 20 % of the way from background to bright cells, or Otsu's if
   lower; the dark gaps between cells are closed, holes filled). Its
   four sides are fitted as straight lines (robust least squares), and the
   corners are where they meet.
2. Straighten : a projective transform maps the four corners to a rectangle,
   which removes perspective and tilt.
3. Grid : the gaps between cells are dark lines across the whole module, so
   they show up as dips in the mean of every row and column. For every possible
   number of cells n, the dips at the n-1 evenly spaced positions are measured
   (each searched within +-10 % of a cell); the weakest of them must stay deep.
   Too many cells would put some positions on busbars (shallow dips), too few
   miss real gaps but keep the deep ones, so the largest n whose weakest dip
   is still close to the best is taken; if no dip is at least half as dark as
   a cell is bright, there is one cell. `grid=(rows, cols)` overrides this.
4. Cells : each cell is cut out between the gaps, tight like the ELPV cells.
   Here the 80th percentile of each row and column is used instead of the
   mean (a dark cell or the cut corners of mono cells barely change it), and a
   gap ends where it is 30 % of the way back to the cell brightness. Each cell
   is checked with the usual detector (resized to 300x300). If the busbars run
   vertically, all cells are turned by 90 degrees first, because the detector
   expects horizontal busbars.
5. Dark cells : like the ELPV cells, every cell is stretched to full contrast
   before checking, so a cell that gives (almost) no light at all would look
   like any other. A module shows what a cell alone cannot: its brightness
   (median above the background, i.e. the gaps) compared with the median cell
   of the module. A cell below DARK_CELL (50 %) of that is DEFECTIVE as a
   "dark cell" whatever the crack detector says. (50 % is a plain choice, not
   fitted: there are no labelled module images to fit it on.)

Limits: the module must be completely in the image, roughly upright (turned
by less than about 30 degrees), and seen from the front (opposite sides differ
in length by less than about 20 %); if the cells are counted wrong, give the
grid. Cells are assumed to be all of the same type; non-square cells
(half-cut) are squeezed to 300x300.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import ndimage as ndi

from .detector import Detector, load_image, to_cell_image, to_grey
from .preprocess import normalize
from .scoring import Model

MAX_CELLS = 40          # per side
MIN_CELL_PX = 40        # a cell must be at least this many pixels wide in the image
OUTLINE_SIDE = 1000     # the outline is searched on a copy at most this large
DIP_KEEP = 0.75         # largest n whose weakest gap dip is >= this * the best one
GAP_LEVEL = 0.3
DARK_CELL = 0.5         # a cell less than this bright as the typical cell is DEFECTIVE         # a gap ends where the profile is this far from its bottom to a cell


# ------------------------------------------------------------------ outline
def _line_fit(pts):
    """Total least squares line through points -> (point on line, unit direction)."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def _robust_line(pts, rounds=3):
    """Line fit that drops points far from the line (e.g. a dark cell at the edge)."""
    c, d = _line_fit(pts)
    for _ in range(rounds):
        n = np.array([-d[1], d[0]])
        r = np.abs((pts - c) @ n)
        keep = r <= 2.5 * np.median(r) + 1.0
        if keep.sum() < 10:
            break
        c, d = _line_fit(pts[keep])
    return c, d


def _intersect(l1, l2):
    """Intersection of two lines given as (point, direction)."""
    (p, d), (q, e) = l1, l2
    a = np.array([d, -e]).T
    t = np.linalg.solve(a, q - p)
    return p + t[0] * d


def find_module(grey):
    """Corners of the module in the image as (x, y), in the order top-left,
    top-right, bottom-right, bottom-left. Raises ValueError if no module is found."""
    from skimage import filters, measure, transform
    h, w = grey.shape
    f = min(1.0, OUTLINE_SIDE / max(h, w))
    small = transform.rescale(grey, f, anti_aliasing=True, preserve_range=True) if f < 1 else grey
    x = ndi.gaussian_filter(normalize(small, 1, 99), 2)
    if np.ptp(x) < 1e-6:
        raise ValueError("the image is blank: no module found")
    # threshold just above the dark background, so that dark (defective) cells still
    # count as module; Otsu alone would split bright from dark cells instead
    bg, bright = np.percentile(x, [2, 90])
    mask = x > min(filters.threshold_otsu(x), bg + 0.2 * (bright - bg))
    r = max(3, int(0.015 * max(small.shape)))       # closes the gaps between cells
    mask = np.pad(mask, r + 1)
    mask = ndi.binary_closing(mask, structure=np.ones((3, 3)), iterations=r)
    mask = ndi.binary_fill_holes(mask)
    lab, n = ndi.label(mask)
    if n == 0:
        raise ValueError("no module found in the image")
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    mask = lab == big
    if mask.sum() < 0.05 * small.size:
        raise ValueError("no module found: the bright region covers less than 5 % of the image")
    contour = max(measure.find_contours(mask.astype(float), 0.5), key=len)
    pts = contour[:, ::-1] - (r + 1)                # (x, y) in the small image
    # turn the outline so that the smallest box around it is upright; then each
    # side's points lie in a band along one side of the box. A dark cell in a
    # corner cuts a notch into the outline, but the rest of both sides still
    # fixes the lines, and their intersection is the true corner.
    angles = np.deg2rad(np.arange(-45, 45.01, 0.5))
    rot = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in angles]
    m = rot[int(np.argmin([np.ptp(pts @ R, axis=0).prod() for R in rot]))]
    q = pts @ m                                     # upright coordinates
    (x0, y0), (x1, y1) = q.min(0), q.max(0)
    w, h = x1 - x0, y1 - y0
    if min(w, h) < 20:
        raise ValueError("no module found: the bright region is too thin")
    bx, by = max(3, 0.06 * w), max(3, 0.06 * h)
    mid_x = (q[:, 0] > x0 + 0.12 * w) & (q[:, 0] < x1 - 0.12 * w)
    mid_y = (q[:, 1] > y0 + 0.12 * h) & (q[:, 1] < y1 - 0.12 * h)
    sides = [mid_x & (q[:, 1] < y0 + by), mid_y & (q[:, 0] > x1 - bx),     # top, right
             mid_x & (q[:, 1] > y1 - by), mid_y & (q[:, 0] < x0 + bx)]     # bottom, left
    if min(s.sum() for s in sides) < 10:
        raise ValueError("no module found: the bright region has no four clear sides")
    lines = [_robust_line(q[s]) for s in sides]
    try:
        corners = np.array([_intersect(lines[k - 1], lines[k]) for k in range(4)]) @ m.T
    except np.linalg.LinAlgError:
        raise ValueError("no module found: the sides of the bright region do not meet") from None
    hs, ws = small.shape
    if (corners < -0.1 * max(hs, ws)).any() or (corners[:, 0] > 1.1 * ws).any() \
            or (corners[:, 1] > 1.1 * hs).any():
        raise ValueError("no module found: the sides of the bright region meet outside the image")
    return corners / f


def straighten(grey, corners):
    """Map the four corners to a rectangle -> (straight image, transform).

    The transform maps (x, y) of the straight image to (x, y) of the input image."""
    from skimage.transform import ProjectiveTransform, warp
    c = np.asarray(corners, float)
    width = max(np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[3]))
    height = max(np.linalg.norm(c[3] - c[0]), np.linalg.norm(c[2] - c[1]))
    w, h = int(round(width)), int(round(height))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
    if hasattr(ProjectiveTransform, "from_estimate"):           # scikit-image >= 0.26
        tf = ProjectiveTransform.from_estimate(dst, c)          # falsy if it failed
        ok = bool(tf)
    else:
        tf = ProjectiveTransform()
        ok = tf.estimate(dst, c)
    if not ok:
        raise ValueError("no module found: its corners do not form a usable quadrilateral")
    out = warp(grey, tf, output_shape=(h, w), order=1, preserve_range=True)
    return out, tf


# --------------------------------------------------------------------- grid
def _gap_positions(profile, n):
    """Positions of the n-1 gaps (each the darkest point near k*L/n) and their dip depths."""
    L = len(profile)
    pitch = L / n
    win = max(1, int(0.1 * pitch))
    base = np.median(profile)
    pos, depth = [], []
    for k in range(1, n):
        c = int(round(k * pitch))
        lo, hi = max(1, c - win), min(L - 1, c + win + 1)
        i = lo + int(np.argmin(profile[lo:hi]))
        pos.append(i)
        depth.append(base - profile[i])
    return pos, np.array(depth)


def _profile(img, axis, sharp=False):
    """Grey values across the module along one axis, lightly smoothed.

    sharp=False : the mean. A gap that is slightly slanted after straightening
                  (strong perspective) still makes a clear dip; used to count cells.
    sharp=True  : the 80th percentile. A gap is dark all the way across, so even
                  the brighter pixels of its row are dark, while the cut corners
                  of mono cells or a dark cell next to it pull a mean down but
                  hardly this percentile; used to find where a gap starts and ends.
    """
    p = np.percentile(img, 80, axis=axis) if sharp else img.mean(axis=axis)
    return ndi.gaussian_filter1d(p, max(0.5, len(p) / 4000))


def count_cells(profile):
    """Number of cells along one side (see the module docstring, step 3)."""
    L = len(profile)
    n_max = min(MAX_CELLS, L // MIN_CELL_PX)
    if n_max < 2:
        return 1
    weakest = {n: _gap_positions(profile, n)[1].min() for n in range(2, n_max + 1)}
    best = max(weakest.values())
    if best < 0.5 * np.median(profile):
        return 1            # no dips nearly as dark as a gap (the image is normalised: 0 = black)
    return max(n for n, v in weakest.items() if v >= DIP_KEEP * best)


def _gap_extent(profile, i, max_half):
    """First and last index of the dark gap around position i: where the profile
    is below half-way between the gap bottom and the typical cell value, but at
    most max_half pixels to each side (a dark cell next to the gap is not gap)."""
    level = profile[i] + GAP_LEVEL * (np.median(profile) - profile[i])
    a = i
    while a > max(0, i - max_half) and profile[a - 1] < level:
        a -= 1
    b = i
    while b < min(len(profile) - 1, i + max_half) and profile[b + 1] < level:
        b += 1
    return a, b


def _edges(profile, n):
    """(starts, ends) of the n cells along one side: from the end of one gap to the
    start of the next, so a cell is cut tight like the ELPV cells. The outer ends
    are trimmed the same way (the outline may include a few dark pixels)."""
    L = len(profile)
    half = max(1, int(0.15 * L / n))
    level = GAP_LEVEL * np.median(profile)          # from black (0) towards a cell
    first = next((k for k in range(half) if profile[k] >= level), 0)
    last = next((L - 1 - k for k in range(half) if profile[L - 1 - k] >= level), L - 1)
    gaps = [_gap_extent(profile, i, half) for i in _gap_positions(profile, n)[0]] if n > 1 else []
    starts = [first] + [b + 1 for _, b in gaps]
    ends = [a for a, _ in gaps] + [last + 1]
    return np.array(starts), np.array(ends)


def find_grid(img, grid=None):
    """Where the cells are in the straight image.

    grid : (rows, cols) to use instead of counting them
    Returns (row_starts, row_ends, col_starts, col_ends): cell i spans rows
    row_starts[i]:row_ends[i].
    """
    x = normalize(img, 1, 99)
    rows, cols = grid if grid else (count_cells(_profile(x, 1)), count_cells(_profile(x, 0)))
    if rows < 1 or cols < 1:
        raise ValueError(f"grid must have at least one row and column, got {rows}x{cols}")
    return (*_edges(_profile(x, 1, sharp=True), rows), *_edges(_profile(x, 0, sharp=True), cols))


def busbars_vertical(cells):
    """True if the busbars of these 300x300 cells run vertically (dips in the
    column means stronger than in the row means)."""
    def dip(p):
        p = p[30:270]
        return np.median(p) - np.percentile(p, 3)
    rows = [dip(c[:, 60:240].astype(float).mean(1)) for c in cells]
    cols = [dip(c[60:240, :].astype(float).mean(0)) for c in cells]
    return bool(np.median(cols) > 1.5 * np.median(rows))


# -------------------------------------------------------------------- check
def cell_label(row, col):
    """Position name of a cell: row letter(s) + column number, e.g. (0, 3) -> "A4"."""
    letters, r = "", row
    while True:
        letters = chr(ord("A") + r % 26) + letters
        r = r // 26 - 1
        if r < 0:
            break
    return f"{letters}{col + 1}"


@dataclass
class ModuleResult:
    """Outcome of checking one module."""
    cell_type: str
    corners: np.ndarray        # 4x2 (x, y) in the image: top-left, top-right, bottom-right, bottom-left
    rows: tuple                # (starts, ends) of the cell rows in the straight image
    cols: tuple                # (starts, ends) of the cell columns
    cells: list                # rows x cols list of Result
    grid_given: bool = False   # True if the grid came from the caller, False if counted
    rotated: bool = False      # True if the cells were turned 90 degrees (vertical busbars)
    image_shape: tuple = ()
    transform: object = field(repr=False, default=None)   # straight (x, y) -> image (x, y)
    straight: np.ndarray = field(repr=False, default=None)
    image: np.ndarray = field(repr=False, default=None)    # the input as grey values
    brightness: np.ndarray = None   # rows x cols: each cell's brightness / the median cell's

    @property
    def grid(self):
        """(rows, cols)"""
        return len(self.rows[0]), len(self.cols[0])

    def items(self):
        """(label, row, col, Result) of every cell, row by row."""
        return [(cell_label(i, j), i, j, r) for i, row in enumerate(self.cells)
                for j, r in enumerate(row)]

    def is_dark(self, i, j):
        """True if cell (i, j) gives too little light (see the module docstring, step 5)."""
        return self.brightness is not None and bool(self.brightness[i][j] < DARK_CELL)

    def is_defective(self, i, j):
        """True if cell (i, j) is judged DEFECTIVE: crack suspected, or a dark cell."""
        return bool(self.cells[i][j].defective) or self.is_dark(i, j)

    def defective_labels(self):
        """Positions of the cells judged DEFECTIVE, e.g. ["B4", "C7"]."""
        return [lab for lab, i, j, _ in self.items() if self.is_defective(i, j)]

    @property
    def defective(self):
        """True if any cell is judged DEFECTIVE."""
        return bool(self.defective_labels())

    def to_dict(self):
        """Plain numbers only (for JSON output)."""
        rows, cols = self.grid
        return dict(cell_type=self.cell_type, defective=self.defective,
                    grid=dict(rows=rows, cols=cols, given=self.grid_given),
                    corners=np.round(self.corners, 1).tolist(), rotated=self.rotated,
                    n_defective=len(self.defective_labels()),
                    defective_cells=self.defective_labels(),
                    cells=[dict(cell=lab, row=i + 1, col=j + 1,
                                **{**r.to_dict(), "defective": self.is_defective(i, j)},
                                dark_cell=self.is_dark(i, j),
                                brightness=float(self.brightness[i][j]))
                           for lab, i, j, r in self.items()])


def _check_cells(model, cells, cell_type):
    det = Detector(model)
    return [det.check(c, cell_type) for c in cells]


def cell_brightness(straight, rows, cols):
    """rows x cols array: median grey value of each cell above the background
    (the darkest 1 % of the straight module: the gaps), divided by that of the
    median cell."""
    bg = np.percentile(straight, 1)
    med = np.array([[np.median(straight[r0:r1, c0:c1]) - bg for c0, c1 in zip(*cols)]
                    for r0, r1 in zip(*rows)])
    typical = np.median(med)
    return med / typical if typical > 0 else np.ones_like(med)


def cut_cells(straight, rows, cols):
    """300x300 uint8 image of every cell, row by row (rows, cols as in ModuleResult)."""
    return [to_cell_image(straight[r0:r1, c0:c1])
            for r0, r1 in zip(*rows) for c0, c1 in zip(*cols)]


def check_module(image, cell_type, model=None, method=None, grid=None, n_jobs=-1):
    """Check every cell of a module.

    image     : file path, or an array (grey or colour, any size and bit depth)
    cell_type : "mono" or "poly" (all cells)
    model     : Model, model file, or None for the bundled model
    method    : "logistic" or "percentile" (None = the model's own rule)
    grid      : (rows, cols), or None to count the cells
    """
    model = model if isinstance(model, Model) else Model.load(model)
    if method is not None:
        model = model.using(method)
    model.healthy(cell_type)                        # unknown cell type -> ValueError first
    raw = load_image(image) if isinstance(image, (str, Path)) else np.asarray(image)
    grey = to_grey(raw)
    corners = find_module(grey)
    straight, tf = straighten(grey, corners)
    r0, r1, c0, c1 = find_grid(straight, grid)
    if min((r1 - r0).min(), (c1 - c0).min()) < 10:
        raise ValueError(f"cells of a {len(r0)}x{len(c0)} grid would be smaller than 10 pixels")
    cells = cut_cells(straight, (r0, r1), (c0, c1))
    rows, cols = len(r0), len(c0)
    rotated = busbars_vertical(cells)
    if rotated:
        cells = [np.ascontiguousarray(np.rot90(c)) for c in cells]
    if n_jobs == 1 or len(cells) < 4:
        flat = _check_cells(model, cells, cell_type)
    else:                                           # a few chunks: less overhead than one job per cell
        bounds = np.linspace(0, len(cells), min(len(cells), 8) + 1).astype(int)
        parts = Parallel(n_jobs=n_jobs)(delayed(_check_cells)(model, cells[a:b], cell_type)
                                        for a, b in zip(bounds[:-1], bounds[1:]))
        flat = [r for part in parts for r in part]
    grid_cells = [flat[i * cols:(i + 1) * cols] for i in range(rows)]
    return ModuleResult(cell_type, corners, (r0, r1), (c0, c1), grid_cells,
                        grid_given=grid is not None, rotated=rotated, image_shape=grey.shape,
                        transform=tf, straight=straight, image=grey,
                        brightness=cell_brightness(straight, (r0, r1), (c0, c1)))


def save_cells(result, folder, stem="module"):
    """Write every cell as <stem>_<label>.png (300x300, as the detector saw it),
    e.g. to calibrate with crack-calibrate. Returns the list of paths."""
    from skimage import io
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for lab, _, _, r in result.items():
        p = folder / f"{stem}_{lab}.png"
        io.imsave(p, r.stages["raw"], check_contrast=False)
        out.append(p)
    return out


def csv_rows(file, mres=None, error="", overlay=""):
    """Lines of the module CSV report: one per cell, or one ERROR line."""
    if mres is None:
        return [dict(file=str(file), cell_type="", verdict="ERROR", error=error)]
    out = []
    for lab, i, j, r in mres.items():
        f, pct = r.features, r.percentiles
        out.append(dict(file=str(file), cell=lab, row=i + 1, col=j + 1, cell_type=r.cell_type,
                        verdict="DEFECTIVE" if mres.is_defective(i, j) else "OK",
                        dark_cell=mres.is_dark(i, j), brightness=float(mres.brightness[i][j]),
                        score=r.score,
                        threshold=r.threshold, method=r.method,
                        crack_length_percentile=pct["crack_length"],
                        dark_area_percentile=pct["dark_area"], n_cracks=int(f["n_cracks"]),
                        crack_length_px=f["crack_length"], crack_area_px=f["crack_area"],
                        dark_area_fraction=f["dark_area"], overlay=overlay))
    return out


def parse_grid(text):
    """"6x10" -> (6, 10)"""
    try:
        rows, cols = (int(v) for v in text.lower().replace("*", "x").split("x"))
    except ValueError:
        raise ValueError(f"grid must look like ROWSxCOLS, e.g. 6x10; got {text!r}") from None
    if rows < 1 or cols < 1 or rows > MAX_CELLS or cols > MAX_CELLS:
        raise ValueError(f"grid rows and columns must be 1-{MAX_CELLS}; got {text!r}")
    return rows, cols

