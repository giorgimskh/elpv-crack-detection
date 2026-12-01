"""
Pictures of the result.

overlay_image / save_overlay : the cell with its cracks in red (no matplotlib needed)
save_stage_figure            : all pipeline stages side by side (needs matplotlib:
                               pip install "elpv-crack[plot]")
"""
from pathlib import Path

import numpy as np

# categorical colours, always used in this order (blue, orange, aqua, yellow, magenta)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def crack_overlay(img, pts, labels):
    """RGB image: the cell dimmed, each crack in its own colour, DBSCAN noise in grey."""
    palette = np.array([[int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)] for c in COLORS])
    over = np.dstack([img] * 3) * 0.7
    noise = labels < 0
    over[pts[noise, 0], pts[noise, 1]] = [0.6, 0.6, 0.6]
    over[pts[~noise, 0], pts[~noise, 1]] = palette[labels[~noise] % len(palette)]
    return over


CRACK_RGB = (230, 30, 30)       # crack pixels
DARK_RGB = (255, 170, 0)        # tint of the dark (inactive) area
OK_RGB = (27, 175, 122)         # frame of a cell judged OK
DEFECT_RGB = (220, 40, 40)      # frame of a cell judged DEFECTIVE
OUTLINE_RGB = (42, 120, 214)    # outline of a found module


def overlay_image(result, scale=2, frame=8, defective=None):
    """RGB uint8 picture of a checked cell for people: the cell in grey, the dark
    (inactive) area tinted orange, the cracks in red (slightly thickened so they
    are visible), and a frame that is green for OK and red for DEFECTIVE.
    These are the two things the score measures. Needs no matplotlib.

    scale     : enlarge the 300x300 cell by this integer factor (2 -> 600x600)
    defective : colour of the frame (None = result.defective; a module can
                judge a cell DEFECTIVE for being dark, see module.py)
    """
    from scipy.ndimage import binary_dilation
    a = result.stages
    grey = a["raw"].astype(float)
    rgb = np.repeat((0.15 * 255 + 0.75 * grey)[..., None], 3, axis=2)   # lighten, keep contrast
    rgb[a["dark"]] = 0.55 * rgb[a["dark"]] + 0.45 * np.array(DARK_RGB)
    crack = np.zeros(grey.shape, bool)
    on = a["cracks"] >= 0
    crack[a["pts"][on, 0], a["pts"][on, 1]] = True
    crack = binary_dilation(crack, iterations=1)
    rgb[crack] = CRACK_RGB
    rgb = np.kron(rgb, np.ones((scale, scale, 1)))                    # nearest-neighbour upscale
    out = np.empty((rgb.shape[0] + 2 * frame, rgb.shape[1] + 2 * frame, 3))
    out[:] = DEFECT_RGB if (result.defective if defective is None else defective) else OK_RGB
    out[frame:-frame, frame:-frame] = rgb
    return np.clip(out, 0, 255).astype(np.uint8)


def save_overlay(result, path, scale=2):
    """Write overlay_image(result) as a PNG; returns the path."""
    from skimage import io
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    io.imsave(path, overlay_image(result, scale), check_contrast=False)
    return path


def _pyplot():
    """matplotlib.pyplot with a non-interactive backend, or a clear error."""
    try:
        import matplotlib
    except ImportError:
        raise ImportError('figures need matplotlib: pip install "elpv-crack[plot]"') from None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_stage_figure(result, path, title=""):
    """Save the five pipeline stages of a checked cell side by side; returns the path."""
    from .edges import log_response
    plt = _pyplot()
    a = result.stages
    R = log_response(a["filled"], a["params"]["sigma"])
    panels = [(a["raw"], "gray", "1. input"),
              (a["filled"], "gray", "2. busbars filled"),
              (np.where(a["valid"], R, 0), "RdBu_r", "3. LoG response"),
              (a["mask"], "gray", "4. candidates"),
              (crack_overlay(a["filled"], a["pts"], a["cracks"]), None, "5. DBSCAN cracks")]
    with plt.rc_context({"figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
                         "font.size": 9}):
        fig, axes = plt.subplots(1, 5, figsize=(9, 2.3))
        for ax, (im, cmap, t) in zip(axes, panels):
            kw = dict(vmin=-0.08, vmax=0.08) if cmap == "RdBu_r" else {}
            ax.imshow(im, cmap=cmap, **kw)
            ax.set_title(t, fontsize=8)
            ax.axis("off")
        if title:
            fig.suptitle(title, fontsize=9)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


# ------------------------------------------------------------------ modules
def module_map_image(mres, max_side=1600):
    """RGB uint8 picture of a checked module as it was photographed: every cell
    tinted green (OK) or red (DEFECTIVE), and the found outline in blue, so you
    can see at a glance whether the module and its cells were found correctly.

    max_side : the picture is shrunk so that its longer side is at most this
    """
    from skimage import draw, transform
    from .preprocess import normalize
    grey = mres.image
    f = min(1.0, max_side / max(grey.shape))
    small = transform.rescale(grey, f, anti_aliasing=True, preserve_range=True) if f < 1 else grey
    rgb = np.repeat((255 * normalize(small, 1, 99))[..., None], 3, axis=2)
    h, w = small.shape
    yy, xx = np.mgrid[0:h, 0:w]
    st = mres.transform.inverse(np.c_[xx.ravel(), yy.ravel()] / f)      # straight (x, y)
    sx, sy = st[:, 0].reshape(h, w), st[:, 1].reshape(h, w)
    (r0, r1), (c0, c1) = mres.rows, mres.cols
    i = np.searchsorted(r0, sy, side="right") - 1
    j = np.searchsorted(c0, sx, side="right") - 1
    inside = (i >= 0) & (j >= 0)
    i, j = np.clip(i, 0, len(r0) - 1), np.clip(j, 0, len(c0) - 1)
    inside &= (sy < r1[i]) & (sx < c1[j])
    rows, cols = mres.grid
    bad = np.array([[mres.is_defective(i, j) for j in range(cols)] for i in range(rows)])
    red, green = inside & bad[i, j], inside & ~bad[i, j]
    rgb[red] = 0.55 * rgb[red] + 0.45 * np.array(DEFECT_RGB)
    rgb[green] = 0.8 * rgb[green] + 0.2 * np.array(OK_RGB)
    c = mres.corners * f
    for k in range(4):
        (x0, y0), (x1, y1) = c[k], c[(k + 1) % 4]
        for d in (-1, 0, 1):
            rr, cc = draw.line(int(round(y0)) + d, int(round(x0)), int(round(y1)) + d, int(round(x1)))
            ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            rgb[rr[ok], cc[ok]] = OUTLINE_RGB
    return np.clip(rgb, 0, 255).astype(np.uint8)


def module_cells_image(mres, spacing=6):
    """RGB uint8 sheet of every cell's overlay (cracks red, dark area orange,
    frame green/red) in the module's layout, as the detector saw the cells."""
    tiles = [[overlay_image(r, scale=1, frame=4, defective=mres.is_defective(i, j))
              for j, r in enumerate(row)] for i, row in enumerate(mres.cells)]
    th, tw = tiles[0][0].shape[:2]
    rows, cols = mres.grid
    out = np.full((rows * (th + spacing) + spacing, cols * (tw + spacing) + spacing, 3), 40,
                  np.uint8)
    for i, row in enumerate(tiles):
        for j, t in enumerate(row):
            y, x = spacing + i * (th + spacing), spacing + j * (tw + spacing)
            out[y:y + th, x:x + tw] = t
    return out


def save_module_overlays(mres, folder, stem):
    """Write <stem>_module.png (module_map_image) and <stem>_cells.png
    (module_cells_image) into folder; returns both paths."""
    from skimage import io
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = folder / f"{stem}_module.png", folder / f"{stem}_cells.png"
    io.imsave(paths[0], module_map_image(mres), check_contrast=False)
    io.imsave(paths[1], module_cells_image(mres), check_contrast=False)
    return paths
