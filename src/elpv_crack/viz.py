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


def overlay_image(result, scale=2, frame=8):
    """RGB uint8 picture of a checked cell for people: the cell in grey, the dark
    (inactive) area tinted orange, the cracks in red (slightly thickened so they
    are visible), and a frame that is green for OK and red for DEFECTIVE.
    These are the two things the score measures. Needs no matplotlib.

    scale : enlarge the 300x300 cell by this integer factor (2 -> 600x600)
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
    out[:] = DEFECT_RGB if result.defective else OK_RGB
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
