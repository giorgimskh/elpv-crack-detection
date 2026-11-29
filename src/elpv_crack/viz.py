"""
Pictures of the result (needs matplotlib: pip install "elpv-crack[plot]").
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
