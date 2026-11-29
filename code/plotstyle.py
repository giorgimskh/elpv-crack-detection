"""Shared figure style (thin marks, recessive grid, fixed categorical colour order)."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# categorical colours, always used in this order (blue, orange, aqua, yellow, magenta)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 4, "legend.frameon": False,
})


def crack_overlay(img, pts, labels):
    """RGB image: the cell dimmed, each crack in its own colour, DBSCAN noise in grey."""
    palette = np.array([[int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)] for c in C])
    over = np.dstack([img] * 3) * 0.7
    noise = labels < 0
    over[pts[noise, 0], pts[noise, 1]] = [0.6, 0.6, 0.6]
    over[pts[~noise, 0], pts[~noise, 1]] = palette[labels[~noise] % len(palette)]
    return over


def save(fig, path):
    """Write the figure (creating the folder if needed) and free its memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
