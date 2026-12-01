"""
Synthetic module images for testing module mode (crack-detect --module).

There are no labelled whole-module EL images in the ELPV dataset, so modules
are built from its cells: the cells are tiled with dark gaps, and the module
is put on a dark background with perspective, rotation and noise, as a camera
in front of a module would see it.

    from synth_module import make_module
    img, corners = make_module(cells, 6, 10, tilt=0.06, rot=4)
"""
import numpy as np
from skimage.transform import ProjectiveTransform, warp


def _transform(src, dst):
    if hasattr(ProjectiveTransform, "from_estimate"):           # scikit-image >= 0.26
        return ProjectiveTransform.from_estimate(src, dst)
    tf = ProjectiveTransform()
    tf.estimate(src, dst)
    return tf


def make_module(cells, rows, cols, gap=8, margin=80, tilt=0.06, rot=0.0, scale=0.9,
                noise=2.0, bits=8, seed=0):
    """Module image built from 300x300 uint8 cells (used row by row, repeated if too few).

    gap    : dark pixels between cells
    tilt   : perspective: the top side is this much shorter than the bottom one
    rot    : rotation in degrees
    scale  : size of the module in the image relative to the cells
    noise  : std of the added camera noise (grey values)
    bits   : 8 -> uint8, 16 -> uint16 (values * 64)
    Returns (image, corners): corners (x, y) of the module in the image,
    top-left, top-right, bottom-right, bottom-left.
    """
    rng = np.random.default_rng(seed)
    c = 300
    H, W = rows * c + (rows - 1) * gap, cols * c + (cols - 1) * gap
    mod = np.full((H, W), 6.0)
    for k in range(rows * cols):
        i, j = divmod(k, cols)
        mod[i * (c + gap):i * (c + gap) + c, j * (c + gap):j * (c + gap) + c] = cells[k % len(cells)]
    CH, CW = H + 2 * margin, W + 2 * margin
    src = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
    dst = src - [W / 2, H / 2]
    dst[:2, 0] *= 1 - tilt                       # top side shorter
    dst[[0, 3], 1] *= 1 - tilt / 2               # left side shorter
    a = np.deg2rad(rot)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = dst @ R.T * scale + [CW / 2, CH / 2]
    img = warp(mod, _transform(dst, src), output_shape=(CH, CW), order=1, cval=6.0,
               preserve_range=True)
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255)
    if bits == 16:
        return (img * 64).astype(np.uint16), dst
    return img.astype(np.uint8), dst
