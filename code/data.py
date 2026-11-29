"""
Data access for the ELPV dataset (Buerhop-Lutz et al., Deitsch et al.).

The images ship inside the pip package `elpv-dataset`, so "downloading" is just
    pip install elpv-dataset
Running this file directly saves a few sample cells to data/ (small enough for
the submission zip) and prints dataset statistics.
"""
import numpy as np

from config import DATA_DIR, SEED, POSITIVE_MIN_PROBA


def load_elpv():
    """Return images (N,300,300) uint8, defect probabilities (N,), types (N,) str."""
    from elpv_dataset.utils import load_dataset  # imported lazily (slow import)
    images, proba, types = load_dataset()
    return images, np.asarray(proba, dtype=float), np.asarray(types).astype(str)


def binary_labels(proba):
    """Labels for evaluation.

    Returns
    -------
    y    : bool array, True = defective (p >= 2/3)
    keep : bool array, False for the uncertain p = 1/3 cells
    """
    y = proba >= POSITIVE_MIN_PROBA
    keep = ~np.isclose(proba, 1.0 / 3.0)
    return y, keep


def stratified_subset(proba, types, n, seed=SEED):
    """Indices of a reproducible subset stratified by (label class, module type).

    The 1/3 cells are left out because they are not used in the binary metrics.
    """
    y, keep = binary_labels(proba)
    rng = np.random.default_rng(seed)
    groups = [np.where(keep & (y == lab) & (types == ty))[0]
              for lab in (False, True) for ty in ("mono", "poly")]
    total = sum(len(g) for g in groups)
    idx = []
    for g in groups:
        k = max(1, round(n * len(g) / total))       # proportional allocation
        idx.append(rng.choice(g, size=min(k, len(g)), replace=False))
    return np.sort(np.concatenate(idx))


def save_samples(images, proba, types, n_per_group=3, seed=SEED):
    """Store a handful of cells as .npz so the demo runs without the full package."""
    rng = np.random.default_rng(seed)
    idx = []
    for ty in ("mono", "poly"):
        for p in (0.0, 1.0):
            g = np.where((types == ty) & np.isclose(proba, p))[0]
            idx.extend(rng.choice(g, n_per_group, replace=False))
    idx = np.array(sorted(idx))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "elpv_samples.npz"
    np.savez_compressed(out, images=images[idx], proba=proba[idx],
                        types=types[idx], index=idx)
    return out


if __name__ == "__main__":
    images, proba, types = load_elpv()
    print("images:", images.shape, images.dtype)
    for p in np.unique(proba):
        print(f"  p = {p:.3f}: {np.sum(proba == p):5d} cells")
    for t in np.unique(types):
        print(f"  {t}: {np.sum(types == t)} cells")
    print("saved", save_samples(images, proba, types))
