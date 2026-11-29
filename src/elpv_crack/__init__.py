"""
Crack detection in solar-cell electroluminescence (EL) images with classical
numerical methods: spline busbar filling, Laplacian of Gaussian, DBSCAN.

    from elpv_crack import Detector
    result = Detector().check("cell.png", "mono")
    result.defective, result.score
"""
__version__ = "0.1.0"

from .detector import Detector, Result, read_image, to_cell_image  # noqa: E402
from .scoring import Model  # noqa: E402

__all__ = ["Detector", "Result", "Model", "read_image", "to_cell_image", "__version__"]
