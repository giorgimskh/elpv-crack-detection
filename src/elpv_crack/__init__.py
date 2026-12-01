"""
Crack detection in solar-cell electroluminescence (EL) images with classical
numerical methods: spline busbar filling, Laplacian of Gaussian, DBSCAN.

    from elpv_crack import Detector
    result = Detector().check("cell.png", "mono")
    result.defective, result.score

    from elpv_crack import find_images, check_many, write_csv
    rows = list(check_many(find_images(["photos/"]), "mono", overlay_dir="overlays"))
    write_csv(rows, "report.csv")

    from elpv_crack import check_module
    m = check_module("module.png", "mono")       # a whole module, cell by cell
    m.grid, m.defective_labels()
"""
__version__ = "0.1.0"
LICENSE_NOTE = ("Non-commercial use only: code MIT, bundled model derived from the ELPV dataset "
                "(CC BY-NC-SA 4.0). See the NOTICE file.")

from .detector import Detector, Result, read_image, to_cell_image  # noqa: E402
from .scoring import Model  # noqa: E402
from .batch import Row, find_images, check_many, write_csv  # noqa: E402
from .module import ModuleResult, check_module  # noqa: E402

__all__ = ["Detector", "Result", "Model", "read_image", "to_cell_image",
           "Row", "find_images", "check_many", "write_csv", "ModuleResult", "check_module",
           "__version__"]
