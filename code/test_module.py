"""
Tests of module mode (crack-detect --module, elpv_crack.module).

    cd code && python test_module.py            # plain Python
    cd code && python -m pytest test_module.py  # also works if pytest is installed

The modules are synthetic (synth_module.py): the 12 sample cells of
data/elpv_samples.npz tiled with dark gaps and seen in perspective, so no
dataset is needed.
"""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from elpv_crack import Detector
from elpv_crack.cli import main as cli_main
from elpv_crack.module import cell_label, check_module, parse_grid
from synth_module import make_module

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "elpv_samples.npz"
CELLS = np.load(SAMPLES)["images"]
_detector = Detector()
SINGLE = [_detector.check(c, "mono") for c in CELLS]      # every sample checked on its own


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli_main(list(argv))
    return code, out.getvalue(), err.getvalue()


def save(img, path):
    from skimage import io as skio
    skio.imsave(path, img, check_contrast=False)
    return str(path)


def same_verdicts(m, expected):
    """Number of cells whose verdict equals that of the expected single-cell result."""
    return sum(r.defective == e.defective for (_, _, _, r), e in zip(m.items(), expected))


# ------------------------------------------------------------------ geometry
def test_cell_labels():
    assert cell_label(0, 0) == "A1" and cell_label(1, 9) == "B10"
    assert cell_label(25, 0) == "Z1" and cell_label(26, 0) == "AA1" and cell_label(27, 2) == "AB3"


def test_parse_grid():
    assert parse_grid("6x10") == (6, 10) and parse_grid("6X12") == (6, 12)
    for bad in ("6", "x10", "0x5", "6x100", "six by ten"):
        try:
            parse_grid(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} was accepted")


def test_module_in_perspective_gives_the_single_cell_verdicts():
    img, corners = make_module(CELLS, 3, 4, tilt=0.06, rot=5)
    m = check_module(img, "mono")
    assert m.grid == (3, 4) and not m.rotated and not m.grid_given
    assert np.abs(m.corners - corners).max() < 12          # pixels, in a 1400 px image
    # cutting and straightening resamples the cells a little; the single-cell detector
    # itself changes about 3 % of its verdicts when a cell moves by one pixel
    assert same_verdicts(m, SINGLE) >= 11


def test_16_bit_image():
    img, _ = make_module(CELLS, 3, 4, bits=16, rot=-4)
    assert img.dtype == np.uint16 and img.max() > 255
    m = check_module(img, "mono")
    assert m.grid == (3, 4) and same_verdicts(m, SINGLE) >= 11


def test_vertical_busbars_are_turned():
    img, _ = make_module(CELLS, 3, 4, tilt=0.0, rot=0.0)
    m = check_module(np.ascontiguousarray(np.rot90(img, -1)), "mono")   # turned clockwise
    assert m.grid == (4, 3) and m.rotated
    # cell (r, c) of the original module is now at (c, 2 - r)
    expected = [SINGLE[(2 - j) * 4 + i] for i in range(4) for j in range(3)]
    assert same_verdicts(m, expected) >= 11


def test_dead_cells_in_the_corners_do_not_move_the_outline():
    cells = [CELLS[k % 12] for k in range(60)]
    cells[0] = cells[59] = np.full((300, 300), 15, np.uint8)     # no light at all
    img, corners = make_module(cells, 6, 10, rot=5)
    m = check_module(img, "mono")
    assert m.grid == (6, 10) and np.abs(m.corners - corners).max() < 15
    # a cell without light is stretched to full contrast like every cell, so the crack
    # detector alone cannot tell; the module compares it with the other cells
    assert m.is_dark(0, 0) and m.is_dark(5, 9) and m.is_defective(0, 0) and m.is_defective(5, 9)
    assert m.brightness[0][0] < 0.1 and m.brightness[5][9] < 0.1
    others = [(i, j) for i in range(6) for j in range(10) if m.is_dark(i, j)][1:-1]
    assert all(m.cells[i][j].defective for i, j in others)   # sample 26: large dark region
    assert {"A1", "F10"} <= set(m.defective_labels())


def test_single_row_and_given_grid():
    img, _ = make_module(CELLS[:6], 1, 6, tilt=0.0, rot=0.0)
    assert check_module(img, "mono").grid == (1, 6)
    img, _ = make_module(CELLS, 3, 4)
    m = check_module(img, "mono", grid=(3, 4))
    assert m.grid == (3, 4) and m.grid_given


def test_blank_image_is_an_error():
    for img in (np.zeros((400, 600), np.uint8), np.full((400, 600), 200, np.uint8)):
        try:
            check_module(img, "mono")
        except ValueError as e:
            assert "no module found" in str(e)
            continue
        raise AssertionError("a blank image gave a module")


def test_result_to_dict():
    img, _ = make_module(CELLS, 3, 4)
    d = check_module(img, "mono").to_dict()
    json.dumps(d)                                             # plain numbers only
    assert d["grid"] == dict(rows=3, cols=4, given=False) and len(d["cells"]) == 12
    assert d["n_defective"] == len(d["defective_cells"]) == sum(c["defective"] for c in d["cells"])
    assert [c["cell"] for c in d["cells"][:5]] == ["A1", "A2", "A3", "A4", "B1"]


# ------------------------------------------------------------------ command line
def test_cli_single_module():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        path = save(make_module(CELLS, 3, 4)[0], d / "mod.png")
        code, out, _ = run_cli(path, "--type", "mono", "--module", "--overlay", str(d / "ov"),
                               "--save-cells", str(d / "cells"), "--csv", str(d / "r.csv"))
        assert code == 0, out
        assert "Grid      : 3 x 4 cells (counted" in out and "RESULT    : DEFECTIVE" in out
        assert (d / "ov" / "mod_module.png").exists() and (d / "ov" / "mod_cells.png").exists()
        assert len(list((d / "cells").glob("mod_*.png"))) == 12
        lines = (d / "r.csv").read_text().splitlines()
        assert lines[0].startswith("file,cell,row,col,") and len(lines) == 13
        assert lines[1].split(",")[1:4] == ["A1", "1", "1"]


def test_cli_several_modules_with_an_error():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        save(make_module(CELLS, 3, 4)[0], d / "a.png")
        save(make_module(CELLS, 2, 2, rot=-3)[0], d / "b.png")
        save(np.zeros((300, 400), np.uint8), d / "c.png")
        code, out, _ = run_cli(str(d), "--type", "poly", "--module", "--csv", str(d / "r.csv"))
        assert code == 2 and "3 module(s)" in out and "1 error(s)" in out
        assert "ERROR" in out and "c.png" in out
        lines = (d / "r.csv").read_text().splitlines()
        assert len(lines) == 1 + 12 + 4 + 1 and ",ERROR," in lines[-1]
        code, out, _ = run_cli(str(d / "a.png"), str(d / "b.png"), "--type", "mono", "--module",
                               "--json")
        r = json.loads(out)
        assert code == 0 and [x["grid"]["rows"] for x in r] == [3, 2]


def test_cli_module_options_and_errors():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        path = save(make_module(CELLS, 3, 4)[0], d / "mod.png")
        code, out, _ = run_cli(path, "--type", "mono", "--module", "--grid", "3x4", "--json")
        assert code == 0 and json.loads(out)["grid"]["given"] is True
        code, _, err = run_cli(path, "--type", "mono", "--module", "--grid", "3by4")
        assert code == 2 and "ROWSxCOLS" in err
        code, _, err = run_cli(path, "--type", "mono", "--grid", "3x4")
        assert code == 2 and "need --module" in err
        code, _, err = run_cli(path, "--type", "mono", "--module", "--figure", str(d / "f.png"))
        assert code == 2 and "single cells only" in err
        blank = save(np.zeros((300, 400), np.uint8), d / "blank.png")
        code, out, err = run_cli(blank, "--type", "mono", "--module")
        assert code == 2 and "no module found" in err and out == ""


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"  ok    {name}")
    print(f"{len(tests)}/{len(tests)} tests passed")
