"""
Tests of the installable package: bundled model, Detector, image input, crack-detect.

    cd code && python test_package.py           # plain Python
    cd code && python -m pytest test_package.py # also works if pytest is installed

Uses only the 12 sample cells in data/elpv_samples.npz, so no dataset is needed.
"""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from elpv_crack import Detector, Model, to_cell_image
from elpv_crack.cli import main as cli_main
from elpv_crack.params import DEFAULTS

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "elpv_samples.npz"

# score of each sample cell with the bundled model (regression values; they match
# the scores of experiment E3 in run_all.py exactly)
EXPECTED = {6: 1.0, 15: 0.9387755102040817, 26: 1.0, 835: 0.8869565217391304,
            882: 0.991304347826087, 1309: 0.39965986394557823, 1474: 0.8469387755102041,
            1646: 1.0, 1871: 0.9934782608695653, 2093: 0.28695652173913044,
            2146: 0.9013605442176871, 2497: 0.6652173913043479}

_detector = Detector()


def samples():
    z = np.load(SAMPLES)
    return [(int(i), im, str(t)) for im, t, i in zip(z["images"], z["types"], z["index"])]


def run_cli(*argv):
    """Run crack-detect in-process -> (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli_main(list(argv))
    return code, out.getvalue(), err.getvalue()


# ------------------------------------------------------------------ model
def test_bundled_model_matches_training_setup():
    m = _detector.model
    assert m.params == DEFAULTS
    assert abs(m.threshold - 0.935374149659864) < 1e-15
    assert (m.n_healthy("mono"), m.n_healthy("poly")) == (294, 460)


def test_model_save_load_roundtrip_is_exact():
    m = _detector.model
    with tempfile.TemporaryDirectory() as d:
        m.save(Path(d) / "m.json")
        m2 = Model.load(Path(d) / "m.json")
    assert m2.threshold == m.threshold and m2.params == m.params
    for t in m.reference:
        for k in m.reference[t]:
            assert np.array_equal(m2.reference[t][k], m.reference[t][k])


def test_unknown_cell_type_is_rejected():
    _, im, _ = samples()[0]
    try:
        _detector.check(im, "thin-film")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ------------------------------------------------------------------ detector
def test_sample_scores_are_unchanged():
    for i, im, t in samples():
        r = _detector.check(im, t)
        assert r.score == EXPECTED[i], (i, r.score)
        assert r.defective == (r.score >= r.threshold)


def test_image_file_gives_same_result_as_array():
    i, im, t = samples()[1]
    from skimage import io as skio
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "cell.png"
        skio.imsave(path, im)
        assert _detector.check(path, t).score == _detector.check(im, t).score
        assert _detector.check(str(path), t).score == EXPECTED[i]


def test_to_cell_image_converts_colour_and_size():
    rgb = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    out = to_cell_image(rgb)
    assert out.shape == (300, 300) and out.dtype == np.uint8
    assert out.min() == 0 and out.max() == 255
    cell = np.full((300, 300), 7, np.uint8)
    assert to_cell_image(cell) is cell          # already a cell image: unchanged


# ------------------------------------------------------------------ command line
def test_cli_json_output():
    i, im, t = samples()[0]
    from skimage import io as skio
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "cell.png"
        skio.imsave(path, im)
        code, out, _ = run_cli(str(path), "--type", t, "--json")
    r = json.loads(out)
    assert code == 0 and r["score"] == EXPECTED[i] and r["defective"] is True


def test_cli_missing_file_is_an_error():
    code, out, err = run_cli("does_not_exist.png", "--type", "mono")
    assert code == 2 and "not found" in err and out == ""


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"  ok    {name}")
    print(f"{len(tests)}/{len(tests)} tests passed")
