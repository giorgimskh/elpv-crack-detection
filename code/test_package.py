"""
Tests of the installable package: bundled model, Detector, image input, batch mode,
overlay pictures and the crack-detect command.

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

from elpv_crack import Detector, Model, to_cell_image, find_images, check_many, write_csv
from elpv_crack.viz import overlay_image, OK_RGB, DEFECT_RGB
from elpv_crack.cli import main as cli_main
from elpv_crack.params import DEFAULTS

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "elpv_samples.npz"

# score of each sample cell with the percentile rule of the bundled model
# (regression values; they match the scores of experiment E3 in run_all.py exactly)
EXPECTED = {6: 1.0, 15: 0.9387755102040817, 26: 1.0, 835: 0.8869565217391304,
            882: 0.991304347826087, 1309: 0.39965986394557823, 1474: 0.8469387755102041,
            1646: 1.0, 1871: 0.9934782608695653, 2093: 0.28695652173913044,
            2146: 0.9013605442176871, 2497: 0.6652173913043479}

# score of each sample cell with the logistic rule (the default); compared to 1e-9
# because exp() and sums may differ in the last bit between numpy builds
EXPECTED_LOGISTIC = {6: 0.9657237316777169, 15: 0.8498035986444387, 26: 0.980821866167409,
                     835: 0.7038982198747641, 882: 0.8701031002740007, 1309: 0.11311771892331501,
                     1474: 0.24606754890026317, 1646: 0.993302890859214,
                     1871: 0.18928940603250158, 2093: 0.11910330195018887,
                     2146: 0.30683677465146614, 2497: 0.13158584469800438}

_detector = Detector()
_percentile = Detector(method="percentile")


def close(a, b):
    return abs(a - b) < 1e-9


def samples():
    z = np.load(SAMPLES)
    return [(int(i), im, str(t)) for im, t, i in zip(z["images"], z["types"], z["index"])]


def write_samples(folder):
    """Save the sample cells as PNG files -> {path: (index, type)}."""
    from skimage import io as skio
    out = {}
    for i, im, t in samples():
        path = Path(folder) / f"cell_{i}_{t}.png"
        skio.imsave(path, im)
        out[path] = (i, t)
    return out


def run_cli(*argv):
    """Run crack-detect in-process -> (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli_main(list(argv))
    return code, out.getvalue(), err.getvalue()


# ------------------------------------------------------------------ model
def test_bundled_model_matches_training_setup():
    m = _detector.model
    assert m.params == DEFAULTS and m.method == "logistic"
    assert abs(m.rules["percentile"]["threshold"] - 0.935374149659864) < 1e-15
    assert abs(m.threshold - 0.4676989335521233) < 1e-12
    assert (m.n_healthy("mono"), m.n_healthy("poly")) == (294, 460)
    assert not m.calibrated("mono") and not m.calibrated("poly")


def test_model_save_load_roundtrip_is_exact():
    m = _detector.model
    with tempfile.TemporaryDirectory() as d:
        m.save(Path(d) / "m.json")
        m2 = Model.load(Path(d) / "m.json")
    assert m2.threshold == m.threshold and m2.params == m.params and m2.rules == m.rules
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
        r = _percentile.check(im, t)
        assert r.score == EXPECTED[i], (i, r.score)
        assert r.defective == (r.score >= r.threshold)
        r = _detector.check(im, t)
        assert close(r.score, EXPECTED_LOGISTIC[i]), (i, r.score)
        assert r.defective == (r.score >= r.threshold)


def test_logistic_contributions_add_up_to_the_score():
    i, im, t = samples()[3]
    r = _detector.check(im, t)
    r_ = _detector.model.rules["logistic"]
    logit = r_["intercept"] + sum(r.contributions.values())
    assert close(1 / (1 + np.exp(-logit)), r.score)
    assert set(r.contributions) == set(r_["features"]) | {"cell type"}


def test_old_format_1_model_still_loads():
    m = _detector.model
    old = dict(format=1, description="", params=m.params,
               threshold=m.rules["percentile"]["threshold"],
               reference={t: {k: m.reference[t][k].tolist() for k in ("crack_length", "dark_area")}
                          for t in m.reference})
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "old.json").write_text(json.dumps(old))
        m1 = Model.load(Path(d) / "old.json")
    i, im, t = samples()[0]
    assert m1.method == "percentile" and Detector(m1).check(im, t).score == EXPECTED[i]


def test_image_file_gives_same_result_as_array():
    i, im, t = samples()[1]
    from skimage import io as skio
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "cell.png"
        skio.imsave(path, im)
        assert _detector.check(path, t).score == _detector.check(im, t).score
        assert _percentile.check(str(path), t).score == EXPECTED[i]


def test_to_cell_image_converts_colour_and_size():
    rgb = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    out = to_cell_image(rgb)
    assert out.shape == (300, 300) and out.dtype == np.uint8
    assert out.min() == 0 and out.max() == 255
    cell = np.full((300, 300), 7, np.uint8)
    assert to_cell_image(cell) is cell          # already a cell image: unchanged


def test_dark_pixels_match_the_dark_area_feature():
    for _, im, t in samples()[:4]:
        r = _detector.check(im, t)
        a = r.stages
        assert a["dark"].sum() / a["valid"].sum() == r.features["dark_area"]


# ------------------------------------------------------------------ batch and overlays
def test_batch_gives_same_scores_as_single_checks():
    with tempfile.TemporaryDirectory() as d:
        cells = write_samples(d)
        mono = [f for f, (_, t) in cells.items() if t == "mono"]
        rows = list(check_many(find_images([d]), "mono", n_jobs=2))
    assert [r.file for r in rows] == sorted(str(f) for f in cells)       # input order kept
    for r in rows:
        if Path(r.file) in mono:
            assert close(r.score, EXPECTED_LOGISTIC[cells[Path(r.file)][0]])
            assert r.verdict == ("DEFECTIVE" if r.score >= r.threshold else "OK")


def test_batch_reports_unreadable_files_and_continues():
    with tempfile.TemporaryDirectory() as d:
        write_samples(d)
        (Path(d) / "broken.png").write_text("not an image")
        rows = list(check_many(find_images([d]), "poly", n_jobs=1))
    bad = [r for r in rows if r.verdict == "ERROR"]
    assert len(rows) == 13 and len(bad) == 1 and "broken.png" in bad[0].file and bad[0].error


def test_find_images_folders_files_and_recursion():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "sub").mkdir()
        for name in ("a.png", "b.JPG", "notes.txt", "sub/c.tif"):
            (d / name).write_bytes(b"")
        assert [f.name for f in find_images([d])] == ["a.png", "b.JPG"]
        assert [f.name for f in find_images([d], recursive=True)] == ["a.png", "b.JPG", "c.tif"]
        assert len(find_images([d, d / "a.png"])) == 2                     # no duplicates
        try:
            find_images([d / "missing"])
        except FileNotFoundError:
            return
    raise AssertionError("expected FileNotFoundError")


def test_csv_report_has_one_line_per_image():
    import csv
    with tempfile.TemporaryDirectory() as d:
        write_samples(d)
        rows = list(check_many(find_images([d]), "mono", n_jobs=1))
        with open(write_csv(rows, Path(d) / "out" / "report.csv")) as fh:
            table = list(csv.DictReader(fh))
    assert len(table) == 12 and {r["verdict"] for r in table} <= {"OK", "DEFECTIVE"}
    assert float(table[0]["score"]) == rows[0].score


def test_overlay_marks_cracks_and_verdict():
    i, im, t = samples()[1]                       # cell 15: one crack, DEFECTIVE
    r = _detector.check(im, t)
    pic = overlay_image(r, scale=2, frame=8)
    assert pic.shape == (616, 616, 3) and pic.dtype == np.uint8
    assert tuple(pic[0, 0]) == DEFECT_RGB
    assert (pic == (230, 30, 30)).all(axis=2).sum() >= 4 * r.features["crack_area"]
    ok = _detector.check(samples()[5][1], samples()[5][2])                # cell 1309: OK
    assert not ok.defective and tuple(overlay_image(ok)[0, 0]) == OK_RGB


# ------------------------------------------------------------------ calibration
def test_calibrating_with_the_reference_itself_changes_nothing():
    from elpv_crack.calibrate import calibrate
    m = _detector.model
    for t in ("mono", "poly"):          # same values as the reference -> same percentiles
        ref = m.reference[t]
        m = calibrate(m, [{k: ref[k][j] for k in ref} for j in range(len(ref["dark_area"]))], t)
    assert m.calibrated("mono") and m.calibrated("poly")
    for i, im, t in samples():
        assert Detector(m.using("percentile")).check(im, t).score == EXPECTED[i]
        r = Detector(m).check(im, t)
        assert abs(r.score - EXPECTED_LOGISTIC[i]) < 0.01 and r.calibrated
    with tempfile.TemporaryDirectory() as d:
        m2 = Model.load(m.save(Path(d) / "cal.json"))
    assert m2.calibrated("mono") and np.array_equal(m2.calibration["reference"]["poly"]["line_fine"],
                                                     m.calibration["reference"]["poly"]["line_fine"])


def write_healthy_variants(folder, cell_type):
    """24 images of healthy cells: the healthy samples of all types, flipped 4 ways."""
    from skimage import io as skio
    n = 0
    for i, im, t in samples():
        if EXPECTED_LOGISTIC[i] < 0.5:
            for k, v in enumerate((im, im[::-1], im[:, ::-1], im[::-1, ::-1])):
                skio.imsave(Path(folder) / f"healthy_{i}_{k}.png", np.ascontiguousarray(v))
                n += 1
    return n


def test_crack_calibrate_command():
    from elpv_crack.calibrate import main as calibrate_main
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "healthy").mkdir()
        n = write_healthy_variants(d / "healthy", "mono")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = calibrate_main([str(d / "healthy"), "--type", "mono", "--out", str(d / "cam.json")])
        assert code == 0 and n >= 20 and "Calibrated mono" in out.getvalue(), err.getvalue()
        m = Model.load(d / "cam.json")
        assert m.calibrated("mono") and not m.calibrated("poly") and m.n_healthy("mono") == n
        _, im, t = samples()[0]
        skio_path = d / "cell.png"
        from skimage import io as skio
        skio.imsave(skio_path, im)
        code, text, _ = run_cli(str(skio_path), "--type", "mono", "--model", str(d / "cam.json"))
        assert code == 0 and "calibrated" in text
        # too few cells is an error
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err := io.StringIO()):
            code = calibrate_main([str(skio_path), "--type", "mono", "--out", str(d / "x.json")])
        assert code == 2 and "at least 20" in err.getvalue() and not (d / "x.json").exists()


# ------------------------------------------------------------------ command line
def test_cli_json_output():
    i, im, t = samples()[0]
    from skimage import io as skio
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "cell.png"
        skio.imsave(path, im)
        code, out, _ = run_cli(str(path), "--type", t, "--json")
    r = json.loads(out)
    assert code == 0 and close(r["score"], EXPECTED_LOGISTIC[i]) and r["defective"] is True
    assert r["method"] == "logistic" and "contributions" in r


def test_cli_batch_writes_csv_and_overlays():
    with tempfile.TemporaryDirectory() as d:
        write_samples(d)
        out = Path(d) / "out"
        code, text, _ = run_cli(d, "--type", "poly", "--csv", str(out / "r.csv"),
                                "--overlay", str(out / "ov"), "--jobs", "2")
        assert code == 0 and "12 image(s)" in text
        assert (out / "r.csv").exists() and len(list((out / "ov").glob("*.png"))) == 12


def test_cli_figure_needs_a_single_image():
    with tempfile.TemporaryDirectory() as d:
        write_samples(d)
        code, _, err = run_cli(d, "--type", "mono", "--figure", str(Path(d) / "x.png"))
    assert code == 2 and "single image" in err


def test_cli_missing_file_is_an_error():
    code, out, err = run_cli("does_not_exist.png", "--type", "mono")
    assert code == 2 and "not found" in err and out == ""


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"  ok    {name}")
    print(f"{len(tests)}/{len(tests)} tests passed")
