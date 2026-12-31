"""The CLI's exit status, and the command-line options only the CLI can carry to a feature.

A featurization that could not be done must tell the shell so. The 3D branches report their error
and return it; a caller that reads only stdout cannot distinguish "no rows because nothing matched"
from "no rows because the run failed", so the exit code is the contract.

This drives the nyxus binary as a subprocess because that is the only place the contract exists:
main() is not reachable from the gtest suite, and the Python binding raises instead of returning a
status. The binary is not built by the PyTest CI job, so these skip unless it is present -- set
NYXUS_CLI to point at it, or build it into one of the usual locations.

--pixelsPerCentimeter is checked here too, through AREA_UM2. The gtest suite drives its parsing and
the settings it reaches; what only a run of the binary shows is the value in the written CSV, and the
exit status and message of a refused value. So is --intSegMapFile, which the Python API does not have:
the rows a run writes for images and masks that share one directory.

--glcmAngles is checked for the same reason: the exit status and message of a refused list, and the
written GLCM columns, each of which holds the value of the angle it is named by.

The columns a --features list writes are checked here for the selection rules that
test_feature_selection_mechanics.h checks on Environment::expand_featuregroups().
"""
import csv
import os
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

REPO = pathlib.Path(__file__).resolve().parent.parent.parent


def _find_cli():
    """NYXUS_CLI, else the newest binary this checkout built where CMake puts it (the checkout root,
    a build directory, or its Release/Debug/... subdirectory with a multi-config generator; not a
    sanitizer build, whose leak report fails the run), else one on PATH: a build of the code under
    test comes before an installed one."""
    env = os.environ.get("NYXUS_CLI")
    if env and pathlib.Path(env).exists():
        return env
    hits = [p for pat in ("nyxus", "nyxus.exe", "build*/nyxus", "build*/nyxus.exe",
                          "build*/*/nyxus", "build*/*/nyxus.exe")
            for p in REPO.glob(pat)
            if p.is_file() and not any("asan" in d.lower() for d in p.relative_to(REPO).parts[:-1])]
    if hits:
        return str(max(hits, key=lambda p: p.stat().st_mtime))
    return shutil.which("nyxus")


CLI = _find_cli()
needs_cli = pytest.mark.skipif(CLI is None, reason="the nyxus CLI is not built here; set NYXUS_CLI")


def _volume_pair(tmp_path, depth_int, depth_seg):
    """A 3D intensity/mask pair, optionally mismatched in depth so the run cannot proceed."""
    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    Y, X = 16, 16
    inten = (1 + np.arange(depth_int * Y * X, dtype=np.uint16).reshape(depth_int, Y, X) % 4000)
    mask = np.zeros((depth_seg, Y, X), np.uint16)
    mask[:, 4:12, 4:12] = 1
    # photometric="minisblack" is what makes the leading axis Z rather than samples: tifffile
    # reads a first axis of length 3 or 4 as RGB/RGBA and writes ONE plane of that many samples
    # per pixel, whatever the axes metadata says. At depth 4 that produced a SamplesPerPixel=4
    # file, which nyxus rightly refuses as not grayscale.
    tifffile.imwrite(str(intdir / "v.ome.tif"), inten, photometric="minisblack", metadata={"axes": "ZYX"})
    tifffile.imwrite(str(segdir / "v.ome.tif"), mask, photometric="minisblack", metadata={"axes": "ZYX"})
    return intdir, segdir


def _run(intdir, segdir, outdir, extra=()):
    cmd = [
        CLI,
        "--intDir=" + str(intdir),
        "--segDir=" + str(segdir),
        "--outDir=" + str(outdir),
        "--features=*3D_ALL_INTENSITY*",
        "--filePattern=.*",
        "--outputType=separatecsv",
        "--dim=3",
        *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600)


@needs_cli
def test_cli_exits_zero_on_a_good_volume_pair_mechanics(tmp_path):
    """The control: a pair that featurizes cleanly exits 0 and writes a row.

    Without this, a test asserting non-zero on a bad pair would also pass against a binary that
    fails on everything.
    """
    intdir, segdir = _volume_pair(tmp_path, 4, 4)
    outdir = tmp_path / "out"
    outdir.mkdir()
    r = _run(intdir, segdir, outdir)
    assert r.returncode == 0, "a good pair must succeed:\n%s\n%s" % (r.stdout[-2000:], r.stderr[-2000:])
    rows = sum(
        max(0, sum(1 for ln in p.read_text().splitlines() if ln.strip()) - 1)
        for p in outdir.glob("*.csv")
    )
    assert rows > 0, "a successful run writes its feature rows"


@needs_cli
def test_cli_exits_nonzero_on_a_failed_volume_run_mechanics(tmp_path):
    """A 3D segmented run that could not featurize its pair exits non-zero and writes no row.

    What this discriminates: reporting the error on stdout and falling through to `return 0` --
    which is what main() did for the 3D branch -- tells every caller that reads the exit code, from
    a CI step to a `set -e` script to a workflow node, that a run which produced nothing succeeded.
    """
    # a mask deeper than its intensity volume: the pair cannot be read as one volume
    intdir, segdir = _volume_pair(tmp_path, 4, 6)
    outdir = tmp_path / "out"
    outdir.mkdir()
    r = _run(intdir, segdir, outdir)

    assert r.returncode != 0, (
        "a run that could not featurize its pair must fail the shell:\n%s\n%s"
        % (r.stdout[-2000:], r.stderr[-2000:])
    )
    rows = sum(
        max(0, sum(1 for ln in p.read_text().splitlines() if ln.strip()) - 1)
        for p in outdir.glob("*.csv")
    )
    assert rows == 0, "and write no row for what it could not measure"


@needs_cli
def test_cli_loader_exception_is_reported_with_exit_one_mechanics(tmp_path):
    """An exception a loader throws mid-run is printed and ends the run with exit code 1.

    The pair is a tiled uint16 volume and a tiled float32 mask: the prescan reads the mask without
    complaint, and the feature pass refuses it as a real-valued mask, a std::runtime_error from the
    tile loader that the 3D workflow does not catch. What this discriminates: main() calling the
    workflows with no try, which hands the exception to std::terminate -- an abort with no message
    on Windows, SIGABRT on Linux.
    """
    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    Z, Y, X = 4, 32, 32
    inten = (1 + np.arange(Z * Y * X) % 4000).astype(np.uint16).reshape(Z, Y, X)
    mask = np.zeros((Z, Y, X), np.float32)
    mask[:, 8:24, 8:24] = 1.0
    tifffile.imwrite(str(intdir / "v.ome.tif"), inten, tile=(16, 16), photometric="minisblack", metadata={"axes": "ZYX"})
    tifffile.imwrite(str(segdir / "v.ome.tif"), mask, tile=(16, 16), photometric="minisblack", metadata={"axes": "ZYX"})
    outdir = tmp_path / "out"
    outdir.mkdir()

    r = _run(intdir, segdir, outdir)
    assert r.returncode == 1, "exit %s, not 1:\n%s\n%s" % (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    assert "not permitted to have TIFF sample format (3)" in r.stderr, (
        "the loader's message must reach stderr:\n%s" % r.stderr[-2000:])


def _slide_only(tmp_path):
    """A 2D whole-slide dataset: nyxus reads it single-ROI when the two dirs are the same."""
    d = tmp_path / "slide"
    d.mkdir()
    img = (1 + np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) % 4000)
    tifffile.imwrite(str(d / "s.tif"), img)
    return d


def _run_2d(intdir, segdir, outdir, extra=()):
    cmd = [
        CLI,
        "--intDir=" + str(intdir),
        "--segDir=" + str(segdir),
        "--outDir=" + str(outdir),
        "--features=*ALL_INTENSITY*",
        "--filePattern=.*",
        "--outputType=separatecsv",
        *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600)


@needs_cli
def test_cli_wholeslide_any_spelling_of_the_dir_is_one_roi_mechanics(tmp_path):
    """--segDir naming the --intDir directory in another spelling is still whole-slide: one row.

    What this discriminates: comparing the two arguments as strings, which reads "slide/" against
    "slide" as two directories and runs segmented with the slide as its own mask, one ROI per
    distinct intensity.
    """
    d = _slide_only(tmp_path)
    for i, seg in enumerate([str(d), str(d) + "/", str(d) + os.sep, str(d / ".." / d.name)]):
        outdir = tmp_path / ("out%d" % i)
        outdir.mkdir()
        r = _run_2d(d, seg, outdir)
        assert r.returncode == 0, "%r:\n%s\n%s" % (seg, r.stdout[-1500:], r.stderr[-1500:])
        rows = sum(
            max(0, sum(1 for ln in p.read_text().splitlines() if ln.strip()) - 1)
            for p in outdir.glob("*.csv")
        )
        assert rows == 1, "%r: %d rows, not one whole-slide row" % (seg, rows)


@needs_cli
def test_cli_mapping_file_pairs_images_of_one_directory_mechanics(tmp_path):
    """--intSegMapFile with the masks beside the intensity images measures the mapped ROIs.

    One directory for both is also how whole-slide mode is asked for. What this discriminates:
    choosing whole-slide from the directories alone, which drops the listed pairs and writes one row.
    An image listed as its own mask is read as a label image, like any other mask. A mapping file
    that is not there is refused, not replaced by a whole-slide run.
    """
    shared, apart = tmp_path / "shared", tmp_path / "apart"
    shared.mkdir()
    apart.mkdir()
    img = (1 + np.arange(32 * 32, dtype=np.uint16).reshape(32, 32) % 200)
    mask = np.zeros((32, 32), np.uint16)
    mask[4:12, 4:12] = 1
    mask[20:28, 20:28] = 2
    tifffile.imwrite(str(shared / "int.tif"), img)
    tifffile.imwrite(str(shared / "msk.tif"), mask)
    tifffile.imwrite(str(apart / "msk.tif"), mask)
    (tmp_path / "map.txt").write_text("int.tif msk.tif\n")

    def rows(segdir, out, mapfile="map.txt"):
        outdir = tmp_path / out
        outdir.mkdir()
        r = _run_2d(shared, segdir, outdir, extra=["--intSegMapDir=" + str(tmp_path), "--intSegMapFile=" + mapfile])
        table = [row for p in outdir.glob("*.csv") for row in csv.DictReader(p.open(newline=""))]
        return r, table

    r, ref = rows(apart, "out_apart")
    assert r.returncode == 0, "%s\n%s" % (r.stdout[-1500:], r.stderr[-1500:])
    assert [int(row["ROI_label"]) for row in ref] == [1, 2], "the control: masks in their own directory"

    r, got = rows(shared, "out_shared")
    assert r.returncode == 0, "%s\n%s" % (r.stdout[-1500:], r.stderr[-1500:])
    assert got == ref

    (tmp_path / "self.txt").write_text("msk.tif msk.tif\n")
    r, got = rows(shared, "out_self", mapfile="self.txt")
    assert r.returncode == 0, "%s\n%s" % (r.stdout[-1500:], r.stderr[-1500:])
    assert [(int(row["ROI_label"]), float(row["MEAN"])) for row in got] == [(1, 1.0), (2, 2.0)]

    r, got = rows(shared, "out_missing", mapfile="nosuch.txt")
    assert r.returncode == 1 and got == []
    assert "cannot access file" in r.stderr and "nosuch.txt" in r.stderr, r.stderr[-1500:]


@needs_cli
def test_cli_wholeslide_exits_nonzero_when_the_slide_cannot_be_featurized_mechanics(tmp_path):
    """A 2D whole-slide run that refused its slide exits non-zero and writes no row.

    What this discriminates: the 2D whole-slide path carries its status through four hand-offs --
    the in-RAM pass to featurize_wholeslide, that to the per-thread rv, the per-thread rvs to the
    dataset's worst, and that to main's exit code. Each was dropped somewhere along the way: the
    pass's result was a bare statement, rv was overwritten by a blanket success, and the collected
    rvals were never read. A run that measured nothing reported success to the shell.
    """
    d = _slide_only(tmp_path)
    outdir = tmp_path / "out"
    outdir.mkdir()

    # the control: the same slide featurizes and exits 0
    ok = _run_2d(d, d, outdir)
    assert ok.returncode == 0, "the slide must featurize normally:\n%s\n%s" % (
        ok.stdout[-1500:], ok.stderr[-1500:])
    assert any(outdir.glob("*.csv")), "a successful run writes its rows"

    # and with no RAM to hold it, the slide is refused -- and that has to reach the shell
    outdir2 = tmp_path / "out2"
    outdir2.mkdir()
    bad = _run_2d(d, d, outdir2, extra=["--ramLimit=0"])
    assert bad.returncode != 0, (
        "a slide the run refused must fail the shell:\n%s\n%s" % (bad.stdout[-1500:], bad.stderr[-1500:]))
    rows = sum(
        max(0, sum(1 for ln in p.read_text().splitlines() if ln.strip()) - 1)
        for p in outdir2.glob("*.csv")
    )
    assert rows == 0, "and write no row for what it did not measure"


@needs_cli
def test_cli_area_um2_from_pixels_per_centimeter_mechanics(tmp_path):
    """--pixelsPerCentimeter=p gives a pixel size of 1e4 / p micrometres, and AREA_UM2 is the pixel
    count times its square; without the option AREA_UM2 cannot be computed and is the --noval
    substitute, and a malformed value fails the run.

    What this discriminates: the resolution is parsed into the environment, and the value checked
    here is the one the morphology features compute from the settings it reaches. The Python API
    gets its own check, and its agreement with this one, in test_2d_morphology_area_um2_mechanics.py;
    this file is the one the CLI build job runs.
    """
    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    mask = np.zeros((40, 40), np.uint16)
    mask[3:13, 4:14] = 1
    mask[20:26, 15:24] = 2
    tifffile.imwrite(str(intdir / "a.tif"), np.where(mask > 0, 50 + mask * 7, 0).astype(np.uint16))
    tifffile.imwrite(str(segdir / "a.tif"), mask)

    def areas(extra):
        outdir = tmp_path / ("out%d" % len(list(tmp_path.glob("out*"))))
        outdir.mkdir()
        cmd = [CLI, "--intDir=" + str(intdir), "--segDir=" + str(segdir), "--outDir=" + str(outdir),
               "--features=AREA_PIXELS_COUNT,AREA_UM2", "--filePattern=.*", "--outputType=singlecsv",
               *extra]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            return r.stderr
        (csv_path,) = outdir.glob("*.csv")
        with open(csv_path, newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda row: int(float(row["ROI_label"])))
        return [(float(row["AREA_PIXELS_COUNT"]), float(row["AREA_UM2"])) for row in rows]

    for ppcm, um in ((20000, 0.5), (5000, 2.0)):
        got = areas(["--pixelsPerCentimeter=%d" % ppcm])
        assert isinstance(got, list), (ppcm, got)
        assert [n for n, _ in got] == [100.0, 54.0]
        for n, um2 in got:
            assert abs(um2 - n * um * um) <= 1e-9 * n * um * um, (ppcm, n, um2)

    assert areas([]) == [(100.0, 0.0), (54.0, 0.0)]
    assert areas(["--noval=-999"]) == [(100.0, -999.0), (54.0, -999.0)]
    # refused at parsing, for this option: the run fails and says which value it would not take
    for bad in ("0", "-5000", "10,000", "20000px", "inf", "0x2710", " 20000", "+20000"):
        stderr = areas(["--pixelsPerCentimeter=" + bad])
        assert isinstance(stderr, str) and "--pixelsPerCentimeter=" + bad + ":" in stderr, (bad, stderr)


def _glcm_pair(tmp_path):
    """A 2D intensity/mask pair whose texture differs along each GLCM direction."""
    intdir, segdir = tmp_path / "gint", tmp_path / "gseg"
    intdir.mkdir()
    segdir.mkdir()
    yy, xx = np.mgrid[0:24, 0:24]
    img = (100 + 40 * (xx % 2) + 25 * (yy % 3) + 10 * ((xx + yy) % 4)).astype(np.uint16)
    mask = np.zeros((24, 24), np.uint16)
    mask[2:22, 2:22] = 1
    tifffile.imwrite(str(intdir / "a.tif"), img)
    tifffile.imwrite(str(segdir / "a.tif"), mask)
    return intdir, segdir


def _run_glcm(tmp_path, intdir, segdir, angles, features="*ALL_GLCM*"):
    """Runs the CLI with --glcmAngles=angles; returns the process and the CSV rows it wrote."""
    outdir = tmp_path / ("out_" + angles.replace(",", "_"))
    outdir.mkdir()
    cmd = [CLI, "--intDir=" + str(intdir), "--segDir=" + str(segdir), "--outDir=" + str(outdir),
           "--features=" + features, "--filePattern=.*", "--outputType=singlecsv",
           "--glcmAngles=" + angles]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    rows = []
    for p in outdir.glob("*.csv"):
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    return r, rows


@needs_cli
@pytest.mark.parametrize("angles, features, message", [
    ("0,30,90", "*ALL_GLCM*", "unsupported GLCM angle 30:"),
    ("30", "*ALL_GLCM*", "unsupported GLCM angle 30:"),
    ("0,45,90,180", "*ALL_GLCM*", "unsupported GLCM angle 180:"),
    ("0,0,90", "*ALL_GLCM*", "GLCM angle 0 is listed more than once"),
    ("0,30", "*ALL_INTENSITY*", "unsupported GLCM angle 30:"),
])
def test_cli_glcm_angles_refused_list_fails_the_run_mechanics(tmp_path, angles, features, message):
    """--glcmAngles with an angle outside {0, 45, 90, 135}, or a repeated one, stops the run.

    Every GLCM column is named by an entry of the list and has to hold that angle's value. The matrix
    has no value at any other angle, and a repeated one would name two columns the same and count
    twice in _AVE, so the run exits non-zero, names the angle and writes no row. The list is checked
    whether or not a GLCM feature is requested.
    """
    intdir, segdir = _glcm_pair(tmp_path)
    r, rows = _run_glcm(tmp_path, intdir, segdir, angles, features)
    assert r.returncode != 0, "exit 0 for --glcmAngles=%s:\n%s" % (angles, r.stdout[-2000:])
    assert message in r.stderr, r.stderr[-2000:]
    assert "{0, 45, 90, 135}" in r.stderr, r.stderr[-2000:]
    assert rows == [], "a refused run writes no row"


@needs_cli
def test_cli_glcm_angle_columns_hold_their_own_angle_mechanics(tmp_path):
    """Any order of the four angles gives each GLCM column the value of the angle it is named by.

    Each column is compared with a run of its angle alone. The texture differs along each direction,
    so a value placed under another angle's name cannot pass.
    """
    intdir, segdir = _glcm_pair(tmp_path)
    single = {}
    for a in ("0", "45", "90", "135"):
        r, rows = _run_glcm(tmp_path, intdir, segdir, a)
        assert r.returncode == 0, r.stderr[-2000:]
        assert len(rows) == 1
        single[a] = rows[0]
    assert len({single[a]["GLCM_CONTRAST_" + a] for a in single}) == 4, "the fixture must tell the angles apart"

    for order in ("0,45,90,135", "135,90,45,0", "90,0,135,45"):
        r, rows = _run_glcm(tmp_path, intdir, segdir, order)
        assert r.returncode == 0, r.stderr[-2000:]
        assert len(rows) == 1
        checked = 0
        for col, val in rows[0].items():
            if not col.startswith("GLCM_") or col.endswith("_AVE"):
                continue
            angle = col.rsplit("_", 1)[1]
            assert val == single[angle][col], "%s under --glcmAngles=%s" % (col, order)
            checked += 1
        assert checked == 4 * 30, "every angled GLCM column is compared"


@needs_cli
def test_cli_glcm_angles_empty_value_keeps_the_default_mechanics(tmp_path):
    """--glcmAngles= writes the columns and values of the default list, 0, 45, 90 and 135."""
    intdir, segdir = _glcm_pair(tmp_path)
    r, rows = _run_glcm(tmp_path, intdir, segdir, "")
    assert r.returncode == 0, r.stderr[-2000:]
    r, default = _run_glcm(tmp_path, intdir, segdir, "0,45,90,135")
    assert r.returncode == 0, r.stderr[-2000:]
    assert len(rows) == 1
    assert rows == default
    assert list(rows[0]) == list(default[0]), "in the same column order"


# ---- feature selection: the columns a --features list writes ----

SELECTION_META = {"mask_image", "intensity_image", "ROI_label", "t_index", "c_index", "phys_unit",
                  "phys_x", "phys_y", "phys_z"}


@pytest.fixture(scope="module")
def selection_pair(tmp_path_factory):
    """A 32 x 32 random image and a mask with one 24 x 20 ROI, in two directories."""
    root = tmp_path_factory.mktemp("selection")
    intdir, segdir = root / "int", root / "seg"
    intdir.mkdir()
    segdir.mkdir()
    seg = np.zeros((32, 32), np.uint16)
    seg[4:28, 6:26] = 1
    img = np.random.default_rng(3).integers(1, 200, (32, 32)).astype(np.uint16)
    tifffile.imwrite(str(intdir / "a.tif"), img)
    tifffile.imwrite(str(segdir / "a.tif"), seg)
    return intdir, segdir


def _select(pair, tmp_path, features):
    """Runs --features on the pair; returns (exit code, set of feature columns, output)."""
    outdir = tmp_path / ("out%d" % len(list(tmp_path.iterdir())))
    outdir.mkdir()
    r = subprocess.run(
        [CLI, "--intDir=" + str(pair[0]), "--segDir=" + str(pair[1]), "--outDir=" + str(outdir),
         "--features=" + ",".join(features), "--filePattern=.*", "--outputType=singlecsv"],
        capture_output=True, text=True, timeout=600)
    cols = set()
    for p in outdir.glob("*.csv"):
        with open(p, newline="") as f:
            cols |= set(next(csv.reader(f)))
    return r.returncode, cols - SELECTION_META, r.stdout + r.stderr


def _hist_cols(cols):
    return sorted(c for c in cols if c.startswith("HISTOGRAM"))


@needs_cli
def test_cli_feature_selection_histogram_mechanics(selection_pair, tmp_path):
    rc, alone, _ = _select(selection_pair, tmp_path, ["HISTOGRAM"])
    assert rc == 0
    rc, inten, _ = _select(selection_pair, tmp_path, ["*ALL_INTENSITY*"])
    assert rc == 0
    assert len(_hist_cols(alone)) > 0 and _hist_cols(inten) == _hist_cols(alone)


@needs_cli
@pytest.mark.parametrize("output_type", ["singlecsv", "separatecsv"])
def test_cli_wholeslide_histogram_columns_mechanics(output_type, tmp_path):
    """A whole-slide CSV row has one cell per HISTOGRAM bin, as its header does: the bins and the
    IH_* features, whose columns follow them, are those of one ROI covering the whole image."""
    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    img = np.random.default_rng(3).integers(1, 200, (32, 32)).astype(np.uint16)
    tifffile.imwrite(str(intdir / "a.tif"), img)
    tifffile.imwrite(str(segdir / "a.tif"), np.ones_like(img))
    rows = []
    for k, labels in enumerate((intdir, segdir)):
        outdir = tmp_path / ("out%d" % k)
        outdir.mkdir()
        r = subprocess.run(
            [CLI, "--intDir=" + str(intdir), "--segDir=" + str(labels), "--outDir=" + str(outdir),
             "--features=*ALL_INTENSITY*,*ALL_IH*", "--ibsi=true", "--filePattern=.*",
             "--outputType=" + output_type],
            capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout + r.stderr
        with open(next(outdir.glob("*.csv")), newline="") as f:
            header, row = list(csv.reader(f))
        assert len(row) == len(header)
        rows.append({c: float(v) for c, v in zip(header, row) if c.startswith(("HISTOGRAM", "IH_"))})
    slide, roi = rows
    assert sum(v for c, v in slide.items() if c.startswith("HISTOGRAM")) == img.size
    assert any(c.startswith("IH_") for c in slide)
    assert slide == roi


@needs_cli
def test_cli_feature_selection_all_but_glcm_mechanics(selection_pair, tmp_path):
    rc, every, _ = _select(selection_pair, tmp_path, ["*ALL*"])
    assert rc == 0
    rc, but, out = _select(selection_pair, tmp_path, ["*ALL_BUT_GLCM*"])
    assert rc == 0, out
    assert but == {c for c in every if not c.startswith("GLCM_")}


@needs_cli
def test_cli_feature_selection_disable_code_zero_mechanics(selection_pair, tmp_path):
    rc, cols, out = _select(selection_pair, tmp_path, ["*ALL*", "-COV"])
    assert rc == 0, out
    assert "COV" not in cols and "MEAN" in cols
    # nothing is left selected, which the command line refuses
    rc, _, out = _select(selection_pair, tmp_path, ["MEAN", "-*ALL*"])
    assert rc != 0 and "no features are selected" in out


@needs_cli
def test_cli_feature_selection_imq_disable_mechanics(selection_pair, tmp_path):
    rc, cols, out = _select(selection_pair, tmp_path, ["FOCUS_SCORE", "-SHARPNESS"])
    assert rc == 0, out
    assert "FOCUS_SCORE" in cols and "SHARPNESS" not in cols


@needs_cli
def test_cli_feature_selection_all_imq_not_last_mechanics(selection_pair, tmp_path):
    for features in (["*ALL_IMQ*", "MEAN"], ["MEAN", "*ALL_IMQ*"]):
        rc, _, out = _select(selection_pair, tmp_path, features)
        assert rc != 0 and "not a valid Image Quality feature name" in out, features


@needs_cli
def test_cli_feature_selection_unknown_group_refused_mechanics(selection_pair, tmp_path):
    rc, _, _ = _select(selection_pair, tmp_path, ["*ALL_NOT_A_GROUP*"])
    assert rc != 0


# ---- --glcmOff: the co-occurrence distance ----

def _run_glcm_offset(tmp_path, intdir, segdir, offset):
    """Runs the CLI in IBSI mode with --glcmOff=offset; returns the process and the CSV rows it wrote."""
    outdir = tmp_path / ("off_" + offset)
    outdir.mkdir()
    cmd = [CLI, "--intDir=" + str(intdir), "--segDir=" + str(segdir), "--outDir=" + str(outdir),
           "--features=*ALL_GLCM*", "--filePattern=.*", "--outputType=singlecsv", "--ibsi=true",
           "--glcmOff=" + offset]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    rows = []
    for p in outdir.glob("*.csv"):
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    return r, rows


@needs_cli
def test_cli_glcm_offset_sets_pair_distance_mechanics(tmp_path):
    """--glcmOff=N pairs pixels N apart.

    In IBSI mode a level is the pixel's intensity, so the 0-degree contrast is the mean squared
    difference of the pixels N columns apart inside the mask, computed here from the image.
    """
    intdir, segdir = _glcm_pair(tmp_path)
    roi = tifffile.imread(str(intdir / "a.tif")).astype(np.float64)[2:22, 2:22]
    for offset in (1, 2, 3):
        r, rows = _run_glcm_offset(tmp_path, intdir, segdir, str(offset))
        assert r.returncode == 0, r.stderr[-2000:]
        assert len(rows) == 1
        expected = np.mean((roi[:, offset:] - roi[:, :-offset]) ** 2)
        assert float(rows[0]["GLCM_CONTRAST_0"]) == pytest.approx(expected, rel=1e-6), offset


@needs_cli
@pytest.mark.parametrize("offset", ["0", "-1", "x"])
def test_cli_glcm_offset_refused_value_fails_the_run_mechanics(tmp_path, offset):
    """--glcmOff takes a positive integer; anything else stops the run and writes no row."""
    intdir, segdir = _glcm_pair(tmp_path)
    r, rows = _run_glcm_offset(tmp_path, intdir, segdir, offset)
    assert r.returncode != 0, r.stdout[-2000:]
    assert "--glcmOff" in r.stderr, r.stderr[-2000:]
    assert rows == []
