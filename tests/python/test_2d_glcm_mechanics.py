"""IBSI-mode 2D GLCM sizes its matrix by the ROI's maximum grey level. A ROI whose matrix cannot be
held gets the noval substitute for itself and a message naming it; the other ROIs of the image are
computed as if it were not there, in RAM and out of core alike.

The CLI's --glcmAngles takes 0, 45, 90 and 135, each at most once; any other list stops the run,
and every GLCM column holds the value of the angle it is named by.
"""
import subprocess

import numpy as np
import pytest
import nyxus

# the Python API has no noval option, so the substitute is the default
NOVAL = 0.0

# the largest level count whose matrix SimpleMatrix can index, plus one
FIRST_REFUSED_MAX = 46341

COMPUTED_PATCH = np.array([[10, 20, 30, 40],
                           [40, 10, 20, 30],
                           [30, 40, 10, 20],
                           [20, 30, 40, 200]], np.uint32)


def _refused_patch(roi_max):
    patch = np.full((4, 4), 1, np.uint32)
    patch[::2, ::2] = roi_max
    patch[1::2, 1::2] = roi_max
    return patch


def _featurize(inten, label):
    nyx = nyxus.Nyxus(["*ALL_GLCM*"], n_feature_calc_threads=1, ibsi=True)
    df = nyx.featurize(inten, label, intensity_names=["i"], label_names=["l"])
    return df.sort_values("ROI_label").reset_index(drop=True)


def _glcm_values(row):
    return row[[c for c in row.index if c.startswith("GLCM_")]].astype(float)


def _image(patches):
    """Patches side by side on background, labelled 1, 2, ... from the left."""
    inten = np.zeros((6, 6 * len(patches)), np.uint32)
    label = np.zeros_like(inten)
    for i, patch in enumerate(patches):
        inten[1:5, 1 + 6 * i:5 + 6 * i] = patch
        label[1:5, 1 + 6 * i:5 + 6 * i] = i + 1
    return inten, label


@pytest.mark.parametrize("refused_label", [1, 2])
@pytest.mark.parametrize("roi_max", [FIRST_REFUSED_MAX, 65535])
def test_2d_glcm_ibsi_refused_roi_is_isolated_mechanics(roi_max, refused_label, capfd):
    patches = [COMPUTED_PATCH, COMPUTED_PATCH]
    patches[refused_label - 1] = _refused_patch(roi_max)
    computed_label = 3 - refused_label

    df = _featurize(*_image(patches))
    err = capfd.readouterr().err

    solo = _glcm_values(_featurize(*_image([COMPUTED_PATCH])).iloc[0])
    computed = _glcm_values(df[df["ROI_label"] == computed_label].iloc[0])
    assert (solo != NOVAL).any()
    assert computed.to_numpy() == pytest.approx(solo.to_numpy(), rel=1e-12, abs=1e-12)

    refused = _glcm_values(df[df["ROI_label"] == refused_label].iloc[0])
    assert (refused == NOVAL).all(), refused[refused != NOVAL].to_dict()
    assert f"ROI {refused_label}" in err and "GLCM" in err, err


def _tile(patch, side=500):
    return np.tile(patch, (side // patch.shape[0], side // patch.shape[1]))


@pytest.mark.parametrize("refused_label", [1, 2])
def test_2d_glcm_ibsi_refused_oversized_roi_is_isolated_mechanics(tmp_path, refused_label, capfd):
    tifffile = pytest.importorskip("tifffile")

    # each 500x500 ROI is well above the 1 MB limit, so ram_limit=1 takes the out-of-core path
    tiles = [_tile(COMPUTED_PATCH), _tile(COMPUTED_PATCH)]
    tiles[refused_label - 1] = _tile(_refused_patch(65535))
    inten = np.hstack(tiles).astype(np.uint16)
    label = np.hstack([np.full(t.shape, i + 1, np.uint16) for i, t in enumerate(tiles)])

    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    tifffile.imwrite(str(intdir / "img.tif"), inten)
    tifffile.imwrite(str(segdir / "img.tif"), label)

    def run(ram_limit):
        nyx = nyxus.Nyxus(["*ALL_GLCM*"], n_feature_calc_threads=1, ibsi=True)
        nyx.set_params(ram_limit=ram_limit)
        df = nyx.featurize_directory(str(intdir) + "/", str(segdir) + "/")
        return df.sort_values("ROI_label").reset_index(drop=True)

    in_ram = run(1000)
    capfd.readouterr()
    ooc = run(1)
    err = capfd.readouterr().err

    assert f"ROI {refused_label}" in err and "GLCM" in err, err
    computed_label = 3 - refused_label
    computed_ooc = _glcm_values(ooc[ooc["ROI_label"] == computed_label].iloc[0])
    computed_ram = _glcm_values(in_ram[in_ram["ROI_label"] == computed_label].iloc[0])
    assert (computed_ram != NOVAL).any()
    assert computed_ooc.to_numpy() == pytest.approx(computed_ram.to_numpy(), rel=1e-12, abs=1e-12)
    assert (_glcm_values(ooc[ooc["ROI_label"] == refused_label].iloc[0]) == NOVAL).all()


def test_2d_glcm_ibsi_8bit_rois_not_refused_mechanics(capfd):
    df = _featurize(*_image([COMPUTED_PATCH, _refused_patch(255)]))
    assert "GLCM" not in capfd.readouterr().err

    for label in (1, 2):
        values = _glcm_values(df[df["ROI_label"] == label].iloc[0])
        assert (values != NOVAL).any()


def _glcm_pair(tmp_path):
    """A 2D intensity/mask pair whose texture differs along each GLCM direction."""
    tifffile = pytest.importorskip("tifffile")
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


def _cli():
    """The nyxus CLI; the calling test is skipped where it is not built (set NYXUS_CLI).

    Imported here rather than at module scope, so that what the CLI tests need does not decide
    whether the featurize tests above run.
    """
    from test_cli_mechanics import CLI
    if CLI is None:
        pytest.skip("the nyxus CLI is not built here; set NYXUS_CLI")
    return CLI


def _run_glcm(tmp_path, intdir, segdir, angles):
    outdir = tmp_path / ("out_" + angles.replace(",", "_").replace("-", "m"))
    outdir.mkdir()
    r = subprocess.run([
        _cli(),
        "--intDir=" + str(intdir),
        "--segDir=" + str(segdir),
        "--outDir=" + str(outdir),
        "--features=*ALL_GLCM*",
        "--filePattern=.*",
        "--outputType=singlecsv",
        "--glcmAngles=" + angles,
    ], capture_output=True, text=True, timeout=600)
    rows = []
    for p in outdir.glob("*.csv"):
        lines = [ln for ln in p.read_text().splitlines() if ln.strip()]
        header = [c.strip('"') for c in lines[0].split(",")]
        rows += [dict(zip(header, ln.split(","))) for ln in lines[1:]]
    return r, rows


@pytest.mark.parametrize("angles, refused", [("0,30,90", "30"), ("30", "30"), ("0,45,90,180", "180")])
def test_2d_glcm_cli_unsupported_angle_refused_mechanics(tmp_path, angles, refused):
    """--glcmAngles with an angle outside {0, 45, 90, 135} stops the run, naming the angle.

    Every GLCM column is named by an entry of the list and has to hold that angle's value. The
    matrix has no value at any other angle, so such a list is refused with a non-zero exit code and
    no row, rather than written with columns that do not hold the angle they are named by.
    """
    intdir, segdir = _glcm_pair(tmp_path)
    r, rows = _run_glcm(tmp_path, intdir, segdir, angles)
    out = r.stdout + r.stderr
    assert r.returncode != 0, "exit 0 for --glcmAngles=%s:\n%s" % (angles, out[-2000:])
    assert "unsupported GLCM angle %s:" % refused in out, out[-2000:]
    assert "{0, 45, 90, 135}" in out, out[-2000:]
    assert rows == [], "a refused run writes no row"


def test_2d_glcm_cli_duplicate_angle_refused_mechanics(tmp_path):
    """A repeated angle stops the run: it would name two columns the same and count twice in _AVE."""
    intdir, segdir = _glcm_pair(tmp_path)
    r, rows = _run_glcm(tmp_path, intdir, segdir, "0,0,90")
    out = r.stdout + r.stderr
    assert r.returncode != 0, out[-2000:]
    assert "GLCM angle 0 is listed more than once" in out, out[-2000:]
    assert rows == []


def test_2d_glcm_cli_angle_columns_hold_their_own_angle_mechanics(tmp_path):
    """Any order of the four angles gives each GLCM column the value of the angle it is named by.

    Each column is compared with a run of its angle alone. The texture differs along each direction,
    so a value placed under another angle's name cannot pass.
    """
    intdir, segdir = _glcm_pair(tmp_path)
    single = {}
    for a in ("0", "45", "90", "135"):
        r, rows = _run_glcm(tmp_path, intdir, segdir, a)
        assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
        assert len(rows) == 1
        single[a] = rows[0]
    assert len({single[a]["GLCM_CONTRAST_" + a] for a in single}) == 4, "the fixture must tell the angles apart"

    for order in ("0,45,90,135", "135,90,45,0", "90,0,135,45"):
        r, rows = _run_glcm(tmp_path, intdir, segdir, order)
        assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
        assert len(rows) == 1
        checked = 0
        for col, val in rows[0].items():
            if not col.startswith("GLCM_") or col.endswith("_AVE"):
                continue
            angle = col.rsplit("_", 1)[1]
            assert val == single[angle][col], "%s under --glcmAngles=%s" % (col, order)
            checked += 1
        assert checked == 4 * 30, "every angled GLCM column is compared"
