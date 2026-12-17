"""AREA_UM2 from the resolution a run is given.

Kind: *mechanics* per tests/vetting/SPEC.md 2 -- this asserts that the resolution reaches the
feature, not a value against an oracle. A ROI of N pixels at s micrometres per pixel has
AREA_UM2 = N * s^2. The Python API takes the resolution as pixels per micrometre (s = 1 / p), in
memory and out of core. With no resolution AREA_UM2 cannot be computed and is reported as 0, the
Python value of a feature that cannot be computed.

The command line takes it as pixels per centimetre (s = 1e4 / p). Its own check is in
test_cli_mechanics.py, which the CLI build job runs; the agreement test here needs both the CLI and
the package, so it runs where both are built and skips otherwise.
"""
import subprocess
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")

from test_cli_mechanics import CLI, needs_cli

FEATURES = ["AREA_PIXELS_COUNT", "AREA_UM2"]


def _pair(tmp_path):
    """Two ROIs: a 10x10 square (100 pixels) and a 6x9 rectangle (54 pixels)."""
    mask = np.zeros((40, 40), np.uint16)
    mask[3:13, 4:14] = 1
    mask[20:26, 15:24] = 2
    inten = np.where(mask > 0, 50 + mask * 7, 0).astype(np.uint16)
    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    tifffile.imwrite(str(intdir / "a.tif"), inten)
    tifffile.imwrite(str(segdir / "a.tif"), mask)
    return intdir, segdir


def _areas(df):
    df = df.sort_values("ROI_label")
    return df["AREA_PIXELS_COUNT"].to_numpy(float), df["AREA_UM2"].to_numpy(float)


def _python_run(intdir, segdir, ram_limit=None, **kw):
    if ram_limit is not None:
        kw["ram_limit"] = ram_limit
    nyx = nyxus.Nyxus(FEATURES, **kw)
    return _areas(nyx.featurize_files([str(intdir / "a.tif")], [str(segdir / "a.tif")], False))


@pytest.mark.parametrize("ram_limit", [None, 0], ids=["in_ram", "out_of_core"])
@pytest.mark.parametrize("pixels_per_micron", [1.0, 2.0, 0.5])
def test_2d_morphology_area_um2_pixels_per_micron_mechanics(tmp_path, pixels_per_micron, ram_limit):
    intdir, segdir = _pair(tmp_path)
    n, um2 = _python_run(intdir, segdir, ram_limit, pixels_per_micron=pixels_per_micron)
    assert n.tolist() == [100.0, 54.0]
    assert um2 == pytest.approx(n / pixels_per_micron ** 2, rel=1e-6)


def test_2d_morphology_area_um2_set_params_mechanics(tmp_path):
    """A resolution set after construction reaches the feature, and replaces the previous one."""
    intdir, segdir = _pair(tmp_path)
    nyx = nyxus.Nyxus(FEATURES, pixels_per_micron=4.0)
    files = ([str(intdir / "a.tif")], [str(segdir / "a.tif")], False)

    n, um2 = _areas(nyx.featurize_files(*files))
    assert um2 == pytest.approx(n / 16.0, rel=1e-6)

    nyx.set_params(pixels_per_micron=0.5)
    assert nyx.get_params("pixels_per_micron")["pixels_per_micron"] == pytest.approx(0.5)
    n, um2 = _areas(nyx.featurize_files(*files))
    assert um2 == pytest.approx(n * 4.0, rel=1e-6)

    nyx.set_environment_params(pixels_per_micron=2.0)
    n, um2 = _areas(nyx.featurize_files(*files))
    assert um2 == pytest.approx(n / 4.0, rel=1e-6)


@pytest.mark.parametrize("ram_limit", [None, 0], ids=["in_ram", "out_of_core"])
@pytest.mark.parametrize("kw", [{}, {"pixels_per_micron": None}, {"pixels_per_micron": 0}],
                         ids=["omitted", "None", "zero"])
def test_2d_morphology_area_um2_no_resolution_mechanics(tmp_path, ram_limit, kw):
    """No resolution given (the default, None or 0): AREA_UM2 is not available and reported as 0,
    and get_params says 0."""
    intdir, segdir = _pair(tmp_path)
    n, um2 = _python_run(intdir, segdir, ram_limit, **kw)
    assert n.tolist() == [100.0, 54.0]
    assert um2.tolist() == [0.0, 0.0]
    assert nyxus.Nyxus(FEATURES, **kw).get_params("pixels_per_micron")["pixels_per_micron"] == 0.0


BAD = [-1, -2.5, float("inf"), float("nan"), True, "2", 1e-310, 1e101, pytest.param(10**400, id="10**400"),
       Fraction(1, 10**400), Fraction(-1, 10**400), Decimal("sNaN"), Decimal("NaN")]


@pytest.mark.parametrize("bad", BAD)
def test_2d_morphology_area_um2_resolution_refused_mechanics(bad):
    """A resolution that is not a number from 1e-100 to 1e100 (a pixel size from 1e-100 to 1e100
    micrometres) is refused, at construction and after it, and a refused set_params() applies none of its other keywords."""
    with pytest.raises(ValueError, match="pixels_per_micron"):
        nyxus.Nyxus(FEATURES, pixels_per_micron=bad)

    nyx = nyxus.Nyxus(FEATURES, pixels_per_micron=2.0, neighbor_distance=5)
    with pytest.raises(ValueError, match="pixels_per_micron"):
        nyx.set_params(neighbor_distance=9, ibsi=True, pixels_per_micron=bad)
    with pytest.raises(ValueError, match="pixels_per_micron"):
        nyx.set_environment_params(neighbor_distance=9, pixels_per_micron=bad)
    assert nyx.get_params("pixels_per_micron", "neighbor_distance", "ibsi") == \
        {"pixels_per_micron": 2.0, "neighbor_distance": 5, "ibsi": 0}


@pytest.mark.parametrize("bad", [1e-300, 1e300, float("nan"), -5.0, float("-inf")])
def test_2d_morphology_area_um2_backend_resolution_refused_mechanics(bad):
    """The backend refuses a resolution out of range by itself, before it changes anything, so a
    caller that skips the Python checks cannot reach an infinite or vanishing AREA_UM2."""
    from nyxus.backend import set_environment_params_imp

    nyx = nyxus.Nyxus(FEATURES, pixels_per_micron=2.0)
    with pytest.raises(ValueError, match="pixels_per_micron"):
        set_environment_params_imp(id(nyx), [], 9, bad, 0, -1, -1.0, -1.0, -1.0, -1, 0)
    assert nyx.get_params("pixels_per_micron", "neighbor_distance") == \
        {"pixels_per_micron": 2.0, "neighbor_distance": 5}


@pytest.mark.parametrize("remove", [None, 0, 0.0])
def test_2d_morphology_area_um2_resolution_not_removed_mechanics(remove):
    """A resolution, once given, can be replaced but not removed."""
    nyx = nyxus.Nyxus(FEATURES, pixels_per_micron=2.0)
    with pytest.raises(ValueError, match="cannot remove"):
        nyx.set_params(pixels_per_micron=remove)
    with pytest.raises(ValueError, match="cannot remove"):
        nyx.set_environment_params(pixels_per_micron=remove)
    assert nyx.get_params("pixels_per_micron")["pixels_per_micron"] == 2.0


@pytest.mark.parametrize("pixels_per_micron", [None, 0.9, 49, 3.0])
def test_2d_morphology_area_um2_get_params_round_trip_mechanics(pixels_per_micron):
    """get_params() reports the resolution as given (0 for none), and it goes back through
    set_params() and the constructor unchanged."""
    nyx = nyxus.Nyxus(FEATURES, pixels_per_micron=pixels_per_micron)
    reported = nyx.get_params("pixels_per_micron")["pixels_per_micron"]
    assert reported == (pixels_per_micron or 0.0)
    nyx.set_params(pixels_per_micron=reported)
    nyx.set_environment_params(pixels_per_micron=reported)
    assert nyx.get_params("pixels_per_micron")["pixels_per_micron"] == reported
    again = nyxus.Nyxus(FEATURES, pixels_per_micron=reported)
    assert again.get_params("pixels_per_micron")["pixels_per_micron"] == reported


@pytest.mark.parametrize("given, as_float", [
    (np.array(2.0), 2.0), (Fraction(1, 2), 0.5), (np.float32(0.5), 0.5), (np.int64(2), 2.0), (2**70, 2.0**70),
    (Decimal("2.5"), 2.5),
], ids=["0-d array", "Fraction", "float32", "int64", "big int", "Decimal"])
def test_2d_morphology_area_um2_numeric_types_mechanics(given, as_float):
    """Any real number in range is a resolution, whatever its type."""
    nyx = nyxus.Nyxus(FEATURES, pixels_per_micron=given)
    assert nyx.get_params("pixels_per_micron")["pixels_per_micron"] == as_float


@needs_cli
@pytest.mark.parametrize("pixels_per_centimeter, pixels_per_micron", [(20000, 2.0), (5000, 0.5)])
def test_2d_morphology_area_um2_cli_agrees_with_python_mechanics(tmp_path, pixels_per_centimeter, pixels_per_micron):
    """The command line at p pixels per centimetre and Python at p / 1e4 pixels per micrometre
    describe the same pixel size, and report the same AREA_UM2 for the same ROIs."""
    intdir, segdir = _pair(tmp_path)
    outdir = tmp_path / "out"
    outdir.mkdir()
    cmd = [
        CLI,
        "--intDir=" + str(intdir),
        "--segDir=" + str(segdir),
        "--outDir=" + str(outdir),
        "--features=" + ",".join(FEATURES),
        "--filePattern=.*",
        "--outputType=singlecsv",
        "--pixelsPerCentimeter=" + str(pixels_per_centimeter),
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr
    csvs = list(outdir.glob("*.csv"))
    assert len(csvs) == 1
    n_cli, um2_cli = _areas(pd.read_csv(csvs[0]))

    n_py, um2_py = _python_run(intdir, segdir, pixels_per_micron=pixels_per_micron)
    assert n_cli.tolist() == n_py.tolist() == [100.0, 54.0]
    assert um2_cli == pytest.approx(n_cli * (1e4 / pixels_per_centimeter) ** 2, rel=1e-6)
    assert um2_cli == pytest.approx(um2_py, rel=1e-6)
