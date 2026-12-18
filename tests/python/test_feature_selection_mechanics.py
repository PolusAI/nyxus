"""Feature selection: which columns a list of feature and group names returns.

Names are applied left to right. A leading ``-`` removes a feature or a group, ``+`` or no prefix
adds it, for 2D, 3D and image quality names alike, and every name in the list is expanded. Each
behaviour is checked through the Python API and, when the binary is built (see
test_cli_mechanics.py), through the command line.

The last tests read the name maps in src/nyx/featureset.cpp: every group name has an expansion,
and no name is listed twice in a map.
"""
import collections
import hashlib
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")

from test_cli_mechanics import CLI, needs_cli

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "docs" / "tools"))
import feature_registry  # noqa: E402

META = {"mask_image", "intensity_image", "ROI_label", "t_index", "c_index", "phys_unit", "phys_x", "phys_y", "phys_z"}

_rng = np.random.default_rng(3)
IMG = _rng.integers(1, 200, (32, 32)).astype(np.uint32)
SEG = np.zeros((32, 32), np.uint32)
SEG[4:28, 6:26] = 1


def _py(features, cls=nyxus.Nyxus):
    return cls(features).featurize(IMG, SEG)


def _cols(df):
    return {c for c in df.columns if c not in META}


@pytest.fixture(scope="module")
def pair_2d(tmp_path_factory):
    root = tmp_path_factory.mktemp("sel2d")
    intdir, segdir = root / "int", root / "seg"
    intdir.mkdir()
    segdir.mkdir()
    tifffile.imwrite(str(intdir / "a.tif"), IMG.astype(np.uint16))
    tifffile.imwrite(str(segdir / "a.tif"), SEG.astype(np.uint16))
    return intdir, segdir


def _cli(pair, tmp_path, features):
    """Runs the CLI on the 2D pair; returns (exit code, column set, output)."""
    outdir = tmp_path / ("out%d" % len(list(tmp_path.iterdir())))
    outdir.mkdir()
    r = subprocess.run(
        [CLI, "--intDir=" + str(pair[0]), "--segDir=" + str(pair[1]), "--outDir=" + str(outdir),
         "--features=" + ",".join(features), "--filePattern=.*", "--outputType=singlecsv"],
        capture_output=True, text=True, timeout=600)
    cols = set()
    for p in outdir.glob("*.csv"):
        cols |= {c.strip('"') for c in p.read_text().splitlines()[0].split(",")}
    return r.returncode, cols - META, r.stdout + r.stderr


def _hist_cols(cols):
    return sorted(c for c in cols if c.startswith("HISTOGRAM"))


# ---- HISTOGRAM ----

def test_feature_selection_histogram_alone_mechanics():
    """HISTOGRAM on its own gives the bins it gives under *ALL*, not columns of zeros."""
    alone, every = _py(["HISTOGRAM"]), _py(["*ALL*"])
    h = _hist_cols(_cols(alone))
    assert len(h) > 0 and h == _hist_cols(_cols(every))
    assert alone[h].to_numpy().sum() == SEG.astype(bool).sum()
    np.testing.assert_array_equal(alone[h].to_numpy(), every[h].to_numpy())


def test_feature_selection_all_intensity_histogram_mechanics():
    """*ALL_INTENSITY* includes the HISTOGRAM_BIN_* columns; MEAN alone has none."""
    assert _hist_cols(_cols(_py(["*ALL_INTENSITY*"]))) == _hist_cols(_cols(_py(["*ALL*"])))
    assert _hist_cols(_cols(_py(["MEAN"]))) == []


@needs_cli
def test_feature_selection_histogram_cli_mechanics(pair_2d, tmp_path):
    rc, alone, _ = _cli(pair_2d, tmp_path, ["HISTOGRAM"])
    assert rc == 0
    rc, inten, _ = _cli(pair_2d, tmp_path, ["*ALL_INTENSITY*"])
    assert rc == 0
    assert len(_hist_cols(alone)) > 0 and _hist_cols(inten) == _hist_cols(alone)


# ---- *ALL_BUT_<family>* ----

@pytest.mark.parametrize("group,prefix", [("*ALL_BUT_GLCM*", "GLCM_"), ("*ALL_BUT_GABOR*", "GABOR")])
def test_feature_selection_all_but_mechanics(group, prefix):
    """*ALL_BUT_<family>* returns the columns of *ALL* except that family's."""
    every = _cols(_py(["*ALL*"]))
    family = {c for c in every if c.startswith(prefix)}
    assert family
    assert _cols(_py([group])) == every - family


@needs_cli
def test_feature_selection_all_but_glcm_cli_mechanics(pair_2d, tmp_path):
    rc, every, _ = _cli(pair_2d, tmp_path, ["*ALL*"])
    assert rc == 0
    rc, but, out = _cli(pair_2d, tmp_path, ["*ALL_BUT_GLCM*"])
    assert rc == 0, out
    assert but == {c for c in every if not c.startswith("GLCM_")}


# ---- '-' on the code-0 names COV and *ALL* ----

def test_feature_selection_disable_code_zero_mechanics():
    cols = _cols(_py(["*ALL*", "-COV"]))
    assert "COV" not in cols and "MEAN" in cols
    assert _cols(_py(["MEAN", "-COV"])) == {"MEAN"}
    assert _cols(_py(["MEAN", "-*ALL*", "+MEDIAN"])) == {"MEDIAN"}


@needs_cli
def test_feature_selection_disable_code_zero_cli_mechanics(pair_2d, tmp_path):
    rc, cols, out = _cli(pair_2d, tmp_path, ["*ALL*", "-COV"])
    assert rc == 0, out
    assert "COV" not in cols and "MEAN" in cols
    # nothing is left selected, which the command line refuses
    rc, _, out = _cli(pair_2d, tmp_path, ["MEAN", "-*ALL*"])
    assert rc != 0 and "no features are selected" in out


# ---- image quality names ----

def test_feature_selection_imq_disable_mechanics():
    assert _cols(_py(["FOCUS_SCORE", "-SHARPNESS"], nyxus.ImageQuality)) == {"FOCUS_SCORE"}
    cols = _cols(_py(["*ALL_IMQ*", "-SHARPNESS"], nyxus.ImageQuality))
    assert "SHARPNESS" not in cols and len(cols) == 5


@needs_cli
def test_feature_selection_imq_disable_cli_mechanics(pair_2d, tmp_path):
    rc, cols, out = _cli(pair_2d, tmp_path, ["FOCUS_SCORE", "-SHARPNESS"])
    assert rc == 0, out
    assert "FOCUS_SCORE" in cols and "SHARPNESS" not in cols


@pytest.mark.parametrize("features", [["*ALL_IMQ*", "MEAN"], ["MEAN", "*ALL_IMQ*"], ["*ALL_IMQ*", "*ALL_INTENSITY*"]])
def test_feature_selection_all_imq_not_last_mechanics(features):
    """A name that is not an image quality name raises wherever it is, also after *ALL_IMQ*."""
    with pytest.raises(ValueError, match="not a valid Image Quality feature name"):
        _py(features, nyxus.ImageQuality)


@needs_cli
def test_feature_selection_all_imq_not_last_cli_mechanics(pair_2d, tmp_path):
    for features in (["*ALL_IMQ*", "MEAN"], ["MEAN", "*ALL_IMQ*"]):
        rc, _, out = _cli(pair_2d, tmp_path, features)
        assert rc != 0 and "not a valid Image Quality feature name" in out, features


# ---- refusals ----

def test_feature_selection_unknown_group_refused_mechanics():
    for features in (["*ALL_NOT_A_GROUP*"], ["*ALL*", "-*ALL_NOT_A_GROUP*"]):
        with pytest.raises(ValueError):
            _py(features)


@needs_cli
def test_feature_selection_unknown_group_refused_cli_mechanics(pair_2d, tmp_path):
    rc, _, _ = _cli(pair_2d, tmp_path, ["*ALL_NOT_A_GROUP*"])
    assert rc != 0


# ---- requests whose columns stay as they are ----

# (number of feature columns, first 12 hex digits of the SHA-1 of the sorted names joined by \n)
UNCHANGED_2D = {
    ("*ALL*",): (748, "f8bf823710de"),
    ("*ALL_GLCM*", "*ALL_NGTDM*"): (155, "48626e975a03"),
    ("*BASIC_MORPHOLOGY*", "-AREA_PIXELS_COUNT"): (14, "047c63090d14"),
    ("MEAN", "MEDIAN", "+P10"): (3, "38dfa5a44a6a"),
    ("*ALL*", "-*ALL_GLCM*", "-GABOR"): (594, "b4cdb8141417"),
    ("*GEOMOMS*", "-*IGEOMOMS*"): (90, "c0da8685093b"),
    ("COV",): (1, "354993e788ab"),
}
UNCHANGED_3D = {
    ("*3D_ALL*",): (214, "ecad27d21ec9"),
    ("*3D_ALL_INTENSITY*", "-3MEAN"): (35, "bad445005c02"),
    ("*3D_GLCM*", "+3MEDIAN"): (61, "37638a628c43"),
}
UNCHANGED_IMQ = {
    ("*ALL_IMQ*",): (6, "03f60ed23050"),
    ("FOCUS_SCORE", "SHARPNESS"): (2, "eb698e842bcd"),
}


def _signature(cols):
    names = sorted(cols)
    return len(names), hashlib.sha1("\n".join(names).encode()).hexdigest()[:12]


@pytest.mark.parametrize("features", list(UNCHANGED_2D))
def test_feature_selection_unchanged_2d_mechanics(features):
    assert _signature(_cols(_py(list(features)))) == UNCHANGED_2D[features]


@pytest.mark.parametrize("features", list(UNCHANGED_IMQ))
def test_feature_selection_unchanged_imq_mechanics(features):
    assert _signature(_cols(_py(list(features), nyxus.ImageQuality))) == UNCHANGED_IMQ[features]


@pytest.mark.parametrize("features", list(UNCHANGED_3D))
def test_feature_selection_unchanged_3d_mechanics(features, tmp_path):
    rng = np.random.default_rng(3)
    vol = rng.integers(1, 200, (8, 16, 16)).astype(np.uint16)
    vseg = np.zeros((8, 16, 16), np.uint16)
    vseg[1:7, 3:13, 2:14] = 1
    dirs = []
    for name, a in (("int", vol), ("seg", vseg)):
        d = tmp_path / name
        d.mkdir()
        tifffile.imwrite(str(d / "v.ome.tif"), a, photometric="minisblack", metadata={"axes": "ZYX"})
        dirs.append(str(d) + os.sep)
    df = nyxus.Nyxus3D(list(features)).featurize_directory(dirs[0], dirs[1], ".*")
    assert _signature(_cols(df)) == UNCHANGED_3D[features]


# ---- the name maps ----

def _map_sources():
    """{map variable: [keys in source order]} for every std::map in featureset.cpp, with
    comments and `#if 0` blocks dropped as the compiler drops them."""
    text = feature_registry.strip_cpp((REPO / "src" / "nyx" / "featureset.cpp").read_text(encoding="utf-8"))
    maps = {}
    for m in re.finditer(r"std::map\s*<\s*std::string\s*,\s*[\w:]+\s*>\s*(\w+)\s*=", text):
        body = feature_registry._block(text, m.end())
        maps[m.group(1)] = re.findall(r'\{\s*"([^"]+)"\s*,', body)
    return maps


def test_feature_selection_name_maps_no_duplicate_mechanics():
    maps = _map_sources()
    assert {"UserFacingFeatureNames", "UserFacing_3D_featureNames", "UserFacingIMQFeatureNames",
            "UserFacing2dFeaturegroupNames", "UserFacing3dFeaturegroupNames",
            "UserFacingIMQFeaturegroupNames"} <= set(maps)
    for name, keys in maps.items():
        assert keys, name
        dup = [k for k, n in collections.Counter(keys).items() if n > 1]
        assert dup == [], "%s lists %s more than once" % (name, dup)


def test_feature_selection_every_group_expanded_mechanics():
    _, groups = feature_registry.load()
    assert groups
    assert [g.name for g in groups if not g.expanded] == []
