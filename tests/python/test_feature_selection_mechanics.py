"""Feature selection: which columns a list of feature and group names returns.

Names are applied left to right. A leading ``-`` removes a feature or a group, ``+`` or no prefix
adds it, for 2D, 3D and image quality names alike, and every name in the list is expanded. Each
behaviour is checked here through the Python API; test_cli_mechanics.py, the file the CLI build job
runs, checks it through the command line.

The last tests read the name maps in src/nyx/featureset.cpp: every group name has an expansion,
and no name is listed twice in a map.
"""
import collections
import hashlib
import os
import pathlib
import re
import sys

import numpy as np
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")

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


# ---- *ALL_BUT_<family>* ----

@pytest.mark.parametrize("group,prefix", [("*ALL_BUT_GLCM*", "GLCM_"), ("*ALL_BUT_GABOR*", "GABOR")])
def test_feature_selection_all_but_mechanics(group, prefix):
    """*ALL_BUT_<family>* returns the columns of *ALL* except that family's."""
    every = _cols(_py(["*ALL*"]))
    family = {c for c in every if c.startswith(prefix)}
    assert family
    assert _cols(_py([group])) == every - family


# ---- '-' on the code-0 names COV and *ALL* ----

def test_feature_selection_disable_code_zero_mechanics():
    cols = _cols(_py(["*ALL*", "-COV"]))
    assert "COV" not in cols and "MEAN" in cols
    assert _cols(_py(["MEAN", "-COV"])) == {"MEAN"}
    assert _cols(_py(["MEAN", "-*ALL*", "+MEDIAN"])) == {"MEDIAN"}


# ---- image quality names ----

def test_feature_selection_imq_disable_mechanics():
    assert _cols(_py(["FOCUS_SCORE", "-SHARPNESS"], nyxus.ImageQuality)) == {"FOCUS_SCORE"}
    cols = _cols(_py(["*ALL_IMQ*", "-SHARPNESS"], nyxus.ImageQuality))
    assert "SHARPNESS" not in cols and len(cols) == 5


@pytest.mark.parametrize("features", [["*ALL_IMQ*", "MEAN"], ["MEAN", "*ALL_IMQ*"], ["*ALL_IMQ*", "*ALL_INTENSITY*"]])
def test_feature_selection_all_imq_not_last_mechanics(features):
    """A name that is not an image quality name raises wherever it is, also after *ALL_IMQ*."""
    with pytest.raises(ValueError, match="not a valid Image Quality feature name"):
        _py(features, nyxus.ImageQuality)


# ---- the hexagonality and polygonality codes, outside ConvexHullFeature's featureset ----

def _grid():
    """A 3 x 3 grid of 8 x 8 ROIs 2 pixels apart: the middle one has 8 neighbours."""
    rng = np.random.default_rng(5)
    img = rng.integers(1, 200, (34, 34)).astype(np.uint32)
    seg = np.zeros((34, 34), np.uint32)
    for k in range(9):
        y, x = 2 + 10 * (k // 3), 2 + 10 * (k % 3)
        seg[y:y + 8, x:x + 8] = k + 1
    return img, seg


@pytest.mark.parametrize("features", [
    ["POLYGONALITY_AVE"],
    ["POLYGONALITY_AVE", "HEXAGONALITY_AVE", "HEXAGONALITY_STDDEV",
     "STAT_FERET_DIAM_MAX", "STAT_FERET_DIAM_MIN"],
])
def test_feature_selection_polygonality_alone_mechanics(features):
    """POLYGONALITY_AVE requested without the morphology group has the value it has under
    *ALL_MORPHOLOGY*: the contour it reads the perimeter from runs for it on its own. So do the
    HEXAGONALITY_* codes, requested with the Feret codes they read."""
    img, seg = _grid()
    alone = nyxus.Nyxus(features).featurize(img, seg).set_index("ROI_label")
    every = nyxus.Nyxus(["*ALL_MORPHOLOGY*"]).featurize(img, seg).set_index("ROI_label")
    assert every.loc[5, "NUM_NEIGHBORS"] == 8
    assert (every.loc[5, features] > 0).all()
    np.testing.assert_allclose(alone[features], every.loc[alone.index, features], rtol=1e-12)


# ---- refusals ----

def test_feature_selection_unknown_group_refused_mechanics():
    for features in (["*ALL_NOT_A_GROUP*"], ["*ALL*", "-*ALL_NOT_A_GROUP*"]):
        with pytest.raises(ValueError):
            _py(features)


# ---- the column set of each request ----

# (number of feature columns, first 12 hex digits of the SHA-1 of the sorted names joined by \n)
COLUMNS_2D = {
    ("*ALL*",): (750, "70754f8acd84"),
    ("*ALL_GLCM*", "*ALL_NGTDM*"): (155, "48626e975a03"),
    ("*BASIC_MORPHOLOGY*", "-AREA_PIXELS_COUNT"): (14, "047c63090d14"),
    ("MEAN", "MEDIAN", "+P10"): (3, "38dfa5a44a6a"),
    ("*ALL*", "-*ALL_GLCM*", "-GABOR"): (596, "59e6e9e63916"),
    ("*GEOMOMS*", "-*IGEOMOMS*"): (90, "c0da8685093b"),
    ("COV",): (1, "354993e788ab"),
}
COLUMNS_3D = {
    ("*3D_ALL*",): (215, "3f58761a76d4"),
    ("*3D_ALL_INTENSITY*", "-3MEAN"): (36, "545558327552"),
    ("*3D_GLCM*", "+3MEDIAN"): (61, "37638a628c43"),
}
COLUMNS_IMQ = {
    ("*ALL_IMQ*",): (6, "03f60ed23050"),
    ("FOCUS_SCORE", "SHARPNESS"): (2, "eb698e842bcd"),
}


def _signature(cols):
    names = sorted(cols)
    return len(names), hashlib.sha1("\n".join(names).encode()).hexdigest()[:12]


@pytest.mark.parametrize("features", list(COLUMNS_2D))
def test_feature_selection_columns_2d_mechanics(features):
    assert _signature(_cols(_py(list(features)))) == COLUMNS_2D[features]


@pytest.mark.parametrize("features", list(COLUMNS_IMQ))
def test_feature_selection_columns_imq_mechanics(features):
    assert _signature(_cols(_py(list(features), nyxus.ImageQuality))) == COLUMNS_IMQ[features]


@pytest.mark.parametrize("features", list(COLUMNS_3D))
def test_feature_selection_columns_3d_mechanics(features, tmp_path):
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
    assert _signature(_cols(df)) == COLUMNS_3D[features]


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
