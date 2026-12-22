"""The feature and group name maps, and the values of a feature requested without its group.

The first test featurizes a grid of ROIs through the Python API. The others read the name maps in
src/nyx/featureset.cpp: every group name has an expansion, and no name is listed twice in a map.

The selection rules (names applied left to right, a leading ``-`` removes a feature or a group) are
in Environment::expand_featuregroups(), which Nyxus, Nyxus3D, ImageQuality and the command line
share. test_feature_selection_mechanics.h checks them there, and test_cli_mechanics.py through the
command line.
"""
import collections
import pathlib
import re
import sys

import numpy as np
import pytest

import nyxus

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "docs" / "tools"))
import feature_registry  # noqa: E402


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
