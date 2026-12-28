"""Mechanics of the grey level a 2D texture family gives an intensity that lies on a level edge.

MATLAB-style binning -- a positive grey depth, 64 by default -- puts intensity x of a ROI whose maximum
is max on level floor(64 x / max) + 1, capped at 64. Over a maximum of 196, 64 * 147 / 196 is exactly 48,
so intensity 147 is on the edge that opens level 49. A level computed from the rounded ratio 64 / 196
comes out 48 and moves those pixels one level down.

The reference is the same ROI with its levels, computed in integers, written into the image and no
binning. Every level 1..64 is populated, so both runs number their matrix rows alike. GLCM's matrix is
asymmetric under MATLAB-style binning and symmetric with no binning, so only its features that read
|i - j| alone, which symmetrising does not change, are compared.

Kind: *mechanics* per tests/vetting/SPEC.md 2. Each case compares two routes to one configuration
and claims no oracle of its own.
"""
import numpy as np
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")

RAM_LIMIT_LARGE_MB = 1000   # the in-RAM side, as in test_ooc_mechanics.py
RAM_LIMIT_OOC_MB = 0        # every ROI footprint is >= 0, so every ROI streams out of core
DEPTH = 64                  # the default coarse grey depth, which the binned runs leave unset

GROUPS = ["*ALL_GLCM*", "*ALL_GLRLM*", "*ALL_GLSZM*", "*ALL_GLDM*", "*ALL_GLDZM*", "*ALL_NGTDM*"]
PREFIXES = ("GLRLM_", "GLSZM_", "GLDM_", "GLDZM_", "NGTDM_", "GLCM_CONTRAST", "GLCM_DIS")

SIDE = 60


def _image(top):
    """Intensities 1..top, every one of them on many pixels."""
    y, x = np.indices((SIDE, SIDE))
    return (1 + (x * 7 + y * 13) % top).astype(np.uint32)


def _levels(inten):
    return np.minimum(DEPTH * inten.astype(np.int64) // int(inten.max()) + 1, DEPTH).astype(np.uint32)


def _row(tmp_path, name, inten, ram_limit, **kw):
    ip, mp = tmp_path / (name + "_i.ome.tif"), tmp_path / (name + "_m.ome.tif")
    tifffile.imwrite(str(ip), inten)
    tifffile.imwrite(str(mp), np.ones(inten.shape, np.uint32))
    df = nyxus.Nyxus(GROUPS, ram_limit=ram_limit, **kw).featurize_files([str(ip)], [str(mp)], False)
    assert len(df) == 1
    return df.iloc[0]


def _assert_binned_equals_prebinned(tmp_path, inten):
    levels = _levels(inten)
    assert set(np.unique(levels)) == set(range(1, DEPTH + 1))
    want = _row(tmp_path, "prebinned", levels, RAM_LIMIT_LARGE_MB, coarse_gray_depth=0)
    for side, limit in (("in RAM", RAM_LIMIT_LARGE_MB), ("out of core", RAM_LIMIT_OOC_MB)):
        got = _row(tmp_path, "binned", inten, limit)
        for prefix in PREFIXES:
            cols = [c for c in want.index if c.startswith(prefix)]
            assert cols, prefix
            bad = [(c, got[c], want[c]) for c in cols
                   if not abs(got[c] - want[c]) <= 1e-9 * max(abs(want[c]), 1.0)]
            assert not bad, "%s %s: binned run parts from the prebinned one: %r" % (side, prefix, bad[:6])


def test_2d_texture_level_on_edge_mechanics(tmp_path):
    inten = _image(196)
    assert inten.max() == 196 and (inten == 147).any()
    _assert_binned_equals_prebinned(tmp_path, inten)


# negative case: 197 is prime, so no intensity but the maximum is on an edge
def test_2d_texture_level_between_edges_mechanics(tmp_path):
    _assert_binned_equals_prebinned(tmp_path, _image(197))
