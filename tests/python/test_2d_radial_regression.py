"""Whole-slide (single-ROI) radial distribution through the file pipeline, pinned.

Kind: *regression* per tests/vetting/SPEC.md 2 -- this pins CURRENT behaviour and establishes no
vetting. `SINGLEROI=true` is a reachable production configuration for the radial features (the
Nyxus whole-slide mode), and this is the one test that runs it end to end, through
`featurize_files(..., single_roi=True)`.

What the cell computes. The ROI is the whole 20 x 20 slide and the background begins outside it. The
4 middle pixels are 10 from it, and the smallest (y, x) of them, (9, 9), is the centre. The counts are
those of the rings of dc / (dc + de + 0.001) around it, dc being the length of the shortest path of
straight and diagonal steps and de the distance to the background.
"""
import os

import numpy as np
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")

SIDE = 20
# FRAC_AT_D_0 .. FRAC_AT_D_7 on the uniform 20 x 20 slide: pixels per ring over the 400 of the slide
WHOLE_SLIDE_COUNTS = [6, 16, 26, 45, 56, 75, 100, 76]


def test_2d_radial_wholeslide_uniform_regression(tmp_path):
    """FRAC_AT_D of a uniform whole slide, pinned as pixel counts out of the slide's 400."""
    image = np.full((SIDE, SIDE), 100, np.uint32)
    ip, sp = os.path.join(tmp_path, "int.tif"), os.path.join(tmp_path, "seg.tif")
    tifffile.imwrite(ip, image)
    tifffile.imwrite(sp, np.ones((SIDE, SIDE), np.uint32))

    df = nyxus.Nyxus(["FRAC_AT_D"]).featurize_files([ip], [sp], True)
    assert len(df) == 1
    got = [float(df[f"FRAC_AT_D_{i}"].iloc[0]) for i in range(len(WHOLE_SLIDE_COUNTS))]

    assert sum(WHOLE_SLIDE_COUNTS) == SIDE * SIDE
    for i, (g, n) in enumerate(zip(got, WHOLE_SLIDE_COUNTS)):
        assert g == pytest.approx(n / (SIDE * SIDE), rel=1e-9), f"FRAC_AT_D_{i}"
