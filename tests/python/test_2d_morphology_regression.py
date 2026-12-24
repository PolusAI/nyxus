"""Whole-slide (single-ROI) contour, edge-intensity, radius and chord behaviour, pinned.

Kind: *regression* per tests/vetting/SPEC.md 2 -- these pin CURRENT behaviour and establish no
vetting. They exist because `SINGLEROI=true` is a reachable production configuration for these
features (the Nyxus whole-slide mode) and SPEC 5.1 requires every cell of the config matrix to carry
a disposition rather than sit unmeasured. This cell is VALID-BUT-PRODUCTION-ONLY: real, reachable,
and reproduced by no external tool -- so it is a snapshot, never an oracle row. See
tests/vetting/matrix/morphology.md.

What the cell computes. `ContourFeature::calculate()` branches on `SINGLEROI` and, when it is set,
calls `buildWholeSlideContour()`, which does not trace a boundary at all: it pushes the four AABB
corner pixels, each carrying `r.aux_max` as its intensity. Every edge statistic is therefore a
statistic of four synthetic corner points at one value, and is degenerate by construction:

    EDGE_MIN == EDGE_MAX == EDGE_MEAN == the image maximum
    EDGE_STDDEV                        == 0            (four identical values)
    EDGE_INTEGRATED                    == 4 * maximum
    PERIMETER                          == the AABB perimeter, not the object's
    DIAMETER_EQUAL_PERIMETER           == that perimeter / pi

`MASS_DISPLACEMENT` is pinned here too but reaches none of the above: it is computed by
`BasicMorphologyFeatures::calculate()` from the geometric and intensity-weighted centroids, never
touches `buildWholeSlideContour()`, and at this cell it is the displacement over the whole image.
CellProfiler reproduces it (see `test_2d_morphology_wholeslide_cellprofiler.py`), so it is the one
whole-slide value that is oracle-backed rather than a snapshot; the pin here is the same number,
kept so this file's fixture and the oracle's stay tied.

That is a different quantity from the per-object edge statistics the segmented cell computes and
CellProfiler vets (test_2d_morphology_cellprofiler.h), which is why the vetted rows state their
scope as the segmented in-RAM path only. Pinning the degeneracy here is what stops a reader assuming
the CellProfiler evidence carries over to whole-slide mode, and makes any change to
`buildWholeSlideContour()` visible.

The chords (`MAXCHORDS_*`, `ALLCHORDS_*`) are pinned here too and read no contour either:
`ChordsFeature` takes them from the rotated frame. Their own test states what is open about them.
"""
import os

import numpy as np
import pytest

import nyxus

import test_data

tifffile = pytest.importorskip("tifffile")

# 64x64 image, one disk ROI, intensities 1 + x + 7y inside it -> maximum 397 at the far corner of
# the disk. The same fixture the out-of-core tests use, so the three matrix cells are measured on
# one shape and their numbers are directly comparable.
IMAGE_MAX = 397.0
SEGMENTED = {
    "PERIMETER": 131.88225099390849,
    "DIAMETER_EQUAL_PERIMETER": 41.97942430353313,
    "MASS_DISPLACEMENT": 2.7526140113386943,
    "EDGE_MEAN_INTENSITY": 257.0,
    "EDGE_STDDEV_INTENSITY": 98.12659593009853,
    "EDGE_MAX_INTENSITY": 397.0,
    "EDGE_MIN_INTENSITY": 117.0,
    "EDGE_INTEGRATED_INTENSITY": 28784.0,
}
WHOLE_SLIDE = {
    "PERIMETER": 256.0,                 # 4 * 64, the AABB walk
    "DIAMETER_EQUAL_PERIMETER": 81.48733086305042,   # = 256/pi, derived on both paths
    "MASS_DISPLACEMENT": 3.3453118163885427,
    "EDGE_MEAN_INTENSITY": 397.0,
    "EDGE_STDDEV_INTENSITY": 0.0,
    "EDGE_MAX_INTENSITY": 397.0,
    "EDGE_MIN_INTENSITY": 397.0,
    "EDGE_INTEGRATED_INTENSITY": 1588.0,  # 4 * 397
    # RoiRadiusFeature measures every image pixel against that same four-corner contour, so the
    # inradius map degenerates into a distance-to-nearest-corner map over the whole frame. The AABB
    # spans 0..64 rather than 0..63 -- the bounding-box width and height report 65 -- so the corners sit one pixel
    # outside the image, and all three values follow in closed form from that geometry.
    "ROI_RADIUS_MEAN": 24.490797504013532,
    "ROI_RADIUS_MAX": 45.254833995939045,      # = 32*sqrt(2), centre (32,32) to a corner
    "ROI_RADIUS_MEDIAN": 25.495097567963924,   # = sqrt(650)
}

FEATURES = ["*ALL_MORPHOLOGY*", "*BASIC_MORPHOLOGY*"]


def _fixture(tmp_path):
    """bench_disk64_diagonal_boundary, built by test_data.disk64_arrays() so the three modules that
    read this fixture cannot drift apart."""
    inten, _ = test_data.disk64_arrays()
    assert inten.max() == IMAGE_MAX, "fixture maximum moved; the pins below are keyed to it"
    return test_data.write_disk64_pair(tmp_path, tifffile, as_dirs=False)


def _featurize(ip, sp, single_roi):
    return nyxus.Nyxus(FEATURES).featurize_files([ip], [sp], single_roi)


def test_2d_morphology_whole_slide_edge_intensity_is_degenerate_regression(tmp_path):
    """The whole-slide cell returns corner-walk statistics, and they are pinned as such.

    Asserted as identities against the image maximum rather than only as literals, so the pins say
    WHY each value is what it is: a fix that made whole-slide mode trace the real slide boundary
    would break all of them, which is the intended signal.
    """
    ip, sp = _fixture(tmp_path)
    df = _featurize(ip, sp, True)
    got = {c: float(df[c].iloc[0]) for c in WHOLE_SLIDE}

    assert got["PERIMETER"] == pytest.approx(WHOLE_SLIDE["PERIMETER"], rel=1e-9)
    assert got["DIAMETER_EQUAL_PERIMETER"] == pytest.approx(WHOLE_SLIDE["DIAMETER_EQUAL_PERIMETER"], rel=1e-9)
    assert got["MASS_DISPLACEMENT"] == pytest.approx(WHOLE_SLIDE["MASS_DISPLACEMENT"], rel=1e-9)
    assert got["EDGE_MEAN_INTENSITY"] == pytest.approx(WHOLE_SLIDE["EDGE_MEAN_INTENSITY"], rel=1e-9)
    assert got["EDGE_STDDEV_INTENSITY"] == pytest.approx(WHOLE_SLIDE["EDGE_STDDEV_INTENSITY"], rel=1e-9)
    assert got["EDGE_MAX_INTENSITY"] == pytest.approx(WHOLE_SLIDE["EDGE_MAX_INTENSITY"], rel=1e-9)
    assert got["EDGE_MIN_INTENSITY"] == pytest.approx(WHOLE_SLIDE["EDGE_MIN_INTENSITY"], rel=1e-9)
    assert got["EDGE_INTEGRATED_INTENSITY"] == pytest.approx(WHOLE_SLIDE["EDGE_INTEGRATED_INTENSITY"], rel=1e-9)

    # the degeneracy stated as relations, not just numbers
    assert got["EDGE_MIN_INTENSITY"] == got["EDGE_MAX_INTENSITY"] == got["EDGE_MEAN_INTENSITY"]
    assert got["EDGE_MEAN_INTENSITY"] == pytest.approx(IMAGE_MAX, rel=1e-9)
    assert got["EDGE_STDDEV_INTENSITY"] == 0.0
    assert got["EDGE_INTEGRATED_INTENSITY"] == pytest.approx(4.0 * IMAGE_MAX, rel=1e-9)


def test_2d_morphology_whole_slide_differs_from_segmented_regression(tmp_path):
    """Whole-slide and segmented are different quantities, and nothing should read across.

    The CellProfiler vetting in test_2d_morphology_cellprofiler.h covers the segmented in-RAM cell.
    This asserts the two cells actually disagree, so a future reader cannot quietly treat that
    evidence as covering whole-slide mode -- and so a change that accidentally made whole-slide take
    the segmented path shows up here rather than silently widening what the vetted rows claim.
    """
    ip, sp = _fixture(tmp_path)
    seg = _featurize(ip, sp, False)
    ws = _featurize(ip, sp, True)

    assert float(seg["PERIMETER"].iloc[0]) == pytest.approx(SEGMENTED["PERIMETER"], rel=1e-9)
    assert float(seg["DIAMETER_EQUAL_PERIMETER"].iloc[0]) == pytest.approx(SEGMENTED["DIAMETER_EQUAL_PERIMETER"], rel=1e-9)
    assert float(seg["MASS_DISPLACEMENT"].iloc[0]) == pytest.approx(SEGMENTED["MASS_DISPLACEMENT"], rel=1e-9)
    assert float(seg["EDGE_MEAN_INTENSITY"].iloc[0]) == pytest.approx(SEGMENTED["EDGE_MEAN_INTENSITY"], rel=1e-9)
    assert float(seg["EDGE_STDDEV_INTENSITY"].iloc[0]) == pytest.approx(SEGMENTED["EDGE_STDDEV_INTENSITY"], rel=1e-9)
    assert float(seg["EDGE_MAX_INTENSITY"].iloc[0]) == pytest.approx(SEGMENTED["EDGE_MAX_INTENSITY"], rel=1e-9)
    assert float(seg["EDGE_MIN_INTENSITY"].iloc[0]) == pytest.approx(SEGMENTED["EDGE_MIN_INTENSITY"], rel=1e-9)
    assert float(seg["EDGE_INTEGRATED_INTENSITY"].iloc[0]) == pytest.approx(SEGMENTED["EDGE_INTEGRATED_INTENSITY"], rel=1e-9)

    same = [c for c in SEGMENTED
            if float(seg[c].iloc[0]) == pytest.approx(float(ws[c].iloc[0]), rel=1e-6)]
    # EDGE_MAX coincides here only because the disk's brightest pixel is also the image maximum,
    # which is a property of this fixture rather than of the two paths.
    assert same == ["EDGE_MAX_INTENSITY"], (
        "expected only EDGE_MAX_INTENSITY to coincide between the whole-slide and segmented cells, "
        "got %r" % (same,)
    )


def test_2d_morphology_whole_slide_roi_radius_is_corner_distance_regression(tmp_path):
    """Whole-slide ROI_RADIUS_* is a distance-to-nearest-corner map, and is pinned as one.

    `reduce_trivial_2d_wholeslide()` calls `ContourFeature::extract()` whenever ROI radius is
    requested and then `RoiRadiusFeature::extract()`, so this is production and not a config no one
    reaches. What the feature is handed at `SINGLEROI=true` is `buildWholeSlideContour()`'s four AABB
    corners, so "distance to the nearest contour pixel" becomes "distance to the nearest corner",
    over every pixel of the frame rather than over an object.

    Asserted as closed forms as well as literals, so the pins say why each value is what it is. The
    AABB spans 0..64 on this 64x64 image -- one pixel past the extent, which the bounding-box width
    and height also report as 65 -- so the centre pixel is 32*sqrt(2) from a corner and that is the
    maximum. A change that
    made whole-slide mode trace the real slide boundary breaks all three, which is the intended
    signal.
    """
    ip, sp = _fixture(tmp_path)
    df = _featurize(ip, sp, True)
    got = {c: float(df[c].iloc[0]) for c in
           ("ROI_RADIUS_MEAN", "ROI_RADIUS_MAX", "ROI_RADIUS_MEDIAN")}

    assert got["ROI_RADIUS_MEAN"] == pytest.approx(WHOLE_SLIDE["ROI_RADIUS_MEAN"], rel=1e-9)
    assert got["ROI_RADIUS_MAX"] == pytest.approx(WHOLE_SLIDE["ROI_RADIUS_MAX"], rel=1e-9)
    assert got["ROI_RADIUS_MEDIAN"] == pytest.approx(WHOLE_SLIDE["ROI_RADIUS_MEDIAN"], rel=1e-9)

    # The geometry the three values come from, tied to the fixture rather than to another feature's
    # output: the corners sit at 0 and `frame`, one pixel past the extent, so the frame centre is
    # frame/2 from a corner along each axis. (The bounding-box width and height report 65 and
    # corroborate it, but asserting them here would pin a second feature at a recipe its registry row
    # does not describe.)
    frame = float(test_data.disk64_arrays()[0].shape[0])        # 64
    assert got["ROI_RADIUS_MAX"] == pytest.approx(frame / 2.0 * np.sqrt(2.0), rel=1e-12)
    assert got["ROI_RADIUS_MEDIAN"] == pytest.approx(np.sqrt(650.0), rel=1e-12)

    # and the degeneracy itself: measured against an object, these are an order of magnitude smaller
    seg = {c: float(_featurize(ip, sp, False)[c].iloc[0])
           for c in ("ROI_RADIUS_MEAN", "ROI_RADIUS_MAX", "ROI_RADIUS_MEDIAN")}
    assert got["ROI_RADIUS_MEAN"] > 4.0 * seg["ROI_RADIUS_MEAN"]
    assert got["ROI_RADIUS_MAX"] > 2.0 * seg["ROI_RADIUS_MAX"]


# The chords of a whole slide 130 wide and 400 tall, the frame of bench_rect130x400_wide_raster.
WHOLE_SLIDE_CHORDS = {
    "MAXCHORDS_MAX": 418.0,
    "MAXCHORDS_MAX_ANG": 0.3141592653589793,
    "MAXCHORDS_MIN": 130.0,
    "MAXCHORDS_MIN_ANG": 1.5707963267948966,
    "MAXCHORDS_MEDIAN": 184.0,
    "MAXCHORDS_MEAN": 235.70000000000002,
    "MAXCHORDS_MODE": 132.0,
    "MAXCHORDS_STDDEV": 112.66769956964504,
    "ALLCHORDS_MAX": 418.0,
    "ALLCHORDS_MAX_ANG": 0.3141592653589793,
    "ALLCHORDS_MIN": 1.0,
    "ALLCHORDS_MIN_ANG": 0.3141592653589793,
    "ALLCHORDS_MEDIAN": 146.0,
    "ALLCHORDS_MEAN": 180.79382270357,
    "ALLCHORDS_MODE": 146.0,
    "ALLCHORDS_STDDEV": 109.1190795655306,
}


def test_2d_morphology_whole_slide_chords_regression(tmp_path):
    """The chords of a whole slide, pinned as they are and not endorsed.

    ChordsFeature takes the frame as one rectangular ROI. Two open questions are in these values. A frame
    200 or more pixels wide at some rotation has only every floor(width/100)-th column read, and
    the whole-slide bounding box reports 131 x 401 for this frame, one pixel more than its extent
    (#493), which moves the pixel the chords are rotated about. So ALLCHORDS_MEAN and ALLCHORDS_STDDEV
    are not those of the same rectangle as a segmented ROI, 180.79503 and 109.11807, which
    test_2d_morphology_regression.h pins. A change to either re-pins this table.

    rel=1e-6 is below the 7e-6 between the two means."""
    inten = np.arange(1, 130 * 400 + 1, dtype=np.uint32).reshape(400, 130)
    path = str(tmp_path / "slide.tif")
    tifffile.imwrite(path, inten)
    df = nyxus.Nyxus(list(WHOLE_SLIDE_CHORDS)).featurize_files([path], None, single_roi=True)
    got = {c: float(df[c].iloc[0]) for c in WHOLE_SLIDE_CHORDS}

    assert got["MAXCHORDS_MAX"] == pytest.approx(WHOLE_SLIDE_CHORDS["MAXCHORDS_MAX"], rel=1e-6)
    assert got["MAXCHORDS_MAX_ANG"] == pytest.approx(WHOLE_SLIDE_CHORDS["MAXCHORDS_MAX_ANG"], rel=1e-6)
    assert got["MAXCHORDS_MIN"] == pytest.approx(WHOLE_SLIDE_CHORDS["MAXCHORDS_MIN"], rel=1e-6)
    assert got["MAXCHORDS_MIN_ANG"] == pytest.approx(WHOLE_SLIDE_CHORDS["MAXCHORDS_MIN_ANG"], rel=1e-6)
    assert got["MAXCHORDS_MEDIAN"] == pytest.approx(WHOLE_SLIDE_CHORDS["MAXCHORDS_MEDIAN"], rel=1e-6)
    assert got["MAXCHORDS_MEAN"] == pytest.approx(WHOLE_SLIDE_CHORDS["MAXCHORDS_MEAN"], rel=1e-6)
    assert got["MAXCHORDS_MODE"] == pytest.approx(WHOLE_SLIDE_CHORDS["MAXCHORDS_MODE"], rel=1e-6)
    assert got["MAXCHORDS_STDDEV"] == pytest.approx(WHOLE_SLIDE_CHORDS["MAXCHORDS_STDDEV"], rel=1e-6)
    assert got["ALLCHORDS_MAX"] == pytest.approx(WHOLE_SLIDE_CHORDS["ALLCHORDS_MAX"], rel=1e-6)
    assert got["ALLCHORDS_MAX_ANG"] == pytest.approx(WHOLE_SLIDE_CHORDS["ALLCHORDS_MAX_ANG"], rel=1e-6)
    assert got["ALLCHORDS_MIN"] == pytest.approx(WHOLE_SLIDE_CHORDS["ALLCHORDS_MIN"], rel=1e-6)
    assert got["ALLCHORDS_MIN_ANG"] == pytest.approx(WHOLE_SLIDE_CHORDS["ALLCHORDS_MIN_ANG"], rel=1e-6)
    assert got["ALLCHORDS_MEDIAN"] == pytest.approx(WHOLE_SLIDE_CHORDS["ALLCHORDS_MEDIAN"], rel=1e-6)
    assert got["ALLCHORDS_MEAN"] == pytest.approx(WHOLE_SLIDE_CHORDS["ALLCHORDS_MEAN"], rel=1e-6)
    assert got["ALLCHORDS_MODE"] == pytest.approx(WHOLE_SLIDE_CHORDS["ALLCHORDS_MODE"], rel=1e-6)
    assert got["ALLCHORDS_STDDEV"] == pytest.approx(WHOLE_SLIDE_CHORDS["ALLCHORDS_STDDEV"], rel=1e-6)
