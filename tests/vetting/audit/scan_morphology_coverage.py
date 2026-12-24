"""Scan the 2D morphology tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_morphology_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree. `--check` runs the acceptance checks against `oracle_coverage.csv`. The coverage rule and the
checks live in scanlib.py; `report_features.py` joins the scan into `report_output.csv`. This file is
the family's declaration.
"""
import os
import sys

import scanlib

SOURCES = [
    "test_2d_morphology_matlab.h",
    "test_2d_morphology_skimage.h",
    "test_2d_morphology_imea.h",
    "test_2d_morphology_cellprofiler.h",
    "test_2d_morphology_fraclac.h",
    "test_2d_morphology_analytic.h",
    "test_2d_morphology_regression.h",
    "test_2d_morphology_invariant.h",
    # the contour tests assert PERIMETER and EDGE_INTEGRATED_INTENSITY on the traced borders
    "test_2d_contour_analytic.h",
    "test_2d_contour_invariant.h",
    "test_2d_contour_opencv.h",
    os.path.join("python", "test_2d_morphology_fraclac.py"),
    os.path.join("python", "test_2d_morphology_hull_invariant.py"),
    os.path.join("python", "test_2d_morphology_invariant.py"),
    # the registry names this file for PERIMETER, DIAMETER_EQUAL_PERIMETER and EDGE_MEAN_INTENSITY;
    # it asserts their values on a mask of isolated speckles, which is edge-case coverage, not vetting
    os.path.join("python", "test_nyxus.py"),
    # the config-matrix cells: the whole-slide snapshot and the out-of-core equality assertions
    # cover contour features, so the scanner has to see them or their rows read as claiming a file
    # that covers nothing
    os.path.join("python", "test_2d_morphology_regression.py"),
    os.path.join("python", "test_2d_ooc_invariant.py"),
]

NOTE = {
    "PERCENT_TOUCHING": "neighbor family convention; documented divergence from CellProfiler",
}

# The SPEC 4 token names the reference semantics and the note records the product that produced the
# pins. This family now uses licensed MATLAB rather than the former Octave surrogate.
ORACLE_NOTE = {
    "matlab": ("licensed MATLAB R2026a + Image Processing Toolbox 26.1 "
               "(gen_morphology_matlab.m); all 33 C++ pins verified; see "
               "morphology_2d_matlab_vetting_report.md"),
}


def note(feature, cov):
    parts = [NOTE[feature]] if feature in NOTE else []
    parts += [ORACLE_NOTE[o] for o in sorted(cov.oracles.get(feature, ())) if o in ORACLE_NOTE]
    return "; ".join(parts)


FAMILY = scanlib.Family(
    dim="2D", family="morphology",
    sources=SOURCES,
    oracle_suffix={"matlab": "matlab", "skimage": "skimage", "imea": "imea",
                   "cellprofiler": "cellprofiler", "fraclac": "fraclac", "analytic": "analytic",
                   "opencv": "opencv"},
    notes=note,
    # the contour tests are registered under their own family stem
    fn_prefix=r"test_2d_(?:morphology|contour)",
    scan_helpers=True,
    # test_2d_ooc_invariant.py names the six ellipse features in a local tuple and EROSIONS_2_VANISH
    # in the comprehension that builds the compared column list, then loops that list while
    # asserting, so no name reaches an assertion line. Same concession the C++ equivalence tests get.
    py_loop_tables=True,
    # assertions with no row of their kind yet, not_covered.md A.4
    unclaimed={
        "analytic": {"FRACT_DIM_BOXCOUNT", "FRACT_DIM_PERIMETER"},
        "invariant": {"ALLCHORDS_MAX", "ALLCHORDS_MAX_ANG", "ALLCHORDS_MEAN", "ALLCHORDS_MIN_ANG",
            "DIAMETER_CIRCUMSCRIBING_CIRCLE", "EROSIONS_2_VANISH", "FRACT_DIM_BOXCOUNT",
            "MAXCHORDS_MAX", "MAXCHORDS_MAX_ANG", "MAXCHORDS_MEAN", "MAXCHORDS_MIN_ANG",
            "SOLIDITY", "STAT_MARTIN_DIAM_MAX", "STAT_MARTIN_DIAM_MEAN",
            "STAT_NASSENSTEIN_DIAM_MAX", "STAT_NASSENSTEIN_DIAM_MEAN"},
        "regression": {"ALLCHORDS_MIN", "AREA_PIXELS_COUNT", "AREA_UM2", "ASPECT_RATIO", "BBOX_HEIGHT",
            "BBOX_WIDTH", "BBOX_XMIN", "BBOX_YMIN", "CENTROID_X", "CENTROID_Y",
            "DIAMETER_EQUAL_AREA", "DIAMETER_MIN_ENCLOSING_CIRCLE", "ECCENTRICITY",
            "ELONGATION", "EULER_NUMBER", "EXTENT", "MAJOR_AXIS_LENGTH", "MINOR_AXIS_LENGTH",
            "ROUNDNESS", "STAT_FERET_DIAM_MAX", "STAT_FERET_DIAM_MEAN",
            "STAT_FERET_DIAM_MEDIAN", "STAT_FERET_DIAM_MIN", "STAT_FERET_DIAM_STDDEV",
            "STAT_MARTIN_DIAM_MAX", "STAT_MARTIN_DIAM_MEAN", "STAT_MARTIN_DIAM_MEDIAN",
            "STAT_MARTIN_DIAM_MIN", "STAT_MARTIN_DIAM_STDDEV", "STAT_NASSENSTEIN_DIAM_MAX",
            "STAT_NASSENSTEIN_DIAM_MEAN", "STAT_NASSENSTEIN_DIAM_MEDIAN",
            "STAT_NASSENSTEIN_DIAM_MIN", "STAT_NASSENSTEIN_DIAM_STDDEV", "WEIGHTED_CENTROID_X",
            "WEIGHTED_CENTROID_Y"},
    },
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
