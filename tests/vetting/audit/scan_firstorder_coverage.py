"""Scan the 2D first-order tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_firstorder_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree. `--check` runs the acceptance checks against `oracle_coverage.csv`. The coverage rule and the
checks live in scanlib.py; `report_features.py` joins the scan into `report_output.csv`. This file is
the family's declaration.
"""
import os
import sys

import scanlib

SOURCES = [
    "test_2d_firstorder_analytic.h",
    "test_2d_firstorder_ibsi.h",
    "test_2d_firstorder_matlab.h",
    "test_2d_firstorder_mirp.h",
    "test_2d_firstorder_pyradiomics.h",
    "test_2d_firstorder_regression.h",
    "test_2d_firstorder_mechanics.h",
    os.path.join("python", "test_2d_firstorder_analytic.py"),
    os.path.join("python", "test_nyxus.py"),
    os.path.join("python", "test_2d_hu_ct_small_pydicom.py"),
    os.path.join("python", "test_2d_morphology_fraclac.py"),
    os.path.join("python", "test_2d_intensity_histogram_analytic.py"),
]

PERCENTILE = "pyradiomics agrees exactly: both sides take numpy's default linear percentiles"

NOTE = {
    "COVERED_IMAGE_INTENSITY_RANGE": "the ROI range as a fraction of the slide's range, so it needs a "
                                     "slide-level fixture: 0..65535 for matlab, fractional slides on "
                                     "each load-time map for the analytic closed form",
    "ENERGY": "pyradiomics agrees exactly at the binCount=64 recipe; matlab is the vetting oracle; the "
              "analytic closed form covers grey levels above 65535",
    "ENTROPY": "the regression drift guard runs at GREYDEPTH=20 and the pyradiomics oracle at "
               "GREYDEPTH=64: two recipes asserting one feature",
    "EXCESS_KURTOSIS": "asserted against IBSI by test_2d_firstorder_kurtosis_ibsi, whose name spells "
                       "KURTOSIS",
    "INTERQUARTILE_RANGE": "the IBSI case is test_2d_firstorder_interquartile_ibsi; "
                           + PERCENTILE,
    "KURTOSIS": "PyRadiomics Kurtosis is the non-excess (+3) convention and matches KURTOSIS "
                "directly; EXCESS_KURTOSIS is the -3 one",
    "MEDIAN_ABSOLUTE_DEVIATION": "the IBSI definition, the mean deviation about the median: MIRP "
                                 "stat_medad, the IBSI phantom and the analytic closed form; MATLAB "
                                 "mad(x,1) is a different quantity",
    "MIN": "the IBSI case is test_2d_firstorder_minimum_ibsi",
    "P10": PERCENTILE,
    "P90": "IBSI documents P90 as 4-4.2 by implementation; numpy's linear rule gives exactly 4 on "
           "the phantom; " + PERCENTILE,
    "ROBUST_MEAN": "MIRP stat_mean over MIRP's own [P10, P90] window, which stat_rmad confirms; "
                   "analytic closed form",
    "ROBUST_MEAN_ABSOLUTE_DEVIATION": "asserted against pyradiomics twice on one golden, by the family "
                                      "table and by its own case; also against ibsi and the "
                                      "analytic closed form",
    "UNIFORMITY": "asserted at two recipes: matlab at GREYDEPTH=20 with IBSI off, pyradiomics at "
                  "GREYDEPTH=64",
    "VARIANCE": "the /(N-1) sample variance; PyRadiomics Variance is the /N population variance, "
                "which is VARIANCE_BIASED, so only VARIANCE_BIASED is compared with it",
    "COV": "the /(N-1) standard deviation over the mean; COV_BIASED is the IBSI /N form",
}
FAMILY = scanlib.Family(
    dim="2D", family="firstorder",
    sources=SOURCES,
    oracle_suffix={"analytic": "analytic", "ibsi": "ibsi", "matlab": "matlab",
                   "mirp": "mirp", "pyradiomics": "pyradiomics"},
    notes=NOTE,
    # not_covered.md A.4: the pydicom cases on the CT slice have no recipe
    unclaimed={"pydicom": {"INTEGRATED_INTENSITY", "MAX", "MEAN", "MIN"}},
    # the pyradiomics and matlab cases each loop a golden table keyed by feature name
    table_owner={"firstorder_2d_pyradiomics_ref_vals": "test_2d_firstorder_pyradiomics",
                 "firstorder_2d_matlab_ref_vals": "test_2d_firstorder_matlab"},
    # a row names the one case its assertion runs in, so the identity tier applies
    checks=scanlib.CORE_CHECKS | scanlib.ORACLE_FILE_CHECK | scanlib.IDENTITY_CHECKS,
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
