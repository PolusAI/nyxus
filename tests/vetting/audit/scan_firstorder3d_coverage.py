"""Scan the 3D first-order tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_firstorder3d_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree. `--check` runs the acceptance checks against `oracle_coverage.csv`. The coverage rule and the
checks live in scanlib.py; `report_features.py` joins the scan into `report_output.csv`. This file is
the family's declaration.
"""
import os
import sys

import scanlib

SOURCES = [
    "test_3d_firstorder_analytic.h",
    "test_3d_firstorder_matlab.h",
    "test_3d_firstorder_mirp.h",
    "test_3d_firstorder_pyradiomics.h",
    "test_3d_firstorder_regression.h",
    "test_3d_firstorder_mechanics.h",
    "test_3d_firstorder_invariant.h",
    os.path.join("python", "test_3d_firstorder_analytic.py"),
]

MATLAB = "MATLAB R2026a "
MATLAB_PCTL = MATLAB + "prctile inclusive"

NOTE = {
    "3COV": MATLAB + "std/mean",
    "3COVERED_IMAGE_INTENSITY_RANGE": "Nyxus-specific slide/ROI ratio; analytic closed form on fractional "
                                      "volumes, and a snapshot on the ut phantom",
    "3ENERGY": "native PyRadiomics Energy; analytic closed form above 65535",
    "3ENTROPY": "native PyRadiomics Entropy at binCount=20",
    "3EXCESS_KURTOSIS": MATLAB + "kurtosis-3",
    "3HYPERFLATNESS": MATLAB + "sixth central moment standardized by std",
    "3HYPERSKEWNESS": MATLAB + "fifth central moment standardized by std",
    "3INTEGRATED_INTENSITY": MATLAB + "sum",
    "3INTERQUARTILE_RANGE": "three oracle recipes; PyRadiomics, MATLAB R2026a prctile "
                            "inclusive and the analytic closed form, all exact",
    "3KURTOSIS": "native kurtosis in both tools",
    "3MAX": "native maximum in both tools",
    "3MEAN": "native mean in both tools",
    "3MEAN_ABSOLUTE_DEVIATION": "native mean absolute deviation in both tools",
    "3MEDIAN": "native median in both tools",
    "3MEDIAN_ABSOLUTE_DEVIATION": "MIRP stat_medad, the IBSI mean deviation about the median; "
                                  "analytic closed form",
    "3MIN": "native minimum in both tools",
    "3MODE": MATLAB + "mode",
    "3P01": MATLAB_PCTL + ", numpy's linear ranks; analytic closed form",
    "3P10": "two native percentile oracles at separate recipes; analytic closed form",
    "3P25": MATLAB_PCTL + "; analytic closed form",
    "3P75": MATLAB_PCTL + "; analytic closed form",
    "3P90": "two native percentile oracles at separate recipes; analytic closed form",
    "3P99": MATLAB_PCTL + "; analytic closed form",
    "3QCOD": "defining ratio over MATLAB R2026a percentile built-ins; analytic closed form",
    "3RANGE": "native range in both tools",
    "3ROBUST_MEAN": "MIRP stat_mean over MIRP's own [P10, P90] window, which stat_rmad confirms; "
                    "analytic closed form",
    "3ROBUST_MEAN_ABSOLUTE_DEVIATION": "native PyRadiomics RobustMeanAbsoluteDeviation; analytic "
                                       "closed form",
    "3ROOT_MEAN_SQUARED": "native RMS in both tools; analytic closed form above 65535",
    "3SKEWNESS": "native skewness in both tools",
    "3STANDARD_DEVIATION": MATLAB + "std with N-1 normalization",
    "3STANDARD_DEVIATION_BIASED": MATLAB + "std with N normalization",
    "3STANDARD_ERROR": "defining std/sqrt(n) over MATLAB R2026a built-in",
    "3UNIFORMITY": "native PyRadiomics Uniformity at binCount=20",
    "3UNIFORMITY_PIU": "defining PIU expression over MATLAB R2026a min/max",
    "3VARIANCE": MATLAB + "var with N-1 normalization; PyRadiomics Variance is the N one, "
                 "3VARIANCE_BIASED",
    "3VARIANCE_BIASED": MATLAB + "var with N normalization; PyRadiomics Variance agrees exactly",
    "3COV_BIASED": "GNU Octave 11.3.0 std with N normalization over mean (the MATLAB R2026a definition), the IBSI coefficient of variation",
}

FAMILY = scanlib.Family(
    dim="3D", family="firstorder",
    sources=SOURCES,
    oracle_suffix={"analytic": "analytic", "matlab": "matlab", "mirp": "mirp",
                   "pyradiomics": "pyradiomics"},
    notes=NOTE,
    enum_dim_prefix=True,
    # test_3d_firstorder_matlab loops its golden table, whose entries are written `{ "3COV", ... }`
    table_owner={"firstorder_3d_matlab_ref_vals": "test_3d_firstorder_matlab"},
    # a row names the one case its assertion runs in, so the identity tier applies
    checks=scanlib.CORE_CHECKS | scanlib.ORACLE_FILE_CHECK | scanlib.IDENTITY_CHECKS,
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
