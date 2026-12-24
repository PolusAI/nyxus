"""Scan the 2D Gabor tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_gabor_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree. `--check` runs the acceptance checks against `oracle_coverage.csv`. The coverage rule and the
checks live in scanlib.py; `report_features.py` joins the scan into `report_output.csv`. This file is
the family's declaration.

The family is one feature, GABOR, asserted at two configurations. Both oracle cases hand a golden
table to `assert_2d_gabor_scores_skimage()`, a file-local helper that holds every assertion, so no
case names the feature itself: scanlib credits each with what the helper it calls asserts.
"""
import re
import sys

import scanlib

SKIMAGE = "test_2d_gabor_skimage.cc"
MECHANICS = "test_2d_gabor_mechanics.h"
SOURCES = [SKIMAGE, MECHANICS]

NOTE = {
    "GABOR": "two config points, both oracle-asserted on bench_dsb2018_2d. skimage supplies the "
             "KERNEL; the f0=0 member and the WND-CHARM count-ratio SCORE are analytic (skimage has "
             "no native equivalent of the score, and gabor_kernel cannot express frequency 0). No "
             "regression file exists: every pinned value carries an oracle claim. The GPU path "
             "carries no oracle claim and is guarded size-only by the mechanics case",
}


FAMILY = scanlib.Family(
    dim="2D", family="gabor",
    sources=SOURCES,
    oracle_suffix={"skimage": "skimage"},
    notes=NOTE,
    # the GPU plumbing guard is not a vetting claim, so current_test names the oracle file only
    current_exempt=(MECHANICS,),
    # each row names the case it runs in, and the case's name carries its configuration
    checks=scanlib.DEFAULT_CHECKS | scanlib.IDENTITY_CHECKS,
    recipe_reader={
        "gabor.cpp_static_defaults": re.compile(r"test_2d_gabor_cpp_static_defaults_"),
        "gabor.python_raw_defaults": re.compile(r"test_2d_gabor_python_raw_defaults_"),
    },
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
