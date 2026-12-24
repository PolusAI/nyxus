"""Scan the 2D radial-distribution tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_radial_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree. `--check` runs the acceptance checks against `oracle_coverage.csv`. The coverage rule and the
checks live in scanlib.py; `report_features.py` joins the scan into `report_output.csv`. This file is
the family's declaration.
"""
import sys

import scanlib

SOURCES = [
    "test_2d_radial_cellprofiler.h",
    "test_2d_radial_regression.h",
    "test_2d_radial_invariant.h",
    "test_2d_radial_mechanics.h",
]

NOTE = {
    "FRAC_AT_D": "8-bin vector, every bin asserted separately: CellProfiler's FracAtD at 8 scaled "
                 "bins.",
    "MEAN_FRAC": "8-bin vector, every bin asserted separately: CellProfiler's MeanFrac at 8 scaled "
                 "bins.",
    "RADIAL_CV": "8-bin vector, every bin asserted separately: CellProfiler's RadialCV at 8 scaled "
                 "bins.",
}

FAMILY = scanlib.Family(
    dim="2D", family="radial",
    sources=SOURCES,
    oracle_suffix={"cellprofiler": "cellprofiler"},
    notes=NOTE,
    checks=scanlib.DEFAULT_CHECKS | scanlib.IDENTITY_CHECKS,
    # assertions with no row of their kind yet, not_covered.md A.4
    unclaimed={
        "invariant": {"FRAC_AT_D", "MEAN_FRAC", "RADIAL_CV"},
    },
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
