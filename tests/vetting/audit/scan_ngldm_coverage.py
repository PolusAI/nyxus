"""Scan the 2D NGLDM tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_ngldm_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree. `--check` runs the acceptance checks against `oracle_coverage.csv`. The coverage rule and the
checks live in scanlib.py; `report_features.py` joins the scan into `report_output.csv`. This file is
the family's declaration.
"""
import sys

import scanlib

SOURCES = [
    "test_2d_ngldm_analytic.h",
    "test_2d_ngldm_ibsi.h",
    "test_2d_ngldm_mechanics.h",
    "test_2d_ngldm_mirp.h",
    "test_2d_ngldm_regression.h",
]

# The 17 IBSI features are deliberately asserted twice, by test_2d_ngldm_ibsi.h and
# test_2d_ngldm_mirp.h. That is not redundancy: the IBSI consensus values are published to three
# significant figures and fix the DEFINITION (rel=1e-2), while mirp reproduces Nyxus to 2.9e-16 and
# fixes the DIGITS (rel=1e-9). Dropping either weakens the family - see
# audit/ngldm_2d_mirp_vetting_report.md.
DUAL_ORACLE = ("asserted against both oracles by design: IBSI fixes the definition at its published "
               "3-significant-figure precision, mirp fixes the digits at 2.9e-16")

NOTE = {
    "NGLDM_GLM": "no IBSI NGLDM counterpart and no mirp column; vetted against its closed form",
    "NGLDM_DCM": "no IBSI NGLDM counterpart and no mirp column; vetted against its closed form",
}

FAMILY = scanlib.Family(
    dim="2D", family="ngldm",
    sources=SOURCES,
    oracle_suffix={"mirp": "mirp", "ibsi": "ibsi", "analytic": "analytic"},
    table_owner={"ngldm_2d_mirp_negdepth_ref_vals": "test_2d_ngldm_negative_greydepth_mirp", "ngldm_2d_mirp_roi_zeros_ref_vals": "test_2d_ngldm_roi_zeros_mirp",
                 "ngldm_2d_mirp_level_zero_ref_vals": "test_2d_ngldm_level_zero_mirp",
                 "ngldm_2d_mirp_roi_zeros_level_zero_ref_vals": "test_2d_ngldm_roi_zeros_level_zero_mirp",
                 "ngldm_2d_mirp_constant_roi_ref_vals": "test_2d_ngldm_constant_roi_mirp"},
    notes=scanlib.dual_oracle_notes(NOTE, DUAL_ORACLE),
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
