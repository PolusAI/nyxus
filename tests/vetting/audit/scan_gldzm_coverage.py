"""Scan the 2D GLDZM tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_gldzm_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree. `--check` runs the acceptance checks against `oracle_coverage.csv`. The coverage rule and the
checks live in scanlib.py; `report_features.py` joins the scan into `report_output.csv`. This file is
the family's declaration.
"""
import re
import sys

import scanlib

SOURCES = [
    "test_2d_gldzm_analytic.h",
    "test_2d_gldzm_ibsi.h",
    "test_2d_gldzm_invariant.h",
    "test_2d_gldzm_mirp.h",
]

# The 14 published IBSI features are deliberately asserted twice, by test_2d_gldzm_ibsi.h and
# test_2d_gldzm_mirp.h. That is not redundancy: the IBSI consensus values are published to three
# significant figures and fix the DEFINITION (rel=1e-2), while mirp reproduces Nyxus to 1.3e-15
# absolute and fixes the DIGITS (SPEC 7 exact tier, abs=1e-9). Dropping either weakens the family -
# see audit/gldzm_2d_mirp_vetting_report.md.
DUAL_ORACLE = ("asserted against both oracles by design: IBSI fixes the definition at its published "
               "3-significant-figure precision, mirp fixes the digits at 1.3e-15 absolute")

NOTE = {
    "GLDZM_GLM": "no IBSI GLDZM counterpart and no mirp column; vetted against its closed form",
    "GLDZM_ZDM": "no IBSI GLDZM counterpart and no mirp column; vetted against its closed form",
    "GLDZM_SDLGLE": "vetted by mirp only; the IBSI file never held a published value for it",
    "GLDZM_ZDV": "vetted by mirp only; the IBSI file never held a published value for it",
}

FAMILY = scanlib.Family(
    dim="2D", family="gldzm",
    sources=SOURCES,
    oracle_suffix={"mirp": "mirp", "ibsi": "ibsi", "analytic": "analytic"},
    # the loose-box case compares every feature of the calculator's own featureset and names none
    featureset_loop=re.compile(r"for\s*\(\s*auto\s+\w+\s*:\s*GLDZMFeature::featureset\s*\)"),
    table_owner={"gldzm_2d_mirp_negdepth_ref_vals": "test_2d_gldzm_negative_greydepth_mirp",
                 "gldzm_2d_mirp_disk15_holed_ref_vals": "test_2d_gldzm_disk15_holed_mirp",
                 "gldzm_2d_mirp_roi_zeros_ref_vals": "test_2d_gldzm_roi_zeros_mirp",
                 "gldzm_2d_mirp_roi_zeros_holed_ref_vals": "test_2d_gldzm_roi_zeros_holed_mirp",
                 "gldzm_2d_mirp_constant_roi_ref_vals": "test_2d_gldzm_constant_roi_mirp"},
    notes=scanlib.dual_oracle_notes(NOTE, DUAL_ORACLE),
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
