"""Scan the 3D GLRLM tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_glrlm3d_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree. `--check` runs the acceptance checks against `oracle_coverage.csv`. The coverage rule and the
checks live in scanlib.py; `report_features.py` joins the scan into `report_output.csv`. This file is
the family's declaration.
"""
import os
import sys

import scanlib

SOURCES = [
    "test_3d_glrlm_analytic.h",
    "test_3d_glrlm_pyradiomics.h",
    "test_3d_glrlm_regression.h",
    os.path.join("python", "test_nyxus.py"),
    os.path.join("python", "test_3d_glrlm_pyradiomics.py"),
    os.path.join("python", "test_ooc_mechanics.py"),
    os.path.join("python", "test_3d_ooc_invariant.py"),
]

NOTE = {
    "3GLRLM_RP_AVE": "registry read oracle=mirp while the base row read oracle=pyradiomics for the "
                     "same quantity; no mirp run for 3D GLRLM has ever existed in the tree",
    "3GLRLM_RE": "the family's only sum over logarithms; fast_log10 puts it 3.9e-4 from "
                 "PyRadiomics, so it is asserted at rel=5e-3 where the rest are at rel=1e-9",
    "3GLRLM_RE_AVE": "same mirp mislabel as 3GLRLM_RP_AVE, and the same log tolerance as 3GLRLM_RE",
}

FAMILY = scanlib.Family(
    dim="3D", family="glrlm",
    sources=SOURCES,
    oracle_suffix={"pyradiomics": "pyradiomics", "analytic": "analytic"},
    # the volmin case asserts the keys of its dict through a shared helper, so the table is credited
    # to the case that loops it; the family's C++ tables need no owner
    table_owner={"GLRLM_3D_VOLMIN_PYRADIOMICS": "test_3d_glrlm_volmin_pyradiomics"},
    table_dialect="python",
    notes=NOTE,
    enum_dim_prefix=True,
    # the _AVE test aliases the enum (`using F = Nyxus::Feature3D;`), so cover `F::` too
    enum_alias="GLRLM",
    other_note="asserted",
    scan_helpers=True, loop_tables=True,
    # the out-of-core cases featurize the whole group and compare every column
    group_compare=("_ooc_vs_ram_3d", "*3D_GLRLM*"),
    # it backs the glrlm3d.ooc_parity rows alone, so the oracle and regression rows need not name it
    current_exempt=("test_ooc_mechanics.py", "test_3d_ooc_invariant.py"),
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
