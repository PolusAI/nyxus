"""Scan the 3D NGTDM tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_ngtdm3d_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree. `--check` runs the acceptance checks against `oracle_coverage.csv`. The coverage rule and the
checks live in scanlib.py; `report_features.py` joins the scan into `report_output.csv`. This file is
the family's declaration.
"""
import os
import re
import sys

import scanlib

SOURCES = [
    "test_3d_ngtdm_pyradiomics.h",
    "test_3d_ngtdm_mirp.h",
    "test_3d_ngtdm_regression.h",
    "test_3d_ngtdm_mechanics.h",
    os.path.join("python", "test_nyxus.py"),
    os.path.join("python", "test_3d_ooc_invariant.py"),
]

NOTE = {
    "3NGTDM_COARSENESS": "the matrix the five features contract is pinned per grey level as well, "
                         "in test_3d_ngtdm_matrix_pyradiomics",
}

# recipe -> the function that asserts AT that recipe. The same five features are read at three
# PyRadiomics configurations -- two radii on one phantom, and the first radius on a phantom that does
# not fill its bounding box -- so feature, kind and oracle are identical between them and only the
# function name says which one a row records. The fourth oracle recipe is MIRP's, on a ROI that holds
# a voxel with no neighbour, where PyRadiomics does not follow IBSI. The last two hold the edge volumes
# (bench_ngtdm3d_edge_rois) to MIRP and to PyRadiomics.
RECIPE_READER = {
    "ngtdm3d.pyradiomics_binwidth1": re.compile(r"^test_3d_ngtdm_[a-z0-9]+_pyradiomics$"),
    "ngtdm3d.pyradiomics_binwidth1_r2": re.compile(r"^test_3d_ngtdm_[a-z0-9]+_r2_pyradiomics$"),
    "ngtdm3d.pyradiomics_binwidth1_ball": re.compile(r"^test_3d_ngtdm_[a-z0-9]+_ball_pyradiomics$"),
    "ngtdm3d.mirp_fbn_mixed": re.compile(r"^test_3d_ngtdm_[a-z0-9]+_mixed_mirp$"),
    "ngtdm3d.mirp_edges": re.compile(r"^test_3d_ngtdm_[a-z0-9]+_edges_mirp$"),
    "ngtdm3d.pyradiomics_edges": re.compile(r"^test_3d_ngtdm_[a-z0-9]+_edges_pyradiomics$"),
    "ngtdm3d.regression_ut_phantom": re.compile(r"^test_3d_ngtdm_[a-z0-9]+_regression$"),
}

FAMILY = scanlib.Family(
    dim="3D", family="ngtdm",
    sources=SOURCES,
    # the out-of-core case featurizes the whole group and compares every column
    group_compare=("_ooc_vs_ram_3d", "*3D_NGTDM*"),
    oracle_suffix={"pyradiomics": "pyradiomics", "mirp": "mirp"},
    notes=NOTE,
    enum_dim_prefix=True,
    other_note="asserted",
    scan_helpers=True, loop_tables=True,
    checks=scanlib.CORE_CHECKS | scanlib.IDENTITY_CHECKS,
    recipe_reader=RECIPE_READER,
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
