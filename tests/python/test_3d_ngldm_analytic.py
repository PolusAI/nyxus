"""3D NGLDM grey level mean and dependence count mean against their closed form on a ROI with grey level 0.

The NGLDM has one entry per ROI voxel, those at grey level 0 included, so over the ROI's N voxels

    3NGLDM_GLM = sum of the voxels' grey levels / N     3NGLDM_DCM = sum of their dependence counts / N

LGLCE, LDLGLE and HDLGLE divide by the squared grey level and are means over the voxels of nonzero
level instead. What this discriminates: either mean dividing by that smaller count, which only a ROI
with a voxel at level 0 can show.

Recipe ngldm3d.mirp_volmin_level_zero_depth8: bench_volmin_3d at coarse_gray_depth=8, where 55 of the
560 ROI voxels are at level 0, in RAM and out of core. SCOPE (SPEC 4): the matrix and the mean given
the levels Nyxus bins to, not the binning.

Goldens: tests/vetting/oracles/gen_texture_means_analytic.py (numpy only), which builds the matrix from
the IBSI definition and reproduces the three values MIRP pins at this recipe from it.

Kind: *analytic* per tests/vetting/SPEC.md 4.
"""

import pytest

from test_data import featurize_volmin

NGLDM_3D_LEVEL_ZERO_DEPTH8_ANALYTIC = {
    "3NGLDM_GLM": 2148 / 560,
    "3NGLDM_DCM": 1828 / 560,
}


@pytest.mark.parametrize("side", ["in_ram", "out_of_core"])
def test_3d_ngldm_level_zero_depth8_analytic(tmp_path, side):
    row = featurize_volmin(["*3D_NGLDM*"], "volmin", side, tmp_path, coarse_gray_depth=8)
    for name, golden in NGLDM_3D_LEVEL_ZERO_DEPTH8_ANALYTIC.items():
        # SPEC 7's exact tier
        assert float(row[name]) == pytest.approx(golden, abs=1e-9, rel=0), "%s, %s" % (name, side)
