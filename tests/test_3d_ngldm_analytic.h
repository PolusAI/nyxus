#pragma once

// Closed-form goldens for 3NGLDM_GLM (grey level mean) and 3NGLDM_DCM (dependence count mean), the two
// features of the family neither MIRP nor IBSI defines.
//
// The NGLDM has one entry per ROI voxel, so over the ROI's N voxels
//     GLM = sum of the voxels' grey levels / N        DCM = sum of their dependence counts / N
// where the count is the voxel itself plus its 26-neighbours in the ROI at the same level. Both sums are
// integers. Each golden is that ratio, spelled out, over bench_ut57_3d's 274432 voxels.
//
// Generator: tests/vetting/oracles/gen_texture_means_analytic.py (numpy only). It counts the dependences
// from the IBSI definition and reproduces all 32 of MIRP's values pinned in test_3d_ngldm_mirp.h from
// them, so these are means over the matrix MIRP computes. They also equal sqrt(HGLCE - GLV) and
// sqrt(HDE - DCV) of those pins, the means inside MIRP's own variances.

// <iomanip> is for the failure message's precision; the rest arrives through the fixture header.
#include <iomanip>

#include "test_3d_ngldm_common.h"   // the fixture, <string>, gtest
#include "test_ref_vals.h"          // ref_vals_map

// Recipe ngldm3d.mirp_samelevels: GREYDEPTH=64, IBSI=false. SCOPE (SPEC 4): the matrix and the mean,
// not the discretisation. The generator reproduces Nyxus' binning to get the levels, as the MIRP
// goldens at this recipe do.
static const ref_vals_map<double> ngldm_3d_analytic_ref_vals{
		{ "3NGLDM_GLM",	11381992. / 274432. },
		{ "3NGLDM_DCM",	1399952. / 274432. }
};

// Recipe ngldm3d.mirp_ibsi_rawlevels: IBSI=true, where nothing is binned and the raw shifted intensity
// is the grey level, so the scope is not narrowed.
static const ref_vals_map<double> ngldm_3d_analytic_ibsi_ref_vals{
		{ "3NGLDM_GLM",	544286216. / 274432. },
		{ "3NGLDM_DCM",	342832. / 274432. }
};

// SPEC 7's exact tier, an absolute 1e-9: only float summation order separates the two sides.
static void assert_3d_ngldm_feature_analytic (const std::string& fname, const Nyxus::Feature3D& expecting_fcode)
{
	ASSERT_TRUE(ngldm_3d_analytic_ref_vals.count(fname) > 0) << fname;

	double actual = 0.0;
	ASSERT_NO_FATAL_FAILURE(calculate_3d_ngldm_feature_value (fname, expecting_fcode, actual));

	ASSERT_NEAR(actual, ngldm_3d_analytic_ref_vals.at(fname), 1e-9)
		<< fname << " actual=" << std::setprecision(17) << actual;
}

static void assert_3d_ngldm_feature_ibsi_analytic (const std::string& fname, const Nyxus::Feature3D& expecting_fcode)
{
	ASSERT_TRUE(ngldm_3d_analytic_ibsi_ref_vals.count(fname) > 0) << fname;

	double actual = 0.0;
	ASSERT_NO_FATAL_FAILURE(calculate_3d_ngldm_feature_value (fname, expecting_fcode, actual, true/*ibsi*/));

	ASSERT_NEAR(actual, ngldm_3d_analytic_ibsi_ref_vals.at(fname), 1e-9)
		<< fname << " actual=" << std::setprecision(17) << actual;
}

void test_3d_ngldm_glm_analytic() {
	assert_3d_ngldm_feature_analytic ("3NGLDM_GLM", Feature3D::NGLDM_GLM);
}

void test_3d_ngldm_dcm_analytic() {
	assert_3d_ngldm_feature_analytic ("3NGLDM_DCM", Feature3D::NGLDM_DCM);
}

void test_3d_ngldm_glm_ibsi_analytic() {
	assert_3d_ngldm_feature_ibsi_analytic ("3NGLDM_GLM", Feature3D::NGLDM_GLM);
}

void test_3d_ngldm_dcm_ibsi_analytic() {
	assert_3d_ngldm_feature_ibsi_analytic ("3NGLDM_DCM", Feature3D::NGLDM_DCM);
}
