#pragma once

// Closed-form goldens for 3GLDZM_GLM (grey level mean) and 3GLDZM_ZDM (zone distance mean), the two
// features of the family neither MIRP nor IBSI defines.
//
// The GLDZM has one entry per zone, so over the ROI's Ns zones
//     GLM = sum of the zones' grey levels / Ns        ZDM = sum of the zones' border distances / Ns
// and both sums are integers. Each golden is that ratio, spelled out, over the compatibility phantom's
// 182 zones.
//
// Generator: tests/vetting/oracles/gen_texture_means_analytic.py (numpy only). It builds the zones from
// the IBSI definition and reproduces all 16 of MIRP's values pinned in test_3d_gldzm_mirp.h from them,
// so these are means over the matrix MIRP computes. They also equal sqrt(HGLZE - GLV) and
// sqrt(LDE - ZDV) of those pins, the means inside MIRP's own variances.
//
// Asserted at the family's two oracle config points, like the MIRP goldens. One table serves both:
// binning into 8 is the identity on this phantom's levels 1..8
// (test_3d_gldzm_radiomics_binning_is_identity_here_mechanics).
//   gldzm3d.mirp_compat_phantom             IBSI=true, no binning
//   gldzm3d.mirp_compat_phantom_radiomics   GREYDEPTH=-8, IBSI=false

// <iomanip> is for the failure message's precision; the rest arrives through the fixture header.
#include <iomanip>

#include "test_3d_gldzm_common.h"   // the compat phantom, make_gldzm3d_settings, extract_3d_gldzm
#include "test_ref_vals.h"          // ref_vals_map

static const ref_vals_map<double> gldzm_3d_analytic_ref_vals{
	{"3GLDZM_GLM",   868. / 182.},
	{"3GLDZM_ZDM",   250. / 182.},
};

// SPEC 7's exact tier, an absolute 1e-9: only float summation order separates the two sides.
void assert_3d_gldzm_feature_analytic (const Nyxus::Feature3D& expecting_fcode, const std::string& fname,
	const Fsettings& s)
{
	// the table is const and read through .at(), so check the key up front to fail by name
	ASSERT_TRUE(gldzm_3d_analytic_ref_vals.count(fname) > 0) << fname;

	auto [ipath, mpath, label] = get_3d_compat_gldzm_phantom();

	// make it find the feature code by name ... and that it's the feature we expect
	Environment e;
	int fcode = -1;
	ASSERT_TRUE(e.theFeatureSet.find_3D_FeatureByString(fname, fcode));
	ASSERT_TRUE((int)expecting_fcode == fcode);

	std::vector<std::vector<double>> fvals;
	ASSERT_NO_FATAL_FAILURE(extract_3d_gldzm(fvals, ipath, mpath, label, s));

	ASSERT_NEAR(fvals[fcode][0], gldzm_3d_analytic_ref_vals.at(fname), 1e-9)
		<< fname << " actual=" << std::setprecision(17) << fvals[fcode][0];
}

void test_3d_gldzm_glm_analytic() {
	assert_3d_gldzm_feature_analytic (Nyxus::Feature3D::GLDZM_GLM, "3GLDZM_GLM",
		make_gldzm3d_settings(64, true));
}

void test_3d_gldzm_zdm_analytic() {
	assert_3d_gldzm_feature_analytic (Nyxus::Feature3D::GLDZM_ZDM, "3GLDZM_ZDM",
		make_gldzm3d_settings(64, true));
}

void test_3d_gldzm_glm_radiomics_analytic() {
	assert_3d_gldzm_feature_analytic (Nyxus::Feature3D::GLDZM_GLM, "3GLDZM_GLM",
		make_gldzm3d_settings(-8, false));
}

void test_3d_gldzm_zdm_radiomics_analytic() {
	assert_3d_gldzm_feature_analytic (Nyxus::Feature3D::GLDZM_ZDM, "3GLDZM_ZDM",
		make_gldzm3d_settings(-8, false));
}
