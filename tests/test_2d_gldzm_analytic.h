#pragma once

#include "test_2d_gldzm_common.h"   // gtest, <string>, <vector>, the fixture and the mean helper
#include "test_ref_vals.h"          // ref_vals_map

// Closed-form goldens for GLDZM_GLM (grey level mean) and GLDZM_ZDM (zone distance mean), the two
// features of the family neither mirp nor the IBSI reference values have a column for.
//
// The GLDZM has one entry per zone, so over a slice's Ns zones
//     GLM = sum of the zones' grey levels / Ns        ZDM = sum of the zones' border distances / Ns
// and both sums are integers. Each golden is that ratio, spelled out; every denominator is the
// slice's zone count.
//
// Recipe gldzm.ibsi_phantom_2d: the four IBSI digital-phantom slices of test_data.h, one ROI each, in
// IBSI mode. generator=tests/vetting/oracles/gen_texture_means_analytic.py (numpy only), which builds
// the zones from the IBSI definition and reproduces all 64 of mirp's per-slice values pinned in
// test_2d_gldzm_mirp.h from them, so these are means over the matrix mirp computes. They also equal
// sqrt(HGLZE - GLV) and sqrt(LDE - ZDV) of those pins, the means inside mirp's own variances.
//
// Asserted slice by slice: a zone border distance above 1 occurs in slice 2 alone, so the other
// three ZDM values hold the distance at the ROI's edge and that one holds it inside.
static const ref_vals_map<double> gldzm_2d_analytic_ref_vals
{
    {"GLDZM_GLM_z1", 16. / 5.},
    {"GLDZM_GLM_z2", 25. / 7.},
    {"GLDZM_GLM_z3", 11. / 3.},
    {"GLDZM_GLM_z4", 11. / 3.},

    {"GLDZM_ZDM_z1", 5. / 5.},
    {"GLDZM_ZDM_z2", 9. / 7.},
    {"GLDZM_ZDM_z3", 3. / 3.},
    {"GLDZM_ZDM_z4", 3. / 3.}
};

// SPEC 7's exact tier, an absolute 1e-9: one division separates the two sides.
void assert_gldzm_feature_analytic (const Feature2D& feature_, const std::string& feature_name)
{
    std::vector<double> per_slice;
    ASSERT_NO_THROW (per_slice = gldzm_2d_phantom_slice_values (feature_));
    ASSERT_EQ (per_slice.size(), 4u);

    for (int z = 1; z <= 4; z++)
    {
        const std::string key = feature_name + "_z" + std::to_string(z);
        ASSERT_TRUE (gldzm_2d_analytic_ref_vals.count(key) > 0) << key;
        ASSERT_NEAR (per_slice[z - 1], gldzm_2d_analytic_ref_vals.at(key), 1e-9) << key;
    }
}

void test_2d_gldzm_glm_analytic()
{
    assert_gldzm_feature_analytic (Nyxus::Feature2D::GLDZM_GLM, "GLDZM_GLM");
}

void test_2d_gldzm_zdm_analytic()
{
    assert_gldzm_feature_analytic (Nyxus::Feature2D::GLDZM_ZDM, "GLDZM_ZDM");
}
