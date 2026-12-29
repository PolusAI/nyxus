#pragma once

#include "test_2d_ngldm_common.h"   // gtest, <string>, <vector>, ngldm_2d_phantom_slice_values
#include "test_ref_vals.h"          // ref_vals_map

// Closed-form goldens for NGLDM_GLM (grey level mean) and NGLDM_DCM (dependence count mean), the two
// features of the family neither mirp nor the IBSI reference values have a column for.
//
// The NGLDM has one entry per ROI pixel, so over a slice's N pixels
//     GLM = sum of the pixels' grey levels / N        DCM = sum of their dependence counts / N
// where the count is the pixel itself plus its 8-neighbours in the ROI at the same level. Both sums
// are integers. Each golden is that ratio, spelled out; every denominator is the slice's pixel count.
//
// Recipe ngldm.ibsi_phantom_2d: the four IBSI digital-phantom slices of test_data.h, one ROI each, in
// IBSI mode. generator=tests/vetting/oracles/gen_texture_means_analytic.py (numpy only), which counts
// the dependences from the IBSI definition and reproduces all 17 of mirp's four-slice means pinned in
// test_2d_ngldm_mirp.h from them, so these are means over the matrix mirp computes.
static const ref_vals_map<double> ngldm_2d_analytic_ref_vals
{
    {"NGLDM_GLM_z1", 59. / 20.},
    {"NGLDM_GLM_z2", 43. / 19.},
    {"NGLDM_GLM_z3", 28. / 17.},
    {"NGLDM_GLM_z4", 29. / 18.},

    {"NGLDM_DCM_z1", 62. / 20.},
    {"NGLDM_DCM_z2", 65. / 19.},
    {"NGLDM_DCM_z3", 75. / 17.},
    {"NGLDM_DCM_z4", 90. / 18.}
};

// The NGLDM has one entry per ROI pixel, those at grey level 0 included, so both means divide by the
// count of all ROI pixels. LGLCE, LDLGLE and HDLGLE divide by the squared grey level and are means over
// the pixels of nonzero level instead; a ROI with a pixel at level 0 is what tells the two counts apart.
//
// Recipe ngldm.mirp_level_zero_depth4: bench_square8_inroi_zeros_holed at GREYDEPTH=4, where 11 of the
// 53 ROI pixels are at level 0. SCOPE (SPEC 4): the matrix and the mean given the levels Nyxus bins to,
// not the binning. The generator reproduces mirp's three values at this recipe from its matrix.
static const ref_vals_map<double> ngldm_2d_analytic_level_zero_ref_vals
{
    {"NGLDM_GLM", 81. / 53.},
    {"NGLDM_DCM", 119. / 53.}
};

// SPEC 7's exact tier, an absolute 1e-9: only float summation order separates the two sides.
void assert_ngldm_feature_analytic (const Feature2D& feature_, const std::string& feature_name)
{
    std::vector<double> per_slice;
    ASSERT_NO_THROW (per_slice = ngldm_2d_phantom_slice_values (feature_));
    ASSERT_EQ (per_slice.size(), 4u);

    for (int z = 1; z <= 4; z++)
    {
        const std::string key = feature_name + "_z" + std::to_string(z);
        ASSERT_TRUE (ngldm_2d_analytic_ref_vals.count(key) > 0) << key;
        ASSERT_NEAR (per_slice[z - 1], ngldm_2d_analytic_ref_vals.at(key), 1e-9) << key;
    }
}

void assert_ngldm_level_zero_feature_analytic (const Feature2D& feature_, const std::string& feature_name)
{
    ASSERT_TRUE (ngldm_2d_analytic_level_zero_ref_vals.count(feature_name) > 0) << feature_name;
    const auto fvals = run_2d_ngldm_square8_holed (4, false);
    ASSERT_NEAR (fvals[(int)feature_][0], ngldm_2d_analytic_level_zero_ref_vals.at(feature_name), 1e-9) << feature_name;
}

void test_2d_ngldm_level_zero_glm_analytic()
{
    assert_ngldm_level_zero_feature_analytic (Nyxus::Feature2D::NGLDM_GLM, "NGLDM_GLM");
}

void test_2d_ngldm_level_zero_dcm_analytic()
{
    assert_ngldm_level_zero_feature_analytic (Nyxus::Feature2D::NGLDM_DCM, "NGLDM_DCM");
}

void test_2d_ngldm_glm_analytic()
{
    assert_ngldm_feature_analytic (Nyxus::Feature2D::NGLDM_GLM, "NGLDM_GLM");
}

void test_2d_ngldm_dcm_analytic()
{
    assert_ngldm_feature_analytic (Nyxus::Feature2D::NGLDM_DCM, "NGLDM_DCM");
}
