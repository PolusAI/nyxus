#pragma once

#include "test_2d_glszm_common.h"   // gtest, <string>, the fixture and the mean helper
#include "test_ref_vals.h"          // ref_vals_map

// Pinned Nyxus output on the four IBSI phantom slices in DEFAULT mode -- ibsi=false at 64 grey
// levels -- averaged. SPEC 2 regression tier: a drift guard, no oracle claim.
//
// This is a different config point from the oracle files, not a duplicate of them. In default mode
// Nyxus weights the grey-level-dependent features by raw intensity instead of by the grey-level
// index, which no reference implementation reproduces: on this same fixture GLSZM_HGLZE is 16.44 in
// IBSI mode and 1884.98 here. That is the mode a caller gets without asking for IBSI compliance, so
// it is worth a drift guard even though nothing vets it. The IBSI-mode values are vetted against
// mirp in test_2d_glszm_mirp.h and against the published consensus in test_2d_glszm_ibsi.h.
//
// GLSZM_ZE goes through Nyxus::fast_log10 here as it does in IBSI mode, so this pin records the
// approximation's output; see test_2d_glszm_mirp.h for the measurement.
//
// The pixels of the bounding box outside the mask are background, so the features that read only the
// zone partition (SAE, LAE, GLN, GLNN, SZN, SZNN, ZP, ZV) equal the mirp-vetted IBSI-mode values of
// test_2d_glszm_mirp.h. The phantom has no ROI pixel of intensity 0, so every value here is also what
// roi_zeros_as_data=true gives at this depth.
static const ref_vals_map<double> glszm_2d_regression_ref_vals
{
    {"GLSZM_SAE", 0.36330794123204835},
    {"GLSZM_LAE", 43.86666666666667},
    {"GLSZM_LGLZE", 0.003080159782502942},
    {"GLSZM_HGLZE", 1884.9785714285715},
    {"GLSZM_SALGLE", 0.00021901068993962952},
    {"GLSZM_SAHGLE", 1173.9007370795541},
    {"GLSZM_LALGLE", 0.3339502279790139},
    {"GLSZM_LAHGLE", 13179.330952380951},
    {"GLSZM_GLN", 1.4142857142857144},
    {"GLSZM_GLNN", 0.3229931972789115},
    {"GLSZM_SZN", 1.4857142857142858},
    {"GLSZM_SZNN", 0.3331972789115646},
    {"GLSZM_ZP", 0.24038957688338494},
    {"GLSZM_GLV", 446.3942403628118},
    {"GLSZM_ZV", 20.997052154195014},
    {"GLSZM_ZE", 1.9280961666788374}
};

/// @brief Pins one GLSZM feature against its recorded default-mode value on the IBSI phantom
void assert_glszm_feature_regression (const Feature2D& feature_, const std::string& feature_name)
{
    // agrees_gt's default frac_tolerance is rel=1e-3, which is the drift band these guards want:
    // the quantities are means over four slices and nothing but a real change should move them
    assert_glszm_feature_against_golden_values (feature_, feature_name, glszm_2d_regression_ref_vals,
                                                "regression ", 1000.,
                                                make_glszm2d_settings (false, 64));
}

void test_2d_glszm_sae_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_SAE, "GLSZM_SAE");
}

void test_2d_glszm_lae_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_LAE, "GLSZM_LAE");
}

void test_2d_glszm_lglze_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_LGLZE, "GLSZM_LGLZE");
}

void test_2d_glszm_hglze_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_HGLZE, "GLSZM_HGLZE");
}

void test_2d_glszm_salgle_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_SALGLE, "GLSZM_SALGLE");
}

void test_2d_glszm_sahgle_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_SAHGLE, "GLSZM_SAHGLE");
}

void test_2d_glszm_lalgle_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_LALGLE, "GLSZM_LALGLE");
}

void test_2d_glszm_lahgle_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_LAHGLE, "GLSZM_LAHGLE");
}

void test_2d_glszm_gln_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_GLN, "GLSZM_GLN");
}

void test_2d_glszm_glnn_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_GLNN, "GLSZM_GLNN");
}

void test_2d_glszm_szn_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_SZN, "GLSZM_SZN");
}

void test_2d_glszm_sznn_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_SZNN, "GLSZM_SZNN");
}

void test_2d_glszm_zp_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_ZP, "GLSZM_ZP");
}

void test_2d_glszm_glv_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_GLV, "GLSZM_GLV");
}

void test_2d_glszm_zv_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_ZV, "GLSZM_ZV");
}

void test_2d_glszm_ze_regression()
{
    assert_glszm_feature_regression (Nyxus::Feature2D::GLSZM_ZE, "GLSZM_ZE");
}
