#pragma once

#include "test_2d_ngtdm_common.h"   // gtest, <string>, the fixture and the mean helper
#include "test_ref_vals.h"          // ref_vals_map

// Pinned Nyxus output on the four IBSI phantom slices in DEFAULT mode -- ibsi=false with
// NGTDMFeature::n_levels set to 100 -- averaged. SPEC 2 regression tier: a drift guard, no oracle
// claim.
//
// This is a different config point from the oracle files, not a duplicate of them. In default mode
// Nyxus bins the intensities to a fixed grey count instead of using the phantom's own levels, and no
// reference implementation reproduces that: on this same fixture NGTDM_CONTRAST is 0.925 in IBSI
// mode and 4256.76 here. That is the mode a caller gets without asking for IBSI compliance, so it is
// worth a drift guard even though nothing vets it. The IBSI-mode values are vetted against mirp in
// test_2d_ngtdm_mirp.h and against the published consensus in test_2d_ngtdm_ibsi.h.
//
// The 100 matters and is passed explicitly rather than assigned to the static and left: these values
// exist only at that grey count, and every NGTDM feature reads the binned levels.
//
// The pixels of the bounding box outside the mask are background, as pixels and as neighbours. The
// phantom has no ROI pixel of intensity 0, so every value here is also what roi_zeros_as_data=true
// gives at this depth, through the mask instead of the intensities.
static const ref_vals_map<double> ngtdm_2d_regression_ref_vals
{
    {"NGTDM_COARSENESS", 0.007239502212959013},
    {"NGTDM_CONTRAST", 4256.763886632305},
    {"NGTDM_BUSYNESS", 2.919083844399008},
    {"NGTDM_COMPLEXITY", 2876.1417223319404},
    {"NGTDM_STRENGTH", 47.734858544104156}
};

// the grey count these pins were recorded at; see the table comment
static const int ngtdm_2d_regression_n_levels = 100;

void assert_ngtdm_feature_regression (const Feature2D& feature_, const std::string& feature_name)
{
    // agrees_gt's default frac_tolerance is rel=1e-3, which is the drift band these guards want:
    // the quantities are means over four slices and nothing but a real change should move them
    assert_ngtdm_feature_against_golden_values (feature_, feature_name, ngtdm_2d_regression_ref_vals,
                                                "regression ", 1000.,
                                                make_ngtdm2d_settings (false),
                                                ngtdm_2d_regression_n_levels);
}

void test_2d_ngtdm_coarseness_regression()
{
    assert_ngtdm_feature_regression (Nyxus::Feature2D::NGTDM_COARSENESS, "NGTDM_COARSENESS");
}

void test_2d_ngtdm_contrast_regression()
{
    assert_ngtdm_feature_regression (Nyxus::Feature2D::NGTDM_CONTRAST, "NGTDM_CONTRAST");
}

void test_2d_ngtdm_busyness_regression()
{
    assert_ngtdm_feature_regression (Nyxus::Feature2D::NGTDM_BUSYNESS, "NGTDM_BUSYNESS");
}

void test_2d_ngtdm_complexity_regression()
{
    assert_ngtdm_feature_regression (Nyxus::Feature2D::NGTDM_COMPLEXITY, "NGTDM_COMPLEXITY");
}

void test_2d_ngtdm_strength_regression()
{
    assert_ngtdm_feature_regression (Nyxus::Feature2D::NGTDM_STRENGTH, "NGTDM_STRENGTH");
}
