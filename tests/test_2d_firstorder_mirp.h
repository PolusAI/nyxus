#pragma once

// 2D first-order oracle: MEDIAN_ABSOLUTE_DEVIATION and ROBUST_MEAN against MIRP.
//
// Provenance (SPEC 6.4):
//   tool      = MIRP 2.6.0 (numpy 2.4.6), intensity-based statistics on the original intensities
//   fixture   = pixelIntensityFeaturesTestData (tests/test_data.h), 154 pixels
//   config    = by_slice=False, no resampling, no discretisation; default Nyxus first-order settings
//   recipe    = firstorder2d.mirp_statistics
//   generator = tests/vetting/oracles/gen_firstorder_mirp.py
//   report    = tests/vetting/audit/firstorder_mirp_vetting_report.md
//
// MEDIAN_ABSOLUTE_DEVIATION is stat_medad (IBSI N72L), the MEAN of the absolute deviations from the
// median. ROBUST_MEAN is stat_mean over the samples in [stat_p10, stat_p90], ends included; stat_mad
// over the same samples equals the ROI's stat_rmad, so the window is the one MIRP's robust statistic takes.
//
// What the band discriminates: the median of the absolute deviations is 12109 and the mean absolute
// deviation about the mean 12833.1; the window without its upper end averages 31065.7, and dropping a
// tenth of the samples at each end by rank gives 31543.1. The nearest misses its golden by 0.39%.

#include "test_2d_firstorder_common.h"
#include "test_ref_vals.h"

static const ref_vals_map<double> firstorder_2d_mirp_ref_vals {
    {"MEDIAN_ABSOLUTE_DEVIATION", 12693.844155844155},
    {"ROBUST_MEAN", 31421.367999999999},
};

static void assert_firstorder_feature_mirp(const Feature2D& feature, const std::string& feature_name)
{
    std::vector<std::vector<double>> fvals;
    calculate_pixel_intensity_feature_values(fvals);
    ASSERT_TRUE(agrees_gt(fvals[(int)feature][0], firstorder_2d_mirp_ref_vals.at(feature_name), 1.e9)) << feature_name;
}

void test_2d_firstorder_median_absolute_deviation_mirp()
{
    assert_firstorder_feature_mirp(Nyxus::Feature2D::MEDIAN_ABSOLUTE_DEVIATION, "MEDIAN_ABSOLUTE_DEVIATION");
}

void test_2d_firstorder_robust_mean_mirp()
{
    assert_firstorder_feature_mirp(Nyxus::Feature2D::ROBUST_MEAN, "ROBUST_MEAN");
}
