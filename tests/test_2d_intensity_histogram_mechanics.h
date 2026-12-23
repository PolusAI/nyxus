#pragma once

// Intensity-histogram contracts, not values. IH features are only computed when the IBSI path is on:
// features return NaN with ibsi=false, and the required predicate reports what the family needs. A
// _VAL ratio whose denominator is 0 reports the --noval substitute, and so do the robust statistics of
// a ROI whose robust window holds no pixel. Mechanics per SPEC 2, so they live here rather than in
// test_2d_intensity_histogram_regression.h, whose assertions are pinned feature values.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "../src/nyx/featureset.h"                     // FeatureSet
#include "../src/nyx/features/intensity_histogram.h"   // IntensityHistogramFeatures
#include "test_2d_intensity_histogram_common.h"        // calc_2d_intensity_histogram_row
#include "test_2d_intensity_histogram_regression.h"    // run_intensity_histogram_fixture, ih_make_settings

// 3) IBSI gate: with IBSI off the family returns the soft-NaN sentinel for all 46.
void test_2d_intensity_histogram_gate_off_returns_nan_mechanics()
{
    const double sentinel = -7777.0;
    std::vector<std::vector<double>> fv;
    run_intensity_histogram_fixture(fv, ih_make_settings(3, /*ibsi*/ false, sentinel));

    for (auto fc : IntensityHistogramFeatures::featureset)
        ASSERT_DOUBLE_EQ(fv[(int)fc][0], sentinel);
}
// 5) required(): the class is only "required" when at least one IH feature is enabled.
void test_2d_intensity_histogram_required_predicate_mechanics()
{
    FeatureSet fs;
    fs.enableAll(false);
    ASSERT_FALSE(IntensityHistogramFeatures::required(fs));
    fs.enableFeature((int)Feature2D::IH_ENTROPY_VAL);
    ASSERT_TRUE(IntensityHistogramFeatures::required(fs));
}

// The two _VAL ratios with a denominator that can be 0 in the slide's own domain: the coefficient of
// variation divides by the mean, and the quantile coefficient of dispersion by P75 + P25. On a slide
// whose stored level 1024 maps to 0, as a CT read in Hounsfield units, both reach 0, and a 0
// denominator reports the --noval substitute (-7777 in these settings). Each ROI is 4 bins over
// -40..40, bin centres -30, -10, 10 and 30, with counts whose shares are exact in binary:
//
//   mean 0    counts 2, 1, 4, 1   mean (-60 - 10 + 40 + 30) / 8 = 0, P25 -15, P75 10
//   P25 = -P75  counts 2, 1, 3, 2   mean 2.5, P25 -15, P75 15
//
// The other ratio of each ROI has a denominator away from 0, and the guard leaves it a finite
// quotient. A third ROI is symmetric about 0 on a fractional map, value = 0.1 * level - 1.3, 5 bins
// over -1.3..1.3 with counts 1, 2, 4, 2, 1: its mean and P75 + P25 are 0 up to rounding of the order
// of 1e-17, a 0 all the same.
void test_2d_intensity_histogram_zero_denominator_mechanics()
{
    const double substitute = -7777.0;
    static const unsigned int mean_zero[] = { 984, 984, 1014, 1024, 1024, 1024, 1024, 1064 };
    static const unsigned int quartiles_opposite[] = { 984, 984, 1014, 1024, 1024, 1024, 1064, 1064 };

    std::vector<std::vector<double>> fv;
    double cov = 0, qcod = 0;

    calc_2d_intensity_histogram_row (mean_zero, 8, 4, fv, 1.0, -1024.0);
    ASSERT_TRUE(read_2d_intensity_histogram_feature (fv, "IH_COEFFICIENT_OF_VARIATION_VAL", cov));
    ASSERT_TRUE(read_2d_intensity_histogram_feature (fv, "IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL", qcod));
    ASSERT_EQ(cov, substitute) << "IH_COEFFICIENT_OF_VARIATION_VAL of a ROI with mean 0";
    ASSERT_TRUE(std::isfinite (qcod) && qcod != substitute) << qcod;

    calc_2d_intensity_histogram_row (quartiles_opposite, 8, 4, fv, 1.0, -1024.0);
    ASSERT_TRUE(read_2d_intensity_histogram_feature (fv, "IH_COEFFICIENT_OF_VARIATION_VAL", cov));
    ASSERT_TRUE(read_2d_intensity_histogram_feature (fv, "IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL", qcod));
    ASSERT_EQ(qcod, substitute) << "IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL of a ROI with P25 = -P75";
    ASSERT_TRUE(std::isfinite (cov) && cov != substitute) << cov;

    static const unsigned int symmetric_fractional[] = { 0, 8, 8, 13, 13, 13, 13, 18, 18, 26 };
    calc_2d_intensity_histogram_row (symmetric_fractional, 10, 5, fv, 0.1, -1.3);
    ASSERT_TRUE(read_2d_intensity_histogram_feature (fv, "IH_COEFFICIENT_OF_VARIATION_VAL", cov));
    ASSERT_TRUE(read_2d_intensity_histogram_feature (fv, "IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL", qcod));
    EXPECT_EQ(cov, substitute) << "IH_COEFFICIENT_OF_VARIATION_VAL of a symmetric ROI on a fractional map";
    EXPECT_EQ(qcod, substitute) << "IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL of a symmetric ROI on a fractional map";

    // 2000 pixels at -0.7, -0.4, 0, 0.4 and 0.7, value = 0.1 * level - 0.7, in 5 bins with counts 499,
    // 1, 1000, 1, 499. Each quartile lies between the pixel of a one-pixel bin and the middle bin, a
    // quarter of the way from the middle: P25 -0.07 and P75 0.07. Mean and P75 + P25 are 0.
    std::vector<unsigned int> sparse_quartile_bins;
    sparse_quartile_bins.insert (sparse_quartile_bins.end(), 499, 0);
    sparse_quartile_bins.push_back (3);
    sparse_quartile_bins.insert (sparse_quartile_bins.end(), 1000, 7);
    sparse_quartile_bins.push_back (11);
    sparse_quartile_bins.insert (sparse_quartile_bins.end(), 499, 14);
    calc_2d_intensity_histogram_row (sparse_quartile_bins.data(), sparse_quartile_bins.size(), 5, fv, 0.1, -0.7);
    ASSERT_TRUE(read_2d_intensity_histogram_feature (fv, "IH_COEFFICIENT_OF_VARIATION_VAL", cov));
    ASSERT_TRUE(read_2d_intensity_histogram_feature (fv, "IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL", qcod));
    EXPECT_EQ(cov, substitute) << "IH_COEFFICIENT_OF_VARIATION_VAL with one-pixel quartile bins";
    EXPECT_EQ(qcod, substitute) << "IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL with one-pixel quartile bins";

    // A small mean that is not 0 stays a ratio, however far the map's offset is from the ROI's range.
    // 400 pixels in 256 bins of width 1 over -128..128, value = level - 4e9: the bin centres cancel in
    // pairs but for -0.5 and 1.5, so the mean is 1/400, and the coefficient of variation is
    // sqrt (sum of squared centres / 400 - mean^2) / mean.
    const unsigned int zero_level = 4000000000u;
    std::vector<unsigned int> small_mean = { zero_level - 128, zero_level + 128, zero_level - 1, zero_level + 1 };
    small_mean.insert (small_mean.end(), 198, zero_level - 5);
    small_mean.insert (small_mean.end(), 198, zero_level + 4);
    calc_2d_intensity_histogram_row (small_mean.data(), small_mean.size(), 256, fv, 1.0, -4e9);
    ASSERT_TRUE(read_2d_intensity_histogram_feature (fv, "IH_COEFFICIENT_OF_VARIATION_VAL", cov));
    const double mean = 1.0 / 400,
        mean_square = (2 * 127.5 * 127.5 + 0.5 * 0.5 + 1.5 * 1.5 + 396 * 4.5 * 4.5) / 400;
    const double expected = std::sqrt (mean_square - mean * mean) / mean;
    EXPECT_NEAR(cov, expected, 1e-9 * expected) << "IH_COEFFICIENT_OF_VARIATION_VAL of a ROI with mean 1/400";
}

// The 10th and 90th percentiles of a two-pixel ROI both lie strictly between its two pixels, so the
// robust window between them is empty and the four robust statistics are the soft-NaN sentinel. The
// rest of the family is a number, and a third pixel between the two is enough to fill the window.
void test_2d_intensity_histogram_two_pixel_robust_window_mechanics()
{
    const double sentinel = -7777.0;    // make_2d_intensity_histogram_ibsi_settings()'s SOFTNAN
    static const unsigned int two[] = { 10, 17 }, three[] = { 10, 14, 17 };
    std::vector<std::vector<double>> fv2, fv3;
    calc_2d_intensity_histogram_row (two, std::size (two), IH_TAIL_NBINS, fv2);
    calc_2d_intensity_histogram_row (three, std::size (three), IH_TAIL_NBINS, fv3);

    for (const auto& [name, code] : Nyxus::UserFacingFeatureNames)
    {
        if (name.rfind ("IH_", 0) != 0)
            continue;
        if (name.rfind ("IH_ROBUST_", 0) == 0)
            EXPECT_EQ (fv2[(int)code][0], sentinel) << name;
        else
        {
            EXPECT_TRUE (std::isfinite (fv2[(int)code][0])) << name;
            EXPECT_NE (fv2[(int)code][0], sentinel) << name;
        }
        EXPECT_TRUE (std::isfinite (fv3[(int)code][0])) << name;
        EXPECT_NE (fv3[(int)code][0], sentinel) << name;
    }
}
