#pragma once

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../src/nyx/featureset.h"                // UserFacingFeatureNames
#include "test_2d_intensity_histogram_common.h"   // the phantom fixture at recipe ih.ibsi_fbn
#include "test_main_nyxus.h"                      // agrees_gt
#include "test_ref_vals.h"                        // ref_vals_map

// mirp 2.6.0, recipe ih.ibsi_fbn (fixed bin number, 6 bins), IBSI digital phantom
// Generated offline by tests/vetting/oracles/gen_intensity_histogram_mirp.py (SPEC 6.4) on the
// IBSI digital phantom as tests/test_data.h stores it, at recipe ih.ibsi_fbn: fixed bin number,
// 6 bins, the whole 4-slice masked voxel set as one ROI.
//
// MIRP works entirely in the discretised domain, so these goldens vet the Nyxus _IDX family - the
// statistics over bin indices - plus the two gradient magnitudes, which carry no domain. The _VAL
// percentile features are vetted further down, against MIRP's intensity statistics of the bin-centre
// image; the rest of the _VAL family is vetted analytically in
// test_2d_intensity_histogram_analytic.h. The conventions are set out in
// tests/vetting/audit/intensity_histogram_2d_analytic_vetting_report.md.
static const ref_vals_map<double> intensity_histogram_2d_mirp_ref_vals
{
    {"IH_COEFFICIENT_OF_VARIATION_IDX", 0.81219785849173143},   // ih_cov
    {"IH_ENTROPY_IDX", 1.2656115555865246},   // ih_entropy
    {"IH_INTERQUANTILE_RANGE_IDX", 3},   // ih_iqr
    {"IH_EXCESS_KURTOSIS_IDX", -0.35462048068783414},   // ih_kurt
    {"IH_MEAN_ABSOLUTE_DEVIATION_IDX", 1.552227903579255},   // ih_mad
    {"IH_MAXIMUM_IDX", 6},   // ih_max
    {"IH_MAX_GRADIENT", 8},   // ih_max_grad
    {"IH_MAX_GRADIENT_IDX", 3},   // ih_max_grad_g
    {"IH_MEAN_IDX", 2.1486486486486487},   // ih_mean
    {"IH_MEDIAN_ABSOLUTE_DEVIATION_IDX", 1.1486486486486487},   // ih_medad
    {"IH_MEDIAN_IDX", 1},   // ih_median
    {"IH_MINIMUM_IDX", 1},   // ih_min
    {"IH_MIN_GRADIENT", -50},   // ih_min_grad
    {"IH_MIN_GRADIENT_IDX", 1},   // ih_min_grad_g
    {"IH_MODE_IDX", 1},   // ih_mode
    {"IH_P10_IDX", 1},   // ih_p10
    {"IH_P90_IDX", 4},   // ih_p90
    {"IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX", 0.59999999999999998},   // ih_qcod
    {"IH_RANGE_IDX", 5},   // ih_range
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX", 1.1138338159946539},   // ih_rmad
    {"IH_SKEWNESS_IDX", 1.0838207225574563},   // ih_skew
    {"IH_UNIFORMITY_IDX", 0.51241782322863394},   // ih_uniformity
    {"IH_VARIANCE_IDX", 3.0454711468224982},   // ih_var
};

void assert_2d_intensity_histogram_feature_mirp (const std::vector<std::vector<double>>& fvals,
                                                 const std::string& feature_name, double golden)
{
    double value = 0;
    ASSERT_TRUE (read_2d_intensity_histogram_feature (fvals, feature_name, value)) << feature_name;
    // Nyxus reproduces MIRP to double precision on every one of these; 1e-9 is ~1e6 tighter than
    // the worst measured deviation and still leaves room for a different libm
    ASSERT_TRUE (Nyxus::agrees_gt (value, golden, 1.e9)) << feature_name;
}

void test_2d_intensity_histogram_family_mirp()
{
    // Every _IDX feature the build exposes has to be pinned here. Without this a feature added to
    // the family later is vetted by nothing while this test still passes over the table it has.
    // IH_ROBUST_MEAN_IDX is the one exemption: the mean over the [P10,P90]-trimmed histogram is a
    // Nyxus feature with no counterpart in MIRP or in the IBSI reference set, and it is vetted
    // analytically instead - on this same phantom in test_2d_intensity_histogram_phantom_analytic,
    // and on the tail-trimming fixture in test_2d_intensity_histogram_dispersion_robust_analytic.
    for (const auto& [name, code] : Nyxus::UserFacingFeatureNames)
        if (name.rfind ("IH_", 0) == 0 && name.size() > 4 &&
            name.compare (name.size() - 4, 4, "_IDX") == 0 && name != "IH_ROBUST_MEAN_IDX")
            ASSERT_TRUE (intensity_histogram_2d_mirp_ref_vals.count (name))
                << name << " has no mirp golden";

    std::vector<std::vector<double>> fvals;
    calc_2d_intensity_histogram_phantom (fvals);
    for (const auto& [feature_name, golden] : intensity_histogram_2d_mirp_ref_vals)
        assert_2d_intensity_histogram_feature_mirp (fvals, feature_name, golden);
}

// mirp 2.6.0, fixed bin number, 20 bins, bench_square12_graded (test_main_nyxus.h)
// Generated offline by tests/vetting/oracles/gen_intensity_histogram_mirp.py. 14 of the 144 pixels
// sit exactly on a bin edge (5 at 127, 4 at 154, 5 at 181). IBSI's fixed bin number,
// floor(N (x - min) / (max - min)), puts each in the bin above its edge; a division by the bin width
// sends the 5 at 181 one bin low, which moves 12 of the features below (the moments, the deviations,
// the entropy, the uniformity, the IQR and QCoD) and leaves the other 11.
//
// The 10th percentile falls between two bins here: rank 0.1 * 143 = 14.3 lies between a pixel of bin
// 2 and one of bin 3, so it is 2.3 and the robust MAD leaves bin 2 out.
static const ref_vals_map<double> intensity_histogram_2d_mirp_square12_ref_vals
{
    {"IH_COEFFICIENT_OF_VARIATION_IDX", 0.56479971572288079},
    {"IH_ENTROPY_IDX", 4.2549907959578306},
    {"IH_EXCESS_KURTOSIS_IDX", -1.2809058131059701},
    {"IH_INTERQUANTILE_RANGE_IDX", 11},
    {"IH_MAXIMUM_IDX", 20},
    {"IH_MAX_GRADIENT", 4},
    {"IH_MAX_GRADIENT_IDX", 20},
    {"IH_MEAN_ABSOLUTE_DEVIATION_IDX", 5.1542245370370372},
    {"IH_MEAN_IDX", 10.395833333333334},
    {"IH_MEDIAN_ABSOLUTE_DEVIATION_IDX", 5.145833333333333},
    {"IH_MEDIAN_IDX", 11},
    {"IH_MINIMUM_IDX", 1},
    {"IH_MIN_GRADIENT", -3.5},
    {"IH_MIN_GRADIENT_IDX", 18},
    {"IH_MODE_IDX", 17},
    {"IH_P10_IDX", 2.3000000000000007},
    {"IH_P90_IDX", 18},
    {"IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX", 0.52380952380952384},
    {"IH_RANGE_IDX", 19},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX", 4.2486668127693772},
    {"IH_SKEWNESS_IDX", 0.0056536902318075708},
    {"IH_UNIFORMITY_IDX", 0.054301697530864196},
    {"IH_VARIANCE_IDX", 34.475260416666664},
};

void test_2d_intensity_histogram_bin_edges_mirp()
{
    std::vector<std::vector<double>> fvals;
    calc_2d_intensity_histogram_square12 (fvals);
    for (const auto& [feature_name, golden] : intensity_histogram_2d_mirp_square12_ref_vals)
        assert_2d_intensity_histogram_feature_mirp (fvals, feature_name, golden);
}

// mirp 2.6.0, fixed bin number, on the one-row ROIs of test_2d_intensity_histogram_common.h
// Generated offline by tests/vetting/oracles/gen_intensity_histogram_mirp.py. The gradient is
// forward at the first bin, backward at the last and central in between; each _IDX is the 1-based
// bin of the first extreme.
static const ref_vals_map<double> intensity_histogram_2d_mirp_gradient_decreasing_ref_vals
{
    {"IH_MAX_GRADIENT", -1},
    {"IH_MAX_GRADIENT_IDX", 3},
    {"IH_MIN_GRADIENT", -2},
    {"IH_MIN_GRADIENT_IDX", 1},
};
static const ref_vals_map<double> intensity_histogram_2d_mirp_gradient_increasing_ref_vals
{
    {"IH_MAX_GRADIENT", 2},
    {"IH_MAX_GRADIENT_IDX", 3},
    {"IH_MIN_GRADIENT", 1},
    {"IH_MIN_GRADIENT_IDX", 1},
};
static const ref_vals_map<double> intensity_histogram_2d_mirp_gradient_flat_ref_vals
{
    {"IH_MAX_GRADIENT", 0},
    {"IH_MAX_GRADIENT_IDX", 1},
    {"IH_MIN_GRADIENT", 0},
    {"IH_MIN_GRADIENT_IDX", 1},
};

// A gradient golden of 0 has no relative tolerance to speak of, so these compare to an absolute 1e-12.
static void assert_2d_intensity_histogram_gradients_mirp (const unsigned int* values, size_t n, int nbins,
                                                          const ref_vals_map<double>& goldens)
{
    std::vector<std::vector<double>> fvals;
    calc_2d_intensity_histogram_row (values, n, nbins, fvals);
    for (const auto& [feature_name, golden] : goldens)
    {
        double value = 0;
        ASSERT_TRUE (read_2d_intensity_histogram_feature (fvals, feature_name, value)) << feature_name;
        ASSERT_NEAR (value, golden, 1e-12) << feature_name;
    }
}

void test_2d_intensity_histogram_gradients_mirp()
{
    // never rises: the largest gradient is negative
    assert_2d_intensity_histogram_gradients_mirp (ih_gradient_decreasing_values,
        std::size (ih_gradient_decreasing_values), 3, intensity_histogram_2d_mirp_gradient_decreasing_ref_vals);
    // never falls: the smallest gradient is positive
    assert_2d_intensity_histogram_gradients_mirp (ih_gradient_increasing_values,
        std::size (ih_gradient_increasing_values), 3, intensity_histogram_2d_mirp_gradient_increasing_ref_vals);
    // flat: both extremes are 0, at the first bin
    assert_2d_intensity_histogram_gradients_mirp (ih_gradient_flat_values,
        std::size (ih_gradient_flat_values), 2, intensity_histogram_2d_mirp_gradient_flat_ref_vals);
}

// mirp 2.6.0, intensity statistics (stat_p10, stat_p90, stat_iqr, stat_qcod, stat_rmad) of the
// bin-centre image
// Generated offline by tests/vetting/oracles/gen_intensity_histogram_mirp.py. A _VAL feature is the
// statistic of the pixels' bin centres, X_min + (i - 0.5) w, so the image that holds each pixel's bin
// centre is the input MIRP's intensity statistics need to report it. The generator bins with IBSI's
// fixed bin number and checks that binning against MIRP's own: the 10th and 90th percentiles below have
// to be the centre map of the ones MIRP's intensity histogram reports from the original image.
static const ref_vals_map<double> intensity_histogram_2d_mirp_centres_phantom_ref_vals
{
    {"IH_INTERQUANTILE_RANGE_VAL", 2.5},
    {"IH_P10_VAL", 1.4166666666666667},
    {"IH_P90_VAL", 3.916666666666667},
    {"IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL", 0.46874999999999994},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL", 0.92819484666221119},
};
static const ref_vals_map<double> intensity_histogram_2d_mirp_centres_square12_ref_vals
{
    {"IH_INTERQUANTILE_RANGE_VAL", 59.399999999999991},
    {"IH_P10_VAL", 109.72},
    {"IH_P90_VAL", 194.5},
    {"IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL", 0.19285714285714284},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL", 22.942800788954639},
};

void test_2d_intensity_histogram_percentile_values_mirp()
{
    std::vector<std::vector<double>> fvals;
    calc_2d_intensity_histogram_phantom (fvals);
    for (const auto& [feature_name, golden] : intensity_histogram_2d_mirp_centres_phantom_ref_vals)
        assert_2d_intensity_histogram_feature_mirp (fvals, feature_name, golden);

    calc_2d_intensity_histogram_square12 (fvals);
    for (const auto& [feature_name, golden] : intensity_histogram_2d_mirp_centres_square12_ref_vals)
        assert_2d_intensity_histogram_feature_mirp (fvals, feature_name, golden);
}

// mirp 2.6.0, fixed bin number, 7 bins, on the mirror-image tail ROIs of
// test_2d_intensity_histogram_common.h: the _IDX values from the intensity histogram, the _VAL values
// from the intensity statistics of the bin-centre image
// Generated offline by tests/vetting/oracles/gen_intensity_histogram_mirp.py. A percentile that falls
// between two occupied bins lies between their indices, in the empty bins, at either end: the second
// ROI's P10 and P90 mirror the first's P90 and P10 (8 - x in bins), and the robust MAD is the same.
static const ref_vals_map<double> intensity_histogram_2d_mirp_low_tail_ref_vals
{
    {"IH_INTERQUANTILE_RANGE_IDX", 2},
    {"IH_INTERQUANTILE_RANGE_VAL", 2},
    {"IH_P10_IDX", 4.6000000000000014},
    {"IH_P10_VAL", 14.100000000000001},
    {"IH_P90_IDX", 7},
    {"IH_P90_VAL", 16.5},
    {"IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX", 0.16666666666666666},
    {"IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL", 0.064516129032258063},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX", 0.93278463648834009},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL", 0.93278463648834009},
};
static const ref_vals_map<double> intensity_histogram_2d_mirp_high_tail_ref_vals
{
    {"IH_INTERQUANTILE_RANGE_IDX", 2},
    {"IH_INTERQUANTILE_RANGE_VAL", 2},
    {"IH_P10_IDX", 1},
    {"IH_P10_VAL", 10.5},
    {"IH_P90_IDX", 3.4000000000000057},
    {"IH_P90_VAL", 12.900000000000006},
    {"IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX", 0.5},
    {"IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL", 0.086956521739130432},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX", 0.93278463648834009},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL", 0.93278463648834009},
};

// The same on ih_split_quartiles_values: both quartiles fall between two occupied bins, 2.5 and 5.5.
static const ref_vals_map<double> intensity_histogram_2d_mirp_split_quartiles_ref_vals
{
    {"IH_INTERQUANTILE_RANGE_IDX", 3},
    {"IH_INTERQUANTILE_RANGE_VAL", 3},
    {"IH_P10_IDX", 1},
    {"IH_P10_VAL", 10.5},
    {"IH_P90_IDX", 7},
    {"IH_P90_VAL", 16.5},
    {"IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX", 0.375},
    {"IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL", 0.1111111111111111},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX", 1.75},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL", 1.75},
};

void test_2d_intensity_histogram_percentile_tails_mirp()
{
    std::vector<std::vector<double>> fvals;
    calc_2d_intensity_histogram_row (ih_low_tail_values, std::size (ih_low_tail_values), IH_TAIL_NBINS, fvals);
    for (const auto& [feature_name, golden] : intensity_histogram_2d_mirp_low_tail_ref_vals)
        assert_2d_intensity_histogram_feature_mirp (fvals, feature_name, golden);

    calc_2d_intensity_histogram_row (ih_high_tail_values, std::size (ih_high_tail_values), IH_TAIL_NBINS, fvals);
    for (const auto& [feature_name, golden] : intensity_histogram_2d_mirp_high_tail_ref_vals)
        assert_2d_intensity_histogram_feature_mirp (fvals, feature_name, golden);

    calc_2d_intensity_histogram_row (ih_split_quartiles_values, std::size (ih_split_quartiles_values), IH_TAIL_NBINS, fvals);
    for (const auto& [feature_name, golden] : intensity_histogram_2d_mirp_split_quartiles_ref_vals)
        assert_2d_intensity_histogram_feature_mirp (fvals, feature_name, golden);
}
