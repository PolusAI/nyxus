#pragma once

// Closed-form (analytic) intensity-histogram assertions: oracle assertions in the SPEC 4 `analytic`
// sense, so no external tool and no tool version applies. Each expected value is either derived in
// the comment above its test or emitted by
// tests/vetting/oracles/gen_intensity_histogram_analytic.py.

#include <gtest/gtest.h>

#include <string>
#include <tuple>
#include <vector>

#include "../src/nyx/dataset.h"                       // Dataset, SlideProps
#include "../src/nyx/feature_settings.h"              // Fsettings
#include "../src/nyx/featureset.h"                    // Feature2D
#include "../src/nyx/features/intensity.h"            // PixelIntensityFeatures
#include "../src/nyx/features/intensity_histogram.h"  // IntensityHistogramFeatures
#include "../src/nyx/roi_cache.h"                     // LR
#include "test_2d_intensity_histogram_common.h"       // the IBSI phantom fixture at recipe ih.ibsi_fbn
#include "test_2d_intensity_histogram_regression.h"   // ih_make_settings, intensityHistogramTestData
#include "test_main_nyxus.h"                          // agrees_gt, load_test_roi_data
#include "test_ref_vals.h"                            // ref_vals_map

// The robust-window statistics on the tail-trimming fixture (defined in the regression header,
// which also drift-guards the percentile features it exercises). At 5 bins over [0,40] the bin
// counts are {1,5,6,4,1}, so binWidth=8 and the [P10,P90] window is bins 2..4 - 15 of the 17
// voxels, both tail bins strictly trimmed, which the phantom does not do at the low end.
// IDX is the mean of their 1-based bin indices, (2*5+3*6+4*4)/15 = 44/15; VAL is the mean of their
// bin centres, (12*5+20*6+28*4)/15 = 292/15 - the same number through the family's centre map,
// VAL = lo + (IDX - 0.5) * binWidth.
static const ref_vals_map<double> intensity_histogram_2d_analytic_robust_ref_vals
{
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX", 0.6222222222},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL", 4.977777778},
    {"IH_ROBUST_MEAN_IDX", 2.933333333},
    {"IH_ROBUST_MEAN_VAL", 19.46666667},
};

void test_2d_intensity_histogram_dispersion_robust_analytic() {
    Fsettings s = ih_make_settings(5, /*ibsi*/ true);
    Dataset ds; ds.dataset_props.push_back(SlideProps("",""));
    LR roidata(100); roidata.slide_idx = -1;
    load_test_roi_data(roidata, intensityHistogramRobustData,
                       sizeof(intensityHistogramRobustData)/sizeof(NyxusPixel));
    roidata.make_nonanisotropic_aabb();
    IntensityHistogramFeatures f; ASSERT_NO_THROW(f.calculate(roidata, s, ds));
    roidata.initialize_fvals(); f.save_value(roidata.fvals);

    for (const auto& [feature_name, golden] : intensity_histogram_2d_analytic_robust_ref_vals)
    {
        double value = 0;
        ASSERT_TRUE(read_2d_intensity_histogram_feature(roidata.fvals, feature_name, value)) << feature_name;
        ASSERT_TRUE(agrees_gt(value, golden, 1e4)) << feature_name;
    }
}

// ---------------------------------------------------------------------------------------------------
// Analytic vetting of Feature2D::HISTOGRAM -- the multi-valued (vector) per-ROI intensity
// histogram computed by PixelIntensityFeatures (src/nyx/features/intensity.cpp:
// val_HISTOGRAM = H.get_cust_frequencies(n_greybins), saved at fvals[(int)Feature2D::HISTOGRAM]
// in PixelIntensityFeatures::save_value). This is a distinct feature class/registry family from the scalar
// IntensityHistogramFeatures (IH_*) tested above; it is in PixelIntensityFeatures::featureset (so in
// *ALL_INTENSITY* and *ALL*) and NOT IBSI-gated.
//
// Binning contract, read from src/nyx/features/histogram.h (TrivialHistogram::initialize /
// get_cust_frequencies) and src/nyx/helpers/helpers.h (Nyxus::to_grayscale):
//   - N = n_cust_bins equal-width bins spanning [minVal_, maxVal_] of the ROI (bin width =
//     range / N).
//   - Bin index of intensity i = floor(N (i - min) / range)  [Nyxus::to_grayscale, through
//     Nyxus::fixed_bin_index: the product is taken first, in 64-bit integers, so a value exactly on
//     an inner bin edge lands in the bin that edge opens].
//   - The internal accumulator has N+1 slots; a value whose floored index lands exactly on N
//     (i.e. i == max, since N (max-min)/range == N) falls into that extra slot, which is then
//     folded into bin N-1 ("Fix the special last bin": bins_cust_[N-1] += bins_cust_[N]).
//     So the histogram is top-inclusive: bin N-1 covers [min + (N-1)*range/N, max].
//   - get_cust_frequencies(N) returns the raw integer bin COUNTS (not normalized frequencies /
//     probabilities), trimmed to exactly N entries (the folded N-th slot is dropped after the
//     fold-in above).
//   - For a plain (non-IBSI) run, n_greybins = STNGS_NGREYS(settings) i.e. the GREYDEPTH
//     setting (falling back to DEFAULT_NUM_HISTO_BINS=24 only when settings are entirely
//     unpopulated) -- see PixelIntensityFeatures::calculate_grey_levels.
//
// Fixture: intensityHistogramTestData = {1,1,3,5,7} (5 px), N=3 bins over [min=1,max=7]
// (range=6, binWidth=2). Bin assignment via floor((i-1)/6*3):
//   i=1 -> floor(0/6*3)=floor(0.0) = 0 -> bin0
//   i=1 -> floor(0/6*3)=floor(0.0) = 0 -> bin0
//   i=3 -> floor(2/6*3)=floor(1.0) = 1 -> bin1
//   i=5 -> floor(4/6*3)=floor(2.0) = 2 -> bin2
//   i=7 -> floor(6/6*3)=floor(3.0) = 3 -> folds into bin (N-1)=2
// Expected per-bin COUNTS: bin0=2 (the two 1's), bin1=1 (the 3), bin2=2 (the 5 and the folded 7).
//   => expected = [2, 1, 2]   (sum = 5 = population; these are raw counts, not probabilities)
void test_2d_intensity_histogram_bin_counts_analytic()
{
    using F = Nyxus::Feature2D;
    const int N = 3;
    // HISTOGRAM is not IBSI-gated; IBSI is left off here to keep the test independent of that gate.
    Fsettings s = ih_make_settings(N, /*ibsi*/ false);

    Dataset ds;
    ds.dataset_props.push_back(SlideProps("", ""));

    LR roidata(100);   // dummy label 100
    roidata.slide_idx = -1;
    load_test_roi_data(roidata, intensityHistogramTestData,
                       sizeof(intensityHistogramTestData) / sizeof(NyxusPixel));
    roidata.make_nonanisotropic_aabb();

    PixelIntensityFeatures f;
    ASSERT_NO_THROW(f.calculate(roidata, s, ds));

    roidata.initialize_fvals();
    f.save_value(roidata.fvals);

    const auto& hist = roidata.fvals[(int)F::HISTOGRAM];
    ASSERT_EQ(hist.size(), (size_t)N);

    // a plain array rather than a ref_vals_map: HISTOGRAM is multi-valued, so there is no one
    // scalar to key by feature name - the golden is the per-bin vector itself
    static const double expected[N] = { 2.0, 1.0, 2.0 };
    for (int k = 0; k < N; k++)
        ASSERT_TRUE(agrees_gt(hist[k], expected[k], 1e4)) << "bin " << k;
}
// HISTOGRAM of a one-row ROI of 'values' at 100 bins, in RAM and out of core. -> { in RAM, out of core }
static std::pair<std::vector<double>, std::vector<double>> histogram_100_both_paths (const std::vector<unsigned int>& values)
{
    std::vector<NyxusPixel> pixels;
    for (size_t k = 0; k < values.size(); k++)
        pixels.push_back ({ k, 0, values[k] });

    Dataset ds;
    LR r (100);
    load_test_roi_data (r, pixels.data(), pixels.size());
    r.make_nonanisotropic_aabb();
    Fsettings s = ih_make_settings (100, /*ibsi*/ false);

    std::vector<double> in_ram, ooc;
    {
        PixelIntensityFeatures f;
        EXPECT_NO_THROW (f.calculate (r, s, ds));
        r.initialize_fvals();
        f.save_value (r.fvals);
        in_ram = r.fvals[(int)Nyxus::Feature2D::HISTOGRAM];
    }
    {
        r.raw_pixels_NT.init (r.label, "nyxus_ut_histogram_ooc");
        for (const Pixel2& p : r.raw_pixels)
            r.raw_pixels_NT.add_pixel (p);
        PixelIntensityFeatures f;
        ImageLoader dummy;	// osized_calculate reads its pixels from the cloud, not the loader
        EXPECT_NO_THROW (f.osized_calculate (r, s, ds, dummy));
        r.initialize_fvals();
        f.save_value (r.fvals);
        ooc = r.fvals[(int)Nyxus::Feature2D::HISTOGRAM];
        r.raw_pixels_NT.clear();	// closes the cloud and removes its backing file
    }
    return { in_ram, ooc };
}

// A value exactly on an inner bin edge lands in the bin that edge opens. {10, 38, 39, 110} at 100 bins
// spans 100 units, one per bin, so 39 lies on the edge that opens bin 29 (0-based) and 38 is alone in
// bin 28; 110 folds into bin 99. The negative case {10, 38, 39, 113} spans 103 units, where no level but
// the ends lies on an edge: 38 and 39 fall in bins floor(2800 / 103) = 27 and floor(2900 / 103) = 28.
// Each ROI fills four bins with one pixel each, in RAM and out of core.
void test_2d_intensity_histogram_bin_counts_edge_analytic()
{
    for (const auto& [values, bins] : {
            std::pair (std::vector<unsigned int> { 10, 38, 39, 110 }, std::vector<int> { 0, 28, 29, 99 }),
            std::pair (std::vector<unsigned int> { 10, 38, 39, 113 }, std::vector<int> { 0, 27, 28, 99 }) })
    {
        auto [in_ram, ooc] = histogram_100_both_paths (values);
        for (const auto& [path, h] : { std::pair ("in RAM", &in_ram), std::pair ("out of core", &ooc) })
        {
            ASSERT_EQ (h->size(), 100u) << path;
            std::vector<double> expected (100, 0.0);
            for (int k : bins)
                expected[k] = 1.0;
            EXPECT_EQ (*h, expected) << path << ", top level " << values.back();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The _VAL family plus IH_ROBUST_MEAN_IDX on the IBSI phantom, at recipe ih.ibsi_fbn (fixed bin
// number, 6 bins).
//
// No external tool reports these: MIRP and PyRadiomics both stay in the discretised domain, which
// is the _IDX family (vetted in test_2d_intensity_histogram_mirp.h), and the mean over the
// [P10,P90]-trimmed histogram is a Nyxus feature neither tool nor the IBSI reference set carries.
// _VAL takes the same statistics back into the intensity domain, by one of three maps:
//
//   bin centre       MEAN, MEDIAN, MODE, ROBUST_MEAN, VARIANCE, the deviation measures and COV -
//                    the statistic over the centre of the bin each voxel falls in,
//                    c = lo + (i - 0.5) * binsize.
//   domain-invariant SKEWNESS, EXCESS_KURTOSIS, ENTROPY, UNIFORMITY - unchanged by that map, or a
//                    function of the bin counts alone, so _VAL equals _IDX and MIRP vets both.
//   intensity        MINIMUM, MAXIMUM, RANGE - the untouched voxel values.
//   domain
//
// The percentile features (P10, P90, IQR, QCoD) are NOT here: they carry no oracle and are pinned
// as drift guards in test_2d_intensity_histogram_regression.h instead.
//
// Goldens generated offline by tests/vetting/oracles/gen_intensity_histogram_analytic.py, which
// evaluates each closed form from the published definitions rather than from
// intensity_histogram.cpp. Evidence:
// tests/vetting/audit/intensity_histogram_2d_analytic_vetting_report.md.
static const ref_vals_map<double> intensity_histogram_2d_analytic_phantom_ref_vals
{
    {"IH_BIN_SIZE", 0.83333333333333337},
    {"IH_COEFFICIENT_OF_VARIATION_VAL", 0.61261603178456026},
    {"IH_ENTROPY_VAL", 1.2656115555865246},
    {"IH_EXCESS_KURTOSIS_VAL", -0.35462048068783236},
    {"IH_MAXIMUM_VAL", 6},
    {"IH_MEAN_ABSOLUTE_DEVIATION_VAL", 1.2935232529827125},
    {"IH_MEAN_VAL", 2.3738738738738738},
    {"IH_MEDIAN_ABSOLUTE_DEVIATION_VAL", 0.95720720720720731},
    {"IH_MEDIAN_VAL", 1.4166666666666667},
    {"IH_MINIMUM_VAL", 1},
    {"IH_MODE_VAL", 1.4166666666666667},
    {"IH_NUM_BINS", 6},
    {"IH_RANGE_VAL", 5},
    {"IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL", 0.92819484666221119},
    {"IH_ROBUST_MEAN_IDX", 1.7462686567164178},
    {"IH_ROBUST_MEAN_VAL", 2.0385572139303481},
    {"IH_SKEWNESS_VAL", 1.0838207225574572},
    {"IH_UNIFORMITY_VAL", 0.51241782322863394},
    {"IH_VARIANCE_VAL", 2.114910518626735},
};

// A value exactly on a bin edge belongs to the bin the edge opens. {10, 17, 24} at 100 bins spans
// [10, 24], so 17 sits on the edge between bins 49 and 50 (0-based): IBSI's fixed bin number gives
// floor(100 * 7 / 14) = 50. A division by the rounded bin width, 7 / 0.14, comes out just under 50
// in floating point and puts it in bin 49. 24 is the maximum and folds into the last bin, 99.
//   IH_MEDIAN_IDX  = bin of the second of three values, 1-based = 51
//   IH_MEDIAN_VAL  = centre of that bin = 10 + 50.5 * 0.14 = 17.07
//   IH_MEAN_IDX    = (0 + 50 + 99) / 3 + 1 = 152 / 3
//   IH_MAXIMUM_IDX = 100
static const ref_vals_map<double> intensity_histogram_2d_analytic_bin_edge_ref_vals
{
    {"IH_MAXIMUM_IDX", 100},
    {"IH_MEAN_IDX", 50.666666666666667},
    {"IH_MEDIAN_IDX", 51},
    {"IH_MEDIAN_VAL", 17.07},
};

void test_2d_intensity_histogram_bin_edge_analytic()
{
    static const unsigned int values[] = { 10, 17, 24 };
    std::vector<std::vector<double>> fvals;
    calc_2d_intensity_histogram_row (values, std::size (values), 100, fvals);

    for (const auto& [feature_name, golden] : intensity_histogram_2d_analytic_bin_edge_ref_vals)
    {
        double value = 0;
        ASSERT_TRUE (read_2d_intensity_histogram_feature (fvals, feature_name, value)) << feature_name;
        ASSERT_NEAR (value, golden, 1e-9) << feature_name;
    }
}

// The same ROI through a load-time map, value = -1000 + 0.4 * stored level (the shape of a CT
// slope and intercept): the map is increasing and affine, so every pixel keeps its bin, and 17 still
// sits on the edge that opens bin 50. In the mapped domain the edge is -993.2, which the subtraction
// of two mapped values does not reproduce exactly; the bins are taken from the stored levels.
//   IH_MEDIAN_IDX = 51, IH_MEAN_IDX = 152 / 3 as above
//   IH_MEDIAN_VAL = centre of bin 50 in the mapped domain = -996 + 50.5 * 0.056 = -993.172
static const ref_vals_map<double> intensity_histogram_2d_analytic_bin_edge_mapped_ref_vals
{
    {"IH_MEAN_IDX", 50.666666666666667},
    {"IH_MEDIAN_IDX", 51},
    {"IH_MEDIAN_VAL", -993.172},
};

void test_2d_intensity_histogram_bin_edge_mapped_analytic()
{
    static const unsigned int values[] = { 10, 17, 24 };
    std::vector<std::vector<double>> fvals;
    calc_2d_intensity_histogram_row (values, std::size (values), 100, fvals, 0.4, -1000.0);

    for (const auto& [feature_name, golden] : intensity_histogram_2d_analytic_bin_edge_mapped_ref_vals)
    {
        double value = 0;
        ASSERT_TRUE (read_2d_intensity_histogram_feature (fvals, feature_name, value)) << feature_name;
        ASSERT_NEAR (value, golden, 1e-9) << feature_name;
    }
}

// The bin of a pixel stays exact at any bin count and range. 3,179,805 bins over [1, 3615438286], a
// range of 3179805 * 1137, so every 1137th level opens a bin; the middle pixel is 2877798165 = 2531045
// * 1137 above the minimum, exactly on the edge that opens bin 2531045. N (v - min) is about 9.2e15
// there, past 2^53, where a double no longer holds every integer.
//   IH_MEDIAN_IDX = 2531045 + 1
static const ref_vals_map<double> intensity_histogram_2d_analytic_bin_edge_many_bins_ref_vals
{
    {"IH_MEDIAN_IDX", 2531046},
};

void test_2d_intensity_histogram_bin_edge_many_bins_analytic()
{
    static const unsigned int values[] = { 1, 2877798166u, 3615438286u };
    std::vector<std::vector<double>> fvals;
    calc_2d_intensity_histogram_row (values, std::size (values), 3179805, fvals);

    for (const auto& [feature_name, golden] : intensity_histogram_2d_analytic_bin_edge_many_bins_ref_vals)
    {
        double value = 0;
        ASSERT_TRUE (read_2d_intensity_histogram_feature (fvals, feature_name, value)) << feature_name;
        ASSERT_NEAR (value, golden, 1e-9) << feature_name;
    }
}

// A percentile exactly on a bin's upper edge names the next bin. 30 pixels over [2957, 57713] at 45
// bins, one each in bins 0, 1 and 2, so the cumulative share reaches 3/30 = 0.1 exactly at the top of
// bin 2 and the 10th percentile is that edge: bin 3, 1-based 4. The edge is rebuilt in floating point
// as 2957 + 3 * (54756 / 45) = 6607.4, and binning that value again lands it in bin 2; the bin is
// taken from where the percentile's walk stops.
static const ref_vals_map<double> intensity_histogram_2d_analytic_edge_percentile_ref_vals
{
    {"IH_P10_IDX", 4},
};

// The upper half's walk, from the top: a percentile exactly on a bin's lower edge belongs to that
// bin. 30 pixels over [1, 503] at 7 bins, one each in bins 4, 5 and 6 (grey levels 288, 360 and 503),
// so the share above bin 4's lower edge is 3/30 = 0.1 and the 90th percentile is that edge: bin 4,
// 1-based 5. The edge is rebuilt as 1 + 4 * (502 / 7) = 287.857..., which bins into bin 3 again.
static const ref_vals_map<double> intensity_histogram_2d_analytic_edge_percentile_upper_ref_vals
{
    {"IH_P90_IDX", 5},
};

void test_2d_intensity_histogram_edge_percentile_analytic()
{
    std::vector<unsigned int> lower { 2957, 4174, 5391 };
    lower.insert (lower.end(), 26, 30000);
    lower.push_back (57713);
    std::vector<unsigned int> upper { 1 };
    upper.insert (upper.end(), 26, 252);
    upper.insert (upper.end(), { 288, 360, 503 });

    for (const auto& [values, nbins, goldens] : {
            std::tuple (lower, 45, &intensity_histogram_2d_analytic_edge_percentile_ref_vals),
            std::tuple (upper, 7, &intensity_histogram_2d_analytic_edge_percentile_upper_ref_vals) })
    {
        std::vector<std::vector<double>> fvals;
        calc_2d_intensity_histogram_row (values.data(), values.size(), nbins, fvals);
        for (const auto& [feature_name, golden] : *goldens)
        {
            double value = 0;
            ASSERT_TRUE (read_2d_intensity_histogram_feature (fvals, feature_name, value)) << feature_name;
            ASSERT_NEAR (value, golden, 1e-9) << feature_name;
        }
    }
}

void test_2d_intensity_histogram_phantom_analytic()
{
    std::vector<std::vector<double>> fvals;
    calc_2d_intensity_histogram_phantom (fvals);

    for (const auto& [feature_name, golden] : intensity_histogram_2d_analytic_phantom_ref_vals)
    {
        double value = 0;
        ASSERT_TRUE (read_2d_intensity_histogram_feature (fvals, feature_name, value)) << feature_name;
        // the closed forms reproduce Nyxus to 7.5e-15 at worst, so 1e-9 is a wide margin over the
        // floating-point noise and far tighter than any convention difference would be
        ASSERT_TRUE (agrees_gt (value, golden, 1.e9)) << feature_name;
    }
}
