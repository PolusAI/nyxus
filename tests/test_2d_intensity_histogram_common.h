#pragma once

// The fixture the 2D intensity-histogram oracle tests share. gtest is deliberately absent: this
// file builds a ROI and a settings bundle and asserts nothing - the files that include it bring
// gtest in themselves, and SPEC 6.3.1 keeps every golden table with the assertions that read it.

#include <string>
#include <vector>

#include "../src/nyx/dataset.h"                            // Dataset, SlideProps
#include "../src/nyx/feature_settings.h"                   // Fsettings, NyxSetting
#include "../src/nyx/featureset.h"                         // UserFacingFeatureNames
#include "../src/nyx/features/intensity_histogram.h"       // IntensityHistogramFeatures
#include "../src/nyx/roi_cache.h"                          // LR
#include "test_data.h"                                     // the IBSI phantom slices
#include "test_main_nyxus.h"                               // load_masked_test_roi_data

// The IBSI intensity-histogram consensus is quoted at fixed bin number with 6 bins, and both the
// published goldens and the reference tools are read at that discretisation.
static const int IH_PHANTOM_NBINS = 6;

// Recipe ih.ibsi_fbn. Kept here rather than taken from the regression header so that an oracle file
// never has to include a snapshot file to reach its fixture.
static Fsettings make_2d_intensity_histogram_ibsi_settings (int nbins = IH_PHANTOM_NBINS)
{
    Fsettings s;
    s.resize ((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::SOFTNAN].rval = -7777.0;
    s[(int)NyxSetting::GREYDEPTH].ival = nbins;
    s[(int)NyxSetting::IBSI].bval = true;
    s[(int)NyxSetting::USEGPU].bval = false;
    s[(int)NyxSetting::FPIMG_ACTIVE].bval = false;
    s[(int)NyxSetting::FPIMG_MIN].rval = 0.0;
    s[(int)NyxSetting::FPIMG_MAX].rval = 1.0;
    s[(int)NyxSetting::FPIMG_TARGET_DR].rval = 1e4;
    return s;
}

// All 4 phantom slices as ONE ROI: the intensity histogram is over the whole masked voxel set
// (74 of the 80 pixels), which is what the IBSI consensus and both reference tools are computed on.
static void make_2d_intensity_histogram_phantom (std::vector<NyxusPixel>& intensity,
                                                 std::vector<NyxusPixel>& mask)
{
    intensity.clear();
    mask.clear();
    for (auto* z : {ibsi_phantom_z1_intensity, ibsi_phantom_z2_intensity,
                    ibsi_phantom_z3_intensity, ibsi_phantom_z4_intensity})
        for (size_t i = 0; i < 20; i++)
            intensity.push_back (z[i]);
    for (auto* z : {ibsi_phantom_z1_mask, ibsi_phantom_z2_mask,
                    ibsi_phantom_z3_mask, ibsi_phantom_z4_mask})
        for (size_t i = 0; i < 20; i++)
            mask.push_back (z[i]);
}

// Computes the whole intensity-histogram feature buffer on the phantom once.
static void calc_2d_intensity_histogram_phantom (std::vector<std::vector<double>>& fvals,
                                                 int nbins = IH_PHANTOM_NBINS)
{
    std::vector<NyxusPixel> intensity, mask;
    make_2d_intensity_histogram_phantom (intensity, mask);

    Dataset ds;
    ds.dataset_props.push_back (SlideProps ("", ""));
    LR roidata (1);
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.make_nonanisotropic_aabb();

    Fsettings s = make_2d_intensity_histogram_ibsi_settings (nbins);
    IntensityHistogramFeatures f;
    f.calculate (roidata, s, ds);
    roidata.initialize_fvals();
    f.save_value (roidata.fvals);
    fvals = roidata.fvals;
}

// bench_square12_graded (test_main_nyxus.h) at 20 bins: 14 of its 144 pixels sit exactly on a bin
// edge, so it separates IBSI's fixed bin number from a division by the bin width.
static const int IH_SQUARE12_NBINS = 20;

static void calc_2d_intensity_histogram_square12 (std::vector<std::vector<double>>& fvals)
{
    std::vector<NyxusPixel> intensity, mask;
    Nyxus::make_2d_square12_graded_phantom (intensity, mask);

    Dataset ds;
    ds.dataset_props.push_back (SlideProps ("", ""));
    LR roidata (1);
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.make_nonanisotropic_aabb();

    Fsettings s = make_2d_intensity_histogram_ibsi_settings (IH_SQUARE12_NBINS);
    IntensityHistogramFeatures f;
    f.calculate (roidata, s, ds);
    roidata.initialize_fvals();
    f.save_value (roidata.fvals);
    fvals = roidata.fvals;
}

// One-row ROIs whose histograms decrease, increase and stay flat. A histogram that never rises has
// a maximum gradient of 0 or below, and one that never falls a minimum gradient of 0 or above.
// tests/vetting/oracles/gen_intensity_histogram_mirp.py feeds MIRP these same values and checks
// that these arrays still hold them.
static const unsigned int ih_gradient_decreasing_values[] = { 1, 1, 1, 1, 2, 2, 3 };   // 3 bins: 4, 2, 1
static const unsigned int ih_gradient_increasing_values[] = { 1, 2, 2, 3, 3, 3, 3 };   // 3 bins: 1, 2, 4
static const unsigned int ih_gradient_flat_values[] = { 1, 2 };                        // 2 bins: 1, 1

// Two mirror-image one-row ROIs of 30 pixels at 7 unit-wide bins over [10, 17]. In the first, 3 pixels
// sit in bin 1 and the 10th percentile falls between bins 1 and 5; in the second, 3 sit in bin 7 and
// the 90th falls between bins 3 and 7. The robust window leaves those 3 pixels out of either ROI.
// gen_intensity_histogram_mirp.py feeds MIRP these same values and checks that the arrays hold them.
static const int IH_TAIL_NBINS = 7;
static const unsigned int ih_low_tail_values[] = { 10, 10, 10, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17 };    // bin 1: 3, bin 5: 10, bin 7: 17
static const unsigned int ih_high_tail_values[] = { 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 17, 17, 17 };        // bin 1: 17, bin 3: 10, bin 7: 3

// 8 pixels at the same 7 bins over [10, 17], in bins 1, 1, 3, 4, 4, 5, 7 and 7: ranks 1.75 and 5.25 put
// the 25th percentile between bins 1 and 3 and the 75th between bins 5 and 7.
static const unsigned int ih_split_quartiles_values[] = { 10, 10, 12, 13, 13, 14, 17, 17 };

// The tail-trimming fixture: 17 px over [0,40] at 5 bins, counts {1,5,6,4,1}, so binWidth=8 and
// the [P10,P90] window is bins 2..4 - both tail bins strictly trimmed, which the phantom does not
// do at the low end. Its robust statistics are vetted analytically in
// test_2d_intensity_histogram_analytic.h.
static const NyxusPixel intensityHistogramRobustData[] = {
    {0,0,0},
    {1,0,10},{2,0,10},{3,0,10},{4,0,10},{5,0,10},
    {6,0,20},{7,0,20},{8,0,20},{9,0,20},{10,0,20},{11,0,20},
    {12,0,30},{13,0,30},{14,0,30},{15,0,30},
    {16,0,40}
};

// A one-row ROI of 'values', at 'nbins' bins. With 'map_scale' other than 1 the slide records the
// load-time map value = map_offset + map_scale * stored level, as a quantized float slide or a CT
// slope does, and the histogram is built in that domain.
static void calc_2d_intensity_histogram_row (const unsigned int* values, size_t n, int nbins,
                                             std::vector<std::vector<double>>& fvals,
                                             double map_scale = 1.0, double map_offset = 0.0)
{
    std::vector<NyxusPixel> row;
    for (size_t x = 0; x < n; x++)
        row.push_back (NyxusPixel {x, 0, values[x]});

    Dataset ds;
    ds.dataset_props.push_back (SlideProps ("", ""));
    ds.dataset_props[0].inten_scale = map_scale;
    ds.dataset_props[0].inten_offset = map_offset;
    LR roidata (1);
    roidata.slide_idx = (map_scale == 1.0 && map_offset == 0.0) ? -1 : 0;
    Nyxus::load_test_roi_data (roidata, row.data(), row.size());
    roidata.make_nonanisotropic_aabb();

    Fsettings s = make_2d_intensity_histogram_ibsi_settings (nbins);
    IntensityHistogramFeatures f;
    f.calculate (roidata, s, ds);
    roidata.initialize_fvals();
    f.save_value (roidata.fvals);
    fvals = roidata.fvals;
}

// Reads one feature out of that buffer by name. Returns false if the name is not a 2D feature, so
// a typo in a golden table fails the test instead of silently checking nothing.
static bool read_2d_intensity_histogram_feature (const std::vector<std::vector<double>>& fvals,
                                                 const std::string& feature_name, double& value)
{
    auto it_code = Nyxus::UserFacingFeatureNames.find (feature_name);
    if (it_code == Nyxus::UserFacingFeatureNames.end())
        return false;

    const auto& fv = fvals[(int) it_code->second];
    if (fv.empty())
        return false;

    value = fv[0];
    return true;
}
