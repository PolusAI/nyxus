#pragma once

// Shared fixture for the 2D NGTDM tests: the settings recipes and the IBSI-phantom scaffolding that
// turns a feature id into the four slice values, and their average, ready to compare against a
// golden.
//
// Fixtures only, no reference data (SPEC 6.3.1) -- each file keeps its own table beside the
// assertions that read it, and this header claims nothing about any of them.

// Every include below is named for the symbol this file uses directly rather than left to arrive
// transitively: gtest for the assertion macros, <string>, <unordered_map> and <vector> for the
// helpers' parameters and return types.
#include <gtest/gtest.h>
#include <string>
#include <unordered_map>
#include <vector>

#include "../src/nyx/feature_settings.h"     // Fsettings, NyxSetting
#include "../src/nyx/featureset.h"           // Feature2D
#include "../src/nyx/roi_cache.h"            // LR
#include "../src/nyx/features/ngtdm.h"       // NGTDMFeature
#include "test_data.h"                       // the IBSI phantom slices, NyxusPixel
#include "test_main_nyxus.h"                 // load_masked_test_roi_data, agrees_gt

// The two configurations the 2D NGTDM tests run on. IBSI mode is the discretisation that makes the
// published consensus values, a mirp run and a PyRadiomics run comparable; Nyxus' default mode bins
// to a fixed grey count instead and no reference reproduces it.
//
// PIXELDISTANCE is deliberately absent: NGTDM never reads it. The neighbourhood is fixed at the
// d=1 8-neighbourhood the IBSI definition uses, which is why setting a pixel distance in a NGTDM
// test would look meaningful and change nothing.
static Fsettings make_ngtdm2d_settings (bool ibsi_mode)
{
    Fsettings s;
    s.resize((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::SOFTNAN].rval = 0.0;
    s[(int)NyxSetting::TINY].rval = 0.0;
    s[(int)NyxSetting::SINGLEROI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = 128;
    s[(int)NyxSetting::PIXELSIZEUM].rval = 100;
    s[(int)NyxSetting::USEGPU].bval = false;
    s[(int)NyxSetting::VERBOSLVL].ival = 0;
    s[(int)NyxSetting::IBSI].bval = ibsi_mode;
    return s;
}

// Featurises the four IBSI digital-phantom slices one at a time, in z order. Each slice is its own
// ROI and yields its own scalar; what the IBSI "2D, averaged" aggregation publishes is their mean.
//
// n_levels is a STATIC on NGTDMFeature, shared by every test in the binary, so it is set and
// restored around the calculation rather than assigned and left. Assigning it and walking away
// makes every later non-IBSI NGTDM test depend on which tests ran before it: at 100 levels this
// fixture's NGTDM_CONTRAST is 3169.93 and at the default 0 it is 6634.50, so the leak would be
// silent and large. In IBSI mode the value is ignored entirely -- ngtdm.cpp forces the grey-binning
// info to 0 -- which the tests confirm rather than assume.
static std::vector<double> ngtdm_2d_phantom_slice_values (const Feature2D& feature_,
                                                          const Fsettings& s,
                                                          int n_levels)
{
    const int saved_n_levels = NGTDMFeature::n_levels;
    NGTDMFeature::n_levels = n_levels;

    const NyxusPixel* intensities[] = { ibsi_phantom_z1_intensity, ibsi_phantom_z2_intensity,
                                        ibsi_phantom_z3_intensity, ibsi_phantom_z4_intensity };
    const NyxusPixel* masks[] = { ibsi_phantom_z1_mask, ibsi_phantom_z2_mask,
                                  ibsi_phantom_z3_mask, ibsi_phantom_z4_mask };
    const size_t counts[] = { sizeof(ibsi_phantom_z1_mask) / sizeof(NyxusPixel),
                              sizeof(ibsi_phantom_z2_mask) / sizeof(NyxusPixel),
                              sizeof(ibsi_phantom_z3_mask) / sizeof(NyxusPixel),
                              sizeof(ibsi_phantom_z4_mask) / sizeof(NyxusPixel) };

    std::vector<double> out;
    for (int z = 0; z < 4; z++)
    {
        LR roidata;
        Nyxus::load_masked_test_roi_data (roidata, intensities[z], masks[z], counts[z]);

        NGTDMFeature f;
        f.calculate (roidata, s);

        roidata.initialize_fvals();
        f.save_value (roidata.fvals);

        out.push_back (roidata.fvals[(int)feature_][0]);
    }

    NGTDMFeature::n_levels = saved_n_levels;
    return out;
}

// The mean of slice values already computed. Callers that assert the per-slice values first pass
// their own vector in, so the mean they check is the mean of the numbers they just checked rather
// than of a second, independent run of the same four featurisations.
static double ngtdm_2d_phantom_slice_mean (const std::vector<double>& per_slice)
{
    double total = 0;
    for (double v : per_slice)
        total += v;
    return total / double (per_slice.size());
}

// bench_ngtdm2d_edge_rois: small ROIs that reach the edges of the NGTDM definitions. Each is drawn
// as rows of characters: '.' is outside the ROI, a digit is the pixel's intensity. None fills its
// bounding box and none is symmetric. tests/vetting/oracles/ngtdm_edge_rois.py parses these arrays
// out of this file, so the oracle generators and the tests read the same pixels.
//
// shape_isolated: five levels, plus one pixel of level 6 two columns away from the rest, which has
// no ROI neighbour, so its row of the matrix is empty and N_g,p is 5 while the ROI has 6 levels.
static const std::vector<std::string> ngtdm_2d_edge_roi_shape_isolated =
{
    "525....",
    "33313.6",
    "21113..",
    "42223..",
    ".5332.."
};

// shape: shape_isolated without the isolated pixel. Every pixel has a ROI neighbour, so tools that
// keep a neighbourless pixel (PyRadiomics) and tools that drop it (IBSI, MIRP) build one matrix.
static const std::vector<std::string> ngtdm_2d_edge_roi_shape =
{
    "525....",
    "33313..",
    "21113..",
    "42223..",
    ".5332.."
};

// constant: an L of one intensity. Every s_i is 0 and N_g,p is 1.
static const std::vector<std::string> ngtdm_2d_edge_roi_constant =
{
    "7777",
    "7...",
    "77.."
};

// single_active_level: a 2x2 block of level 1 and a pixel of level 2 that has no ROI neighbour. Only
// level 1 has p_i > 0, so N_g,p is 1 although the ROI has two levels.
static const std::vector<std::string> ngtdm_2d_edge_roi_single_active_level =
{
    "11..2",
    "11..."
};

// equal_weighted_levels: four pixels of level 1 and two of level 2, all with a ROI neighbour, so
// 1 * p_1 = 2 * p_2 = 2/3 and the denominator of busyness is 0 while N_g,p is 2.
static const std::vector<std::string> ngtdm_2d_edge_roi_equal_weighted_levels =
{
    "1112",
    "1..2"
};

// no_neighbours: four pixels of one level, none within reach of another. The matrix is empty.
static const std::vector<std::string> ngtdm_2d_edge_roi_no_neighbours =
{
    "1.1",
    "...",
    "1.1"
};

// Settings with no binning: the grey levels are the intensities, as in IBSI mode, but through the
// grey-depth path rather than the IBSI switch.
static Fsettings make_ngtdm2d_settings_greydepth (int greydepth)
{
    Fsettings s = make_ngtdm2d_settings (false);
    s[(int)NyxSetting::GREYDEPTH].ival = greydepth;
    return s;
}

// Featurises one edge ROI, every intensity raised by 'offset', and returns its feature vector
// (indexed by Feature2D). NGTDMFeature::n_levels is held at 0 for the call and restored, for the
// reason ngtdm_2d_phantom_slice_values() gives.
static std::vector<std::vector<double>> ngtdm_2d_edge_roi_values (const std::vector<std::string>& rows,
                                                                  unsigned int offset,
                                                                  const Fsettings& s)
{
    std::vector<NyxusPixel> intensity, mask;
    for (size_t y = 0; y < rows.size(); y++)
        for (size_t x = 0; x < rows[y].size(); x++)
        {
            const bool in_roi = rows[y][x] != '.';
            intensity.push_back (NyxusPixel {x, y, in_roi ? (unsigned int) (rows[y][x] - '0') + offset : 0u});
            mask.push_back (NyxusPixel {x, y, in_roi ? 1u : 0u});
        }

    const int saved_n_levels = NGTDMFeature::n_levels;
    NGTDMFeature::n_levels = 0;

    LR roidata;
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    NGTDMFeature f;
    f.calculate (roidata, s);
    roidata.initialize_fvals();
    f.save_value (roidata.fvals);

    NGTDMFeature::n_levels = saved_n_levels;
    return roidata.fvals;
}

// The settings the edge ROIs are asserted under: IBSI mode and no binning, each at the ROI's own
// intensities and raised by 9. IBSI and PyRadiomics number the grey levels from 1 at the ROI's
// lowest, so one reference value holds for all four.
struct Ngtdm2dEdgeConfig
{
    std::string name;
    Fsettings s;
    unsigned int offset;
};

//
// The soft-NaN value is a sentinel no NGTDM feature takes, so a feature IBSI defines as 0 cannot pass
// by coming out undefined.
static std::vector<Ngtdm2dEdgeConfig> ngtdm_2d_edge_configs()
{
    Fsettings ibsi = make_ngtdm2d_settings (true),
        raw = make_ngtdm2d_settings_greydepth (0);
    ibsi[(int)NyxSetting::SOFTNAN].rval = raw[(int)NyxSetting::SOFTNAN].rval = -12345.0;
    return { { "ibsi", ibsi, 0 },
             { "ibsi+9", ibsi, 9 },
             { "greydepth0", raw, 0 },
             { "greydepth0+9", raw, 9 } };
}

// Compares the four-slice mean against the caller's table. The table, the settings, the tolerance
// and the trace prefix come from the caller, so each file asserts against its own goldens at its own
// tier and on its own recipe.
//
// A mean is all this can check, and a mean is weaker than the four values behind it: errors in two
// slices that cancel leave it unmoved, and a defect confined to one slice reaches it diluted by
// four. Where the reference exposes per-slice values, as mirp does, the caller asserts those
// separately and derives the mean from that same vector.
void assert_ngtdm_feature_against_golden_values (
    const Feature2D& feature_,
    const std::string& feature_name,
    const std::unordered_map<std::string, double>& feature_reference_values,
    const std::string& trace_prefix,
    double frac_tolerance,
    const Fsettings& s,
    int n_levels)
{
    SCOPED_TRACE (trace_prefix + feature_name);

    // a missing key would otherwise be compared against a default-inserted zero
    ASSERT_TRUE (feature_reference_values.count(feature_name) > 0) << feature_name;

    // Verdict
    const double aveTotal =
        ngtdm_2d_phantom_slice_mean (ngtdm_2d_phantom_slice_values (feature_, s, n_levels));
    ASSERT_TRUE (agrees_gt (aveTotal, feature_reference_values.at(feature_name), frac_tolerance))
        << feature_name;
}
