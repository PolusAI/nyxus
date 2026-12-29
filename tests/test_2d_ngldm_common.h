#pragma once

// Shared fixture for the 2D NGLDM tests: the settings recipe and the IBSI-phantom scaffolding that
// turns a feature id into the four slice values, and their average, ready to compare against a golden.
//
// Fixtures only, no reference data (SPEC 6.3.1). This header exists because the mirp and regression
// files reached the assertion scaffolding by including test_2d_ngldm_ibsi.h -- one oracle file
// including another to borrow a helper, which put the IBSI consensus table in scope of every
// assertion that did so, and made the include graph say "mirp depends on IBSI" when only the
// fixture is shared.

// What this header includes is what the helper below spells: gtest for the assertion macros, and
// <string> / <unordered_map> / <vector> for the parameters and return types. The files that include it
// read their gtest macros and std::string through it and repeat none of these -- a second #include of a
// header already in the translation unit is noise that #pragma once hides rather than justifies.
#include <gtest/gtest.h>
#include <string>
#include <unordered_map>
#include <vector>

#include "../src/nyx/environment.h"
#include "../src/nyx/features/ngldm.h"
#include "test_data.h"
#include "test_main_nyxus.h"

// The settings every 2D NGLDM test runs on. Only the IBSI flag varies: the matrix tests exercise
// both modes, while the feature assertions are IBSI-mode only, which is what makes the published
// consensus values and mirp's ngldm_distance=1 / difference_level=0 run comparable.
static Fsettings make_ngldm2d_settings(bool ibsi_mode)
{
    Fsettings s;
    s.resize((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::SOFTNAN].rval = 0.0;
    s[(int)NyxSetting::TINY].rval = 0.0;
    s[(int)NyxSetting::SINGLEROI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = 128;
    s[(int)NyxSetting::PIXELSIZEUM].rval = 100;
    s[(int)NyxSetting::PIXELDISTANCE].ival = 5;
    s[(int)NyxSetting::USEGPU].bval = false;
    s[(int)NyxSetting::VERBOSLVL].ival = 0;
    s[(int)NyxSetting::IBSI].bval = ibsi_mode;
    return s;
}

// Featurises the four IBSI digital-phantom slices one at a time, in z order. Each slice is its own
// ROI and yields its own scalar; what the IBSI "2D, averaged" aggregation publishes is their mean.
static std::vector<double> ngldm_2d_phantom_slice_values(const Feature2D& feature_)
{
    const Fsettings s = make_ngldm2d_settings(true);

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

        NGLDMfeature f;
        f.calculate (roidata, s);

        roidata.initialize_fvals();
        f.save_value (roidata.fvals);

        out.push_back (roidata.fvals[(int)feature_][0]);
    }
    return out;
}

// The feature values of bench_square8_inroi_zeros_holed at a positive 'greydepth'
static std::vector<std::vector<double>> run_2d_ngldm_square8_holed (int greydepth, bool zeros_as_data)
{
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, true);

	Fsettings s = make_ngldm2d_settings (false);
	s[(int)NyxSetting::GREYDEPTH].ival = greydepth;
	s[(int)NyxSetting::ROI_ZEROS_AS_DATA].bval = zeros_as_data;

	LR roidata;
	Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
	NGLDMfeature f;
	f.calculate (roidata, s);
	roidata.initialize_fvals();
	f.save_value (roidata.fvals);
	return roidata.fvals;
}

// Compares the four-slice average against the caller's table -- the 2D-averaged aggregation the IBSI
// NGLDM values and the mirp run both use. The table, the tolerance and the trace prefix come from the
// caller, so each file asserts against its own goldens at its own tier and this header claims nothing
// about any of them.
void assert_ngldm_feature_against_golden_values(
    const Feature2D& feature_,
    const std::string& feature_name,
    const std::unordered_map<std::string, double>& feature_reference_values,
    const std::string& trace_prefix,
    double frac_tolerance)
{
    SCOPED_TRACE(trace_prefix + feature_name);
    ASSERT_TRUE(feature_reference_values.count(feature_name) > 0);

    std::vector<double> per_slice;
    ASSERT_NO_THROW(per_slice = ngldm_2d_phantom_slice_values(feature_));

    double total = 0;
    for (double v : per_slice)
        total += v;

    // Verdict
    double aveTotal = total / 4.0;
    ASSERT_TRUE(agrees_gt(aveTotal, feature_reference_values.at(feature_name), frac_tolerance));
}
