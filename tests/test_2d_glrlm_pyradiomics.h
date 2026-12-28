#pragma once

#include <gtest/gtest.h>

#include <string>
#include <unordered_set>

#include "../src/nyx/featureset.h"   // UserFacingFeatureNames
#include "test_2d_glrlm_common.h"    // the phantom fixture and calc_2d_glrlm_phantom_feature
#include "test_main_nyxus.h"         // agrees_gt
#include "test_ref_vals.h"           // ref_vals_map

// pyradiomics v3.0.1, recipe glrlm.ibsi_ng128, IBSI digital phantom (4 slices, averaged)
// Generated offline by tests/vetting/oracles/gen_glrlm_pyradiomics.py (SPEC 6.4) on the IBSI digital
// phantom as tests/test_data.h stores it, at recipe glrlm.ibsi_ng128.
// PyRadiomics side: binWidth=1 (identity on this integer phantom, so neither
// tool discretises), distances=[1], force2D=True, force2Ddimension=0,
// weightingNorm=None, label=1; one value per feature over the 4 directions.
//
// Each quantity is pinned twice: once for the per-direction feature, once for its _AVE twin. The
// tool reports one value over the 4 in-slice directions, which is what _AVE holds and what
// averaging the 4 directional values of the base feature produces.
static const ref_vals_map<double> glrlm_2d_pyradiomics_ref_vals
{
    {"GLRLM_GLN", 5.1970624045072578},   // GrayLevelNonUniformity
    {"GLRLM_GLN_AVE", 5.1970624045072578},   // GrayLevelNonUniformity
    {"GLRLM_GLNN", 0.45972933667496541},   // GrayLevelNonUniformityNormalized
    {"GLRLM_GLNN_AVE", 0.45972933667496541},   // GrayLevelNonUniformityNormalized
    {"GLRLM_GLV", 3.353028391107876},   // GrayLevelVariance
    {"GLRLM_GLV_AVE", 3.353028391107876},   // GrayLevelVariance
    {"GLRLM_HGLRE", 9.8242744540998217},   // HighGrayLevelRunEmphasis
    {"GLRLM_HGLRE_AVE", 9.8242744540998217},   // HighGrayLevelRunEmphasis
    {"GLRLM_LRE", 3.7783842230073845},   // LongRunEmphasis
    {"GLRLM_LRE_AVE", 3.7783842230073845},   // LongRunEmphasis
    {"GLRLM_LRHGLE", 17.387027111981155},   // LongRunHighGrayLevelEmphasis
    {"GLRLM_LRHGLE_AVE", 17.387027111981155},   // LongRunHighGrayLevelEmphasis
    {"GLRLM_LRLGLE", 3.1444829924551891},   // LongRunLowGrayLevelEmphasis
    {"GLRLM_LRLGLE_AVE", 3.1444829924551891},   // LongRunLowGrayLevelEmphasis
    {"GLRLM_LGLRE", 0.60435790773853737},   // LowGrayLevelRunEmphasis
    {"GLRLM_LGLRE_AVE", 0.60435790773853737},   // LowGrayLevelRunEmphasis
    {"GLRLM_RE", 2.1695507975592441},   // RunEntropy
    {"GLRLM_RE_AVE", 2.1695507975592441},   // RunEntropy
    {"GLRLM_RLN", 6.1228637477718353},   // RunLengthNonUniformity
    {"GLRLM_RLN_AVE", 6.1228637477718353},   // RunLengthNonUniformity
    {"GLRLM_RLNN", 0.49174138091394598},   // RunLengthNonUniformityNormalized
    {"GLRLM_RLNN_AVE", 0.49174138091394598},   // RunLengthNonUniformityNormalized
    {"GLRLM_RP", 0.62709945820433444},   // RunPercentage
    {"GLRLM_RP_AVE", 0.62709945820433444},   // RunPercentage
    {"GLRLM_RV", 0.76147506092087514},   // RunVariance
    {"GLRLM_RV_AVE", 0.76147506092087514},   // RunVariance
    {"GLRLM_SRE", 0.6406243545397956},   // ShortRunEmphasis
    {"GLRLM_SRE_AVE", 0.6406243545397956},   // ShortRunEmphasis
    {"GLRLM_SRHGLE", 8.5731367652806068},   // ShortRunHighGrayLevelEmphasis
    {"GLRLM_SRHGLE_AVE", 8.5731367652806068},   // ShortRunHighGrayLevelEmphasis
    {"GLRLM_SRLGLE", 0.29396584677839466},   // ShortRunLowGrayLevelEmphasis
    {"GLRLM_SRLGLE_AVE", 0.29396584677839466},   // ShortRunLowGrayLevelEmphasis
};

// Nyxus reproduces this tool to double precision on 15 of the 16 quantities. The exception is run
// entropy, the family's only sum over logarithms, which Nyxus evaluates through fast_log10 with an
// EPSILON guard: measured 1.1e-3 away, so it is held to 5e-3 and everything else to 1e-9. See
// tests/vetting/audit/glrlm_2d_pyradiomics_vetting_report.md.
static double glrlm_2d_pyradiomics_frac_tolerance (const std::string& feature_name)
{
    static const std::unordered_set<std::string> log_based { "GLRLM_RE", "GLRLM_RE_AVE" };
    return log_based.count (feature_name) ? 200. : 1.e9;
}

void assert_2d_glrlm_feature_pyradiomics (const std::string& feature_name, double golden)
{
    double value = 0;
    ASSERT_TRUE (calc_2d_glrlm_phantom_feature (feature_name, value)) << feature_name;
    ASSERT_TRUE (Nyxus::agrees_gt (value, golden, glrlm_2d_pyradiomics_frac_tolerance (feature_name)))
        << feature_name;
}

void test_2d_glrlm_family_pyradiomics()
{
    // Every 2D GLRLM feature the build exposes has to be pinned here. Without this a feature added
    // to the family later is vetted by nothing while this test still passes over the table it has.
    for (const auto& [name, code] : Nyxus::UserFacingFeatureNames)
        if (name.rfind ("GLRLM_", 0) == 0)
            ASSERT_TRUE (glrlm_2d_pyradiomics_ref_vals.count (name)) << name << " has no pyradiomics golden";

    for (const auto& [feature_name, golden] : glrlm_2d_pyradiomics_ref_vals)
        assert_2d_glrlm_feature_pyradiomics (feature_name, golden);
}

// ---------------------------------------------------------------------------------------------------
// roi_zeros_as_data, recipe glrlm.pyradiomics_roi_zeros_bincount8: ROI membership is read from the mask, so a ROI pixel
// of intensity 0 is binned into a grey level like any other, as PyRadiomics does. Fixture bench_square8_inroi_zeros_holed
// (test_main_nyxus.h): an 8x8 ROI with 8 pixels of intensity 0 inside the mask and 3 pixels of nonzero
// intensity left out of it. GREYDEPTH=-8 bins the ROI into 8 PyRadiomics-style bins over its own
// [min, max], which includes 0, and the tool bins it the same way for itself.
//
// Provenance (SPEC 6.4): tool=pyradiomics 3.0.1, binCount=8, distances=[1], force2D, no resampling, weightingNorm=None;
// generator=tests/vetting/oracles/gen_texture_roi_zeros_pyradiomics.py (re-verifies every pin).
// Asserted at rel=1e-9, and at rel=5e-3 for GLRLM_RE_AVE, the band this family's
// logarithms carry against the reference elsewhere in the registry.
static const ref_vals_map<double> glrlm_2d_pyradiomics_roi_zeros_ref_vals {
	{ "GLRLM_GLNN_AVE", 0.13517419810110781 },
	{ "GLRLM_GLN_AVE", 7.4378869969040249 },
	{ "GLRLM_GLV_AVE", 5.2310531001480483 },
	{ "GLRLM_HGLRE_AVE", 21.795508993070914 },
	{ "GLRLM_LGLRE_AVE", 0.22389605598139423 },
	{ "GLRLM_LRE_AVE", 1.3434228954739791 },
	{ "GLRLM_LRHGLE_AVE", 25.73812288073124 },
	{ "GLRLM_LRLGLE_AVE", 0.26919277024458488 },
	{ "GLRLM_RE_AVE", 3.3053015615487977 },
	{ "GLRLM_RLNN_AVE", 0.81185857137108275 },
	{ "GLRLM_RLN_AVE", 44.802465723131363 },
	{ "GLRLM_RP_AVE", 0.90163934426229508 },
	{ "GLRLM_RV_AVE", 0.10618144095805722 },
	{ "GLRLM_SRE_AVE", 0.91959089922518711 },
	{ "GLRLM_SRHGLE_AVE", 20.858875128998967 },
	{ "GLRLM_SRLGLE_AVE", 0.21317705775933901 }
};

void test_2d_glrlm_roi_zeros_pyradiomics()
{
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, true);

	Fsettings s = make_2d_glrlm_ibsi_settings();
	s[(int)NyxSetting::IBSI].bval = false;
	s[(int)NyxSetting::GREYDEPTH].ival = -8;
	s[(int)NyxSetting::ROI_ZEROS_AS_DATA].bval = true;

	LR roidata;
	Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
	// the family's own depth, which other tests set, held at 0 and given back however the test ends
	struct Restore { int n; ~Restore() { GLRLMFeature::n_levels = n; } } restore { GLRLMFeature::n_levels };
	GLRLMFeature::n_levels = 0;
	GLRLMFeature f;
	f.calculate (roidata, s);
	roidata.initialize_fvals();
	f.save_value (roidata.fvals);

	for (const auto& [name, golden] : glrlm_2d_pyradiomics_roi_zeros_ref_vals)
	{
		SCOPED_TRACE ("PYRADIOMICS_ORACLE__" + name);
		const double frac = (name == "GLRLM_RE_AVE") ? 200 : 1e9;
		ASSERT_TRUE (agrees_gt (roidata.fvals[(int)Nyxus::UserFacingFeatureNames.at(name)][0], golden, frac)) << name;
	}
}

// ---------------------------------------------------------------------------------------------------
// A ROI of one grey level, recipe glrlm.pyradiomics_constant_roi: fixture bench_constant_roi_2d
// (test_main_nyxus.h), 6 x 5, every pixel of intensity 7. binWidth=1 puts the one
// intensity in grey level 1, the level a grey depth of -8 gives a ROI whose range has zero width.
//
// Provenance (SPEC 6.4): tool=pyradiomics 3.0.1, binWidth=1, distances=[1], no resampling, force2D, weightingNorm=None;
// generator=tests/vetting/oracles/gen_texture_constant_roi_pyradiomics.py (re-verifies every pin).
// Asserted at abs=1e-9, relative to the pin where it exceeds 1, and at abs=4e-3 for GLRLM_RE_AVE,
// whose logarithm Nyxus takes with the approximation fast_log10().
static const ref_vals_map<double> glrlm_2d_pyradiomics_constant_roi_ref_vals {
	{ "GLRLM_GLNN_AVE", 1 },
	{ "GLRLM_GLN_AVE", 7.75 },
	{ "GLRLM_GLV_AVE", 0 },
	{ "GLRLM_HGLRE_AVE", 1 },
	{ "GLRLM_LGLRE_AVE", 1 },
	{ "GLRLM_LRE_AVE", 20.75 },
	{ "GLRLM_LRHGLE_AVE", 20.75 },
	{ "GLRLM_LRLGLE_AVE", 20.75 },
	{ "GLRLM_RE_AVE", 1.1609640474436804 },
	{ "GLRLM_RLNN_AVE", 0.59999999999999998 },
	{ "GLRLM_RLN_AVE", 3.75 },
	{ "GLRLM_RP_AVE", 0.25833333333333336 },
	{ "GLRLM_RV_AVE", 1 },
	{ "GLRLM_SRE_AVE", 0.16330555555555556 },
	{ "GLRLM_SRHGLE_AVE", 0.16330555555555556 },
	{ "GLRLM_SRLGLE_AVE", 0.16330555555555556 }
};

// Both paths that compute the family agree with PyRadiomics on every pin.
void test_2d_glrlm_constant_roi_pyradiomics()
{
	// GLRLMFeature::n_levels, when nonzero, overrides GREYDEPTH; hold it at 0 for the call
	struct Restore { int n; ~Restore() { GLRLMFeature::n_levels = n; } } restore { GLRLMFeature::n_levels };
	GLRLMFeature::n_levels = 0;

	Fsettings s = make_2d_glrlm_ibsi_settings();
	s[(int)NyxSetting::IBSI].bval = false;
	s[(int)NyxSetting::GREYDEPTH].ival = -8;
	std::vector<std::vector<double>> in_ram, ooc;
	ASSERT_NO_FATAL_FAILURE (run_2d_feature_both_paths<GLRLMFeature> (make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, constant_roi_level),
		s, "glrlm2d_constant_roi", in_ram, ooc));

	for (const auto& [name, golden] : glrlm_2d_pyradiomics_constant_roi_ref_vals)
		for (const auto* fv : { &in_ram, &ooc })
		{
			SCOPED_TRACE ("PYRADIOMICS_ORACLE__" + name + (fv == &in_ram ? ", in RAM" : ", out of core"));
			const double band = name == "GLRLM_RE_AVE" ? 4e-3 : 1e-9 * std::max (1.0, std::abs (golden));
			ASSERT_NEAR ((*fv)[(int)Nyxus::UserFacingFeatureNames.at(name)][0], golden, band);
		}
}
