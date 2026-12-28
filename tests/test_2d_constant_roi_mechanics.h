#pragma once

// Mechanics of a ROI of one grey level in the 2D run-length, zone and dependence families: which ROIs a
// family computes and which it reports as the no-value substitute. Claims no oracle (SPEC 2); the values are
// vetted in the families' oracle files (recipes <family>.pyradiomics_constant_roi and
// <family>.mirp_constant_roi). Every family is
// walked through its own featureset, so a feature added to a family is covered here the day it is added.

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "../src/nyx/feature_settings.h"
#include "../src/nyx/features/gldm.h"
#include "../src/nyx/features/gldzm.h"
#include "../src/nyx/features/glrlm.h"
#include "../src/nyx/features/glszm.h"
#include "../src/nyx/features/ngldm.h"
#include "test_main_nyxus.h"   // run_2d_feature_both_paths, make_2d_constant_roi

// The substitute of these tests, a value no feature of a constant ROI has
static const double constant_roi_2d_noval = -999.;

static Fsettings make_2d_constant_roi_settings (int grey_depth, bool ibsi = false, bool zeros_as_data = false)
{
	Fsettings s;
	s.resize ((int)NyxSetting::__COUNT__);
	s[(int)NyxSetting::SOFTNAN].rval = constant_roi_2d_noval;
	s[(int)NyxSetting::GREYDEPTH].ival = grey_depth;
	s[(int)NyxSetting::USEGPU].bval = false;
	s[(int)NyxSetting::VERBOSLVL].ival = 0;
	s[(int)NyxSetting::IBSI].bval = ibsi;
	s[(int)NyxSetting::ROI_ZEROS_AS_DATA].bval = zeros_as_data;
	return s;
}

// Holds the static grey depths of GLRLM and GLDZM at 0 for its lifetime, so the settings decide the
// binning, and gives them back their values when it goes out of scope
struct ZeroedStaticLevels2dConstantRoi
{
	const int glrlm = GLRLMFeature::n_levels, gldzm = GLDZMFeature::n_levels;
	ZeroedStaticLevels2dConstantRoi() { GLRLMFeature::n_levels = GLDZMFeature::n_levels = 0; }
	~ZeroedStaticLevels2dConstantRoi() { GLRLMFeature::n_levels = glrlm; GLDZMFeature::n_levels = gldzm; }
};

// The values of every feature of family F, angle by angle, in featureset order. The in-RAM and the
// out-of-core path have to agree on them.
template <class F>
static void calc_2d_constant_roi (std::vector<double>& out, const std::vector<NyxusPixel>& roi, const Fsettings& s)
{
	ZeroedStaticLevels2dConstantRoi zeroed;
	std::vector<std::vector<double>> in_ram, ooc;
	ASSERT_NO_FATAL_FAILURE (run_2d_feature_both_paths<F> (roi, s, "constant_roi_2d", in_ram, ooc));
	out.clear();
	for (auto code : F::featureset)
	{
		const auto& a = in_ram[(int)code];
		const auto& b = ooc[(int)code];
		ASSERT_EQ (a.size(), b.size()) << "feature code " << (int)code;
		for (size_t i = 0; i < a.size(); i++)
		{
			ASSERT_TRUE (std::isfinite (a[i])) << "feature code " << (int)code;
			ASSERT_NEAR (a[i], b[i], 1e-12 * std::max (1.0, std::abs (a[i]))) << "in RAM and out of core, feature code " << (int)code << " value " << i;
			out.push_back (a[i]);
		}
	}
	ASSERT_FALSE (out.empty());
}

// Every value is computed and the two ROIs share them
static void assert_2d_constant_roi_same (const std::vector<double>& a, const std::vector<double>& b)
{
	ASSERT_EQ (a.size(), b.size());
	for (size_t i = 0; i < a.size(); i++)
	{
		ASSERT_NE (a[i], constant_roi_2d_noval) << "value " << i;
		ASSERT_NEAR (a[i], b[i], 1e-12 * std::max (1.0, std::abs (b[i]))) << "value " << i;
	}
}

static void assert_2d_constant_roi_noval (const std::vector<double>& a)
{
	for (size_t i = 0; i < a.size(); i++)
		ASSERT_EQ (a[i], constant_roi_2d_noval) << "value " << i;
}

template <class F>
static void check_2d_constant_roi_is_computed (const char* family)
{
	SCOPED_TRACE (family);
	const auto roi = [] (unsigned int level) { return make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, level); };
	std::vector<double> raw1, raw64, raw7, ibsi7, matlab7, radiomics7;
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (raw1, roi (1), make_2d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (raw64, roi (64), make_2d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (raw7, roi (7), make_2d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (ibsi7, roi (7), make_2d_constant_roi_settings (64, true)));
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (matlab7, roi (7), make_2d_constant_roi_settings (64)));
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (radiomics7, roi (7), make_2d_constant_roi_settings (-8)));
	ASSERT_NO_FATAL_FAILURE (assert_2d_constant_roi_same (ibsi7, raw7));
	ASSERT_NO_FATAL_FAILURE (assert_2d_constant_roi_same (matlab7, raw64));
	ASSERT_NO_FATAL_FAILURE (assert_2d_constant_roi_same (radiomics7, raw1));
	ASSERT_NE (raw7, raw1);		// the grey level enters the values
}

// A ROI of one intensity has one grey level and is computed like any other, on both paths and under each
// binning: with none the level is the intensity, MATLAB-style binning at depth 64 puts it in level 64 and
// PyRadiomics-style binning in level 1, so those two give the values of an unbinned ROI of 64 and of 1.
void test_2d_constant_roi_is_computed_mechanics()
{
	check_2d_constant_roi_is_computed<GLRLMFeature> ("GLRLM");
	check_2d_constant_roi_is_computed<GLSZMFeature> ("GLSZM");
	check_2d_constant_roi_is_computed<GLDMFeature> ("GLDM");
	check_2d_constant_roi_is_computed<GLDZMFeature> ("GLDZM");
	check_2d_constant_roi_is_computed<NGLDMfeature> ("NGLDM");
}

template <class F>
static void check_2d_constant_roi_zeros (const char* family)
{
	SCOPED_TRACE (family);
	// intensity 7 with a corner row of intensity 0, against the ROI without that row
	auto with_zeros = make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, constant_roi_level);
	for (int x = 0; x < constant_roi_2d_w; x++)
		with_zeros[x].intensity = 0;
	std::vector<double> a, b;
	const auto without_zeros = make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h - 1, constant_roi_level);
	for (int depth : { 0, 64, -8 })
	{
		SCOPED_TRACE ("grey depth " + std::to_string (depth));
		ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (a, with_zeros, make_2d_constant_roi_settings (depth)));
		ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (b, without_zeros, make_2d_constant_roi_settings (depth)));
		ASSERT_NO_FATAL_FAILURE (assert_2d_constant_roi_same (a, b));
	}

	// a ROI of intensity 0 alone: background by default, so no grey level under any binning
	const auto zeros = make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, 0);
	for (int depth : { 0, 64, -8 })
	{
		SCOPED_TRACE ("grey depth " + std::to_string (depth));
		ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (a, zeros, make_2d_constant_roi_settings (depth)));
		ASSERT_NO_FATAL_FAILURE (assert_2d_constant_roi_noval (a));
	}

	// with roi_zeros_as_data it is a constant ROI like any other, in level 1 of the PyRadiomics-style bins
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (a, zeros, make_2d_constant_roi_settings (-8, false, true)));
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (b, make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, 1), make_2d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (assert_2d_constant_roi_same (a, b));
}

// Under roi_zeros_as_data NGLDM reads a ROI of intensity 0 alone at grey level 0, with its own positive scheme
// and with no binning. The three emphases that divide by the squared level have no pixel to average and are the
// substitute, the features that multiply by the level are 0, and the ones that read the dependence counts
// alone, or the spread of the levels, are those of the same ROI at level 1.
static void check_2d_ngldm_level0()
{
	using F2 = Nyxus::Feature2D;
	std::vector<double> a, level1;
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<NGLDMfeature> (level1, make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, 1), make_2d_constant_roi_settings (0)));
	for (int depth : { 0, 64 })
	{
		SCOPED_TRACE ("NGLDM at level 0, grey depth " + std::to_string (depth));
		ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<NGLDMfeature> (a, make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, 0), make_2d_constant_roi_settings (depth, false, true)));
		ASSERT_EQ (a.size(), NGLDMfeature::featureset.size());
		ASSERT_EQ (a.size(), level1.size());
		size_t i = 0;
		for (auto code : NGLDMfeature::featureset)
		{
			double expected = level1[i];
			if (code == F2::NGLDM_LGLCE || code == F2::NGLDM_LDLGLE || code == F2::NGLDM_HDLGLE)
				expected = constant_roi_2d_noval;
			else if (code == F2::NGLDM_HGLCE || code == F2::NGLDM_LDHGLE || code == F2::NGLDM_HDHGLE || code == F2::NGLDM_GLM)
				expected = 0;
			ASSERT_NEAR (a[i], expected, 1e-12 * std::max (1.0, std::abs (expected))) << "feature code " << (int)code;
			i++;
		}
	}
}

// By default a ROI pixel of intensity 0 is background: a ROI of one other intensity is the ROI without
// its zeros, and a ROI of zeros alone has no grey level, the one case reported as the substitute. With
// roi_zeros_as_data that ROI is computed too, but for the NGLDM features that level 0 leaves undefined.
void test_2d_constant_roi_zeros_mechanics()
{
	check_2d_constant_roi_zeros<GLRLMFeature> ("GLRLM");
	check_2d_constant_roi_zeros<GLSZMFeature> ("GLSZM");
	check_2d_constant_roi_zeros<GLDMFeature> ("GLDM");
	check_2d_constant_roi_zeros<GLDZMFeature> ("GLDZM");
	check_2d_constant_roi_zeros<NGLDMfeature> ("NGLDM");
	check_2d_ngldm_level0();
}

template <class F>
static void check_2d_constant_roi_bright (const char* family)
{
	SCOPED_TRACE (family);
	const auto roi = make_2d_constant_roi (400, 300, 60000);
	std::vector<double> raw, matlab;
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (raw, roi, make_2d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (matlab, roi, make_2d_constant_roi_settings (60000)));
	ASSERT_NO_FATAL_FAILURE (assert_2d_constant_roi_same (raw, matlab));
}

// With no binning the matrix of a constant ROI has the one row of its level, not a row per intensity
// below it. GLSZM's zone here is 120,000 pixels wide, so 60,000 rows would be 27 GB.
void test_2d_constant_roi_bright_mechanics()
{
	check_2d_constant_roi_bright<GLRLMFeature> ("GLRLM");
	check_2d_constant_roi_bright<GLSZMFeature> ("GLSZM");
	check_2d_constant_roi_bright<GLDMFeature> ("GLDM");
	check_2d_constant_roi_bright<GLDZMFeature> ("GLDZM");
}

template <class F>
static void check_2d_constant_roi_top_intensity (const char* family)
{
	SCOPED_TRACE (family);
	constexpr PixIntens top = (std::numeric_limits<PixIntens>::max)();
	std::vector<double> at_top, below;
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (at_top, make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, top), make_2d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_2d_constant_roi<F> (below, make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, top - 1), make_2d_constant_roi_settings (0)));
	ASSERT_EQ (at_top.size(), below.size());
	for (size_t i = 0; i < at_top.size(); i++)
	{
		ASSERT_NE (at_top[i], constant_roi_2d_noval) << "value " << i;
		ASSERT_NEAR (at_top[i], below[i], 1e-9 * std::max (1.0, std::abs (below[i]))) << "value " << i;
	}
}

// The largest intensity a pixel can hold is a grey level like any other with no binning, though the run and
// zone scans of GLRLM, GLSZM and GLDZM mark the cells they have visited with that value when no level has it.
// A level one lower gives the same matrix and, to 1e-9, the same values.
void test_2d_constant_roi_top_intensity_mechanics()
{
	check_2d_constant_roi_top_intensity<GLRLMFeature> ("GLRLM");
	check_2d_constant_roi_top_intensity<GLSZMFeature> ("GLSZM");
	check_2d_constant_roi_top_intensity<GLDMFeature> ("GLDM");
	check_2d_constant_roi_top_intensity<GLDZMFeature> ("GLDZM");
	check_2d_constant_roi_top_intensity<NGLDMfeature> ("NGLDM");
}
