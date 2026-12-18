#pragma once

// Mechanics of the roi_zeros_as_data setting of the 2D texture families: which pixels a family reads as
// the ROI, and which settings refuse it. Claims no oracle (SPEC 2); the values themselves are vetted in
// the families' oracle files (recipes <family>.pyradiomics_roi_zeros_bincount8 and
// <family>.mirp_roi_zeros_fbn8). Every family is walked through its own featureset, so a feature added
// to a family is covered here the day it is added.

#include <gtest/gtest.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/nyx/environment.h"
#include "../src/nyx/helpers/fsystem.h"
#include "../src/nyx/feature_settings.h"
#include "../src/nyx/features/glcm.h"
#include "../src/nyx/features/gldm.h"
#include "../src/nyx/features/gldzm.h"
#include "../src/nyx/features/glrlm.h"
#include "../src/nyx/features/glszm.h"
#include "../src/nyx/features/ngldm.h"
#include "../src/nyx/features/ngtdm.h"
#include "../src/nyx/features/texture_feature.h"
#include "test_main_nyxus.h"   // make_2d_square8_inroi_zeros_phantom, load_masked_test_roi_data

// Settings every 2D texture family reads, at one grey depth for all of them
static Fsettings make_2d_roi_zeros_settings (int grey_depth, bool zeros_as_data)
{
	Fsettings s;
	s.resize ((int)NyxSetting::__COUNT__);
	s[(int)NyxSetting::SOFTNAN].rval = 0.0;
	s[(int)NyxSetting::TINY].rval = 0.0;
	s[(int)NyxSetting::SINGLEROI].bval = false;
	s[(int)NyxSetting::GREYDEPTH].ival = grey_depth;
	s[(int)NyxSetting::PIXELSIZEUM].rval = 100;
	s[(int)NyxSetting::PIXELDISTANCE].ival = 5;
	s[(int)NyxSetting::USEGPU].bval = false;
	s[(int)NyxSetting::VERBOSLVL].ival = 0;
	s[(int)NyxSetting::IBSI].bval = false;
	s[(int)NyxSetting::ROI_ZEROS_AS_DATA].bval = zeros_as_data;
	s[(int)NyxSetting::GLCM_GREYDEPTH].ival = grey_depth;
	s[(int)NyxSetting::GLCM_OFFSET].ival = 1;
	s[(int)NyxSetting::NGTDM_RADIUS].ival = 1;
	return s;
}

// Holds the static grey depths of GLRLM, GLDZM and NGTDM at 0 for its lifetime, so the settings decide
// the binning, and gives them back their values when it goes out of scope, a calculation that throws
// included
struct ZeroedStaticLevels2dRoiZeros
{
	const int glrlm = GLRLMFeature::n_levels, gldzm = GLDZMFeature::n_levels, ngtdm = NGTDMFeature::n_levels;
	ZeroedStaticLevels2dRoiZeros() { GLRLMFeature::n_levels = GLDZMFeature::n_levels = NGTDMFeature::n_levels = 0; }
	~ZeroedStaticLevels2dRoiZeros()
	{
		GLRLMFeature::n_levels = glrlm;
		GLDZMFeature::n_levels = gldzm;
		NGTDMFeature::n_levels = ngtdm;
	}
};

// The fvals of family F on the ROI 'intensity'/'mask', the family's own static depths held at 0 so the
// settings decide the binning
template <class F>
static std::vector<std::vector<double>> calc_2d_roi_zeros_fvals (const std::vector<NyxusPixel>& intensity, const std::vector<NyxusPixel>& mask, const Fsettings& s)
{
	LR r;
	Nyxus::load_masked_test_roi_data (r, intensity.data(), mask.data(), intensity.size());
	F f;
	{
		ZeroedStaticLevels2dRoiZeros zeroed;
		f.calculate (r, s);
	}
	r.initialize_fvals();
	f.save_value (r.fvals);
	return r.fvals;
}

// Asserts family F gives the same value for every feature of its featureset, angle by angle, on two ROIs
template <class F>
static void assert_2d_roi_zeros_same_fvals (const char* family, const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b)
{
	for (auto code : F::featureset)
	{
		const auto& va = a[(int)code];
		const auto& vb = b[(int)code];
		ASSERT_EQ (va.size(), vb.size()) << family << " feature " << (int)code;
		for (size_t i = 0; i < va.size(); i++)
			ASSERT_NEAR (va[i], vb[i], 1e-12 * std::max (1.0, std::abs (va[i]))) << family << " feature " << (int)code << " value " << i;
	}
}

// Whether family F gives a different value for any feature of its featureset on the two ROIs
template <class F>
static bool any_2d_roi_zeros_fval_differs (const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b)
{
	for (auto code : F::featureset)
	{
		const auto& va = a[(int)code];
		const auto& vb = b[(int)code];
		if (va.size() != vb.size())
			return true;
		for (size_t i = 0; i < va.size(); i++)
			if (std::abs (va[i] - vb[i]) > 1e-12 * std::max (1.0, std::abs (va[i])))
				return true;
	}
	return false;
}

// The intensities of 'intensity' with 'f' applied to every pixel the mask holds
template <class Fn>
static std::vector<NyxusPixel> map_2d_roi_zeros_roi (std::vector<NyxusPixel> intensity, const std::vector<NyxusPixel>& mask, Fn f)
{
	for (size_t i = 0; i < intensity.size(); i++)
		if (mask[i].intensity)
			intensity[i].intensity = f (intensity[i].intensity);
	return intensity;
}

template <class F>
static void assert_2d_roi_zeros_shift_invariant (const char* family)
{
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, true);
	auto shifted = map_2d_roi_zeros_roi (intensity, mask, [] (unsigned int x) { return x + 1; });
	Fsettings s = make_2d_roi_zeros_settings (-8, true);
	assert_2d_roi_zeros_same_fvals<F> (family, calc_2d_roi_zeros_fvals<F> (intensity, mask, s), calc_2d_roi_zeros_fvals<F> (shifted, mask, s));
}

// With roi_zeros_as_data every pixel of the mask is a grey level, and PyRadiomics-style binning bins a
// ROI over its own [min, max], so adding 1 to every ROI pixel -- which turns the pixels of intensity 0
// into pixels of intensity 1 -- changes no feature of any family. A family that reads a pixel of
// intensity 0 as background fails it, because the shift adds those pixels to its ROI.
void test_2d_roi_zeros_as_data_shift_invariance_mechanics()
{
	assert_2d_roi_zeros_shift_invariant<GLCMFeature> ("GLCM");
	assert_2d_roi_zeros_shift_invariant<GLRLMFeature> ("GLRLM");
	assert_2d_roi_zeros_shift_invariant<GLSZMFeature> ("GLSZM");
	assert_2d_roi_zeros_shift_invariant<GLDMFeature> ("GLDM");
	assert_2d_roi_zeros_shift_invariant<NGTDMFeature> ("NGTDM");
	assert_2d_roi_zeros_shift_invariant<GLDZMFeature> ("GLDZM");
	assert_2d_roi_zeros_shift_invariant<NGLDMfeature> ("NGLDM");
}

template <class F>
static void assert_2d_roi_zeros_matlab_counts_zeros (const char* family)
{
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, true);
	auto ones = map_2d_roi_zeros_roi (intensity, mask, [] (unsigned int x) { return x ? x : 1u; });
	Fsettings s = make_2d_roi_zeros_settings (4, true);
	assert_2d_roi_zeros_same_fvals<F> (family, calc_2d_roi_zeros_fvals<F> (intensity, mask, s), calc_2d_roi_zeros_fvals<F> (ones, mask, s));
}

// MATLAB-style binning at 4 levels over [0, 7] puts intensities 0 and 1 in the same level, so with
// roi_zeros_as_data, where a pixel of intensity 0 is a ROI pixel at that level, writing 1 in place of
// every in-ROI 0 changes no feature. GLRLM's run percentage then divides the runs by the pixels of the
// mask, zeros included, and stays at most 1 in every direction.
void test_2d_roi_zeros_as_data_matlab_binning_mechanics()
{
	assert_2d_roi_zeros_matlab_counts_zeros<GLCMFeature> ("GLCM");
	assert_2d_roi_zeros_matlab_counts_zeros<GLRLMFeature> ("GLRLM");
	assert_2d_roi_zeros_matlab_counts_zeros<GLSZMFeature> ("GLSZM");
	assert_2d_roi_zeros_matlab_counts_zeros<GLDMFeature> ("GLDM");
	assert_2d_roi_zeros_matlab_counts_zeros<NGTDMFeature> ("NGTDM");
	assert_2d_roi_zeros_matlab_counts_zeros<GLDZMFeature> ("GLDZM");
	assert_2d_roi_zeros_matlab_counts_zeros<NGLDMfeature> ("NGLDM");

	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, true);
	auto fv = calc_2d_roi_zeros_fvals<GLRLMFeature> (intensity, mask, make_2d_roi_zeros_settings (4, true));
	const auto& rp = fv[(int)Nyxus::Feature2D::GLRLM_RP];
	ASSERT_EQ (rp.size(), 4u);
	for (double v : rp)
	{
		ASSERT_GT (v, 0.0);
		ASSERT_LE (v, 1.0);
	}
}

template <class F>
static void assert_2d_roi_zeros_default_drops_zeros (const char* family, bool drops, bool* switch_moves)
{
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, true);
	auto no_zeros_mask = mask;
	for (size_t i = 0; i < mask.size(); i++)
		if (mask[i].intensity && intensity[i].intensity == 0)
			no_zeros_mask[i].intensity = 0;
	// raw levels, so that leaving the zeros out of the mask, which raises the ROI's minimum, moves no bin
	Fsettings raw = make_2d_roi_zeros_settings (0, false);
	if (drops)
		assert_2d_roi_zeros_same_fvals<F> (family, calc_2d_roi_zeros_fvals<F> (intensity, mask, raw), calc_2d_roi_zeros_fvals<F> (intensity, no_zeros_mask, raw));
	*switch_moves = any_2d_roi_zeros_fval_differs<F> (
		calc_2d_roi_zeros_fvals<F> (intensity, mask, make_2d_roi_zeros_settings (-8, false)),
		calc_2d_roi_zeros_fvals<F> (intensity, mask, make_2d_roi_zeros_settings (-8, true)));
}

// Without roi_zeros_as_data GLCM, GLRLM, GLSZM, GLDM and NGTDM read ROI membership from the intensity:
// at raw levels the ROI with its pixels of intensity 0 gives the features of the same ROI with those
// pixels left out of the mask. GLDZM builds its zones the same way, but its zone percentage divides by
// the pixels of the mask, zeros included, so it is held only to moving with the setting. The setting
// is what changes the membership, so at PyRadiomics-style binning each of these families moves when
// it is turned on. NGLDM reads membership from the mask either way, and the setting changes only the
// level PyRadiomics-style binning gives a pixel of intensity 0.
void test_2d_roi_zeros_as_data_default_mechanics()
{
	bool moves = false;
	assert_2d_roi_zeros_default_drops_zeros<GLCMFeature> ("GLCM", true, &moves);	ASSERT_TRUE (moves) << "GLCM";
	assert_2d_roi_zeros_default_drops_zeros<GLRLMFeature> ("GLRLM", true, &moves);	ASSERT_TRUE (moves) << "GLRLM";
	assert_2d_roi_zeros_default_drops_zeros<GLSZMFeature> ("GLSZM", true, &moves);	ASSERT_TRUE (moves) << "GLSZM";
	assert_2d_roi_zeros_default_drops_zeros<GLDMFeature> ("GLDM", true, &moves);	ASSERT_TRUE (moves) << "GLDM";
	assert_2d_roi_zeros_default_drops_zeros<NGTDMFeature> ("NGTDM", true, &moves);	ASSERT_TRUE (moves) << "NGTDM";
	assert_2d_roi_zeros_default_drops_zeros<GLDZMFeature> ("GLDZM", false, &moves);	ASSERT_TRUE (moves) << "GLDZM";

	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, true);
	auto off = calc_2d_roi_zeros_fvals<NGLDMfeature> (intensity, mask, make_2d_roi_zeros_settings (-8, false));
	auto on = calc_2d_roi_zeros_fvals<NGLDMfeature> (intensity, mask, make_2d_roi_zeros_settings (-8, true));
	ASSERT_TRUE (any_2d_roi_zeros_fval_differs<NGLDMfeature> (off, on));
}

// Raw grey levels keep a pixel of intensity 0 at level 0, the level of the background, so every place
// the setting can be combined with them refuses it: the binning helper the families share, a family
// handed the combination directly, the Environment check behind the CLI and the Python constructor,
// and the --roiZerosAsData command line itself. A 3D command line, where no family reads the setting,
// drops it instead of refusing it.
void test_2d_roi_zeros_as_data_refusal_mechanics()
{
	ASSERT_THROW (TextureFeature::require_level_for_background (0), std::invalid_argument);
	ASSERT_NO_THROW (TextureFeature::require_level_for_background (-8));
	ASSERT_NO_THROW (TextureFeature::require_level_for_background (8));

	// A refused calculation leaves the families' static grey depths as it found them
	const int glrlm = GLRLMFeature::n_levels, gldzm = GLDZMFeature::n_levels, ngtdm = NGTDMFeature::n_levels;
	GLRLMFeature::n_levels = 5;
	GLDZMFeature::n_levels = 6;
	NGTDMFeature::n_levels = 7;
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, true);
	EXPECT_THROW (calc_2d_roi_zeros_fvals<GLRLMFeature> (intensity, mask, make_2d_roi_zeros_settings (0, true)), std::invalid_argument);
	EXPECT_THROW (calc_2d_roi_zeros_fvals<NGLDMfeature> (intensity, mask, make_2d_roi_zeros_settings (0, true)), std::invalid_argument);
	Fsettings ibsi = make_2d_roi_zeros_settings (-8, true);
	ibsi[(int)NyxSetting::IBSI].bval = true;
	EXPECT_THROW (calc_2d_roi_zeros_fvals<GLCMFeature> (intensity, mask, ibsi), std::invalid_argument);
	const int glrlm_after = GLRLMFeature::n_levels, gldzm_after = GLDZMFeature::n_levels, ngtdm_after = NGTDMFeature::n_levels;
	GLRLMFeature::n_levels = glrlm;
	GLDZMFeature::n_levels = gldzm;
	NGTDMFeature::n_levels = ngtdm;
	ASSERT_EQ (glrlm_after, 5);
	ASSERT_EQ (gldzm_after, 6);
	ASSERT_EQ (ngtdm_after, 7);

	Environment e;
	e.roi_zeros_as_data = true;
	ASSERT_TRUE (e.check_roi_zeros_as_data (0, "coarse_gray_depth").has_value());
	ASSERT_FALSE (e.check_roi_zeros_as_data (-8, "coarse_gray_depth").has_value());
	ASSERT_FALSE (e.check_roi_zeros_as_data (64, "coarse_gray_depth").has_value());
	e.ibsi_compliance = true;
	ASSERT_TRUE (e.check_roi_zeros_as_data (-8, "coarse_gray_depth").has_value());
	e.ibsi_compliance = false;
	e.roi_zeros_as_data = false;
	ASSERT_FALSE (e.check_roi_zeros_as_data (0, "coarse_gray_depth").has_value());

	// The command line, its directories the temp directory, which exists, so the two settings are what
	// can refuse it. 'zeros_as_data' receives the setting the parsed environment keeps.
	auto parse = [] (const std::vector<std::string>& extra, std::string& err, const std::string& features = "*ALL_GLCM*", bool* zeros_as_data = nullptr) -> bool
	{
		const std::string tmp = fs::temp_directory_path().generic_string() + "/";
		std::vector<std::string> args = { "nyxus", "--intDir=" + tmp, "--segDir=" + tmp, "--outDir=" + tmp,
			"--features=" + features, "--filePattern=.*\\.tif", "--outputType=singlecsv" };
		args.insert (args.end(), extra.begin(), extra.end());
		std::vector<char*> argv;
		for (auto& a : args)
			argv.push_back (a.data());
		Environment env;
		testing::internal::CaptureStderr();
		bool ok = env.parse_cmdline ((int) argv.size(), argv.data());
		err = testing::internal::GetCapturedStderr();
		if (zeros_as_data)
			*zeros_as_data = env.roi_zeros_as_data;
		return ok;
	};
	std::string err;
	ASSERT_FALSE (parse ({ "--roiZerosAsData=true", "--coarseGrayDepth=0" }, err));
	ASSERT_NE (err.find ("--roiZerosAsData"), std::string::npos) << err;
	ASSERT_FALSE (parse ({ "--roiZerosAsData=true", "--ibsi=true" }, err));
	ASSERT_NE (err.find ("ibsi"), std::string::npos) << err;
	ASSERT_TRUE (parse ({ "--roiZerosAsData=true", "--coarseGrayDepth=-8" }, err)) << err;
	ASSERT_TRUE (parse ({ "--roiZerosAsData=false", "--coarseGrayDepth=0" }, err)) << err;

	// A 3D run has no family that reads the setting, so it neither refuses nor keeps it
	bool kept = true;
	ASSERT_TRUE (parse ({ "--roiZerosAsData=true", "--coarseGrayDepth=0", "--dim=3" }, err, "*3D_GLCM*", &kept)) << err;
	ASSERT_FALSE (kept);
	ASSERT_TRUE (parse ({ "--roiZerosAsData=true", "--coarseGrayDepth=-8" }, err, "*ALL_GLCM*", &kept)) << err;
	ASSERT_TRUE (kept);
}
