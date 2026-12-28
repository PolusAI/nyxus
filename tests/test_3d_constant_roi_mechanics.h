#pragma once

// Mechanics of a ROI of one grey level in the 3D run-length, zone and dependence families: which ROIs a
// family computes and which it reports as the no-value substitute. Claims no oracle (SPEC 2); the values are
// vetted in the families' oracle files (recipes <family>3d.pyradiomics_constant_roi and
// <family>3d.mirp_constant_roi). Every family is
// walked through its own featureset, so a feature added to a family is covered here the day it is added.

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "../src/nyx/feature_settings.h"
#include "../src/nyx/features/3d_gldm.h"
#include "../src/nyx/features/3d_gldzm.h"
#include "../src/nyx/features/3d_glrlm.h"
#include "../src/nyx/features/3d_glszm.h"
#include "../src/nyx/features/3d_ngldm.h"
#include "test_main_nyxus.h"   // run_3d_feature_both_paths, make_3d_roi_both_clouds

// The substitute of these tests, a value no feature of a constant ROI has
static const double constant_roi_3d_noval = -999.;

// One grey depth for every family, each of which reads its own setting
static Fsettings make_3d_constant_roi_settings (int grey_depth, bool ibsi = false)
{
	Fsettings s;
	s.resize ((int)NyxSetting::__COUNT__);
	s[(int)NyxSetting::SOFTNAN].rval = constant_roi_3d_noval;
	s[(int)NyxSetting::GREYDEPTH].ival = grey_depth;
	s[(int)NyxSetting::GLRLM_GREYDEPTH].ival = grey_depth;
	s[(int)NyxSetting::GLSZM_GREYDEPTH].ival = grey_depth;
	s[(int)NyxSetting::GLDM_GREYDEPTH].ival = grey_depth;
	s[(int)NyxSetting::USEGPU].bval = false;
	s[(int)NyxSetting::VERBOSLVL].ival = 0;
	s[(int)NyxSetting::IBSI].bval = ibsi;
	return s;
}

// The values of every feature of family F, direction by direction, in featureset order, on the w x h x d
// ROI whose every voxel has intensity 'level'. The in-RAM and the out-of-core path have to agree on them.
template <class F>
static void calc_3d_constant_roi (std::vector<double>& out, PixIntens level, const Fsettings& s, int w = constant_roi_3d_w, int h = constant_roi_3d_h, int d = constant_roi_3d_d)
{
	const std::vector<PixIntens> voxels (size_t(w) * h * d, level);
	std::vector<std::vector<double>> in_ram, ooc;
	ASSERT_NO_FATAL_FAILURE (run_3d_feature_both_paths<F> (voxels, w, h, d, s, "constant_roi_3d", in_ram, ooc, /*zeros_are_voxels=*/ true));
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
static void assert_3d_constant_roi_same (const std::vector<double>& a, const std::vector<double>& b)
{
	ASSERT_EQ (a.size(), b.size());
	for (size_t i = 0; i < a.size(); i++)
	{
		ASSERT_NE (a[i], constant_roi_3d_noval) << "value " << i;
		ASSERT_NEAR (a[i], b[i], 1e-12 * std::max (1.0, std::abs (b[i]))) << "value " << i;
	}
}

static void assert_3d_constant_roi_noval (const std::vector<double>& a)
{
	for (size_t i = 0; i < a.size(); i++)
		ASSERT_EQ (a[i], constant_roi_3d_noval) << "value " << i;
}

template <class F>
static void check_3d_constant_roi_is_computed (const char* family)
{
	SCOPED_TRACE (family);
	std::vector<double> raw1, raw64, raw7, ibsi7, matlab7, radiomics7;
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (raw1, 1, make_3d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (raw64, 64, make_3d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (raw7, 7, make_3d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (ibsi7, 7, make_3d_constant_roi_settings (64, true)));
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (matlab7, 7, make_3d_constant_roi_settings (64)));
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (radiomics7, 7, make_3d_constant_roi_settings (-8)));
	ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_same (ibsi7, raw7));
	ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_same (matlab7, raw64));
	ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_same (radiomics7, raw1));
	ASSERT_NE (raw7, raw1);		// the grey level enters the values
}

// A ROI of one intensity has one grey level and is computed like any other, on both paths and under each
// binning: with none the level is the intensity, MATLAB-style binning at depth 64 puts it in level 64 and
// PyRadiomics-style binning in level 1, so those two give the values of an unbinned ROI of 64 and of 1.
void test_3d_constant_roi_is_computed_mechanics()
{
	check_3d_constant_roi_is_computed<D3_GLRLM_feature> ("GLRLM");
	check_3d_constant_roi_is_computed<D3_GLSZM_feature> ("GLSZM");
	check_3d_constant_roi_is_computed<D3_GLDM_feature> ("GLDM");
	check_3d_constant_roi_is_computed<D3_GLDZM_feature> ("GLDZM");
	check_3d_constant_roi_is_computed<D3_NGLDM_feature> ("NGLDM");
}

// The 3D NGLDM values 'a' of a ROI at grey level 0 alone, against those of the same ROI at level 1. The three
// emphases that divide by the squared level have no voxel to average and are the substitute, the features that
// multiply by the level are 0, and the ones that read the dependence counts alone, or the spread of the
// levels, do not change.
static void assert_3d_ngldm_level0 (const std::vector<double>& a, const std::vector<double>& level1)
{
	using F3 = Nyxus::Feature3D;
	ASSERT_EQ (a.size(), D3_NGLDM_feature::featureset.size());
	ASSERT_EQ (a.size(), level1.size());
	size_t i = 0;
	for (auto code : D3_NGLDM_feature::featureset)
	{
		double expected = level1[i];
		if (code == F3::NGLDM_LGLCE || code == F3::NGLDM_LDLGLE || code == F3::NGLDM_HDLGLE)
			expected = constant_roi_3d_noval;
		else if (code == F3::NGLDM_HGLCE || code == F3::NGLDM_LDHGLE || code == F3::NGLDM_HDHGLE || code == F3::NGLDM_GLM)
			expected = 0;
		ASSERT_NEAR (a[i], expected, 1e-12 * std::max (1.0, std::abs (expected))) << "feature code " << (int)code;
		i++;
	}
}

// 'level0' says what a family does with a ROI at intensity 0 and no binning
enum class ZeroLevel3d { substitute, lifted_to_1, kept };

template <class F>
static void check_3d_constant_roi_zeros (const char* family, ZeroLevel3d level0)
{
	SCOPED_TRACE (family);
	std::vector<double> raw0, raw1, binned;
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (raw0, 0, make_3d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (raw1, 1, make_3d_constant_roi_settings (0)));
	if (level0 == ZeroLevel3d::substitute)
		ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_noval (raw0));
	else if (level0 == ZeroLevel3d::lifted_to_1)
		ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_same (raw0, raw1));
	else
		ASSERT_NO_FATAL_FAILURE (assert_3d_ngldm_level0 (raw0, raw1));

	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (binned, 0, make_3d_constant_roi_settings (-8)));
	ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_same (binned, raw1));
	// NGLDM's own positive scheme counts levels from 0, the others' MATLAB-style binning from 1
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (binned, 0, make_3d_constant_roi_settings (64)));
	if (level0 == ZeroLevel3d::kept)
		ASSERT_NO_FATAL_FAILURE (assert_3d_ngldm_level0 (binned, raw1));
	else
		ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_same (binned, raw1));
}

// The mask decides which voxels are the ROI's in 3D, so a ROI of intensity 0 has a grey level wherever the
// binning gives it one: 1 under both binning schemes. With no binning the level is 0, which GLRLM and
// GLSZM read as background, leaving no grey level and the substitute; GLDM and GLDZM lift it to 1 and NGLDM
// counts level 0, at which its three low grey level emphases are undefined and are the substitute.
void test_3d_constant_roi_zeros_mechanics()
{
	check_3d_constant_roi_zeros<D3_GLRLM_feature> ("GLRLM", ZeroLevel3d::substitute);
	check_3d_constant_roi_zeros<D3_GLSZM_feature> ("GLSZM", ZeroLevel3d::substitute);
	check_3d_constant_roi_zeros<D3_GLDM_feature> ("GLDM", ZeroLevel3d::lifted_to_1);
	check_3d_constant_roi_zeros<D3_GLDZM_feature> ("GLDZM", ZeroLevel3d::lifted_to_1);
	check_3d_constant_roi_zeros<D3_NGLDM_feature> ("NGLDM", ZeroLevel3d::kept);
}

template <class F>
static void check_3d_constant_roi_bright (const char* family)
{
	SCOPED_TRACE (family);
	std::vector<double> raw, matlab;
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (raw, 60000, make_3d_constant_roi_settings (0), 50, 50, 48));
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (matlab, 60000, make_3d_constant_roi_settings (60000), 50, 50, 48));
	ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_same (raw, matlab));
}

// With no binning the matrix of a constant ROI has the one row of its level, not a row per intensity
// below it. GLSZM's zone here is 120,000 voxels wide, so 60,000 rows would be 27 GB.
void test_3d_constant_roi_bright_mechanics()
{
	check_3d_constant_roi_bright<D3_GLRLM_feature> ("GLRLM");
	check_3d_constant_roi_bright<D3_GLSZM_feature> ("GLSZM");
	check_3d_constant_roi_bright<D3_GLDM_feature> ("GLDM");
	check_3d_constant_roi_bright<D3_GLDZM_feature> ("GLDZM");
}

template <class F>
static void check_3d_constant_roi_instance_reuse (const char* family, ZeroLevel3d level0)
{
	SCOPED_TRACE (family);
	std::vector<double> alone, level1;
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (level1, 1, make_3d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (alone, 7, make_3d_constant_roi_settings (0)));

	const size_t n = size_t(constant_roi_3d_w) * constant_roi_3d_h * constant_roi_3d_d;
	F f;	// one instance for every ROI, as the out-of-core pass keeps
	for (PixIntens level : { 7, 0, 7, 0 })
	{
		SCOPED_TRACE ("intensity " + std::to_string (level));
		LR r (1);
		ASSERT_NO_FATAL_FAILURE (make_3d_roi_both_clouds (r, std::vector<PixIntens> (n, level), constant_roi_3d_w, constant_roi_3d_h, constant_roi_3d_d, "constant_roi_3d_reuse", true));
		ImageLoader dummy;	// osized_calculate reads the cloud, not the loader
		r.initialize_fvals();
		f.osized_calculate (r, make_3d_constant_roi_settings (0), dummy);
		f.save_value (r.fvals);
		r.raw_voxels_NT.clear();
		std::vector<double> got;
		for (auto code : F::featureset)
			got.insert (got.end(), r.fvals[(int)code].begin(), r.fvals[(int)code].end());
		if (level)
			ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_same (got, alone));
		else if (level0 == ZeroLevel3d::lifted_to_1)
			ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_same (got, level1));
		else
			ASSERT_NO_FATAL_FAILURE (assert_3d_constant_roi_noval (got));
	}
}

// The out-of-core pass runs one feature object over its ROIs in turn: a ROI at intensity 0, which has no
// grey level in GLRLM and GLSZM and level 1 in GLDM, leaves nothing behind for the next one, nor the next
// one for it.
void test_3d_constant_roi_instance_reuse_mechanics()
{
	check_3d_constant_roi_instance_reuse<D3_GLRLM_feature> ("GLRLM", ZeroLevel3d::substitute);
	check_3d_constant_roi_instance_reuse<D3_GLSZM_feature> ("GLSZM", ZeroLevel3d::substitute);
	check_3d_constant_roi_instance_reuse<D3_GLDM_feature> ("GLDM", ZeroLevel3d::lifted_to_1);
}

template <class F>
static void check_3d_constant_roi_top_intensity (const char* family)
{
	SCOPED_TRACE (family);
	constexpr PixIntens top = (std::numeric_limits<PixIntens>::max)();
	std::vector<double> at_top, below;
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (at_top, top, make_3d_constant_roi_settings (0)));
	ASSERT_NO_FATAL_FAILURE (calc_3d_constant_roi<F> (below, top - 1, make_3d_constant_roi_settings (0)));
	ASSERT_EQ (at_top.size(), below.size());
	for (size_t i = 0; i < at_top.size(); i++)
	{
		ASSERT_NE (at_top[i], constant_roi_3d_noval) << "value " << i;
		ASSERT_NEAR (at_top[i], below[i], 1e-9 * std::max (1.0, std::abs (below[i]))) << "value " << i;
	}
}

// The largest intensity a voxel can hold is a grey level like any other with no binning, though the scans of
// GLRLM and GLSZM mark the cells they have visited with that value when no level has it. Out of core GLDM and
// NGLDM look a level's row up in a table with an entry per intensity, which one level does without: 16 GB here.
// A level one lower gives the same matrix and, to 1e-9, the same values.
void test_3d_constant_roi_top_intensity_mechanics()
{
	check_3d_constant_roi_top_intensity<D3_GLRLM_feature> ("GLRLM");
	check_3d_constant_roi_top_intensity<D3_GLSZM_feature> ("GLSZM");
	check_3d_constant_roi_top_intensity<D3_GLDM_feature> ("GLDM");
	check_3d_constant_roi_top_intensity<D3_GLDZM_feature> ("GLDZM");
	check_3d_constant_roi_top_intensity<D3_NGLDM_feature> ("NGLDM");
}
