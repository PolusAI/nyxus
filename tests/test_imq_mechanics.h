#pragma once

#include <gtest/gtest.h>

#include "test_imq_common.h"                     // fixture: calc_imq_feature_on_spikes, imq_soft_nan, <vector>, <utility>, and FeatureIMQ via featureset.h
#include "../src/nyx/features/focus_score.h"     // FocusScoreFeature
#include "../src/nyx/features/image_matrix_nontriv.h"   // WriteImageMatrix_nontriv
#include "../src/nyx/features/power_spectrum.h"   // PowerSpectrumFeature

// LOCAL_FOCUS_SCORE conventions Nyxus defines for itself (SPEC 2, mechanics): which pixels belong to
// no tile, and what an ROI with no room for a tile returns. Neither is a closed form or another
// tool's output, so these pin behaviour without vetting it. The tile scores themselves are vetted in
// test_imq_analytic.h and test_imq_opencv.h.
//
// get_local_focus_score() cuts the ROI into a scale x scale grid of (height/scale) x (width/scale)
// tiles; calculate() uses scale = 2.

static const double imq_mechanics_abs_tolerance = 0.0;

// The last width % scale columns and height % scale rows belong to no tile. On a 9 x 13 ROI the
// tiles are 4 x 6, so column 8 and row 12 are outside the grid; spikes only there leave every tile
// all zero, and the score is 0.
void test_imq_local_focus_score_remainder_mechanics()
{
	std::vector<std::pair<size_t, size_t>> spikes = { {8, 3}, {2, 12} };

	ASSERT_NEAR (calc_imq_feature_on_spikes<FocusScoreFeature> (Nyxus::FeatureIMQ::LOCAL_FOCUS_SCORE, 9, 13, spikes),
		0.0, imq_mechanics_abs_tolerance);
}

// An ROI one pixel thin on either side is shorter than scale = 2, so height / scale or width / scale
// is 0 and no tile fits. The score is undefined and reads as the soft-NaN setting, which the fixture
// sets to a value no score can take, so the assertion tells it from a computed 0. FOCUS_SCORE needs
// no tile and is still computed.
void test_imq_local_focus_score_thin_roi_mechanics()
{
	{
		SCOPED_TRACE ("MECHANICS__LOCAL_FOCUS_SCORE 5 x 1");
		ASSERT_EQ (calc_imq_feature_on_spikes<FocusScoreFeature> (Nyxus::FeatureIMQ::LOCAL_FOCUS_SCORE, 5, 1, {{2, 0}}), imq_soft_nan);
		ASSERT_GT (calc_imq_feature_on_spikes<FocusScoreFeature> (Nyxus::FeatureIMQ::FOCUS_SCORE, 5, 1, {{2, 0}}), 0.0);
	}
	{
		SCOPED_TRACE ("MECHANICS__LOCAL_FOCUS_SCORE 1 x 5");
		ASSERT_EQ (calc_imq_feature_on_spikes<FocusScoreFeature> (Nyxus::FeatureIMQ::LOCAL_FOCUS_SCORE, 1, 5, {{0, 2}}), imq_soft_nan);
		ASSERT_GT (calc_imq_feature_on_spikes<FocusScoreFeature> (Nyxus::FeatureIMQ::FOCUS_SCORE, 1, 5, {{0, 2}}), 0.0);
	}
}

// The other side of that guard: a 2 x 2 ROI is the smallest a 2 x 2 grid fits, with 1 x 1 tiles.
// A one-pixel tile's Laplacian is a single value, whose variance is 0, so the score is a defined 0
// and not the soft-NaN.
void test_imq_local_focus_score_smallest_tiled_roi_mechanics()
{
	ASSERT_NEAR (calc_imq_feature_on_spikes<FocusScoreFeature> (Nyxus::FeatureIMQ::LOCAL_FOCUS_SCORE, 2, 2, {{0, 0}}),
		0.0, imq_mechanics_abs_tolerance);
}

// osized_calculate() reads its disk-backed image a whole row at a time through
// WriteImageMatrix_nontriv::get_row(). Every row it returns must equal the same row read pixel by
// pixel with yx(), and a row past the last one must be refused rather than returned as whatever the
// buffer held.
void test_imq_focus_score_ooc_row_read_mechanics()
{
	const int w = 5, h = 3;
	WriteImageMatrix_nontriv m ("nyxus_ut_imq_row_read", 1);
	m.allocate (w, h, 0);
	for (int row = 0; row < h; row++)
		for (int col = 0; col < w; col++)
			m.set_at (row, col, 10.0 * row + col + 1);

	std::vector<double> buf;
	for (int row = 0; row < h; row++)
	{
		m.get_row (row, buf);
		ASSERT_EQ (buf.size(), (size_t)w) << "row " << row;
		for (int col = 0; col < w; col++)
			ASSERT_EQ (buf[col], m.yx (row, col)) << "row " << row << ", col " << col;
	}

	ASSERT_THROW (m.get_row (h, buf), std::runtime_error);
}

// POWER_SPECTRUM_SLOPE counts a ring whose coefficients average at most 1e-14 of the root mean
// square coefficient as rounding. One grey level on a full-range 32-bit image stays above that: a
// 512 x 512 checkerboard of 0 and 4294967295 puts all its power off the fitted rings, so with one of
// its 0 pixels raised to 1 the fitted rings hold exactly the lone pixel's flat spectrum, at about
// 9e-13 of the root mean square coefficient. The slope is then the lone pixel's, not the 0 of an
// empty spectrum.
static std::vector<NyxusPixel> imq_faint_pixel_intensity (bool on_checkerboard)
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 512; y++)
		for (size_t x = 0; x < 512; x++)
		{
			unsigned int v = on_checkerboard && (x + y) % 2 ? 4294967295u : 0u;
			if (x == 100 && y == 200)
				v = 1;	// (100 + 200) is even, a 0 pixel of the checkerboard
			px.push_back (NyxusPixel {x, y, v});
		}
	return px;
}

// The two slopes differ by the transform's rounding of the checkerboard, measured 9.7e-14: SPEC 7's
// exact tier covers it
static const double imq_faint_pixel_abs_tolerance = 1e-9;

void test_imq_power_spectrum_slope_faint_ring_mechanics()
{
	std::vector<NyxusPixel> lone = imq_faint_pixel_intensity (false), both = imq_faint_pixel_intensity (true),
		mask = imq_all_ones_mask (512, 512);
	double lone_slope = calc_imq_feature_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE, lone.data(), mask.data(), mask.size());
	ASSERT_NE (lone_slope, 0.0);
	ASSERT_NEAR (calc_imq_feature_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE, both.data(), mask.data(), mask.size()),
		lone_slope, imq_faint_pixel_abs_tolerance);
}
