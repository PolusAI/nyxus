#pragma once

// 2D GLDZM invariants (SPEC 2): the distance map behind the zones' distances equals an exhaustive
// search pixel by pixel, and background around the ROI's box changes no feature. The feature values are
// vetted against MIRP in test_2d_gldzm_mirp.h.

#include <algorithm>
#include <cstdlib>
#include <utility>

#include "test_2d_gldzm_common.h"   // gtest, <string>, <vector>, GLDZMFeature, the settings and the disk

// calc_dist2border() against the definition: the smallest |dx| + |dy| to a pixel outside the ROI, where a
// one-pixel frame around the matrix stands for everything beyond it.
static void assert_2d_gldzm_border_distance (const std::vector<int>& roi, int w, int h, const std::string& what)
{
	SCOPED_TRACE (what);
	SimpleMatrix<int> dist (w, h);
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
			dist.yx (y, x) = roi[y * w + x];

	GLDZMFeature::calc_dist2border (dist);

	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			int want = 0;
			if (roi[y * w + x])
			{
				want = w + h;
				for (int v = -1; v <= h; v++)
					for (int u = -1; u <= w; u++)
						if (u < 0 || v < 0 || u == w || v == h || roi[v * w + u] == 0)
							want = std::min (want, std::abs (u - x) + std::abs (v - y));
			}
			EXPECT_EQ (dist.yx (y, x), want) << "row " << y << ", column " << x;
		}
}

// Solid boxes, down to one pixel and one row; a single hole, whose nearest pixels lie in every
// direction from it; and masks with scattered holes at several densities, wide and tall. The marks are 7
// rather than 1 in one of them: any nonzero value is a ROI pixel.
void test_2d_gldzm_border_distance_equals_exhaustive_search_invariant()
{
	assert_2d_gldzm_border_distance (std::vector<int> (1, 1), 1, 1, "one pixel");
	assert_2d_gldzm_border_distance (std::vector<int> (9, 1), 9, 1, "one row");
	assert_2d_gldzm_border_distance (std::vector<int> (9, 1), 1, 9, "one column");
	assert_2d_gldzm_border_distance (std::vector<int> (11 * 8, 7), 11, 8, "solid box");
	assert_2d_gldzm_border_distance (std::vector<int> (12, 0), 4, 3, "no ROI pixel");

	std::vector<int> one_hole (15 * 13, 1);
	one_hole[6 * 15 + 8] = 0;
	assert_2d_gldzm_border_distance (one_hole, 15, 13, "one hole");

	unsigned int seed = 12345;
	for (int one_in : {3, 10, 40})
		for (auto [w, h] : {std::pair<int, int> {17, 9}, {9, 17}, {16, 16}})
		{
			std::vector<int> roi;
			for (int i = 0; i < w * h; i++)
			{
				seed = seed * 1103515245u + 12345u;		// a fixed sequence, the same on every platform
				roi.push_back ((seed >> 16) % one_in != 0);
			}
			assert_2d_gldzm_border_distance (roi, w, h, "holes, one pixel in " + std::to_string (one_in)
				+ ", " + std::to_string (w) + "x" + std::to_string (h));
		}
}

// Background beside the ROI is outside it like the area beyond the matrix, so a bounding box larger than
// the ROI changes no feature. The disk is featurised in its tight box and in one with a background row
// and column past its last ones.
void test_2d_gldzm_loose_box_invariant()
{
	const Fsettings s = make_gldzm2d_settings (true);
	std::vector<std::vector<double>> fvals[2];		// tight box, larger box
	for (int widened = 0; widened < 2; widened++)
	{
		LR roidata;
		load_gldzm_2d_disk15_holed_roi (roidata);
		if (widened)
		{
			// the disk spans columns and rows 0..14; the box now ends one past them, as whole-slide mode's does
			roidata.aabb.update_x (15);
			roidata.aabb.update_y (15);
			roidata.aux_image_matrix.allocate (roidata.aabb.get_width(), roidata.aabb.get_height());
			roidata.aux_image_matrix.calculate_from_pixelcloud (roidata.raw_pixels, roidata.aabb);
		}
		GLDZMFeature f;
		f.calculate (roidata, s);
		roidata.initialize_fvals();
		f.save_value (roidata.fvals);
		fvals[widened] = roidata.fvals;
	}
	for (auto code : GLDZMFeature::featureset)
		EXPECT_EQ (fvals[1][(int) code][0], fvals[0][(int) code][0]) << (int) code;
}
