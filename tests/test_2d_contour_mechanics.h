#pragma once

#include "test_2d_contour_common.h"

// LR::merge_multicontour lists every contour pixel once, where it is first met, so a border all of whose
// pixels an earlier border holds adds none. Here the second border's pixels all lie on the first.
void test_2d_contour_merge_skips_covered_border_mechanics()
{
	LR r (1);
	r.multicontour_ = { { Pixel2(4, 4, 1), Pixel2(5, 4, 1), Pixel2(5, 5, 1) }, { Pixel2(5, 4, 1), Pixel2(5, 5, 1) }, { Pixel2(9, 9, 1) } };
	r.merge_multicontour();
	ASSERT_EQ(r.contour_pixels_, (std::vector<Pixel2>{ Pixel2(4, 4, 1), Pixel2(5, 4, 1), Pixel2(5, 5, 1), Pixel2(9, 9, 1) }));
}
