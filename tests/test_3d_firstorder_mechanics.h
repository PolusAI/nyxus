#pragma once

// What 3COVERED_IMAGE_INTENSITY_RANGE reports when there is no volume range to divide by, in RAM and
// out of core: 1, as in 2D (see test_2d_firstorder_mechanics.h).

#include "../src/nyx/featureset.h"
#include "test_3d_firstorder_common.h"

// A ROI that names no scanned volume (slide_idx -1).
void test_3d_firstorder_covered_range_no_slide_mechanics()
{
	Dataset ds;
	auto [in_ram, ooc] = firstorder_3d_both_paths ({ 3, 9, 5 }, ds, -1);
	EXPECT_EQ (in_ram[(int)Feature3D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
	EXPECT_EQ (ooc[(int)Feature3D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
}

// A volume whose scanned range is zero: every voxel of it holds 7.
void test_3d_firstorder_covered_range_flat_slide_mechanics()
{
	Dataset ds;
	SlideProps p;
	p.min_preroi_inten = p.max_preroi_inten = p.min_allpix_inten = p.max_allpix_inten = 7.0;
	ds.dataset_props.push_back (p);
	auto [in_ram, ooc] = firstorder_3d_both_paths ({ 7, 7, 7 }, ds, 0);
	EXPECT_EQ (in_ram[(int)Feature3D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
	EXPECT_EQ (ooc[(int)Feature3D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
}
