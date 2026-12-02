#pragma once

// What COVERED_IMAGE_INTENSITY_RANGE reports when there is no slide range to divide by, in RAM and out
// of core. Both paths answer 1: a ROI whose slide is unknown is taken as its own slide, and a slide
// whose range is zero is a constant one, which any ROI of it covers whole. A ratio of a range to a zero
// range is 0/0, and neither 0 nor a NaN says what the ROI covers.

#include "test_2d_firstorder_common.h"

// A ROI that names no scanned slide (slide_idx -1).
void test_2d_firstorder_covered_range_no_slide_mechanics()
{
	Dataset ds;
	auto [in_ram, ooc] = firstorder_2d_both_paths ({ 3, 9, 5 }, ds, -1);
	EXPECT_EQ (in_ram[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
	EXPECT_EQ (ooc[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
}

// A real-valued slide of finite samples over [10.25, 20.25] that also holds a NaN, read on the offset
// map: the finite samples store grey levels 10 to 20, the NaN level 0. A ROI holding the NaN and the
// slide's maximum spans levels 0 to 20, twice the slide's 10, and covers the slide whole: 1.
void test_2d_firstorder_covered_range_nonfinite_sample_mechanics()
{
	Dataset ds;
	SlideProps p;
	p.fp_phys_pivoxels = true;
	p.min_preroi_inten = p.min_allpix_inten = 10.25;
	p.max_preroi_inten = p.max_allpix_inten = 20.25;
	p.inten_map = IntenMap::offset;
	ds.dataset_props.push_back (p);
	auto [in_ram, ooc] = firstorder_2d_both_paths ({ 0, 15, 20 }, ds, 0);
	EXPECT_EQ (in_ram[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
	EXPECT_EQ (ooc[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
}

// A slide whose range is wider than the grey type, read on the offset map under preserve_hu: its top
// stores the grey type's maximum, where every narrowing saturates. A ROI from level 0 to that maximum
// spans the slide as stored and covers it whole: 1.
void test_2d_firstorder_covered_range_saturated_slide_mechanics()
{
	Dataset ds;
	SlideProps p;
	p.fp_phys_pivoxels = true;
	p.preserve_hu = true;
	p.min_preroi_inten = p.min_allpix_inten = -1.0e10;
	p.max_preroi_inten = p.max_allpix_inten = 1.0e10;
	p.inten_map = IntenMap::offset;
	p.inten_offset = -1.0e10;
	ds.dataset_props.push_back (p);
	ASSERT_EQ (p.to_grey_level (p.max_allpix_inten), 4294967295u) << "the fixture must saturate the grey type";
	auto [in_ram, ooc] = firstorder_2d_both_paths ({ 0, 7, 4294967295u }, ds, 0);
	EXPECT_EQ (in_ram[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
	EXPECT_EQ (ooc[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
}

// A segmented real-valued slide quantized over its masked pixels' range [0, 1] into 1024 levels, with
// an off-mask pixel at 2^30. A stored level stops at the map's top, 1024, while that pixel's grey
// coordinate is 1024 * 2^30 = 2^40, past the grey type's maximum; on this map it is not capped there.
// A ROI spanning the whole map, levels 0 to 1024, covers 2^-30 of the slide.
void test_2d_firstorder_covered_range_quantized_far_pixel_mechanics()
{
	Dataset ds;
	SlideProps p;
	p.fp_phys_pivoxels = true;
	p.min_preroi_inten = p.min_allpix_inten = 0.0;
	p.max_preroi_inten = 1.0;
	p.max_allpix_inten = 1073741824.0;		// 2^30
	p.inten_map = IntenMap::quantized;
	p.inten_offset = 0.0;
	p.inten_scale = 1.0 / 1024;
	p.inten_top_grey = 1024;
	ds.dataset_props.push_back (p);
	auto [in_ram, ooc] = firstorder_2d_both_paths ({ 0, 512, 1024 }, ds, 0);
	EXPECT_EQ (in_ram[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0 / 1073741824.0);
	EXPECT_EQ (ooc[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0 / 1073741824.0);
}

// A real-valued slide quantized over [0, 1] into 2^33 levels, more than the grey type holds: the
// loader stores the top half of the map at the grey type's maximum, 4294967295. A ROI from level 0 to
// that maximum spans the slide as stored and covers it whole: 1.
void test_2d_firstorder_covered_range_quantized_wide_map_mechanics()
{
	Dataset ds;
	SlideProps p;
	p.fp_phys_pivoxels = true;
	p.min_preroi_inten = p.min_allpix_inten = 0.0;
	p.max_preroi_inten = p.max_allpix_inten = 1.0;
	p.inten_map = IntenMap::quantized;
	p.inten_offset = 0.0;
	p.inten_scale = 1.0 / 8589934592.0;		// 2^-33
	p.inten_top_grey = 8589934592.0;		// 2^33
	ds.dataset_props.push_back (p);
	ASSERT_EQ (p.to_grey_level (p.max_allpix_inten), 4294967295u) << "the fixture must saturate the grey type";
	auto [in_ram, ooc] = firstorder_2d_both_paths ({ 0, 7, 4294967295u }, ds, 0);
	EXPECT_EQ (in_ram[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
	EXPECT_EQ (ooc[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
}

// A slide whose scanned range is zero: every pixel of it holds 7.
void test_2d_firstorder_covered_range_flat_slide_mechanics()
{
	Dataset ds;
	SlideProps p;
	p.min_preroi_inten = p.max_preroi_inten = p.min_allpix_inten = p.max_allpix_inten = 7.0;
	ds.dataset_props.push_back (p);
	auto [in_ram, ooc] = firstorder_2d_both_paths ({ 7, 7, 7 }, ds, 0);
	EXPECT_EQ (in_ram[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
	EXPECT_EQ (ooc[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
}
