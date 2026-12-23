#pragma once

#include <gtest/gtest.h>

#include "test_imq_common.h"                     // fixture: calc_imq_feature_on, imq_all_ones_mask, the ROI builders, and FeatureIMQ via featureset.h
#include "test_ref_vals.h"                       // ref_vals_map, and <string> for the helper
#include "../src/nyx/features/sharpness.h"       // SharpnessFeature

// Reference oracle for SHARPNESS (SPEC 2 / 6.1), the DOM measure of Kumar, Chen, Doermann, "Sharpness
// estimation for document and scene images", ICPR 2012.
// tool=pydom 0.1 (github.com/umang-singhal/pydom at 2554af8), DOM.get_sharpness() at its defaults,
// width 2, sharpness threshold 2, edge threshold 0.0001;
// env=nyxus_mirp (conda); recipe=imq.sharpness_pydom; generator=tests/vetting/oracles/gen_imq_pydom.py.
//
// pydom is GPL-3.0: the generator invokes it and nothing of it is in this repository.
//
// The cells: the im_quality fixture; pseudo-random 16-bit grey levels, 70 x 45; a two-level disk,
// 96 x 80; a constant ROI, which has no sharp edge pixel and scores 0; an ellipse inscribed in a
// 48 x 40 box, whose outside is 0 in the image matrix, as in the array pydom is given; a 16-bit image
// whose faint steps lie on both sides of the edge threshold; and a paraboloid, many of whose pixels
// have a ratio of sums of exactly 2, the threshold.
//
// The last cell's pin is pydom run with its median-filtered image in grey levels. As shipped it divides
// that image by 255 first, which rounds the sums and drops some of the exact ties below the
// threshold: 0.14834230321033778 there. The ratio does not depend on the scale, and Nyxus sums
// integers. On the other cells the two runs are the same number. See
// tests/vetting/audit/imq_pydom_vetting_report.md.
static const ref_vals_map<double> imq_pydom_ref_vals {
	{"SHARPNESS", 0.54592951157710823},
	{"SHARPNESS_RANDOM", 0.91041101350936771},
	{"SHARPNESS_DISK", 0.75428786294943995},
	{"SHARPNESS_CONSTANT", 0.0},
	{"SHARPNESS_ELLIPSE_MASK", 0.98570834832008647},
	{"SHARPNESS_FAINT_STEPS", 0.93428943532853914},
	{"SHARPNESS_TIES", 0.15439405201740106}
};

// SPEC 7's exact tier, an absolute band. Both sides count the same pixels, so the residual is that of
// two divisions and a square root.
static const double imq_pydom_abs_tolerance = 1e-9;

// The feature enum is on the CALL line because audit/scan_imq_coverage.py attributes coverage from the
// assertion line
static void assert_imq_pydom_on (Nyxus::FeatureIMQ feature, const std::string& pin_name,
	const std::vector<NyxusPixel>& intensity, const std::vector<NyxusPixel>& mask)
{
	SCOPED_TRACE (std::string("PYDOM__") + pin_name);

	// .at() on a const table: operator[] would default-insert a missing key and compare against
	// the zero it just created, so a missing pin would read as a golden of 0
	ASSERT_TRUE (imq_pydom_ref_vals.count(pin_name) > 0) << pin_name;

	ASSERT_NEAR (calc_imq_feature_on<SharpnessFeature> (feature, intensity.data(), mask.data(), mask.size()),
		imq_pydom_ref_vals.at(pin_name), imq_pydom_abs_tolerance) << pin_name;
}

void test_imq_sharpness_pydom()
{
	const size_t n = sizeof(im_quality_mask) / sizeof(NyxusPixel);
	assert_imq_pydom_on (Nyxus::FeatureIMQ::SHARPNESS, "SHARPNESS",
		std::vector<NyxusPixel> (im_quality_intensity, im_quality_intensity + n),
		std::vector<NyxusPixel> (im_quality_mask, im_quality_mask + n));
}

void test_imq_sharpness_random_pydom()
{
	assert_imq_pydom_on (Nyxus::FeatureIMQ::SHARPNESS, "SHARPNESS_RANDOM",
		imq_lcg16_intensity (70, 45), imq_all_ones_mask (70, 45));
}

void test_imq_sharpness_disk_pydom()
{
	assert_imq_pydom_on (Nyxus::FeatureIMQ::SHARPNESS, "SHARPNESS_DISK",
		imq_disk_96x80_intensity(), imq_all_ones_mask (96, 80));
}

void test_imq_sharpness_constant_pydom()
{
	assert_imq_pydom_on (Nyxus::FeatureIMQ::SHARPNESS, "SHARPNESS_CONSTANT",
		imq_constant_40x40_intensity(), imq_all_ones_mask (40, 40));
}

void test_imq_sharpness_ellipse_mask_pydom()
{
	assert_imq_pydom_on (Nyxus::FeatureIMQ::SHARPNESS, "SHARPNESS_ELLIPSE_MASK",
		imq_lcg16_intensity (48, 40), imq_ellipse_mask_48x40_mask());
}

// 30 x 24: 1, 4, 7, 10 in blocks of 3 x 4 pixels on the left 20 columns, 60000 on the rest. The largest
// gradient along either axis is near 30000, which puts the edge threshold near a gradient of 3: a block
// step of 3 grey levels has a gradient of 1.5 and is no edge, one of 9 has 4.5 and is one.
static std::vector<NyxusPixel> imq_faint_steps_30x24_intensity()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 24; y++)
		for (size_t x = 0; x < 30; x++)
			px.push_back (NyxusPixel {x, y, x >= 20 ? 60000u : (unsigned int)(1 + 3 * ((x / 3 + y / 4) % 4))});
	return px;
}

void test_imq_sharpness_faint_steps_pydom()
{
	assert_imq_pydom_on (Nyxus::FeatureIMQ::SHARPNESS, "SHARPNESS_FAINT_STEPS",
		imq_faint_steps_30x24_intensity(), imq_all_ones_mask (30, 24));
}

// 30 x 24: (x^2 + y^2) / 8, rounded down
static std::vector<NyxusPixel> imq_paraboloid_30x24_intensity()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 24; y++)
		for (size_t x = 0; x < 30; x++)
			px.push_back (NyxusPixel {x, y, (unsigned int)((x * x + y * y) / 8)});
	return px;
}

void test_imq_sharpness_ties_pydom()
{
	assert_imq_pydom_on (Nyxus::FeatureIMQ::SHARPNESS, "SHARPNESS_TIES",
		imq_paraboloid_30x24_intensity(), imq_all_ones_mask (30, 24));
}
