#pragma once

#include <gtest/gtest.h>

#include "test_imq_common.h"                      // fixture: calc_imq_feature, imq_all_ones_mask, the ROI builders, and FeatureIMQ via featureset.h
#include "test_ref_vals.h"                        // ref_vals_map, and <string> for the helper
#include "../src/nyx/features/power_spectrum.h"   // PowerSpectrumFeature
#include "../src/nyx/features/saturation.h"       // SaturationFeature

// CellProfiler oracle for the image-quality features MIN_SATURATION, MAX_SATURATION and
// POWER_SPECTRUM_SLOPE (SPEC 2 / 6.1: correctness claims live in oracle files, never in
// _regression files).
// tool=CellProfiler 4.2.8, cellprofiler.modules.MeasureImageQuality.calculate_saturation() and
// calculate_power_spectrum() (centrosome 1.2.3 radial_power_spectrum.rps);
// env=nyxus_cellprofiler (conda); recipes=imq.saturation_observed_extremum, imq.power_spectrum_cellprofiler;
// generator=tests/vetting/oracles/gen_imq_cellprofiler.py.
//
// Both tools use the same convention -- the fraction of pixels equal to the image's own observed
// extremum, not a fixed bit-depth threshold -- and both count the same 18 and 16 of the 96 pixels.
// MIN_SATURATION agrees bit for bit, because 18/96 = 0.1875 is exact in binary. MAX_SATURATION
// differs by one ulp, 2.8e-17 absolute (1.7e-16 relative): CellProfiler reports a PERCENTAGE, and
// 100.0*16/96 divided by 100.0 is one ulp above the 16/96 Nyxus computes. The pins carry
// CellProfiler's digits, so MAX_SATURATION's last digit is 9 rather than the 6 Nyxus produces. See
// tests/vetting/audit/imq_cellprofiler_vetting_report.md.
//
// Two more cells pin what the fixture does not reach. On a constant ROI (4 x 4, min == max) each
// extreme is counted on its own, so both fractions are 1. Under a mask narrower than its bounding box
// (5 of the 16 pixels of a 4 x 4 box) only the masked pixels are counted: one of the five is the
// smallest and one the largest, 1/5 each. CellProfiler runs that cell with its own image mask.
//
// CellProfiler's FocusScore / LocalFocusScore are a *different* statistic from Nyxus' (normalized
// variance of the raw image vs variance of the Laplacian), so they are not vetted here -- see
// test_imq_opencv.h.
//
// POWER_SPECTRUM_SLOPE is pinned at the three cells CellProfiler's algorithm has: a short side
// under 24 px leaves no radius to fit (the im_quality fixture, 8 px wide); 24 to 31 px leaves one,
// radius 2, and a line through one point has no slope (a 24 x 24 ROI); from 32 px on the fit runs
// (a 70 x 45 pseudo-random ROI and a 96 x 80 disk, neither side a power of 2, and a 64 x 45
// pseudo-random ROI, whose 64 px side the transform takes without Bluestein). CellProfiler's
// value in the first two cells is 0 by the same rule Nyxus applies. A constant ROI is 0 in both
// tools although it is wide enough to fit. On a ROI whose median absolute deviation from the mean
// is 0, CellProfiler reading it as a 16-bit image keeps a rounding residue and fits, and Nyxus
// fits without the division. The
// last cells are masks narrower than their box, an ellipse inscribed in a 48 x 40 box and a
// diagonal band over 28% of a 64 x 64 one: both tools set the box pixels outside the mask to the
// mean of the pixels inside before the transform; on the band, once more with a mean that is exact
// in floating point. A 40 x 40 checkerboard has no power on the fitted rings, and both tools give 0.
static const ref_vals_map<double> imq_cellprofiler_ref_vals {
	{"MIN_SATURATION", 0.1875},
	{"MAX_SATURATION", 0.16666666666666669},
	{"MIN_SATURATION_CONSTANT_ROI", 1.0},
	{"MAX_SATURATION_CONSTANT_ROI", 1.0},
	{"MIN_SATURATION_NARROW_MASK", 0.2},
	{"MAX_SATURATION_NARROW_MASK", 0.2},
	{"POWER_SPECTRUM_SLOPE", 0.0},
	{"POWER_SPECTRUM_SLOPE_ONE_RADIUS", 0.0},
	{"POWER_SPECTRUM_SLOPE_RANDOM", 1.0866060272907354},
	{"POWER_SPECTRUM_SLOPE_DISK", -2.6419873400551723},
	{"POWER_SPECTRUM_SLOPE_POW2_SIDE", 1.3103907800297123},
	{"POWER_SPECTRUM_SLOPE_CONSTANT", 0.0},
	{"POWER_SPECTRUM_SLOPE_ZERO_MAD", 2.4450146894826243},
	{"POWER_SPECTRUM_SLOPE_ELLIPSE_MASK", 1.1635716864254535},
	{"POWER_SPECTRUM_SLOPE_BAND_MASK", 1.5155943401938861},
	{"POWER_SPECTRUM_SLOPE_EXACT_MEAN_MASK", -2.6131108346477512},
	{"POWER_SPECTRUM_SLOPE_CHECKERBOARD", 0.0}
};

// SPEC 7's exact tier verbatim: an absolute band, so ASSERT_NEAR rather than the relative agrees_gt
// the looser-tiered files use. The worst residual the band covers is the 2.8e-17 percent-conversion
// ulp on MAX_SATURATION; the other saturations' is 0, and so is every slope pinned at 0.
static const double imq_cellprofiler_abs_tolerance = 1e-9;

// The band of a computed slope. cellprofiler_core.image.Image stores every image as float32, so
// CellProfiler takes the transform of a single-precision image and FFTPACK computes it in single
// precision; Nyxus computes in double. Measured: 2.0e-7 on POWER_SPECTRUM_SLOPE_RANDOM, 7.8e-8 on
// POWER_SPECTRUM_SLOPE_POW2_SIDE, 7.4e-8 on POWER_SPECTRUM_SLOPE_DISK, 3.2e-7 on
// POWER_SPECTRUM_SLOPE_ELLIPSE_MASK, 7.5e-8 on POWER_SPECTRUM_SLOPE_BAND_MASK, 4.9e-8 on
// POWER_SPECTRUM_SLOPE_EXACT_MEAN_MASK and 1.2e-7 on POWER_SPECTRUM_SLOPE_ZERO_MAD. centrosome's rps run on the same arrays in float64 agrees with
// Nyxus to 3e-14, so the residual is CellProfiler's float32 storage.
static const double imq_cellprofiler_slope_abs_tolerance = 1e-6;

// The pin key is the feature plus the cell for the cells outside the im_quality fixture, so no two
// cells share a golden. The feature enum is on the CALL line because audit/scan_imq_coverage.py
// attributes coverage from the assertion line; the key may wrap, since it reads the keys over the
// whole function.
template <class F>
static void assert_imq_cellprofiler_on (Nyxus::FeatureIMQ feature, const std::string& pin_name,
	const std::vector<NyxusPixel>& intensity, const std::vector<NyxusPixel>& mask, double abs_tolerance)
{
	SCOPED_TRACE (std::string("CELLPROFILER__") + pin_name);

	// .at() on a const table: operator[] would default-insert a missing key and compare against
	// the zero it just created, so a missing pin would read as a golden of 0
	ASSERT_TRUE (imq_cellprofiler_ref_vals.count(pin_name) > 0) << pin_name;

	ASSERT_NEAR (calc_imq_feature_on<F> (feature, intensity.data(), mask.data(), mask.size()),
		imq_cellprofiler_ref_vals.at(pin_name), abs_tolerance) << pin_name;
}

template <class F>
static void assert_imq_cellprofiler (Nyxus::FeatureIMQ feature, const std::string& feature_name)
{
	SCOPED_TRACE (std::string("CELLPROFILER__") + feature_name);

	// .at() on a const table: operator[] would default-insert a missing key and compare against
	// the zero it just created, so a missing pin would read as a golden of 0
	ASSERT_TRUE (imq_cellprofiler_ref_vals.count(feature_name) > 0) << feature_name;

	ASSERT_NEAR (calc_imq_feature<F>(feature),
		imq_cellprofiler_ref_vals.at(feature_name), imq_cellprofiler_abs_tolerance) << feature_name;
}

void test_imq_min_saturation_cellprofiler()
{
	assert_imq_cellprofiler_on<SaturationFeature> (Nyxus::FeatureIMQ::MIN_SATURATION, "MIN_SATURATION",
		imq_quality_image_intensity(), imq_all_ones_mask (8, 12), imq_cellprofiler_abs_tolerance);
}

void test_imq_max_saturation_cellprofiler()
{
	assert_imq_cellprofiler_on<SaturationFeature> (Nyxus::FeatureIMQ::MAX_SATURATION, "MAX_SATURATION",
		imq_quality_image_intensity(), imq_all_ones_mask (8, 12), imq_cellprofiler_abs_tolerance);
}

// 4 x 4 of grey level 7
static std::vector<NyxusPixel> imq_constant_roi_intensity()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 4; y++)
		for (size_t x = 0; x < 4; x++)
			px.push_back (NyxusPixel {x, y, 7u});
	return px;
}

// 4 x 4, all values distinct and none 0
static std::vector<NyxusPixel> imq_narrow_mask_intensity()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 4; y++)
		for (size_t x = 0; x < 4; x++)
			px.push_back (NyxusPixel {x, y, (unsigned int)(10 + x + 4 * y)});
	return px;
}

static std::vector<NyxusPixel> imq_narrow_mask_mask()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 4; y++)
		for (size_t x = 0; x < 4; x++)
		{
			// the 2 x 2 top-left block plus the far corner: keeps the AABB the full 4 x 4 while
			// leaving 11 in-box pixels out of the mask
			bool in = (x < 2 && y < 2) || (x == 3 && y == 3);
			px.push_back (NyxusPixel {x, y, in ? 1u : 0u});
		}
	return px;
}

void test_imq_min_saturation_constant_roi_cellprofiler()
{
	assert_imq_cellprofiler_on<SaturationFeature> (Nyxus::FeatureIMQ::MIN_SATURATION,
		"MIN_SATURATION_CONSTANT_ROI", imq_constant_roi_intensity(), imq_all_ones_mask (4, 4),
		imq_cellprofiler_abs_tolerance);
}

void test_imq_max_saturation_constant_roi_cellprofiler()
{
	assert_imq_cellprofiler_on<SaturationFeature> (Nyxus::FeatureIMQ::MAX_SATURATION,
		"MAX_SATURATION_CONSTANT_ROI", imq_constant_roi_intensity(), imq_all_ones_mask (4, 4),
		imq_cellprofiler_abs_tolerance);
}

void test_imq_min_saturation_narrow_mask_cellprofiler()
{
	assert_imq_cellprofiler_on<SaturationFeature> (Nyxus::FeatureIMQ::MIN_SATURATION,
		"MIN_SATURATION_NARROW_MASK", imq_narrow_mask_intensity(), imq_narrow_mask_mask(),
		imq_cellprofiler_abs_tolerance);
}

void test_imq_max_saturation_narrow_mask_cellprofiler()
{
	assert_imq_cellprofiler_on<SaturationFeature> (Nyxus::FeatureIMQ::MAX_SATURATION,
		"MAX_SATURATION_NARROW_MASK", imq_narrow_mask_intensity(), imq_narrow_mask_mask(),
		imq_cellprofiler_abs_tolerance);
}

// ---------------------------------------------------------------------------------------------
// POWER_SPECTRUM_SLOPE. gen_imq_cellprofiler.py builds the same arrays from the same integer
// formulas and runs MeasureImageQuality on each. A change to a builder here has to be made there
// too, and one to a builder in test_imq_common.h there and in gen_imq_pydom.py, or the generators
// stop vetting these pins.

// 24 x 24, short side 24 to 31: one radius. A modular ramp, integer-valued and textured.
static std::vector<NyxusPixel> imq_one_radius_24x24_intensity()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 24; y++)
		for (size_t x = 0; x < 24; x++)
			px.push_back (NyxusPixel {x, y, (unsigned int)(1 + (x * 7 + y * 13) % 64)});
	return px;
}

// 40 x 40 of grey level 1000, except 1003 at x = 0..9 of row 0 and 997 at x = 0..9 of row 1. The
// mean is exactly 1000, so 1580 of the 1600 absolute deviations are 0 and so is their median.
// CellProfiler, reading the 16-bit image scaled by 1/65535 in float32, keeps a residue and fits.
static std::vector<NyxusPixel> imq_zero_mad_40x40_intensity()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 40; y++)
		for (size_t x = 0; x < 40; x++)
			px.push_back (NyxusPixel {x, y, x < 10 && y == 0 ? 1003u : x < 10 && y == 1 ? 997u : 1000u});
	return px;
}

void test_imq_power_spectrum_slope_cellprofiler()
{
	assert_imq_cellprofiler<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE, "POWER_SPECTRUM_SLOPE");
}

void test_imq_power_spectrum_slope_one_radius_cellprofiler()
{
	assert_imq_cellprofiler_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE,
		"POWER_SPECTRUM_SLOPE_ONE_RADIUS", imq_one_radius_24x24_intensity(), imq_all_ones_mask (24, 24),
		imq_cellprofiler_abs_tolerance);
}

// The pseudo-random ROIs are imq_lcg16_intensity() at 70 x 45 and 64 x 45. Both sides clear the
// 32 px of a fit, and the fit runs over radii 2 to 4. The power per coefficient is flat, so the
// ring sums grow with the ring and the slope is positive.
void test_imq_power_spectrum_slope_random_cellprofiler()
{
	assert_imq_cellprofiler_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE,
		"POWER_SPECTRUM_SLOPE_RANDOM", imq_lcg16_intensity (70, 45), imq_all_ones_mask (70, 45),
		imq_cellprofiler_slope_abs_tolerance);
}

void test_imq_power_spectrum_slope_pow2_side_cellprofiler()
{
	assert_imq_cellprofiler_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE,
		"POWER_SPECTRUM_SLOPE_POW2_SIDE", imq_lcg16_intensity (64, 45), imq_all_ones_mask (64, 45),
		imq_cellprofiler_slope_abs_tolerance);
}

// The disk's power falls with frequency, so the slope is negative; the radii run from 2 to 9.
void test_imq_power_spectrum_slope_disk_cellprofiler()
{
	assert_imq_cellprofiler_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE,
		"POWER_SPECTRUM_SLOPE_DISK", imq_disk_96x80_intensity(), imq_all_ones_mask (96, 80),
		imq_cellprofiler_slope_abs_tolerance);
}

void test_imq_power_spectrum_slope_constant_cellprofiler()
{
	assert_imq_cellprofiler_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE,
		"POWER_SPECTRUM_SLOPE_CONSTANT", imq_constant_40x40_intensity(), imq_all_ones_mask (40, 40),
		imq_cellprofiler_abs_tolerance);
}

void test_imq_power_spectrum_slope_zero_mad_cellprofiler()
{
	assert_imq_cellprofiler_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE,
		"POWER_SPECTRUM_SLOPE_ZERO_MAD", imq_zero_mad_40x40_intensity(), imq_all_ones_mask (40, 40),
		imq_cellprofiler_slope_abs_tolerance);
}

// Unfilled, the corners outside the ellipse would read 0 and the mask outline would add power at
// every frequency.
void test_imq_power_spectrum_slope_ellipse_mask_cellprofiler()
{
	assert_imq_cellprofiler_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE,
		"POWER_SPECTRUM_SLOPE_ELLIPSE_MASK", imq_lcg16_intensity (48, 40), imq_ellipse_mask_48x40_mask(),
		imq_cellprofiler_slope_abs_tolerance);
}

// A diagonal band |x - y| <= 9 across a 64 x 64 box of pseudo-random 16-bit grey levels: it touches
// all four sides and covers 28% of the box. More than half the deviations from the mean are then
// those of the filled pixels, |fill - mean|, 0 in exact arithmetic. CellProfiler's float32 image
// keeps a rounding residue there and fits, and Nyxus fits as well, unscaled where its residue is 0;
// the slope does not depend on that scale.
static std::vector<NyxusPixel> imq_band_mask_64x64_mask()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 64; y++)
		for (size_t x = 0; x < 64; x++)
			px.push_back (NyxusPixel {x, y, (x > y ? x - y : y - x) <= 9 ? 1u : 0u});
	return px;
}

void test_imq_power_spectrum_slope_band_mask_cellprofiler()
{
	assert_imq_cellprofiler_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE,
		"POWER_SPECTRUM_SLOPE_BAND_MASK", imq_lcg16_intensity (64, 64), imq_band_mask_64x64_mask(),
		imq_cellprofiler_slope_abs_tolerance);
}

// The band mask over 1000 + 50 (x - y), 1000 outside the band. The band holds as many pixels at
// x - y = k as at -k, so the mean inside it is exactly 1000 and so is the fill, and in Nyxus every
// deviation of a filled pixel is exactly 0. CellProfiler reads the image as 16-bit, scaled by
// 1/65535 in float32, keeps a residue and fits.
static std::vector<NyxusPixel> imq_exact_mean_64x64_intensity()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 64; y++)
		for (size_t x = 0; x < 64; x++)
		{
			long d = (long) x - (long) y;
			px.push_back (NyxusPixel {x, y, (unsigned int)(d >= -9 && d <= 9 ? 1000 + 50 * d : 1000)});
		}
	return px;
}

void test_imq_power_spectrum_slope_exact_mean_mask_cellprofiler()
{
	assert_imq_cellprofiler_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE,
		"POWER_SPECTRUM_SLOPE_EXACT_MEAN_MASK", imq_exact_mean_64x64_intensity(), imq_band_mask_64x64_mask(),
		imq_cellprofiler_slope_abs_tolerance);
}

// 40 x 40, 100 where x + y is odd and 0 elsewhere. All its power is at the folded frequency 19 on
// both axes, outside the fitted radii 2 to 4, which hold only the transform's rounding.
static std::vector<NyxusPixel> imq_checkerboard_40x40_intensity()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 40; y++)
		for (size_t x = 0; x < 40; x++)
			px.push_back (NyxusPixel {x, y, (x + y) % 2 ? 100u : 0u});
	return px;
}

void test_imq_power_spectrum_slope_checkerboard_cellprofiler()
{
	assert_imq_cellprofiler_on<PowerSpectrumFeature> (Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE,
		"POWER_SPECTRUM_SLOPE_CHECKERBOARD", imq_checkerboard_40x40_intensity(), imq_all_ones_mask (40, 40),
		imq_cellprofiler_abs_tolerance);
}
