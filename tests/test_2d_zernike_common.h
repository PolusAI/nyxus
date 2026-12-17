#pragma once

// The fixture the 2D Zernike tests share. gtest is deliberately absent: this file builds a ROI and a
// settings bundle and asserts nothing - the files that include it bring gtest in themselves, and
// SPEC 6.3.1 keeps every golden table with the assertions that read it.

// Every include below is named for a symbol this file uses directly rather than left to arrive
// transitively: <vector> for calculate_zernike_2d_values' parameter type.
#include <vector>

#include "../src/nyx/feature_settings.h"        // Fsettings
#include "../src/nyx/features/zernike.h"        // ZernikeFeature
#include "../src/nyx/roi_cache.h"               // LR
#include "test_data.h"                          // NyxusPixel, shape2d_morphology_{intensity,mask}
#include "test_main_nyxus.h"                    // load_masked_test_roi_data, make_shape2d_settings

// The 8x8 shape2d fixture at make_shape2d_settings() - a single 26-pixel concave ROI with one
// interior hole, carrying an asymmetric intensity gradient. ZernikeFeature reads the ROI's image
// matrix and nothing any other feature produces, so the loader is the whole prerequisite; the
// family builds its own ROI rather than borrowing the morphology fixture (SPEC 6.3.1).
// Recipe zernike.shape2d_native in tests/vetting/config_recipes.md.
static void build_zernike_2d_roi (LR& roidata)
{
	Fsettings s = make_shape2d_settings();

	load_masked_test_roi_data(
		roidata,
		shape2d_morphology_intensity,
		shape2d_morphology_mask,
		sizeof(shape2d_morphology_mask) / sizeof(NyxusPixel));
	roidata.initialize_fvals();

	ZernikeFeature zernike;
	zernike.calculate(roidata, s);
	zernike.save_value(roidata.fvals);
}

// The same ROI, returning only the feature values the tables read.
static void calculate_zernike_2d_values (std::vector<std::vector<double>>& fvals)
{
	LR roidata(101);
	build_zernike_2d_roi(roidata);
	fvals = roidata.fvals;
}

// A 3x3 ROI, [[1,2,1],[2,4,2],[1,2,1]], whose intensity centroid falls exactly on its middle pixel:
// that pixel sits at the centre of the unit disk, r = 0, where only the m = 0 radial polynomials are
// non-zero. Every pixel is inside the disk, so A(0,0) is 1/pi. Placed away from the image origin.
static const NyxusPixel zernike_2d_centred_intensity[] = {
	{5, 7, 1}, {6, 7, 2}, {7, 7, 1},
	{5, 8, 2}, {6, 8, 4}, {7, 8, 2},
	{5, 9, 1}, {6, 9, 2}, {7, 9, 1},
};

// The same box with one corner raised to 3, [[1,2,1],[2,4,2],[1,2,3]], which moves the intensity
// centroid off every pixel centre, so no pixel lies at r = 0.
static const NyxusPixel zernike_2d_off_centre_intensity[] = {
	{5, 7, 1}, {6, 7, 2}, {7, 7, 1},
	{5, 8, 2}, {6, 8, 4}, {7, 8, 2},
	{5, 9, 1}, {6, 9, 2}, {7, 9, 3},
};

// Both 3x3 fixtures cover their whole box.
static const NyxusPixel zernike_2d_3x3_mask[] = {
	{5, 7, 1}, {6, 7, 1}, {7, 7, 1},
	{5, 8, 1}, {6, 8, 1}, {7, 8, 1},
	{5, 9, 1}, {6, 9, 1}, {7, 9, 1},
};

// Loads a 3x3 fixture into 'roidata' and measures ZERNIKE2D on it through the entry point the
// in-RAM reduction calls.
static void build_zernike_2d_3x3_roi (LR& roidata, const NyxusPixel* intensity)
{
	Fsettings s = make_shape2d_settings();

	load_masked_test_roi_data(roidata, intensity, zernike_2d_3x3_mask,
		sizeof(zernike_2d_3x3_mask) / sizeof(NyxusPixel));
	roidata.initialize_fvals();

	ZernikeFeature::extract(roidata, s);
}

// The same, with pixels of size (sx, sy), through the entry point the anisotropic workflows call
// for the features they measure on the pixels as acquired.
static void build_zernike_2d_3x3_roi_anisotropic (LR& roidata, const NyxusPixel* intensity, double sx, double sy)
{
	Fsettings s = make_shape2d_settings();

	load_masked_test_roi_data(roidata, intensity, zernike_2d_3x3_mask,
		sizeof(zernike_2d_3x3_mask) / sizeof(NyxusPixel));
	roidata.initialize_fvals();

	ZernikeFeature::extract(roidata, s, sx, sy);
}
