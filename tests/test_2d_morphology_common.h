#pragma once

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../src/nyx/roi_cache.h"
#include "../src/nyx/features/basic_morphology.h"
#include "../src/nyx/features/contour.h"
#include "../src/nyx/features/convex_hull.h"
#include "../src/nyx/features/ellipse_fitting.h"
#include "../src/nyx/features/extrema.h"
#include "../src/nyx/features/roi_radius.h"
#include "../src/nyx/features/euler_number.h"
#include "../src/nyx/features/geodetic_len_thickness.h"
#include "../src/nyx/features/erosion.h"
#include "../src/nyx/features/fractal_dim.h"
#include "../src/nyx/features/circle.h"
#include "../src/nyx/features/caliper.h"
#include "../src/nyx/features/chords.h"
#include "../src/nyx/features/hexagonality_polygonality.h"
#include "../src/nyx/features/neighbors.h"
#include "test_data.h"
#include "test_main_nyxus.h"   // shared config: make_shape2d_settings

#include <filesystem>
#include <memory>
#include "../src/nyx/grayscale_tiff.h"

// The 2D shape features the morphology assertions read off the 8x8 shape2d fixture: basic
// morphology, contour, hull, ellipse fit, extrema, radii, Euler number, fractal dimension,
// circles, geodetic length, calipers, chords and erosions. One ROI, one pass -- the feature
// classes are independent, so a caller that reads only a few of them still gets the same numbers
// it would from a narrower fixture. Radial distribution and Zernike are not here: they are other
// families' features, and each builds the ROI it measures in its own file (SPEC 6.3.1).
static void calculate_shape2d_feature_values(std::vector<std::vector<double>>& fvals)
{
	Fsettings s = make_shape2d_settings();

	LR roidata(101);
	load_masked_test_roi_data(
		roidata,
		shape2d_morphology_intensity,
		shape2d_morphology_mask,
		sizeof(shape2d_morphology_mask) / sizeof(NyxusPixel));
	roidata.initialize_fvals();

	BasicMorphologyFeatures basic;
	basic.calculate(roidata, s);
	basic.save_value(roidata.fvals);

	ContourFeature contour;
	contour.calculate(roidata, s);
	contour.save_value(roidata.fvals);

	ConvexHullFeature hull;
	hull.calculate(roidata, s);
	hull.save_value(roidata.fvals);

	EllipseFittingFeature ellipse;
	ellipse.calculate(roidata, s);
	ellipse.save_value(roidata.fvals);

	ExtremaFeature extrema;
	extrema.calculate(roidata, s);
	extrema.save_value(roidata.fvals);

	RoiRadiusFeature radius;
	radius.calculate(roidata, s);
	radius.save_value(roidata.fvals);

	EulerNumberFeature euler;
	euler.calculate(roidata, s);
	euler.save_value(roidata.fvals);

	FractalDimensionFeature fractal;
	fractal.calculate(roidata, s);
	fractal.save_value(roidata.fvals);

	EnclosingInscribingCircumscribingCircleFeature circle;
	circle.calculate(roidata, s);
	circle.save_value(roidata.fvals);

	GeodeticLengthThicknessFeature geodetic;
	geodetic.calculate(roidata, s);
	geodetic.save_value(roidata.fvals);

	CaliperFeretFeature feret;
	feret.calculate(roidata, s);
	feret.save_value(roidata.fvals);

	CaliperMartinFeature martin;
	martin.calculate(roidata, s);
	martin.save_value(roidata.fvals);

	CaliperNassensteinFeature nassenstein;
	nassenstein.calculate(roidata, s);
	nassenstein.save_value(roidata.fvals);

	ChordsFeature chords;
	chords.calculate(roidata, s);
	chords.save_value(roidata.fvals);

	ErosionPixelsFeature erosion;
	erosion.calculate(roidata, s);
	erosion.save_value(roidata.fvals);

	fvals = roidata.fvals;
}

// The erosion features of the bitten square in test_data.h, computed on their own as in a run that
// asks for nothing else: the erosion builds the ROI's convex hull itself.
static void calculate_erosion_bitten_square_values(std::vector<std::vector<double>>& fvals)
{
	Fsettings s = make_shape2d_settings();

	LR roidata(102);
	const size_t n = sizeof(erosion_bitten_square_mask) / sizeof(NyxusPixel);
	load_masked_test_roi_data(roidata, erosion_bitten_square_mask, erosion_bitten_square_mask, n);
	roidata.initialize_fvals();

	ErosionPixelsFeature erosion;
	erosion.calculate(roidata, s);
	erosion.save_value(roidata.fvals);

	fvals = roidata.fvals;
}

// The multi-ROI neighborhood scene, one LR per label: hexagonality and polygonality need the
// neighbor reduction, so every ROI gets its shape features and then NeighborsFeature runs over
// the whole set.
static void calculate_polygonality_scene_feature_values(std::unordered_map<int, LR>& roiData)
{
	Fsettings s = make_shape2d_settings();
	s[static_cast<int>(NyxSetting::PIXELSIZEUM)].rval = 1.0;
	std::unordered_set<int> uniqueLabels;

	for (const auto& px : neighborhood2d_scene_labels)
	{
		int label = static_cast<int>(px.intensity);
		uniqueLabels.insert(label);

		auto [it, inserted] = roiData.try_emplace(label, label);
		LR& roi = it->second;

		if (inserted)
			init_label_record_3(roi, static_cast<int>(px.x), static_cast<int>(px.y), 1);
		else
			update_label_record_3(roi, static_cast<int>(px.x), static_cast<int>(px.y), 1);

		roi.raw_pixels.push_back(Pixel2(static_cast<size_t>(px.x), static_cast<size_t>(px.y), static_cast<PixIntens>(1)));
	}

	BasicMorphologyFeatures basic;
	ContourFeature contour;
	ConvexHullFeature hull;
	CaliperFeretFeature feret;
	for (auto& item : roiData)
	{
		LR& roi = item.second;
		roi.make_nonanisotropic_aabb();
		roi.aux_image_matrix = ImageMatrix(roi.raw_pixels);
		roi.initialize_fvals();

		basic.calculate(roi, s);
		basic.save_value(roi.fvals);

		contour.calculate(roi, s);
		contour.save_value(roi.fvals);

		hull.calculate(roi, s);
		hull.save_value(roi.fvals);

		feret.calculate(roi, s);
		feret.save_value(roi.fvals);
	}

	NeighborsFeature::manual_reduce(roiData, s, uniqueLabels);

	HexagonalityPolygonalityFeature hexpoly;
	for (auto& item : roiData)
	{
		hexpoly.calculate(item.second, s);
		hexpoly.save_value(item.second.fvals);
	}
}

// Build a filled ellipse (a=20, b=10) ROI and compute its caliper features. Mirrors the
// rasterization in morph_oracle/caliper_proto.py so the imea reference values in
// test_2d_morphology_imea.h line up.
static void calculate_ellipse_caliper_values(std::vector<std::vector<double>>& fvals)
{
	Fsettings s = make_shape2d_settings();

	LR roi(1);
	const double a = 20.0, b = 10.0, cx = 26.0, cy = 16.0;	// pad=6, matches the prototype fixture
	bool first = true;
	for (int y = 0; y <= 32; y++)
		for (int x = 0; x <= 52; x++)
		{
			double dx = (x - cx) / a, dy = (y - cy) / b;
			if (dx * dx + dy * dy <= 1.0)
			{
				if (first)
				{
					init_label_record_3(roi, x, y, 1);
					first = false;
				}
				else
					update_label_record_3(roi, x, y, 1);
				roi.raw_pixels.push_back(Pixel2(static_cast<size_t>(x), static_cast<size_t>(y), static_cast<PixIntens>(1)));
			}
		}
	roi.make_nonanisotropic_aabb();
	roi.aux_image_matrix = ImageMatrix(roi.raw_pixels);
	roi.initialize_fvals();

	BasicMorphologyFeatures basic;	// provides CENTROID_X/Y for the circle features
	basic.calculate(roi, s);
	basic.save_value(roi.fvals);

	ContourFeature contour;
	contour.calculate(roi, s);
	contour.save_value(roi.fvals);

	ConvexHullFeature hull;
	hull.calculate(roi, s);
	hull.save_value(roi.fvals);

	CaliperFeretFeature feret;
	feret.calculate(roi, s);
	feret.save_value(roi.fvals);

	CaliperMartinFeature martin;
	martin.calculate(roi, s);
	martin.save_value(roi.fvals);

	CaliperNassensteinFeature nassenstein;
	nassenstein.calculate(roi, s);
	nassenstein.save_value(roi.fvals);

	// ALLCHORDS_MIN is vetted against imea on this clean fixture, not on the 8x8 raster
	ChordsFeature chords;
	chords.calculate(roi, s);
	chords.save_value(roi.fvals);

	EnclosingInscribingCircumscribingCircleFeature circle;
	circle.calculate(roi, s);
	circle.save_value(roi.fvals);

	fvals = roi.fvals;
}

// One ROI drawn as rows of text, 'X' a ROI pixel of intensity 1 and anything else background, its
// first row at y0 and its first column at x0. Computes the features its prerequisites allow: basic
// morphology, contour, hull, the three calipers, chords and the three circle diameters. 'noval' is
// the --noval substitute the features report where they have no value.
static void calculate_drawn_roi_shape_values (const std::vector<std::string>& rows, int x0, int y0, std::vector<std::vector<double>>& fvals, double noval = 0.0)
{
	Fsettings s = make_shape2d_settings();
	s[static_cast<int>(NyxSetting::SOFTNAN)].rval = noval;

	LR roi(5);
	bool first = true;
	for (int r = 0; r < (int)rows.size(); r++)
		for (int c = 0; c < (int)rows[r].size(); c++)
		{
			if (rows[r][c] != 'X')
				continue;
			const int x = x0 + c, y = y0 + r;
			if (first) { init_label_record_3(roi, x, y, 1); first = false; }
			else update_label_record_3(roi, x, y, 1);
			roi.raw_pixels.push_back(Pixel2(static_cast<size_t>(x), static_cast<size_t>(y), static_cast<PixIntens>(1)));
		}
	roi.make_nonanisotropic_aabb();
	roi.aux_image_matrix = ImageMatrix(roi.raw_pixels);
	roi.initialize_fvals();

	BasicMorphologyFeatures basic;	// CENTROID_X/Y for the circle diameters
	basic.calculate(roi, s);
	basic.save_value(roi.fvals);

	ContourFeature contour;
	contour.calculate(roi, s);
	contour.save_value(roi.fvals);

	ConvexHullFeature hull;
	hull.calculate(roi, s);
	hull.save_value(roi.fvals);

	CaliperFeretFeature feret;
	feret.calculate(roi, s);
	feret.save_value(roi.fvals);

	CaliperMartinFeature martin;
	martin.calculate(roi, s);
	martin.save_value(roi.fvals);

	CaliperNassensteinFeature nassenstein;
	nassenstein.calculate(roi, s);
	nassenstein.save_value(roi.fvals);

	ChordsFeature chords;
	chords.calculate(roi, s);
	chords.save_value(roi.fvals);

	EnclosingInscribingCircumscribingCircleFeature circle;
	circle.calculate(roi, s);
	circle.save_value(roi.fvals);

	fvals = roi.fvals;
}

// Optimised builds, and builds instrumented by a sanitizer, which run many times slower. The tests
// that build very large ROIs run in an optimised, uninstrumented build only.
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define NYX_TEST_INSTRUMENTED_BUILD
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define NYX_TEST_INSTRUMENTED_BUILD
#endif
#if defined(__OPTIMIZE__) || (defined(_MSC_VER) && !defined(_DEBUG))
#define NYX_TEST_OPTIMISED_BUILD
#endif

// DIAMETER_MIN_ENCLOSING_CIRCLE of three one-pixel-wide arms from the pixel (c + 20, c + 20): along x
// to the tip (+a, 0), and along the diagonals to (-b, +b) and (-c, -c), relative to that pixel, with
// c >= b. 'seconds' is the wall time of the circle feature alone, the contour already traced.
static void calculate_three_arm_circle_values (int a, int b, int c, std::vector<std::vector<double>>& fvals, double& seconds)
{
	const int ox = c + 20, oy = c + 20;
	std::set<std::pair<int, int>> pix;
	for (int k = 0; k <= a; k++)
		pix.insert({ ox + k, oy });
	for (int k = 0; k <= b; k++)
		pix.insert({ ox - k, oy + k });
	for (int k = 0; k <= c; k++)
		pix.insert({ ox - k, oy - k });

	Fsettings s = make_shape2d_settings();
	LR roi(5);
	bool first = true;
	for (auto& [x, y] : pix)
	{
		if (first) { init_label_record_3(roi, x, y, 1); first = false; }
		else update_label_record_3(roi, x, y, 1);
		roi.raw_pixels.push_back(Pixel2(static_cast<size_t>(x), static_cast<size_t>(y), static_cast<PixIntens>(1)));
	}
	roi.make_nonanisotropic_aabb();
	roi.aux_image_matrix = ImageMatrix(roi.raw_pixels);
	roi.initialize_fvals();
	BasicMorphologyFeatures basic;
	basic.calculate(roi, s);
	basic.save_value(roi.fvals);
	ContourFeature contour;
	contour.calculate(roi, s);
	contour.save_value(roi.fvals);

	const auto t0 = std::chrono::steady_clock::now();
	EnclosingInscribingCircumscribingCircleFeature circle;
	circle.calculate(roi, s);
	circle.save_value(roi.fvals);
	seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

	fvals = roi.fvals;
}

// The diameter of the circle through the three arm tips of calculate_three_arm_circle_values,
// plus the 1e-4 the fit adds to the radius
static double three_arm_circumcircle_diameter (int a, int b, int c)
{
	const double ax = a, ay = 0, bx = -b, by = b, cx = -c, cy = -c;
	const double a11 = 2 * (bx - ax), a12 = 2 * (by - ay), r1 = bx * bx + by * by - ax * ax - ay * ay,
		a21 = 2 * (cx - ax), a22 = 2 * (cy - ay), r2 = cx * cx + cy * cy - ax * ax - ay * ay,
		det = a11 * a22 - a12 * a21,
		px = (r1 * a22 - r2 * a12) / det, py = (a11 * r2 - a21 * r1) / det;
	return 2.0 * (std::hypot(ax - px, ay - py) + 1e-4);
}

// The worked example of the morphology documentation page (docs/examples/morphology_worked_example.py,
// ROI 1): a 12x12 square with a notch cut from its top edge and its corners trimmed, 116 pixels, at
// x 1..12, y 1..12.
static const std::vector<std::string> notched_docs_roi_rows = {
	"..XXX...XXX.",
	".XXXX...XXXX",
	"XXXXX...XXXX",
	"XXXXX...XXXX",
	"XXXXX...XXXX",
	"XXXXXXXXXXXX",
	"XXXXXXXXXXXX",
	"XXXXXXXXXXXX",
	"XXXXXXXXXXXX",
	"XXXXXXXXXXX.",
	".XXXXXXXXX..",
	"..XXXXXXX..."
};

// A filled square of side 'n' pixels, as rows of text
static std::vector<std::string> square_roi_rows (int n)
{
	return std::vector<std::string> (n, std::string(n, 'X'));
}

// A filled digital disk of radius R, {(x,y) : (x-c)^2 + (y-c)^2 <= R^2} with c = R + 3, as rows of text
static std::vector<std::string> disk_roi_rows (int R)
{
	const int side = 2 * R + 7, c = R + 3;
	std::vector<std::string> rows (side, std::string(side, '.'));
	for (int y = 0; y < side; y++)
		for (int x = 0; x < side; x++)
			if ((x - c) * (x - c) + (y - c) * (y - c) <= R * R)
				rows[y][x] = 'X';
	return rows;
}

// An outline with no mirror symmetry about the image axes, as rows of text: a disk of radius 20 joined with an ellipse of
// semi-axes 80 and 10 through its centre (86, 86). The ellipse's long axis runs along
// (0.6428, 0.7660) = (sin 40, cos 40), rounded, so that no trigonometric function decides which
// pixels belong to it. 3005 pixels, 103 wide and 123 tall.
static std::vector<std::string> disk_ellipse_roi_rows ()
{
	const int side = 173, c = 86;
	std::vector<std::string> rows (side, std::string(side, '.'));
	for (int y = 0; y < side; y++)
		for (int x = 0; x < side; x++)
		{
			const double dx = x - c, dy = y - c,
				u = (dx * 0.6428 + dy * 0.7660) / 80.0,
				v = (dx * 0.7660 - dy * 0.6428) / 10.0;
			if (dx * dx + dy * dy <= 400.0 || u * u + v * v <= 1.0)
				rows[y][x] = 'X';
		}
	return rows;
}

// An outline whose longest chord is the same length at many rotations, and longer or shorter at the rest:
// a disk of radius 20, a double sector of radius 40.4 within 45 degrees of the axis
// (0.6428, 0.7660) and an ellipse of semi-axes 64 and 6 along it, all centred at (62, 62). The double
// sector sets the most frequent length, 81, and the shortest, 47, the width of one of its halves; the disk
// keeps the other short ones above that, and the ellipse sets the longer ones.
// 3505 pixels, 83 wide and 99 tall.
static std::vector<std::string> double_sector_roi_rows ()
{
	const int side = 125, c = 62;
	std::vector<std::string> rows (side, std::string(side, '.'));
	for (int y = 0; y < side; y++)
		for (int x = 0; x < side; x++)
		{
			const double dx = x - c, dy = y - c, r2 = dx * dx + dy * dy,
				u = dx * 0.6428 + dy * 0.7660,
				v = dx * 0.7660 - dy * 0.6428;
			if (r2 <= 400.0 || (r2 <= 1632.0 && std::abs(v) <= std::abs(u)) ||
				u * u / 4096.0 + v * v / 36.0 <= 1.0)
				rows[y][x] = 'X';
		}
	return rows;
}

// Build a filled circle (r=15) ROI and compute basic morphology + contour + the 3 circle diameters.
static void calculate_circle_shape_values(std::vector<std::vector<double>>& fvals)
{
	Fsettings s = make_shape2d_settings();

	LR roi(2);
	const double r = 15.0, cx = 21.0, cy = 21.0;	// pad=6
	bool first = true;
	for (int y = 0; y <= 42; y++)
		for (int x = 0; x <= 42; x++)
		{
			double dx = (x - cx) / r, dy = (y - cy) / r;
			if (dx * dx + dy * dy <= 1.0)
			{
				if (first) { init_label_record_3(roi, x, y, 1); first = false; }
				else update_label_record_3(roi, x, y, 1);
				roi.raw_pixels.push_back(Pixel2(static_cast<size_t>(x), static_cast<size_t>(y), static_cast<PixIntens>(1)));
			}
		}
	roi.make_nonanisotropic_aabb();
	roi.aux_image_matrix = ImageMatrix(roi.raw_pixels);
	roi.initialize_fvals();

	BasicMorphologyFeatures basic;
	basic.calculate(roi, s);
	basic.save_value(roi.fvals);

	ContourFeature contour;
	contour.calculate(roi, s);
	contour.save_value(roi.fvals);

	EnclosingInscribingCircumscribingCircleFeature circle;
	circle.calculate(roi, s);
	circle.save_value(roi.fvals);

	fvals = roi.fvals;
}

// Filled digital disks of radius R centred at 'centres' under one label, each with a centred square
// hole of side 2 * hole_half + 1 when hole_half >= 0, and basic morphology + contour + the 3 circle
// diameters on them. The disks are scanned in raster order over a frame padded by 3.
static void calculate_disks_circle_values (const std::vector<std::pair<int, int>>& centres, double R, int hole_half, std::vector<std::vector<double>>& fvals)
{
	Fsettings s = make_shape2d_settings();

	int xmax = 0, ymax = 0;
	for (const auto& c : centres)
	{
		xmax = std::max(xmax, c.first + int(R) + 3);
		ymax = std::max(ymax, c.second + int(R) + 3);
	}

	LR roi(4);
	bool first = true;
	for (int y = 0; y <= ymax; y++)
		for (int x = 0; x <= xmax; x++)
			for (const auto& c : centres)
			{
				const int dx = x - c.first, dy = y - c.second;
				if (dx * dx + dy * dy > R * R)
					continue;
				if (std::abs(dx) <= hole_half && std::abs(dy) <= hole_half)
					continue;
				if (first) { init_label_record_3(roi, x, y, 1); first = false; }
				else update_label_record_3(roi, x, y, 1);
				roi.raw_pixels.push_back(Pixel2(static_cast<size_t>(x), static_cast<size_t>(y), static_cast<PixIntens>(1)));
			}
	roi.make_nonanisotropic_aabb();
	roi.aux_image_matrix = ImageMatrix(roi.raw_pixels);
	roi.initialize_fvals();

	BasicMorphologyFeatures basic;
	basic.calculate(roi, s);
	basic.save_value(roi.fvals);

	ContourFeature contour;
	contour.calculate(roi, s);
	contour.save_value(roi.fvals);

	EnclosingInscribingCircumscribingCircleFeature circle;
	circle.calculate(roi, s);
	circle.save_value(roi.fvals);

	fvals = roi.fvals;
}

// A filled digital disk of radius R -- {(x,y) : (x-c)^2 + (y-c)^2 <= R^2} on a frame padded by 3 on
// every side -- with its contour and the three ROI_RADIUS_* statistics. The radius features are
// vetted on disks rather than on the 8x8 shape2d raster for the reason PERIMETER is vetted on the
// circles fixture above: on 26 pixels with a hole the two boundary conventions have nothing to
// converge to. Three radii and not one because a single disk cannot distinguish a distance from its
// square -- only their growth across R can.
// tests/vetting/oracles/gen_morphology_radius_skimage.py builds the same disk one line at a time.
static void calculate_disk_radius_values (double R, std::vector<std::vector<double>>& fvals)
{
	Fsettings s = make_shape2d_settings();

	LR roi(3);
	const int pad = 3, side = int(2.0 * R) + 2 * pad;
	const double c = R + pad;
	bool first = true;
	for (int y = 0; y <= side; y++)
		for (int x = 0; x <= side; x++)
		{
			double dx = x - c, dy = y - c;
			if (dx * dx + dy * dy <= R * R)
			{
				if (first) { init_label_record_3(roi, x, y, 1); first = false; }
				else update_label_record_3(roi, x, y, 1);
				roi.raw_pixels.push_back(Pixel2(static_cast<size_t>(x), static_cast<size_t>(y), static_cast<PixIntens>(1)));
			}
		}
	roi.make_nonanisotropic_aabb();
	roi.aux_image_matrix = ImageMatrix(roi.raw_pixels);
	roi.initialize_fvals();

	// RoiRadiusFeature measures every ROI pixel against the contour, so the contour goes first
	ContourFeature contour;
	contour.calculate(roi, s);
	contour.save_value(roi.fvals);

	RoiRadiusFeature radius;
	radius.calculate(roi, s);
	radius.save_value(roi.fvals);

	fvals = roi.fvals;
}

// Loads the large ROI mask tests/data/fractal_blob512_seg.ome.tif (path resolved relative to this
// source file) into a single-ROI LR and computes the fractal features.
static void calculate_fractal_blob512_feature_values(std::vector<std::vector<double>>& fvals)
{
	Fsettings s = make_shape2d_settings();

	std::filesystem::path here(__FILE__);
	std::string path = (here.parent_path() / "data" / "fractal_blob512_seg.ome.tif").string();
	NyxusGrayscaleTiffStripLoader<uint16_t> loader(1, path);
	size_t W = loader.fullWidth(0), H = loader.fullHeight(0);
	size_t tw = loader.tileWidth(0), th = loader.tileHeight(0), td = loader.tileDepth(0);
	auto tile = std::make_shared<std::vector<uint16_t>>(tw * th * td);
	loader.loadTileFromFile(tile, 0, 0, 0, 0/*channel*/, 0/*timeframe*/, 0);	// 512x512 <= 1024 strip tile: one read

	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < H; y++)
		for (size_t x = 0; x < W; x++)
		{
			uint16_t v = (*tile)[y * tw + x];
			if (v != 0)
				px.push_back(NyxusPixel{ x, y, (unsigned int)v });
		}

	// Finalize the ROI through the shared masked-loader helper (raw_pixels -> AABB -> image matrix)
	// instead of re-implementing those steps inline, so this fixture tracks the same finalize path
	// the other 2D shape tests use. (intensity == mask here: the shape features ignore intensity.)
	LR roidata(1);
	load_masked_test_roi_data(roidata, px.data(), px.data(), px.size());
	roidata.initialize_fvals();

	BasicMorphologyFeatures basic;
	basic.calculate(roidata, s);
	basic.save_value(roidata.fvals);

	// FRACT_DIM_PERIMETER walks the contour, so populate it before the fractal feature
	ContourFeature contour;
	contour.calculate(roidata, s);
	contour.save_value(roidata.fvals);

	FractalDimensionFeature fractal;
	fractal.calculate(roidata, s);
	fractal.save_value(roidata.fvals);

	fvals = roidata.fvals;
}

// Fixtures only, no reference data and no assertions (SPEC 6.3.1). The tables that used to live here
// now sit with the assertions that read them, and the two shared assert helpers are split per oracle.
// They had to be: one lookup searched the matlab, skimage, imea and regression tables in a single
// pass, so a _matlab assertion could resolve its "oracle" value out of a snapshot, and one helper
// judged _skimage and _cellprofiler functions against morphology_2d_regression_ref_vals -- the SPEC
// 6.2.1 defect, reached through file layout rather than through naming.
//
// These fixtures are morphology's own, read only from a test_2d_morphology_*.h file: the shape2d ROI
// the morphology assertions measure, the polygonality scene, the imea ellipse and circle rasters and
// the 512x512 fractal blob. Radial and zernike measure the same shape2d pixels but build their ROI in
// their own file, each running only the features it asserts -- a family reaches what it needs through
// the harness header, never by including another family's (SPEC 6.3.1). What the three genuinely
// share is the config, make_shape2d_settings() in test_main_nyxus.h, so every golden pinned on this
// ROI answers to one definition of it.
