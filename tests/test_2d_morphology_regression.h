#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "test_2d_morphology_common.h"

#include "test_ref_vals.h"

// The caliper/chord statistics on the 8x8 shape2d raster. These are Nyxus snapshots and claim
// nothing: imea's own values on this fixture differ by 3.9-79.3% (the 8x8 raster is too coarse for the
// hull-vs-raster conventions to converge), so they lived in an imea-named table read by an
// imea-named helper without ever having been compared to imea. The diameters themselves
// are vetted against imea on the clean ellipse in test_2d_morphology_imea.h.
static const ref_vals_map<double> morphology_2d_regression_caliper_shape2d_ref_vals{
	{"STAT_FERET_DIAM_MIN", 4.47301},
	{"STAT_FERET_DIAM_MAX", 6.3222},
	{"STAT_FERET_DIAM_MEAN", 5.43117},
	{"STAT_FERET_DIAM_MEDIAN", 5.33013},
	{"STAT_FERET_DIAM_STDDEV", 0.557044},
	{"STAT_FERET_DIAM_MODE", 5.0},
	{"STAT_MARTIN_DIAM_MIN", 4.25885},
	{"STAT_MARTIN_DIAM_MAX", 6.12801},
	{"STAT_MARTIN_DIAM_MEAN", 5.01762},
	{"STAT_MARTIN_DIAM_MEDIAN", 4.97511},
	{"STAT_MARTIN_DIAM_STDDEV", 0.553162},
	{"STAT_MARTIN_DIAM_MODE", 4.0},
	{"STAT_NASSENSTEIN_DIAM_MIN", 1.67316},
	{"STAT_NASSENSTEIN_DIAM_MAX", 6.24165},
	{"STAT_NASSENSTEIN_DIAM_MEAN", 4.77746},
	{"STAT_NASSENSTEIN_DIAM_MEDIAN", 5.03857},
	{"STAT_NASSENSTEIN_DIAM_STDDEV", 1.09628},
	{"STAT_NASSENSTEIN_DIAM_MODE", 5.0},	// 8 of the 18 diameters lie in [5, 6), the one at 90 degrees exactly 5
	{"ALLCHORDS_MIN", 1.0},
};

static void assert_morphology_caliper_shape2d_regression(const std::vector<std::vector<double>>& fvals,
	Nyxus::Feature2D feature, const std::string& feature_name, double frac_tolerance = 1000.0)
{
	SCOPED_TRACE(std::string("REGRESSION__") + feature_name);
	ASSERT_TRUE(morphology_2d_regression_caliper_shape2d_ref_vals.count(feature_name) > 0) << feature_name;
	ASSERT_TRUE(agrees_gt(fvals[static_cast<int>(feature)][0], morphology_2d_regression_caliper_shape2d_ref_vals.at(feature_name), frac_tolerance));
}

void test_2d_morphology_caliper_shape2d_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MIN, "STAT_FERET_DIAM_MIN");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MAX, "STAT_FERET_DIAM_MAX");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MEAN, "STAT_FERET_DIAM_MEAN");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MEDIAN, "STAT_FERET_DIAM_MEDIAN");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_STDDEV, "STAT_FERET_DIAM_STDDEV");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MODE, "STAT_FERET_DIAM_MODE");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MIN, "STAT_MARTIN_DIAM_MIN");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MAX, "STAT_MARTIN_DIAM_MAX");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MEAN, "STAT_MARTIN_DIAM_MEAN");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MEDIAN, "STAT_MARTIN_DIAM_MEDIAN");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_STDDEV, "STAT_MARTIN_DIAM_STDDEV");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MODE, "STAT_MARTIN_DIAM_MODE");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MIN, "STAT_NASSENSTEIN_DIAM_MIN");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MAX, "STAT_NASSENSTEIN_DIAM_MAX");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MEAN, "STAT_NASSENSTEIN_DIAM_MEAN");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MEDIAN, "STAT_NASSENSTEIN_DIAM_MEDIAN");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_STDDEV, "STAT_NASSENSTEIN_DIAM_STDDEV");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MODE, "STAT_NASSENSTEIN_DIAM_MODE");
	assert_morphology_caliper_shape2d_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MIN, "ALLCHORDS_MIN");
}

static const ref_vals_map<double> morphology_2d_regression_caliper_chords_ref_vals{
	{"MIN_FERET_ANGLE", 40.0},
	// On this 8x8 mask the Feret angles are drift guards: they tie between near-equal per-angle
	// diameters, which makes them sensitive to the float-precision hull rotation (rotation.cpp
	// rotate_around_center_fp). MAX_FERET_ANGLE is vetted against imea on the oblique outline, and the
	// diameters on the ellipse, in test_2d_morphology_imea.h; MIN_FERET_ANGLE is vetted in closed form
	// in test_2d_morphology_analytic.h.
	{"MAX_FERET_ANGLE", 110.0},
	{"MAXCHORDS_MAX", 7.0},
	{"MAXCHORDS_MIN", 5.0},
	{"MAXCHORDS_MEDIAN", 6.0},
	{"MAXCHORDS_MEAN", 5.7999999999999998},
	{"MAXCHORDS_MODE", 6.0},
	{"MAXCHORDS_STDDEV", 0.52314836378059693},
	{"ALLCHORDS_MAX", 7.0},
	// the ALLCHORDS_* statistics range over every chord, not only the per-angle maxima
	{"ALLCHORDS_MEDIAN", 3.0},
	{"ALLCHORDS_MEAN", 3.6093750000000004},
	{"ALLCHORDS_MODE", 2.0},
	{"ALLCHORDS_STDDEV", 1.5885137658364721},
};

static const ref_vals_map<double> morphology_2d_regression_polygonality_chords_ref_vals{
	// Polus-specific scores with no external oracle, so these are self-referential snapshots.
	// POLYGONALITY_AVE depends only on neighbors/area/perimeter. HEXAGONALITY_AVE and
	// HEXAGONALITY_STDDEV read CONVEX_HULL_AREA through area_hull (hexagonality_polygonality.cpp),
	// which is a Pick's-theorem pixel count -- the same quantity the Polus reference gets from
	// area/solidity, and skimage from convex_area. HEXAGONALITY_STDDEV additionally tracks
	// STAT_FERET_DIAM_MIN/MAX, so it moves with the caliper hull rotation.
	{"POLYGONALITY_AVE", 2.0833333333333357},
	{"HEXAGONALITY_AVE", 6.8823312738837217},
	{"HEXAGONALITY_STDDEV", 0.188079},
	// the max-angle indexes the longest chord, which on this fixture lies at 4 pi / 20
	{"MAXCHORDS_MAX_ANG", 0.62831853071795862},
	{"MAXCHORDS_MIN_ANG", 1.2566370614359172},
	{"ALLCHORDS_MAX_ANG", 0.62831853071795862},
	{"ALLCHORDS_MIN_ANG", 0.31415926535897931},
};

static void assert_morphology_polygonality_chords_regression(
	const std::vector<std::vector<double>>& fvals,
	Nyxus::Feature2D feature,
	const std::string& feature_name,
	double frac_tolerance = 1000.0)
{
	SCOPED_TRACE(std::string("REGRESSION__") + feature_name);
	ASSERT_TRUE(morphology_2d_regression_polygonality_chords_ref_vals.count(feature_name) > 0);
	ASSERT_TRUE(agrees_gt(fvals[static_cast<int>(feature)][0], morphology_2d_regression_polygonality_chords_ref_vals.at(feature_name), frac_tolerance));
}

static void assert_morphology_caliper_chords_regression(
	const std::vector<std::vector<double>>& fvals,
	Nyxus::Feature2D feature,
	const std::string& feature_name,
	double frac_tolerance = 1000.0)
{
	SCOPED_TRACE(std::string("REGRESSION__") + feature_name);
	ASSERT_TRUE(morphology_2d_regression_caliper_chords_ref_vals.count(feature_name) > 0) << feature_name;
	const double ref_val = morphology_2d_regression_caliper_chords_ref_vals.at(feature_name);
	ASSERT_TRUE(agrees_gt(fvals[static_cast<int>(feature)][0], ref_val, frac_tolerance));
}

static void assert_morphology_polygonality_regression(
	const std::unordered_map<int, LR>& roiData,
	Nyxus::Feature2D feature,
	const std::string& feature_name,
	double frac_tolerance = 1000.0)
{
	SCOPED_TRACE(std::string("REGRESSION__") + feature_name);
	// Value-compare against the regression golden so any drift (e.g. a change in the shared
	// CONVEX_HULL_AREA that feeds area_hull) is caught, instead of the old bounds-only check that
	// left the golden values on this map never actually compared.
	ASSERT_TRUE(morphology_2d_regression_polygonality_chords_ref_vals.count(feature_name) > 0);
	const double actual = roiData.at(1).fvals[static_cast<int>(feature)][0];
	ASSERT_GT(actual, 0.0);
	ASSERT_TRUE(agrees_gt(actual, morphology_2d_regression_polygonality_chords_ref_vals.at(feature_name), frac_tolerance));
}

static void assert_morphology_polygonality_score_regression(
	const std::unordered_map<int, LR>& roiData,
	Nyxus::Feature2D feature,
	const std::string& feature_name,
	double frac_tolerance = 1000.0)
{
	assert_morphology_polygonality_regression(roiData, feature, feature_name, frac_tolerance);
	// The polygonality/hexagonality scores are bounded above by 10 by construction - keep this as
	// a cheap semantic invariant on top of the value comparison.
	ASSERT_LE(roiData.at(1).fvals[static_cast<int>(feature)][0], 10.0);
}

static void assert_morphology_polygonality_no_value_for_sparse_neighbors(
	const std::unordered_map<int, LR>& roiData,
	Nyxus::Feature2D feature)
{
	for (int label : {2, 3, 4, 5})
		ASSERT_EQ(roiData.at(label).fvals[static_cast<int>(feature)][0], -1.0);
}


// Pinned Nyxus output for the shape-2D features with no external reference. Establishes no vetting
// (SPEC 1), which is why nothing outside this file compares against it any more.
static const ref_vals_map<double> morphology_2d_regression_ref_vals
{
	{"AREA_PIXELS_COUNT", 26.0},
	{"AREA_UM2", 104.0},
	{"CENTROID_X", 2.61538461538462},
	{"CENTROID_Y", 2.84615384615385},
	{"WEIGHTED_CENTROID_X", 2.84160305343511},
	{"WEIGHTED_CENTROID_Y", 3.43893129770992},
	{"COMPACTNESS", 0.027517678630878},
	{"BBOX_XMIN", 0.0},
	{"BBOX_YMIN", 0.0},
	{"BBOX_WIDTH", 6.0},
	{"BBOX_HEIGHT", 7.0},
	{"DIAMETER_EQUAL_AREA", 5.75362739175159},
	{"EXTENT", 0.619047619047619},
	{"ASPECT_RATIO", 0.857142857142857},
	{"MAJOR_AXIS_LENGTH", 6.96881616898619},
	{"MINOR_AXIS_LENGTH", 5.48870991295738},
	{"ELONGATION", 0.787610087547462},
	{"ECCENTRICITY", 0.616173960820708},
	{"ORIENTATION", 70.4173944984207},
	{"ROUNDNESS", 0.681656295209303},
	// The outer border and the border of the one-pixel hole, summed. OpenCV's border following gives
	// the same number (test_2d_contour_opencv.h), which is where PERIMETER is vetted.
	{"PERIMETER", 22.970562748477146},
	{"CIRCULARITY", 0.671081973229055},
	{"EULER_NUMBER", 0.0},
	{"DIAMETER_MIN_ENCLOSING_CIRCLE", 6.32475519180298},
	// The three ROI_RADIUS_* statistics on this ROI. RoiRadiusFeature measures every ROI pixel's
	// distance to the ROI's contour and reports the mean, maximum and median of those distances.
	//
	// The statistics are vetted on filled disks -- against scikit-image in
	// test_2d_morphology_skimage.h and, for MAX, against the closed form in
	// test_2d_morphology_analytic.h. These three rows are drift guards on shape2d.
	//
	// 18 of the 26 pixels are edge pixels, at distance 0, and the other 8 are one pixel from the
	// edge: MEAN = 8/26, MAX = 1 and MEDIAN = 0. A ROI this small cannot tell a distance from its
	// square, which is part of why the vetting claim lives on disks rather than on this fixture.
	{"ROI_RADIUS_MEAN", 0.30769230769230771},
	{"ROI_RADIUS_MAX", 1.0},
	{"ROI_RADIUS_MEDIAN", 0.0},
	// Its six siblings, EDGE_STDDEV_INTENSITY_BIASED among them, are vetted against CellProfiler in
	// test_2d_morphology_cellprofiler.h; this one cannot be. Both tools take the same 18 edge pixels,
	// then this feature divides the variance by n-1 (Moments4::std()) and CellProfiler by n, so the
	// two answers differ by exactly sqrt(18/17) = 1.0289915. EDGE_STDDEV_INTENSITY_BIASED is the n
	// form and is CellProfiler's number; this one stays a snapshot. gen_morphology_cellprofiler.py
	// checks the ratio as an identity.
	{"EDGE_STDDEV_INTENSITY", 16.7691944455582}
};

static const ref_vals_map<double> morphology_2d_regression_diameters_ref_vals{
	// Both measured from the centroid to the outer border; the hole's border is not part of it. The
	// centroid and the points cv2.findContours(RETR_EXTERNAL) returns for this mask give the same two
	// numbers.
	{"DIAMETER_CIRCUMSCRIBING_CIRCLE", 6.8888040545348037},
	{"DIAMETER_INSCRIBING_CIRCLE", 3.6047306196492248},
};

static void assert_morphology_feature_regression(const std::vector<std::vector<double>>& fvals,
	Nyxus::Feature2D feature, const std::string& feature_name, double frac_tolerance = 1000.0)
{
	SCOPED_TRACE(std::string("REGRESSION__") + feature_name);
	ASSERT_TRUE(morphology_2d_regression_ref_vals.count(feature_name) > 0) << feature_name;
	ASSERT_TRUE(agrees_gt(fvals[static_cast<int>(feature)][0], morphology_2d_regression_ref_vals.at(feature_name), frac_tolerance));
}

static void assert_morphology_diameter_regression(const std::vector<std::vector<double>>& fvals,
	Nyxus::Feature2D feature, const std::string& feature_name, double frac_tolerance = 1000.0)
{
	SCOPED_TRACE(std::string("REGRESSION__") + feature_name);
	ASSERT_TRUE(morphology_2d_regression_diameters_ref_vals.count(feature_name) > 0) << feature_name;
	ASSERT_TRUE(agrees_gt(fvals[static_cast<int>(feature)][0], morphology_2d_regression_diameters_ref_vals.at(feature_name), frac_tolerance));
}

void test_2d_morphology_basic_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::AREA_PIXELS_COUNT, "AREA_PIXELS_COUNT");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::AREA_UM2, "AREA_UM2");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::CENTROID_X, "CENTROID_X");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::CENTROID_Y, "CENTROID_Y");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::WEIGHTED_CENTROID_X, "WEIGHTED_CENTROID_X");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::WEIGHTED_CENTROID_Y, "WEIGHTED_CENTROID_Y");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::COMPACTNESS, "COMPACTNESS");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::BBOX_XMIN, "BBOX_XMIN");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::BBOX_YMIN, "BBOX_YMIN");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::BBOX_WIDTH, "BBOX_WIDTH");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::BBOX_HEIGHT, "BBOX_HEIGHT");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::DIAMETER_EQUAL_AREA, "DIAMETER_EQUAL_AREA");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::EXTENT, "EXTENT");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::ASPECT_RATIO, "ASPECT_RATIO");
}

void test_2d_morphology_ellipse_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::MAJOR_AXIS_LENGTH, "MAJOR_AXIS_LENGTH");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::MINOR_AXIS_LENGTH, "MINOR_AXIS_LENGTH");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::ELONGATION, "ELONGATION");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::ECCENTRICITY, "ECCENTRICITY");
	// ORIENTATION is vetted vs scikit-image in test_2d_morphology_skimage.h; ROUNDNESS is vetted by
	// documented-formula conformance in test_2d_morphology_analytic.h. The snapshot below is drift-only.
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::ROUNDNESS, "ROUNDNESS");
}

void test_2d_morphology_contour_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::PERIMETER, "PERIMETER");
	// Edge-intensity sibling of the five asserted in test_2d_morphology_cellprofiler.h. It is here
	// rather than there because CellProfiler computes the other estimator; see the table comment.
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::EDGE_STDDEV_INTENSITY, "EDGE_STDDEV_INTENSITY");
}

void test_2d_morphology_misc_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::EULER_NUMBER, "EULER_NUMBER");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::DIAMETER_MIN_ENCLOSING_CIRCLE, "DIAMETER_MIN_ENCLOSING_CIRCLE");
}

// Documented-formula conformance for CIRCULARITY/ROUNDNESS is a correctness claim, so it lives in the
// oracle file test_2d_morphology_analytic.h, not here -- this file is a snapshot drift guard and claims
// nothing (SPEC 2).

void test_2d_morphology_radius_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::ROI_RADIUS_MEAN, "ROI_RADIUS_MEAN");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::ROI_RADIUS_MAX, "ROI_RADIUS_MAX");
	assert_morphology_feature_regression(fvals, Nyxus::Feature2D::ROI_RADIUS_MEDIAN, "ROI_RADIUS_MEDIAN");
}

// DIAMETER_EQUAL_PERIMETER is now vetted against imea's perimeter_equal_diameter (the same ISO
// perimeter/pi transform) in test_2d_morphology_imea.h.

void test_2d_morphology_fractal_circle_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	// Fractal dimensions are validated in test_2d_morphology_fractal_dimension_blob512_fraclac.
	// Here we keep the inscribing/circumscribing circle diameters.
	assert_morphology_diameter_regression(fvals, Nyxus::Feature2D::DIAMETER_CIRCUMSCRIBING_CIRCLE, "DIAMETER_CIRCUMSCRIBING_CIRCLE");
	assert_morphology_diameter_regression(fvals, Nyxus::Feature2D::DIAMETER_INSCRIBING_CIRCLE, "DIAMETER_INSCRIBING_CIRCLE");
}

// GEODETIC_LENGTH + THICKNESS are now vetted against imea's geodeticlength_and_thickness (the same
// DIN ISO 9276-6 rectangle model) in test_2d_morphology_imea.h, after the geo_len_thickness.cpp
// perimeter-truncation fix.

// ---------------------------------------------------------------------------------------------------
// Migrated from test_2d_remaining_features.h (Wave 6): caliper (feret/martin/nassenstein), chord
// stats and chord angles, and polygonality/hexagonality. All map to test_2d_morphology_regression.h
// per the registry target_test. Shared fixture/oracle-data lives in test_2d_morphology_common.h.
// ---------------------------------------------------------------------------------------------------

// The 18 STAT_* caliper statistics and ALLCHORDS_MIN moved to test_2d_morphology_imea.h: their
// registry rows are status=vetted, oracle=imea and target that file, and they were only reachable
// from here through a lookup that spanned an imea table and this one.
void test_2d_morphology_caliper_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::MIN_FERET_ANGLE, "MIN_FERET_ANGLE");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::MAX_FERET_ANGLE, "MAX_FERET_ANGLE");
}

void test_2d_morphology_chord_stat_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MAX, "MAXCHORDS_MAX");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MIN, "MAXCHORDS_MIN");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MEDIAN, "MAXCHORDS_MEDIAN");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MEAN, "MAXCHORDS_MEAN");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MODE, "MAXCHORDS_MODE");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::MAXCHORDS_STDDEV, "MAXCHORDS_STDDEV");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MAX, "ALLCHORDS_MAX");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MEDIAN, "ALLCHORDS_MEDIAN");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MEAN, "ALLCHORDS_MEAN");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MODE, "ALLCHORDS_MODE");
	assert_morphology_caliper_chords_regression(fvals, Nyxus::Feature2D::ALLCHORDS_STDDEV, "ALLCHORDS_STDDEV");
}

void test_2d_morphology_chord_angle_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	assert_morphology_polygonality_chords_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MAX_ANG, "MAXCHORDS_MAX_ANG");
	assert_morphology_polygonality_chords_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MIN_ANG, "MAXCHORDS_MIN_ANG");
	assert_morphology_polygonality_chords_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MAX_ANG, "ALLCHORDS_MAX_ANG");
	assert_morphology_polygonality_chords_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MIN_ANG, "ALLCHORDS_MIN_ANG");
}

// Snapshots of the chord statistics on a solid bar 130 pixels wide and 400 tall. Turned, its raster is up
// to about 420 pixels wide, and ChordsFeature reads every floor(width/100)-th column of a raster 200 or more
// wide, so these values move with that step. They claim no correctness: the step is set per rotation, which
// makes a wide rotation weigh less in the ALLCHORDS statistics. imea, which reads every line, gives an
// ALLCHORDS_MEAN of 154.594, a MEDIAN of 137 and a STDDEV of 84.632 on the same bar. Whether the step stays
// is undecided, and a change to it is meant to fail here and re-pin the table. MAXCHORDS_MIN and its
// angle are absent because the closed form in test_2d_morphology_analytic.h holds them on this bar.
//
// The tolerance is relative 1e-6: one chord a pixel longer among the bar's 2493 moves ALLCHORDS_MEAN by 2e-6.
static const ref_vals_map<double> morphology_2d_regression_chords_wide_raster_ref_vals{
	{"MAXCHORDS_MAX", 418.0},
	{"MAXCHORDS_MAX_ANG", 0.3141592653589793},
	{"MAXCHORDS_MEDIAN", 184.0},
	{"MAXCHORDS_MEAN", 235.70000000000002},
	{"MAXCHORDS_MODE", 132.0},
	{"MAXCHORDS_STDDEV", 112.66769956964504},
	{"ALLCHORDS_MAX", 418.0},
	{"ALLCHORDS_MAX_ANG", 0.3141592653589793},
	{"ALLCHORDS_MIN", 1.0},
	{"ALLCHORDS_MIN_ANG", 0.3141592653589793},
	{"ALLCHORDS_MEDIAN", 146.0},
	{"ALLCHORDS_MEAN", 180.79502607300435},
	{"ALLCHORDS_MODE", 146.0},
	{"ALLCHORDS_STDDEV", 109.11806500337865},
};

static void assert_chords_wide_raster_regression(
	const std::vector<std::vector<double>>& fvals,
	Nyxus::Feature2D feature,
	const std::string& feature_name)
{
	SCOPED_TRACE(std::string("REGRESSION__WIDE_RASTER__") + feature_name);
	ASSERT_TRUE(morphology_2d_regression_chords_wide_raster_ref_vals.count(feature_name) > 0) << feature_name;
	const double ref_val = morphology_2d_regression_chords_wide_raster_ref_vals.at(feature_name);
	ASSERT_NEAR(fvals[static_cast<int>(feature)][0], ref_val, 1e-6 * ref_val) << feature_name;
}

void test_2d_morphology_chords_wide_raster_regression()
{
	std::vector<std::vector<double>> fvals;
	calculate_drawn_roi_shape_values (std::vector<std::string>(400, std::string(130, 'X')), 2, 2, fvals);

	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MAX, "MAXCHORDS_MAX");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MAX_ANG, "MAXCHORDS_MAX_ANG");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MEDIAN, "MAXCHORDS_MEDIAN");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MEAN, "MAXCHORDS_MEAN");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::MAXCHORDS_MODE, "MAXCHORDS_MODE");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::MAXCHORDS_STDDEV, "MAXCHORDS_STDDEV");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MAX, "ALLCHORDS_MAX");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MAX_ANG, "ALLCHORDS_MAX_ANG");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MIN, "ALLCHORDS_MIN");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MIN_ANG, "ALLCHORDS_MIN_ANG");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MEDIAN, "ALLCHORDS_MEDIAN");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MEAN, "ALLCHORDS_MEAN");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::ALLCHORDS_MODE, "ALLCHORDS_MODE");
	assert_chords_wide_raster_regression(fvals, Nyxus::Feature2D::ALLCHORDS_STDDEV, "ALLCHORDS_STDDEV");
}

void test_2d_morphology_polygonality_hexagonality_regression()
{
	std::unordered_map<int, LR> roiData;
	calculate_polygonality_scene_feature_values(roiData);

	ASSERT_EQ(roiData.at(1).fvals[static_cast<int>(Nyxus::Feature2D::NUM_NEIGHBORS)][0], 4.0);
	assert_morphology_polygonality_score_regression(roiData, Nyxus::Feature2D::POLYGONALITY_AVE, "POLYGONALITY_AVE");
	assert_morphology_polygonality_score_regression(roiData, Nyxus::Feature2D::HEXAGONALITY_AVE, "HEXAGONALITY_AVE");
	assert_morphology_polygonality_regression(roiData, Nyxus::Feature2D::HEXAGONALITY_STDDEV, "HEXAGONALITY_STDDEV");

	assert_morphology_polygonality_no_value_for_sparse_neighbors(roiData, Nyxus::Feature2D::POLYGONALITY_AVE);
	assert_morphology_polygonality_no_value_for_sparse_neighbors(roiData, Nyxus::Feature2D::HEXAGONALITY_AVE);
	assert_morphology_polygonality_no_value_for_sparse_neighbors(roiData, Nyxus::Feature2D::HEXAGONALITY_STDDEV);
}
