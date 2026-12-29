#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "test_2d_morphology_common.h"   // calculate_{shape2d_feature,ellipse_caliper,circle_shape}_values

#include "test_ref_vals.h"

// imea goldens, one table per benchmark: the shape2d mask, the a=20/b=10 ellipse, the 81x31
// rectangle, the oblique disk-and-ellipse outline and the double sector. They cannot be one table: the
// same feature is measured on more than one fixture with different values (MAXCHORDS_MIN is 31 on the rectangle and
// 47 on the double sector), so merging would collide keys and drop one fixture's numbers.
// SPEC 6.3.1 covers this with the _<subject> qualifier.
//
// This table holds only what imea actually produces on the shape2d fixture: the two ISO transforms.
// The caliper/chord statistics are NOT comparable to imea on this 8x8 raster -- its own values there
// differ from Nyxus by 3.9-79.3%, too coarse for the hull-vs-raster conventions to converge -- so
// they are regression snapshots in test_2d_morphology_regression.h and the diameters are vetted
// against imea on the clean ellipse below. Measured in audit/morphology_2d_imea_vetting_report.md.
static const ref_vals_map<double> morphology_2d_imea_shape2d_ref_vals{
	{"DIAMETER_EQUAL_PERIMETER", 7.311757214045382},
	{"GEODETIC_LENGTH", 8.384216364883956},
	{"THICKNESS", 3.101065009354617}
};

// The caliper benchmark: a filled ellipse a=20, b=10 (calculate_ellipse_caliper_values), clean
// enough that the hull-vs-raster convention gap is bounded instead of dominating.
//
// Provenance (SPEC 6.4): tool=imea 0.3.5; env=nyxus_mirp (conda);
// config=imea.shape_measurements_2d(mask, spatial_resolution_xy=1.0, dalpha=10);
// generator=tests/vetting/oracles/gen_morphology_imea.py.
//
// dalpha=10 is not arbitrary -- it is the step Nyxus' own calipers sweep
// (rot_angle_increment = 10 degrees, caliper.h), so the two sample the same angles. Every value here
// comes from one run at that step; mixing steps inflates the tolerance
// (audit/morphology_2d_imea_vetting_report.md). Worst residual 4.76%.
static const ref_vals_map<double> morphology_2d_imea_ellipse_ref_vals{
	{"STAT_MARTIN_DIAM_MIN", 19.0},
	{"STAT_MARTIN_DIAM_MAX", 41.0},
	{"STAT_MARTIN_DIAM_MEAN", 27.5},
	{"STAT_MARTIN_DIAM_MEDIAN", 25.5},
	{"STAT_MARTIN_DIAM_STDDEV", 7.197607627229728},
	{"STAT_NASSENSTEIN_DIAM_MIN", 18.0},
	{"STAT_NASSENSTEIN_DIAM_MAX", 41.0},
	{"STAT_NASSENSTEIN_DIAM_MEAN", 24.833333333333332},
	{"STAT_NASSENSTEIN_DIAM_MEDIAN", 21.0},
	{"STAT_NASSENSTEIN_DIAM_STDDEV", 7.365459931328117},
	{"STAT_FERET_DIAM_MIN", 21.0},
	{"STAT_FERET_DIAM_MAX", 41.0},
	{"STAT_FERET_DIAM_MEAN", 31.555555555555557},
	{"STAT_FERET_DIAM_MEDIAN", 32.0},
	{"STAT_FERET_DIAM_STDDEV", 6.7595382996689475},
	// the shortest chord across the ellipse is one pixel on both sides
	{"ALLCHORDS_MIN", 1.0},
	// Minimum enclosing circle (Welzl / cv2.minEnclosingCircle) is centroid-independent and matches
	// imea/OpenCV to 8 digits: for the ellipse a=20 its diameter is the major axis, 2a = 40. (The
	// circle fixture's value 30 is asserted inline.) NOTE: DIAMETER_CIRCUMSCRIBING_CIRCLE and
	// DIAMETER_INSCRIBING_CIRCLE are NOT here -- they are imea's crude max/min centroid-to-contour
	// distance approximation (not a true geometric circle). On the r=15 circle Nyxus gives 30 and
	// 28.07, twice the largest and smallest distance from the centre to an edge pixel.
	{"DIAMETER_MIN_ENCLOSING_CIRCLE", 40.00019836425781},
};

// The chords, and the angle of the largest Feret diameter. imea turns the mask by nearest neighbour,
// as Nyxus does, and a step of 9 degrees gives it the 20 rotations of ChordsFeature (0 to 171 degrees);
// the Feret angle comes from a run at a step of 10, the step of the Feret caliper.
//
// Two conversions, both done by the generator. The standard deviations are the n-1 ones of imea's
// own lengths, because imea divides by n. imea turns the mask the other way and measures across
// Nyxus' axis: its chords are runs along rows, Nyxus' along columns, and its Feret diameter is the
// vertical extent, Nyxus' the horizontal one. For both, its rotation a is Nyxus' rotation 90 - a
// (mod 180). imea gets each mask cropped to its bounding box, as its own shape_measurements_2d
// crops it: an empty margin moves the rotated raster by a fraction of a pixel, and the lengths with it.
//
// Provenance (SPEC 6.4): tool=imea 0.3.5 on scikit-image 0.26.0, whose rotate() makes the rasters;
// env=nyxus_mirp (conda); config=imea.measure_2d.statistical_length.compute_statistical_lengths(mask, 9),
// mask cropped to its bounding box, and (mask, 10) for the Feret angle;
// generator=tests/vetting/oracles/gen_morphology_imea.py.
//
// The solid rectangle 81 wide and 31 tall. At every rotation each column of its raster is one run, so
// imea's chords, every run, and Nyxus' chords, the longest run of each column, are the same set.
// MAXCHORDS_MODE is absent: the rectangle is symmetric about the image axes, so its longest chords come
// in equal pairs and no length is the most frequent. ALLCHORDS_STDDEV does not
// tell n - 1 from n, which differ by 0.04% over the rectangle's 1416 chords; MAXCHORDS_STDDEV, over 20, does.
static const ref_vals_map<double> morphology_2d_imea_chords_rectangle_ref_vals{
	{"MAXCHORDS_MIN", 31.0},
	{"MAXCHORDS_MEDIAN", 43.5},
	{"MAXCHORDS_MEAN", 52.8},
	{"MAXCHORDS_STDDEV", 21.199801389337786},
	{"ALLCHORDS_MIN", 1.0},
	{"ALLCHORDS_MEDIAN", 33.0},
	{"ALLCHORDS_MEAN", 35.45268361581921},
	{"ALLCHORDS_MODE", 31.0},
	{"ALLCHORDS_STDDEV", 18.39674325538148},
};

// The disk joined with an oblique ellipse (disk_ellipse_roi_rows). It has no mirror symmetry about
// the image axes and one longest direction, so each angle here belongs to one rotation only: the
// longest chord, 139, is 8 pixels longer than any other rotation's in both tools. The ALLCHORDS
// median, mean, mode and standard deviation are absent: a column can cross the raster of a curved
// outline in several runs, and the two tools then count different chords. The longest of them is the
// same. MAXCHORDS_STDDEV is absent too: imea's own value moves by 1.99% with the raster, which would
// leave almost nothing of its 2% band. So is MAXCHORDS_MODE: it is the disk's width,
// which is the shortest of the longest chords as well. And so is MAXCHORDS_MIN: imea's is 40 or 41 as the
// raster moves and Nyxus' is 41, a pixel of rounding, while the other two outlines hold it exactly.
// ALLCHORDS_MIN is one pixel here too, as on the ellipse and the rectangle, where it is compared.
static const ref_vals_map<double> morphology_2d_imea_chords_oblique_ref_vals{
	{"MAXCHORDS_MEDIAN", 43.0},
	{"MAXCHORDS_MEAN", 59.4},
	{"MAXCHORDS_MAX_ANG", 0.6283185307179586},	// 36 degrees
	{"ALLCHORDS_MAX_ANG", 0.6283185307179586},
	{"MAX_FERET_ANGLE", 130.0},
};

// The two maxima of the rectangle and of the oblique outline: the smallest and the largest of imea's own
// values as the raster moves. On the cropped mask imea gives 86 and 139. The test holds Nyxus to these
// ranges, because 86 +/- 1 would let 87 pass and 139 +/- 2 would let 137 pass, which imea never gives.
// The generator fails if its draws give another range.
static const ref_vals_map<double> morphology_2d_imea_chords_rectangle_low_ref_vals{
	{"MAXCHORDS_MAX", 85.0},
	{"ALLCHORDS_MAX", 85.0},
};
static const ref_vals_map<double> morphology_2d_imea_chords_rectangle_high_ref_vals{
	{"MAXCHORDS_MAX", 86.0},
	{"ALLCHORDS_MAX", 86.0},
};
static const ref_vals_map<double> morphology_2d_imea_chords_oblique_low_ref_vals{
	{"MAXCHORDS_MAX", 138.0},
	{"ALLCHORDS_MAX", 138.0},
};
static const ref_vals_map<double> morphology_2d_imea_chords_oblique_high_ref_vals{
	{"MAXCHORDS_MAX", 141.0},
	{"ALLCHORDS_MAX", 141.0},
};

// The double sector (double_sector_roi_rows), for the mode and the minimum of the longest chords. imea's
// longest chord is 81 at 5 rotations and no other length occurs twice, so the mode is unique, and it is 10
// pixels or more from the shortest, the median and the longest of them in both tools, so none of those
// passes for it. The minimum, 47, is that of one rotation, wherever the raster falls, on an outline without
// mirror symmetry, so its angle is compared too.
static const ref_vals_map<double> morphology_2d_imea_chords_sector_ref_vals{
	{"MAXCHORDS_MODE", 81.0},
	{"MAXCHORDS_MIN", 47.0},
	{"MAXCHORDS_MIN_ANG", 2.5132741228718345},	// 144 degrees
};

static void assert_iso_transform_imea(const std::vector<std::vector<double>>& fvals,
	Nyxus::Feature2D feature, const std::string& feature_name, double frac_tolerance = 1000.0)
{
	SCOPED_TRACE(std::string("IMEA_ORACLE__") + feature_name);
	ASSERT_TRUE(morphology_2d_imea_shape2d_ref_vals.count(feature_name) > 0) << feature_name;
	ASSERT_TRUE(agrees_gt(fvals[static_cast<int>(feature)][0], morphology_2d_imea_shape2d_ref_vals.at(feature_name), frac_tolerance));
}

static void assert_caliper_close_to_imea(
	const std::vector<std::vector<double>>& fvals,
	Nyxus::Feature2D feature,
	const std::string& feature_name,
	// Measured residuals against the dalpha=10 goldens: Martin 1.4-4.6%, Nassenstein 0.3-3.8%,
	// Feret 2.0-4.8%. All three sweep theta = 0..170, as imea does. The floor is STAT_FERET_DIAM_MIN at
	// 4.76%: imea measures the rotated raster's pixel extent (21 across the minor axis), Nyxus the
	// hull of pixel centres (20). That is the hull-vs-raster convention, not a precision loss, so 0.06
	// is the honest bound.
	double reltol = 0.06)
{
	SCOPED_TRACE(std::string("CALIPER_VS_IMEA__") + feature_name);
	ASSERT_TRUE(morphology_2d_imea_ellipse_ref_vals.count(feature_name) > 0);
	const double imea_ref = morphology_2d_imea_ellipse_ref_vals.at(feature_name);
	const double actual = fvals[static_cast<int>(feature)][0];
	const double denom = std::max(std::abs(imea_ref), 1e-9);
	ASSERT_LE(std::abs(actual - imea_ref) / denom, reltol)
		<< feature_name << " nyxus=" << actual << " imea=" << imea_ref;
}

// The caliper spreads and the shortest chord, on the clean ellipse where imea and Nyxus are
// comparable. The MODE statistics are deliberately absent: imea's own mode is an artifact of its
// angular step (19..24 across dalpha 5..30), so it cannot be vetted at any honest tolerance and
// stays a regression row.
void test_2d_morphology_caliper_spread_imea()
{
	std::vector<std::vector<double>> fvals;
	calculate_ellipse_caliper_values(fvals);

	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_STDDEV, "STAT_FERET_DIAM_STDDEV");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_STDDEV, "STAT_MARTIN_DIAM_STDDEV");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_STDDEV, "STAT_NASSENSTEIN_DIAM_STDDEV");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::ALLCHORDS_MIN, "ALLCHORDS_MIN", 1e-9);
}



// DIAMETER_EQUAL_PERIMETER vetted vs imea (tests/vetting/oracles/gen_morphology_imea.py).
//
// imea.measure_2d.macro.perimeter_equal_diameter(perimeter) is a third-party implementation of the
// DIN ISO 9276-6 perimeter-equal diameter (perimeter/pi) -- the same documented transform Nyxus
// applies in contour.cpp. Fed the Nyxus PERIMETER (22.970562748477146) it returns 7.311757214045382,
// matching the Nyxus DIAMETER_EQUAL_PERIMETER to double precision, so this is asserted at the SPEC 7
// "exact" tier.
//
// SCOPE: this vets the TRANSFORM, not the perimeter it consumes. Nyxus sums the closed walks of every
// border, the hole's included (22.9706), while imea takes cv2.arcLength over the OpenCV contour
// (12.6569), so imea's END-TO-END diameter_equal_perimeter on this fixture is 4.0288 -- it does NOT
// agree with Nyxus, and the whole gap is inherited from PERIMETER, which is vetted against OpenCV's
// border following in test_2d_contour_opencv.h. What is pinned here is that Nyxus' derived diameter
// is the ISO quantity a third-party package computes from the same input.
void test_2d_morphology_diameter_equal_perimeter_imea()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	// imea 0.3.5: macro.perimeter_equal_diameter(22.970562748477146). Read from the table rather than
	// repeated inline -- the two copies had already drifted (8.57365809435587 vs ...881), and only
	// the copy an assertion reads is under test.
	assert_iso_transform_imea(fvals, Nyxus::Feature2D::DIAMETER_EQUAL_PERIMETER, "DIAMETER_EQUAL_PERIMETER");
}

// GEODETIC_LENGTH + THICKNESS vetted vs imea (tests/vetting/oracles/gen_morphology_imea.py).
//
// imea.measure_2d.macro.geodeticlength_and_thickness(area, perimeter) is a third-party implementation
// of the DIN ISO 9276-6 rectangle model -- the rectangle with the same area and perimeter as the
// object, whose side lengths are the roots of x^2 - (P/2)x + A = 0, i.e. P/4 +- sqrt(P^2/16 - A).
// That is the same documented model Nyxus applies in geo_len_thickness.cpp. Fed the Nyxus
// AREA_PIXELS_COUNT (26) and PERIMETER (22.970562748477146) it returns 8.384216364883956 /
// 3.101065009354617, which are the Nyxus values to double precision, so this is asserted at the
// SPEC 7 "exact" tier.
//
// SCOPE: this vets the TRANSFORM, not the area and perimeter it consumes. imea derives its own
// perimeter from cv2.arcLength (12.6569 on this fixture) instead of summing the closed walks of every
// border, and with that perimeter (P/4)^2 - A goes negative and imea clamps the root, so its
// END-TO-END geodeticlength and thickness both collapse to 3.1642 -- neither agrees with Nyxus. The
// whole gap is inherited from PERIMETER, which is vetted against OpenCV in test_2d_contour_opencv.h. What
// is pinned here is that Nyxus' two side lengths are the ISO quantities a third-party package computes
// from the same two inputs -- the same scope as the DIAMETER_EQUAL_PERIMETER claim above.
void test_2d_morphology_geodetic_length_thickness_imea()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	// imea 0.3.5: macro.geodeticlength_and_thickness(26.0, 22.970562748477146)
	assert_iso_transform_imea(fvals, Nyxus::Feature2D::GEODETIC_LENGTH, "GEODETIC_LENGTH");
	assert_iso_transform_imea(fvals, Nyxus::Feature2D::THICKNESS, "THICKNESS");
}

// Vets the reimplemented Martin (area-bisecting chord) and Nassenstein (bottom-tangent vertical
// chord) diameters against imea on a clean filled ellipse (a=20, b=10). See the oracle block in
// test_2d_morphology_common.h. Robust stats (min/max/mean/median) agree with imea within the
// hull-vs-raster convention tolerance; the >0 lower bound pins that the old min+max-chord bug
// (0-length Nassenstein diameters) is gone.
void test_2d_morphology_caliper_martin_nassenstein_imea()
{
	std::vector<std::vector<double>> fvals;
	calculate_ellipse_caliper_values(fvals);

	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MIN, "STAT_MARTIN_DIAM_MIN");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MAX, "STAT_MARTIN_DIAM_MAX");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MEAN, "STAT_MARTIN_DIAM_MEAN");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MEDIAN, "STAT_MARTIN_DIAM_MEDIAN");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MIN, "STAT_NASSENSTEIN_DIAM_MIN");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MAX, "STAT_NASSENSTEIN_DIAM_MAX");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MEAN, "STAT_NASSENSTEIN_DIAM_MEAN");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MEDIAN, "STAT_NASSENSTEIN_DIAM_MEDIAN");

	// Bug-gone invariant: a solid shape cannot have a 0-length diameter (the old code produced 0).
	ASSERT_GT(fvals[static_cast<int>(Nyxus::Feature2D::STAT_MARTIN_DIAM_MIN)][0], 2.0);
	ASSERT_GT(fvals[static_cast<int>(Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MIN)][0], 2.0);
}
// Vets the Feret diameter distribution against imea on the same filled ellipse. Feret is a correct
// rotating-calipers implementation; robust stats (min/max/mean/median) agree with imea within the
// hull-vs-raster convention tolerance. (MAX_FERET_ANGLE is compared on the oblique outline
// of test_2d_morphology_chords_oblique_imea, since this ellipse is symmetric about its axes.)
void test_2d_morphology_caliper_feret_imea()
{
	std::vector<std::vector<double>> fvals;
	calculate_ellipse_caliper_values(fvals);

	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MIN, "STAT_FERET_DIAM_MIN");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MAX, "STAT_FERET_DIAM_MAX");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MEAN, "STAT_FERET_DIAM_MEAN");
	assert_caliper_close_to_imea(fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MEDIAN, "STAT_FERET_DIAM_MEDIAN");
}
// Vets the minimum-enclosing-circle diameter (Welzl / cv2.minEnclosingCircle) against its exact
// geometric/imea value on two clean fixtures: ellipse a=20 -> 2a=40, circle r=15 -> 30. This is
// centroid-independent, so it matches to <0.1%. (DIAMETER_CIRCUMSCRIBING/INSCRIBING_CIRCLE are left
// regression: imea's centroid-to-contour-distance approximation, convention-sensitive.)
void test_2d_morphology_min_enclosing_circle_imea()
{
	std::vector<std::vector<double>> ell;
	calculate_ellipse_caliper_values(ell);
	assert_caliper_close_to_imea(ell, Nyxus::Feature2D::DIAMETER_MIN_ENCLOSING_CIRCLE, "DIAMETER_MIN_ENCLOSING_CIRCLE", 0.05);

	std::vector<std::vector<double>> cir;
	calculate_circle_shape_values(cir);
	const double d = cir[static_cast<int>(Nyxus::Feature2D::DIAMETER_MIN_ENCLOSING_CIRCLE)][0];
	ASSERT_NEAR(d, 30.0, 30.0 * 0.05) << "circle min-enclosing nyxus=" << d << " expected~30";
}

// The tolerances of the chord features, absolute (pixels, radians, degrees) and relative. The generator
// reads these tables. A run is rounded to whole pixels by where the rotated raster falls, which differs
// between the tools, so a tolerance has to cover how far imea's own value moves when only that changes.
// The generator measures it, with 0 to 35 empty pixels drawn for each side of the mask, and fails if a
// tolerance is narrower: MAXCHORDS_MEDIAN moves by half a pixel, MAXCHORDS_STDDEV by 1.2% and the other
// means and standard deviations by 0.7%; the relative tolerances round these up. The two maxima have no
// tolerance here, they are held to the ranges in the tables above.
// Dividing by n rather than n - 1
// would put MAXCHORDS_STDDEV 2.5% off. The minima, the modes, ALLCHORDS_MEDIAN and
// the angles compared here do not move: on
// the rectangle the most frequent length of all chords, 31, is far more frequent than the next and one pixel
// from what the longest chords alone would give, and an angle is a rotation of the sweep, so it is the same
// one or a different one.
static const ref_vals_map<double> morphology_2d_imea_chords_abs_ref_tols{
	{"MAXCHORDS_MIN", 1e-9},
	{"MAXCHORDS_MEDIAN", 0.5},
	{"MAXCHORDS_MODE", 1e-9},
	{"MAXCHORDS_MAX_ANG", 1e-9},
	{"MAXCHORDS_MIN_ANG", 1e-9},
	{"ALLCHORDS_MIN", 1e-9},
	{"ALLCHORDS_MEDIAN", 1e-9},
	{"ALLCHORDS_MODE", 1e-9},
	{"ALLCHORDS_MAX_ANG", 1e-9},
	{"MAX_FERET_ANGLE", 1e-9},
};
static const ref_vals_map<double> morphology_2d_imea_chords_rel_ref_tols{
	{"MAXCHORDS_MEAN", 1e-2},
	{"MAXCHORDS_STDDEV", 2e-2},
	{"ALLCHORDS_MEAN", 1e-2},
	{"ALLCHORDS_STDDEV", 1e-2},
};

// Each chord feature against imea's value for the same ROI.
static void assert_chords_imea(const std::vector<std::vector<double>>& fvals,
	const ref_vals_map<double>& ref_vals, Nyxus::Feature2D feature, const std::string& feature_name)
{
	SCOPED_TRACE(std::string("CHORDS_VS_IMEA__") + feature_name);
	ASSERT_TRUE(ref_vals.count(feature_name) > 0);
	const double imea_ref = ref_vals.at(feature_name);
	const auto rel = morphology_2d_imea_chords_rel_ref_tols.find(feature_name);
	const double tolerance = rel != morphology_2d_imea_chords_rel_ref_tols.end() ? rel->second * imea_ref
		: morphology_2d_imea_chords_abs_ref_tols.at(feature_name);
	ASSERT_NEAR(fvals[static_cast<int>(feature)][0], imea_ref, tolerance) << feature_name;
}

// A maximum against the range of imea's own values on the same outline.
static void assert_chords_in_imea_range(const std::vector<std::vector<double>>& fvals,
	const ref_vals_map<double>& low_ref_vals, const ref_vals_map<double>& high_ref_vals,
	Nyxus::Feature2D feature, const std::string& feature_name)
{
	SCOPED_TRACE(std::string("CHORDS_IN_IMEA_RANGE__") + feature_name);
	const double value = fvals[static_cast<int>(feature)][0];
	ASSERT_GE(value, low_ref_vals.at(feature_name)) << feature_name;
	ASSERT_LE(value, high_ref_vals.at(feature_name)) << feature_name;
}

void test_2d_morphology_chords_rectangle_imea()
{
	std::vector<std::vector<double>> fvals;
	calculate_drawn_roi_shape_values (std::vector<std::string>(31, std::string(81, 'X')), 4, 4, fvals);

	const auto& ref = morphology_2d_imea_chords_rectangle_ref_vals;
	const auto& low = morphology_2d_imea_chords_rectangle_low_ref_vals;
	const auto& high = morphology_2d_imea_chords_rectangle_high_ref_vals;
	assert_chords_in_imea_range(fvals, low, high, Nyxus::Feature2D::MAXCHORDS_MAX, "MAXCHORDS_MAX");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAXCHORDS_MIN, "MAXCHORDS_MIN");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAXCHORDS_MEDIAN, "MAXCHORDS_MEDIAN");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAXCHORDS_MEAN, "MAXCHORDS_MEAN");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAXCHORDS_STDDEV, "MAXCHORDS_STDDEV");
	assert_chords_in_imea_range(fvals, low, high, Nyxus::Feature2D::ALLCHORDS_MAX, "ALLCHORDS_MAX");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::ALLCHORDS_MIN, "ALLCHORDS_MIN");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::ALLCHORDS_MEDIAN, "ALLCHORDS_MEDIAN");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::ALLCHORDS_MEAN, "ALLCHORDS_MEAN");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::ALLCHORDS_MODE, "ALLCHORDS_MODE");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::ALLCHORDS_STDDEV, "ALLCHORDS_STDDEV");
}

void test_2d_morphology_chords_oblique_imea()
{
	// the generator builds the same mask and checks the same pixel count
	const std::vector<std::string> rows = disk_ellipse_roi_rows();
	size_t n = 0;
	for (const auto& row : rows)
		n += std::count(row.begin(), row.end(), 'X');
	ASSERT_EQ(n, 3005u);

	std::vector<std::vector<double>> fvals;
	calculate_drawn_roi_shape_values (rows, 0, 0, fvals);

	const auto& ref = morphology_2d_imea_chords_oblique_ref_vals;
	const auto& low = morphology_2d_imea_chords_oblique_low_ref_vals;
	const auto& high = morphology_2d_imea_chords_oblique_high_ref_vals;
	assert_chords_in_imea_range(fvals, low, high, Nyxus::Feature2D::MAXCHORDS_MAX, "MAXCHORDS_MAX");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAXCHORDS_MEDIAN, "MAXCHORDS_MEDIAN");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAXCHORDS_MEAN, "MAXCHORDS_MEAN");
	assert_chords_in_imea_range(fvals, low, high, Nyxus::Feature2D::ALLCHORDS_MAX, "ALLCHORDS_MAX");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAXCHORDS_MAX_ANG, "MAXCHORDS_MAX_ANG");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::ALLCHORDS_MAX_ANG, "ALLCHORDS_MAX_ANG");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAX_FERET_ANGLE, "MAX_FERET_ANGLE");
}

void test_2d_morphology_chords_sector_imea()
{
	// the generator builds the same mask and checks the same pixel count
	const std::vector<std::string> rows = double_sector_roi_rows();
	size_t n = 0;
	for (const auto& row : rows)
		n += std::count(row.begin(), row.end(), 'X');
	ASSERT_EQ(n, 3505u);

	std::vector<std::vector<double>> fvals;
	calculate_drawn_roi_shape_values (rows, 0, 0, fvals);

	const auto& ref = morphology_2d_imea_chords_sector_ref_vals;
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAXCHORDS_MODE, "MAXCHORDS_MODE");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAXCHORDS_MIN_ANG, "MAXCHORDS_MIN_ANG");
	assert_chords_imea(fvals, ref, Nyxus::Feature2D::MAXCHORDS_MIN, "MAXCHORDS_MIN");
}
