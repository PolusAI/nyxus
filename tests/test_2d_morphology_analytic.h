#pragma once

#include <algorithm>
#include <vector>

#include "../src/nyx/features/rotation.h"
#include "test_2d_morphology_common.h"

// Documented-formula conformance (oracle=analytic, SPEC 4). These features have a recognized closed
// form but their VALUE uses Nyxus' own conventions (pixel-count area, contour perimeter, moment-fit
// major axis), so no third-party tool reproduces the number. What we CAN pin is that the code applies
// the published formula to its own constituents without an implementation bug -- recompute the formula
// from AREA_PIXELS_COUNT / PERIMETER / MAJOR_AXIS_LENGTH and require an exact match. This is weaker
// than external-oracle vetting, and it is a correctness claim, so per SPEC 2 it lives in this
// `_analytic` oracle file rather than in test_2d_morphology_regression.h (which claims nothing).
void test_2d_morphology_documented_formula_conformance_analytic()
{
	std::vector<std::vector<double>> fvals;
	calculate_shape2d_feature_values(fvals);

	const double PI = 3.14159265358979323846;
	const double A = fvals[static_cast<int>(Nyxus::Feature2D::AREA_PIXELS_COUNT)][0];
	const double P = fvals[static_cast<int>(Nyxus::Feature2D::PERIMETER)][0];
	const double major = fvals[static_cast<int>(Nyxus::Feature2D::MAJOR_AXIS_LENGTH)][0];

	// CIRCULARITY = sqrt(4*pi*A) / P   (convex_hull_nontriv.cpp)
	const double circ_formula = std::sqrt(4.0 * PI * A) / P;
	ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::CIRCULARITY)][0], circ_formula, 1e-9)
		<< "CIRCULARITY does not match sqrt(4*pi*A)/P";

	// ROUNDNESS = 4*A / (pi*major^2)   (ellipse_fitting.cpp)
	const double round_formula = 4.0 * A / (PI * major * major);
	ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::ROUNDNESS)][0], round_formula, 1e-9)
		<< "ROUNDNESS does not match 4A/(pi*major^2)";

	// DIAMETER_EQUAL_PERIMETER (= P/pi) is vetted against the third-party imea implementation of the
	// same ISO transform in test_2d_morphology_imea.h, so it is not re-derived here. GEODETIC_LENGTH and
	// THICKNESS (the rectangle-model roots P/4 +- sqrt(P^2/16 - A)) are vetted the same way, against
	// imea's geodeticlength_and_thickness, so they are not re-derived here either.
}

// COMPACTNESS against closed forms (oracle=analytic): 2*pi times the mean squared distance of the
// pixels from the centroid, divided by the pixel count.
//
// Rectangles. The variance of w consecutive integers is (w^2 - 1)/12, so a w x h rectangle has
// exactly 2*pi * ((w^2 - 1) + (h^2 - 1))/12 / (w h) = pi (w^2 + h^2 - 2) / (6 w h). A square tends to
// pi/3 as it grows, a one-pixel-wide bar grows with its length, and a single pixel is 0. The
// rectangles are drawn near the image origin and 50000 pixels out.
//
// Disks. A continuous disk of radius R has mean squared distance R^2/2 and area pi R^2, so its value
// is 1, whatever its size. No ROI of N pixels is below 1 - pi/(3N): the pixels as unit squares have
// a mean squared distance 1/6 above that of their centres, and no region of a given area has a
// smaller one than the disk. The digital disks lie within 1/R^2 of 1.
void test_2d_morphology_compactness_closed_form_analytic()
{
	const double PI = 3.14159265358979323846;

	for (const auto& [w, h] : std::vector<std::pair<int, int>>{ {1, 1}, {2, 1}, {9, 9}, {40, 40}, {9, 5}, {5, 9}, {40, 4}, {13, 1} })
		for (int origin : { 1, 50001 })
		{
			SCOPED_TRACE("ANALYTIC_ORACLE__COMPACTNESS__RECTANGLE_" + std::to_string(w) + "x" + std::to_string(h) + "_AT_" + std::to_string(origin));
			std::vector<std::vector<double>> fvals;
			calculate_drawn_roi_shape_values (std::vector<std::string>(h, std::string(w, 'X')), origin, origin, fvals);
			const double expected = PI * (w * w + h * h - 2) / (6.0 * w * h);
			ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::COMPACTNESS)][0], expected, 1e-12 * expected);
		}

	for (int R : { 10, 20, 40 })
	{
		SCOPED_TRACE("ANALYTIC_ORACLE__COMPACTNESS__DISK_R" + std::to_string(R));
		std::vector<std::vector<double>> fvals;
		calculate_drawn_roi_shape_values (disk_roi_rows(R), 2, 2, fvals);
		const double n = fvals[static_cast<int>(Nyxus::Feature2D::AREA_PIXELS_COUNT)][0];
		ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::COMPACTNESS)][0], 1.0, 1.0 / (R * R));
		ASSERT_GE(fvals[static_cast<int>(Nyxus::Feature2D::COMPACTNESS)][0], 1.0 - PI / (3.0 * n));
	}
}

// ROI_RADIUS_MAX against the closed form for a filled digital disk (oracle=analytic, SPEC 4), on the
// same `bench_radius_disks` fixture test_2d_morphology_skimage.h pins against scikit-image. Two
// independent oracles for one feature is the redundancy SPEC 3.1 tracks, and here they check
// genuinely different things: the skimage row says Nyxus agrees with a reference implementation of
// the same definition, this one says the value obeys the geometry regardless of any tool.
//
// THE CLOSED FORM IS EXACT, not a band. ROI_RADIUS_MAX is the largest distance from any ROI pixel to
// the ROI's boundary, and on a disk the centre attains it, so the value is the centre's distance to
// the NEAREST boundary pixel. That pixel is not the axial (R, 0) at distance R -- it is the pixel at
// offset (1, R-1):
//
//   it is inside      1 + (R-1)^2 <= R^2  <=>  2 <= 2R,  true for every R >= 1
//   it is boundary    its neighbour (1, R) has 1 + R^2 > R^2, so that one is background
//   and it is nearer  (R-1)^2 + 1 = R^2 - 2R + 2 < R^2  for every R > 1
//
// so  ROI_RADIUS_MAX == sqrt((R-1)^2 + 1)  exactly. Verified at R = 5, 10, 20, 40, 80 and 160: the
// nearest boundary pixel is at (1, R-1) at every one of them.
//
// That form is also why MAX/(R-1) = sqrt(1 + 1/(R-1)^2) converges to 1 from above as 1/(2(R-1)^2) --
// 1.006154, 1.001384, 1.000329 at R = 10, 20, 40 -- i.e. MAX grows LINEARLY in R.
//
// What the assertion discriminates: a squared distance would read 82, 362 and 1522 here, ratios to
// R-1 of 9.1, 19.1 and 39.0 that grow instead of converging. One disk cannot tell a distance from
// its square, since either is just a number; the exact form separates them at every radius.
void test_2d_morphology_roi_radius_disk_closed_form_analytic()
{
	for (double R : {10.0, 20.0, 40.0})
	{
		std::vector<std::vector<double>> fvals;
		calculate_disk_radius_values(R, fvals);

		// The nearest boundary pixel to the centre, derived above. Both sides are the square root of
		// the same integer, so this is an equality and not an approximation; the tolerance is
		// float-representation slack, not a convention band.
		const double expected = std::sqrt((R - 1.0) * (R - 1.0) + 1.0);

		SCOPED_TRACE(std::string("ANALYTIC_ORACLE__ROI_RADIUS_MAX__R") + std::to_string((int)R));

		// The feature is named on the assertion line rather than only on the readout:
		// scan_morphology_coverage.py credits a feature from the ASSERTION line and deliberately
		// does not count a line that merely reads a value out of the buffer.
		ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::ROI_RADIUS_MAX)][0], expected, 1e-12 * expected)
			<< "ROI_RADIUS_MAX is not sqrt((R-1)^2+1) = " << expected << " at R = " << R
			<< " -- it is not the distance from the disk's centre to its boundary";
	}
}

// DIAMETER_INSCRIBING_CIRCLE and DIAMETER_CIRCUMSCRIBING_CIRCLE on the r=15 circle
// (calculate_circle_shape_values): twice the smallest and the largest distance from the centroid to
// a contour pixel. The centroid is the centre (21, 21) by symmetry, the contour pixels are the disk's
// edge pixels, and both extremes have closed forms:
//
//   farthest   the axial pixel (R, 0) is inside (R^2 <= R^2) and on the edge, and no disk pixel is
//              farther than R, so the circumscribing diameter is 2R
//   nearest    the edge pixel at offset (1, R-1), derived for ROI_RADIUS_MAX above, so the
//              inscribing diameter is 2 sqrt((R-1)^2 + 1)
//
// Both depend on the contour and the centroid being in one frame: shifting either by a pixel moves
// the two diameters apart by up to 2 sqrt(2).
void test_2d_morphology_circle_diameters_closed_form_analytic()
{
	const double R = 15.0;
	std::vector<std::vector<double>> fvals;
	calculate_circle_shape_values(fvals);

	// the precondition the closed forms rest on, not a claim about the centroid features
	const double cx = fvals[static_cast<int>(Nyxus::Feature2D::CENTROID_X)][0],
		cy = fvals[static_cast<int>(Nyxus::Feature2D::CENTROID_Y)][0];
	ASSERT_EQ(cx, 21.0);
	ASSERT_EQ(cy, 21.0);

	SCOPED_TRACE("ANALYTIC_ORACLE__CIRCLE_DIAMETERS__R15");
	const double circ = 2.0 * R, insc = 2.0 * std::sqrt((R - 1.0) * (R - 1.0) + 1.0);
	ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::DIAMETER_CIRCUMSCRIBING_CIRCLE)][0], circ, 1e-12 * circ);
	ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::DIAMETER_INSCRIBING_CIRCLE)][0], insc, 1e-12 * insc);
}

// The two diameters are measured to the ROI's outer borders only, the external contour imea reads:
// a hole's border is not part of the outline. The r=15 disk of the case above with a centred 3x3
// hole keeps its centroid at the centre by symmetry and its outer border unchanged, so both closed
// forms hold as they do for the solid disk. The hole's border is 2 from the centre, and measuring
// to it would give an inscribing diameter of 4.
void test_2d_morphology_circle_diameters_holed_disk_analytic()
{
	const double R = 15.0;
	std::vector<std::vector<double>> fvals;
	calculate_disks_circle_values({ { 21, 21 } }, R, 1, fvals);

	// the precondition the closed forms rest on, not a claim about the centroid features
	const double cx = fvals[static_cast<int>(Nyxus::Feature2D::CENTROID_X)][0],
		cy = fvals[static_cast<int>(Nyxus::Feature2D::CENTROID_Y)][0];
	ASSERT_EQ(cx, 21.0);
	ASSERT_EQ(cy, 21.0);

	SCOPED_TRACE("ANALYTIC_ORACLE__CIRCLE_DIAMETERS__R15_HOLED");
	const double circ = 2.0 * R, insc = 2.0 * std::sqrt((R - 1.0) * (R - 1.0) + 1.0);
	ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::DIAMETER_CIRCUMSCRIBING_CIRCLE)][0], circ, 1e-12 * circ);
	ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::DIAMETER_INSCRIBING_CIRCLE)][0], insc, 1e-12 * insc);
}

// DIAMETER_MIN_ENCLOSING_CIRCLE on the documentation page's notched ROI, against the exact smallest
// circle (oracle=analytic). Four of the ROI's hull pixels lie on one circle, (12,2), (11,1), (1,10)
// and (3,12): its centre (255/38, 239/38) is equidistant from them and every other ROI pixel is
// inside, so the smallest enclosing circle's diameter is 2 sqrt((201/38)^2 + (163/38)^2) =
// sqrt(66970)/19 = 13.6203. The centre lies between pixels, so the fit has to keep the midpoints
// of its chords exact to find it.
//
// The fit adds 1e-4 to the radius (circle.h), so the diameter carries 2e-4 above the exact value,
// which the tolerance covers. The same ROI 50000 pixels from the image origin has the same circle:
// the fit runs in double precision on the contour taken relative to its first pixel.
void test_2d_morphology_min_enclosing_circle_notched_analytic()
{
	const double exact = std::sqrt(66970.0) / 19.0;
	for (int origin : { 1, 50001 })
	{
		SCOPED_TRACE("ANALYTIC_ORACLE__MIN_ENCLOSING_CIRCLE__NOTCHED_DOCS_ROI_AT_" + std::to_string(origin));
		std::vector<std::vector<double>> fvals;
		calculate_drawn_roi_shape_values (notched_docs_roi_rows, origin, origin, fvals);
		ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::DIAMETER_MIN_ENCLOSING_CIRCLE)][0], exact, 2.5e-4)
			<< "DIAMETER_MIN_ENCLOSING_CIRCLE is not the smallest enclosing circle's diameter " << exact;
	}
}

// DIAMETER_MIN_ENCLOSING_CIRCLE of a large ROI (oracle=analytic): three one-pixel-wide arms from one
// pixel, along x to the tip A = (+a, 0), and along the diagonals to B = (-b, +b) and C = (-c, -c),
// relative to that pixel (calculate_three_arm_circle_values). ABC is acute and every arm pixel lies
// on a segment inside it, so the smallest enclosing circle is ABC's circumcircle. Its centre solves
// 2 (B - A) . P = |B|^2 - |A|^2 and 2 (C - A) . P = |C|^2 - |A|^2, and the fit adds 1e-4 to the
// radius. The arms 600/400/500 give a contour of about 3,000 pixels and the arms 3000/2000/2500 one
// of about 15,000; with coordinates of a few thousand pixels the fit agrees to 1e-7. The longer arms
// span a 5,500 x 4,500 raster and are measured in optimised, uninstrumented builds only.
void test_2d_morphology_min_enclosing_circle_large_three_point_analytic()
{
#if defined(NYX_TEST_OPTIMISED_BUILD) && !defined(NYX_TEST_INSTRUMENTED_BUILD)
	const std::vector<int> scales = { 1, 5 };
#else
	const std::vector<int> scales = { 1 };
#endif
	for (int scale : scales)
	{
		SCOPED_TRACE("ANALYTIC_ORACLE__MIN_ENCLOSING_CIRCLE__THREE_ARMS_x" + std::to_string(scale));
		const int a = 600 * scale, b = 400 * scale, c = 500 * scale;
		std::vector<std::vector<double>> fvals;
		double seconds = 0;
		calculate_three_arm_circle_values (a, b, c, fvals, seconds);
		ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::DIAMETER_MIN_ENCLOSING_CIRCLE)][0], three_arm_circumcircle_diameter (a, b, c), 1e-7);
	}
}

// DIAMETER_MIN_ENCLOSING_CIRCLE where its support is two points: a one-pixel-wide line of 21 pixels,
// whose smallest circle has the end pixels as a diameter, 20 long, and the r=15 disk, whose axial
// pixels (0, +-15) give 30. All of a line's pixels are collinear, and the circle must still be the
// two-point one.
void test_2d_morphology_min_enclosing_circle_two_point_analytic()
{
	std::vector<std::vector<double>> line;
	calculate_drawn_roi_shape_values ({ std::string(21, 'X') }, 2, 2, line);

	std::vector<std::vector<double>> disk;
	calculate_drawn_roi_shape_values (disk_roi_rows(15), 0, 0, disk);

	SCOPED_TRACE("ANALYTIC_ORACLE__MIN_ENCLOSING_CIRCLE__LINE21_DISK15");
	ASSERT_NEAR(line[static_cast<int>(Nyxus::Feature2D::DIAMETER_MIN_ENCLOSING_CIRCLE)][0], 20.0, 2.5e-4);
	ASSERT_NEAR(disk[static_cast<int>(Nyxus::Feature2D::DIAMETER_MIN_ENCLOSING_CIRCLE)][0], 30.0, 2.5e-4);
}

// The three calipers of a 9x9 square against their closed forms (oracle=analytic). The convex hull of
// the pixel centres is a square of side a = 8, and turned by theta its
//
//   Feret diameter (x extent)                              is a (|cos theta| + |sin theta|)
//   Martin diameter (the horizontal chord through the centre, which halves the area by symmetry)
//   Nassenstein diameter (the vertical chord from the lowest vertex to the opposite side)
//                                                          are both a / max(|cos theta|, |sin theta|)
//
// since both chords cross two parallel sides a apart. The calipers sample theta = 0, 10, ..., 170
// degrees, 180 being the 0-degree caliper again. The mean and spread of 18 samples differ from those
// of any other set of angles, so they pin the sweep for every caliper; MIN and MAX do not. The square
// is drawn near the image origin and 50000 pixels out, and both give the closed forms.
struct CaliperSquareStats { double min, max, mean, median, stddev; };

// The statistics of the 18 closed-form diameters, as the calipers take them: population standard
// deviation, and the median of an even count the mean of the two middle values
static CaliperSquareStats caliper_square_stats (std::vector<double> v)
{
	double mean = 0, var = 0;
	for (double x : v)
		mean += x;
	mean /= v.size();
	for (double x : v)
		var += (x - mean) * (x - mean);
	std::sort(v.begin(), v.end());
	return { v.front(), v.back(), mean, (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2.0, std::sqrt(var / v.size()) };
}

// One caliper statistic of the square against its closed form. The rotation runs in single
// precision, so the agreement is to about 1e-7 of the value.
static void assert_caliper_square_analytic (const std::vector<std::vector<double>>& fvals, Nyxus::Feature2D code, double expected, const std::string& name)
{
	SCOPED_TRACE(std::string("ANALYTIC_ORACLE__CALIPER_SQUARE9__") + name);
	ASSERT_NEAR(fvals[static_cast<int>(code)][0], expected, 1e-6 * expected) << name;
}

void test_2d_morphology_caliper_square_analytic()
{
	const double PI = 3.14159265358979323846, a = 8.0;
	std::vector<double> feret, chord;
	for (int deg = 0; deg < 180; deg += 10)
	{
		double c = std::abs(std::cos(deg * PI / 180.0)), s = std::abs(std::sin(deg * PI / 180.0));
		feret.push_back (a * (c + s));
		chord.push_back (a / std::max(c, s));
	}
	const CaliperSquareStats f = caliper_square_stats(feret), m = caliper_square_stats(chord);

	for (int origin : { 2, 50001 })
	{
		SCOPED_TRACE("origin " + std::to_string(origin));
		std::vector<std::vector<double>> fvals;
		calculate_drawn_roi_shape_values (square_roi_rows(9), origin, origin, fvals);

		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MIN, f.min, "STAT_FERET_DIAM_MIN");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MAX, f.max, "STAT_FERET_DIAM_MAX");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MEAN, f.mean, "STAT_FERET_DIAM_MEAN");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_FERET_DIAM_MEDIAN, f.median, "STAT_FERET_DIAM_MEDIAN");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_FERET_DIAM_STDDEV, f.stddev, "STAT_FERET_DIAM_STDDEV");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MIN, m.min, "STAT_MARTIN_DIAM_MIN");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MAX, m.max, "STAT_MARTIN_DIAM_MAX");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MEAN, m.mean, "STAT_MARTIN_DIAM_MEAN");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_MEDIAN, m.median, "STAT_MARTIN_DIAM_MEDIAN");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_MARTIN_DIAM_STDDEV, m.stddev, "STAT_MARTIN_DIAM_STDDEV");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MIN, m.min, "STAT_NASSENSTEIN_DIAM_MIN");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MAX, m.max, "STAT_NASSENSTEIN_DIAM_MAX");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MEAN, m.mean, "STAT_NASSENSTEIN_DIAM_MEAN");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MEDIAN, m.median, "STAT_NASSENSTEIN_DIAM_MEDIAN");
		assert_caliper_square_analytic (fvals, Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_STDDEV, m.stddev, "STAT_NASSENSTEIN_DIAM_STDDEV");
	}
}

// The calipers of a 9x5 rectangle at the right angles (oracle=analytic). The convex hull of the pixel
// centres is 8 wide and 4 tall: the Feret diameter at 90 degrees, the Martin chord at 90 degrees and
// the Nassenstein chord at 0 degrees are each its short side, 4, and no angle gives less. A whole
// number stays whole, so the minima equal 4 exactly, near the image origin and 50000 pixels out.
void test_2d_morphology_caliper_rectangle_right_angle_analytic()
{
	for (int origin : { 2, 50001 })
	{
		SCOPED_TRACE("ANALYTIC_ORACLE__CALIPER_RECT9X5__origin " + std::to_string(origin));
		std::vector<std::vector<double>> fvals;
		calculate_drawn_roi_shape_values (std::vector<std::string>(5, std::string(9, 'X')), origin, origin, fvals);

		ASSERT_EQ(fvals[static_cast<int>(Nyxus::Feature2D::STAT_FERET_DIAM_MIN)][0], 4.0);
		ASSERT_EQ(fvals[static_cast<int>(Nyxus::Feature2D::MIN_FERET_ANGLE)][0], 90.0);
		ASSERT_EQ(fvals[static_cast<int>(Nyxus::Feature2D::STAT_MARTIN_DIAM_MIN)][0], 4.0);
		ASSERT_EQ(fvals[static_cast<int>(Nyxus::Feature2D::STAT_NASSENSTEIN_DIAM_MIN)][0], 4.0);
	}
}

// Chords of a solid 3x5 rectangle, 3 rows by 5 columns (oracle=analytic). Unrotated, every column is
// one vertical run of 3 pixels; turned by 90 degrees, every column of the raster is a run of 5. Each
// of those runs reaches the raster's last row. MAXCHORDS_MIN is the 3 at angle 0.
//
// A standing bar 130 pixels wide and 400 tall has its shortest maximum chord at 90 degrees, where
// every column is a run of 130. Tilted by 9 degrees or more from that, a column through the bar
// crosses at least 130 / cos 9 = 131.6 pixels, and the raster rounds a run by less than a pixel, so
// no other rotation gets down to 130. (A thin bar would not do: 3 / cos 18 rounds to 3.) Its longest
// maximum chord is at least the 400 of every column at angle 0, and no chord is longer than the bar's
// diagonal, sqrt(399^2 + 129^2) + 1 = 420.3 pixels, so MAXCHORDS_MAX lies in [400, 421].
void test_2d_morphology_chords_rectangle_analytic()
{
	const std::vector<std::string> rect (3, "XXXXX");
	std::vector<Pixel2> cloud;
	for (int y = 0; y < 3; y++)
		for (int x = 0; x < 5; x++)
			cloud.push_back(Pixel2(x + 2, y + 2, 1));

	SCOPED_TRACE("ANALYTIC_ORACLE__CHORDS__RECT3X5");
	struct Turn { double ang; int columns, len; };
	for (const Turn& t : { Turn{ 0.0, 5, 3 }, Turn{ 3.14159265358979323846 / 2.0, 3, 5 } })
	{
		std::vector<Pixel2> rotated;
		Rotation::rotate_cloud (Rotation::CloudRaster (cloud), 4.0, 3.0, t.ang, rotated);
		ImageMatrix im (rotated);
		ASSERT_EQ(im.width, t.columns);
		ASSERT_EQ(im.height, t.len);
		for (int col = 0; col < im.width; col++)
			ASSERT_EQ(im.get_chlen(col), t.len) << "column " << col << " at " << t.ang << " rad";
	}

	std::vector<std::vector<double>> fvals;
	calculate_drawn_roi_shape_values (rect, 2, 2, fvals);
	ASSERT_EQ(fvals[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MIN)][0], 3.0);
	ASSERT_EQ(fvals[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MIN_ANG)][0], 0.0);

	// a standing bar, 400 rows by 130 columns: its shortest maximum chord, 130, is at 90 degrees
	SCOPED_TRACE("ANALYTIC_ORACLE__CHORDS__BAR130X400");
	std::vector<std::vector<double>> standing;
	calculate_drawn_roi_shape_values (std::vector<std::string>(400, std::string(130, 'X')), 2, 2, standing);
	ASSERT_EQ(standing[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MIN)][0], 130.0);
	ASSERT_NEAR(standing[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MIN_ANG)][0], 3.14159265358979323846 / 2.0, 1e-12);
	ASSERT_GE(standing[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MAX)][0], 400.0);
	ASSERT_LE(standing[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MAX)][0], 421.0);
}

// Chords of filled digital disks of radius R = 10 and 20 (oracle=analytic). A disk is 2R + 1 pixels
// across in every direction, so at each of the 20 rotations its longest chord is 2R + 1 give or take
// the one pixel the raster rounds off: MAXCHORDS_MIN and MAXCHORDS_MAX are both 2R or 2R + 1. The rotated
// raster has no holes either. Turned about its centre c, the disk is the same disk, so every pixel
// within R - 1 of c is a ROI pixel of the raster at every angle. Only the stair-stepped rim, within a
// pixel of radius R, depends on how the raster rounds.
void test_2d_morphology_chords_disk_analytic()
{
	for (int R : { 10, 20 })
	{
		SCOPED_TRACE(std::string("ANALYTIC_ORACLE__CHORDS__DISK_R") + std::to_string(R));

		std::vector<std::vector<double>> fvals;
		calculate_drawn_roi_shape_values (disk_roi_rows(R), 0, 0, fvals);
		ASSERT_GE(fvals[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MIN)][0], 2.0 * R);
		ASSERT_LE(fvals[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MIN)][0], 2.0 * R + 1);
		ASSERT_GE(fvals[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MAX)][0], 2.0 * R);
		ASSERT_LE(fvals[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MAX)][0], 2.0 * R + 1);

		const auto rows = disk_roi_rows(R);
		std::vector<Pixel2> cloud;
		for (int y = 0; y < (int)rows.size(); y++)
			for (int x = 0; x < (int)rows[y].size(); x++)
				if (rows[y][x] == 'X')
					cloud.push_back(Pixel2(x, y, 1));
		const int c = R + 3;
		for (int k = 0; k < 20; k++)
		{
			std::vector<Pixel2> rotated;
			Rotation::rotate_cloud (Rotation::CloudRaster (cloud), c, c, k * 3.14159265358979323846 / 20.0, rotated);
			std::set<std::pair<StatsInt, StatsInt>> raster;
			for (auto& p : rotated)
				raster.insert({ p.x, p.y });
			for (int y = c - R; y <= c + R; y++)
				for (int x = c - R; x <= c + R; x++)
					if ((x - c) * (x - c) + (y - c) * (y - c) <= (R - 1) * (R - 1))
						ASSERT_EQ(raster.count({ x, y }), 1u) << "hole at (" << x << "," << y << ") in the raster turned by " << k * 9 << " degrees";
		}
	}
}

// A ROI of several fragments has one outer border per fragment, and the diameters are measured from
// the ROI's centroid to all of them. Two disks of radius 10 with centres D = 40 apart have their
// centroid midway; the nearest outer-border pixel is the axial one facing it, D/2 - R away, and the
// farthest the axial one opposite, D/2 + R away, so the diameters are D - 2R = 20 and D + 2R = 60.
void test_2d_morphology_circle_diameters_two_fragments_analytic()
{
	const double R = 10.0, D = 40.0;
	std::vector<std::vector<double>> fvals;
	calculate_disks_circle_values({ { 13, 13 }, { 53, 13 } }, R, -1, fvals);

	// the precondition the closed forms rest on, not a claim about the centroid features
	const double cx = fvals[static_cast<int>(Nyxus::Feature2D::CENTROID_X)][0],
		cy = fvals[static_cast<int>(Nyxus::Feature2D::CENTROID_Y)][0];
	ASSERT_EQ(cx, 33.0);
	ASSERT_EQ(cy, 13.0);

	SCOPED_TRACE("ANALYTIC_ORACLE__CIRCLE_DIAMETERS__TWO_R10_DISKS");
	const double circ = D + 2.0 * R, insc = D - 2.0 * R;
	ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::DIAMETER_CIRCUMSCRIBING_CIRCLE)][0], circ, 1e-12 * circ);
	ASSERT_NEAR(fvals[static_cast<int>(Nyxus::Feature2D::DIAMETER_INSCRIBING_CIRCLE)][0], insc, 1e-12 * insc);
}
