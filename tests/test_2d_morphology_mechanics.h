#pragma once

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

#include <algorithm>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "../src/nyx/features/convex_hull.h"
#include "../src/nyx/features/edt.h"
#include "../src/nyx/features/rotation.h"
#include "test_2d_morphology_common.h"   // gtest, erosion.h, roi_radius.h, test_main_nyxus.h; calculate_drawn_roi_shape_values

// Degenerate and out-of-range inputs to the two distance engines (SPEC 2 mechanics tier -- plumbing,
// no oracle claim).
//
// The transform indexes a raster it allocates from ROI geometry, so the inputs that matter are the
// ones where that geometry is empty, is a single cell, or does not contain the sites. The exhaustive
// scan reaches the same cases through a different path and must answer the same way. Every
// assertion below states a defined outcome rather than merely "does not crash": a routine that
// returned a plausible-looking number for a ROI with no contour would pass a no-crash test and be
// wrong.

// A raster with no site inside it resolves to no distance at all, and says so rather than
// inventing one. -1 is the marked value; a finite number here would be a fabricated measurement.
inline void test_2d_edt_no_sites_mechanics()
{
    std::vector<int64_t> sq;

    // No sites at all.
    Nyxus::exact_sqedt ({}, 0, 0, 4, 3, sq);
    ASSERT_EQ ((size_t)12, sq.size());
    for (size_t i = 0; i < sq.size(); i++)
        ASSERT_EQ (-1, sq[i]) << "cell " << i << " of a site-free raster";

    // Sites exist but all fall outside the raster, which is the shape of the bug a raster sized to
    // the pixel cloud alone would have: a contour traced on a padded image can sit outside it.
    std::vector<Pixel2> outside = { Pixel2(100L, 100L, (PixIntens)1), Pixel2(-5L, 7L, (PixIntens)1) };
    Nyxus::exact_sqedt (outside, 0, 0, 4, 3, sq);
    ASSERT_EQ ((size_t)12, sq.size());
    for (size_t i = 0; i < sq.size(); i++)
        ASSERT_EQ (-1, sq[i]) << "cell " << i << " with every site outside the raster";
}

// A raster with no cells produces no cells, and does not index anything to find that out.
inline void test_2d_edt_empty_raster_mechanics()
{
    std::vector<Pixel2> sites = { Pixel2(0L, 0L, (PixIntens)1) };
    std::vector<int64_t> sq (7, 12345);   // pre-filled, so a no-op would be visible

    Nyxus::exact_sqedt (sites, 0, 0, 0, 5, sq);
    ASSERT_TRUE (sq.empty()) << "a zero-width raster should yield no cells";

    Nyxus::exact_sqedt (sites, 0, 0, 5, 0, sq);
    ASSERT_TRUE (sq.empty()) << "a zero-height raster should yield no cells";
}

// The smallest raster there is, holding its own site.
inline void test_2d_edt_single_cell_mechanics()
{
    std::vector<Pixel2> sites = { Pixel2(9L, 4L, (PixIntens)1) };
    std::vector<int64_t> sq;
    Nyxus::exact_sqedt (sites, 9, 4, 1, 1, sq);
    ASSERT_EQ ((size_t)1, sq.size());
    ASSERT_EQ (0, sq[0]) << "a cell holding a site is at distance zero from itself";
}

// One site in an open raster: every cell's answer is the squared Euclidean distance to it, so this
// pins the transform against arithmetic rather than against the scan.
inline void test_2d_edt_single_site_mechanics()
{
    const long sx = 3, sy = 2;
    std::vector<Pixel2> sites = { Pixel2(sx, sy, (PixIntens)1) };
    std::vector<int64_t> sq;
    const size_t W = 7, H = 5;
    Nyxus::exact_sqedt (sites, 0, 0, W, H, sq);

    ASSERT_EQ (W * H, sq.size());
    for (size_t y = 0; y < H; y++)
        for (size_t x = 0; x < W; x++)
        {
            const int64_t dx = (int64_t)x - sx, dy = (int64_t)y - sy;
            ASSERT_EQ (dx * dx + dy * dy, sq[y * W + x])
                << "cell (" << x << "," << y << ") against the one site at (" << sx << "," << sy << ")";
        }
}

// Sites on the raster's edges and corners, where a row or column pass has no neighbour on one side.
inline void test_2d_edt_boundary_sites_mechanics()
{
    const size_t W = 6, H = 6;
    std::vector<Pixel2> corners = {
        Pixel2(0L, 0L, (PixIntens)1), Pixel2((long)W - 1, 0L, (PixIntens)1),
        Pixel2(0L, (long)H - 1, (PixIntens)1), Pixel2((long)W - 1, (long)H - 1, (PixIntens)1)
    };
    std::vector<int64_t> sq;
    Nyxus::exact_sqedt (corners, 0, 0, W, H, sq);

    ASSERT_EQ (W * H, sq.size());
    for (size_t y = 0; y < H; y++)
        for (size_t x = 0; x < W; x++)
        {
            int64_t best = -1;
            for (const auto& s : corners)
            {
                const int64_t dx = (int64_t)x - s.x, dy = (int64_t)y - s.y, d = dx * dx + dy * dy;
                if (best < 0 || d < best)
                    best = d;
            }
            ASSERT_EQ (best, sq[y * W + x]) << "cell (" << x << "," << y << ")";
        }
}

// A ROI with no pixels, and a ROI whose contour never got built. Both report zeros rather than
// reading an empty buffer, on the in-RAM path and the out-of-core path alike.
inline void test_2d_roi_radius_empty_inputs_mechanics()
{
    Fsettings s;

    {   // no pixels, no contour
        LR roi(1);
        roi.initialize_fvals();
        RoiRadiusFeature f;
        ASSERT_NO_THROW (f.calculate (roi, s));
        f.save_value (roi.fvals);
        ASSERT_EQ (0.0, roi.fvals[(int)Nyxus::Feature2D::ROI_RADIUS_MEAN][0]);
        ASSERT_EQ (0.0, roi.fvals[(int)Nyxus::Feature2D::ROI_RADIUS_MAX][0]);
        ASSERT_EQ (0.0, roi.fvals[(int)Nyxus::Feature2D::ROI_RADIUS_MEDIAN][0]);
    }

    {   // pixels but no contour: nothing to measure a distance to
        LR roi(1);
        roi.initialize_fvals();
        for (long y = 0; y < 4; y++)
            for (long x = 0; x < 4; x++)
                roi.raw_pixels.push_back (Pixel2(x, y, (PixIntens)1));
        roi.make_nonanisotropic_aabb();
        RoiRadiusFeature f;
        ASSERT_NO_THROW (f.calculate (roi, s));
        f.save_value (roi.fvals);
        ASSERT_EQ (0.0, roi.fvals[(int)Nyxus::Feature2D::ROI_RADIUS_MEAN][0]);
        ASSERT_EQ (0.0, roi.fvals[(int)Nyxus::Feature2D::ROI_RADIUS_MAX][0]);
        ASSERT_EQ (0.0, roi.fvals[(int)Nyxus::Feature2D::ROI_RADIUS_MEDIAN][0]);
    }
}

// A one-pixel ROI is its own contour, so every statistic is zero -- the smallest case where the
// raster is a single cell and the scan compares a pixel with itself.
inline void test_2d_roi_radius_single_pixel_mechanics()
{
    Fsettings s;
    LR roi(1);
    roi.initialize_fvals();
    const Pixel2 p (17L, 23L, (PixIntens)1);
    roi.raw_pixels.push_back (p);
    roi.multicontour_.push_back ({ p });
    roi.merge_multicontour();
    roi.make_nonanisotropic_aabb();

    RoiRadiusFeature f;
    ASSERT_NO_THROW (f.calculate (roi, s));
    f.save_value (roi.fvals);
    ASSERT_EQ (0.0, roi.fvals[(int)Nyxus::Feature2D::ROI_RADIUS_MEAN][0]);
    ASSERT_EQ (0.0, roi.fvals[(int)Nyxus::Feature2D::ROI_RADIUS_MAX][0]);
    ASSERT_EQ (0.0, roi.fvals[(int)Nyxus::Feature2D::ROI_RADIUS_MEDIAN][0]);
}

// A contour lying partly outside the ROI's own bounding box, set on the ROI directly rather than
// traced. RoiRadiusFeature sizes its raster to hold both; sizing it to the cloud alone would index
// past the buffer here.
inline void test_2d_roi_radius_contour_outside_bbox_mechanics()
{
    Fsettings s;
    LR roi(1);
    roi.initialize_fvals();

    std::vector<Pixel2> contour;
    for (long y = 0; y < 5; y++)
        for (long x = 0; x < 5; x++)
        {
            roi.raw_pixels.push_back (Pixel2(x, y, (PixIntens)1));
            if (x == 0 || y == 0 || x == 4 || y == 4)
                contour.push_back (Pixel2(x + 1, y + 1, (PixIntens)1));   // shifted one pixel off the cloud
        }
    roi.multicontour_.push_back (contour);
    roi.merge_multicontour();
    roi.make_nonanisotropic_aabb();

    RoiRadiusFeature f;
    ASSERT_NO_THROW (f.calculate (roi, s));
    f.save_value (roi.fvals);

    // Every distance is finite and no larger than the diagonal of the union of the two extents.
    const double bound = std::sqrt (6.0 * 6.0 + 6.0 * 6.0);
    const double mx = roi.fvals[(int)Nyxus::Feature2D::ROI_RADIUS_MAX][0];
    ASSERT_GE (mx, 0.0);
    ASSERT_LE (mx, bound) << "a distance past the union's diagonal means the raster was mis-sized";
}

// Textbook erosion, one image pass per erosion: a pixel stays set when it and its 4 neighbours are
// set, a neighbour outside the image being background. Counts the erosions until nothing is left.
static int iterative_cross_erosions (std::vector<uint8_t> m, size_t w, size_t h)
{
	auto set = [&] (const std::vector<uint8_t>& a, long x, long y)
	{
		return x >= 0 && y >= 0 && x < (long)w && y < (long)h && a[y * w + x] != 0;
	};
	int k = 0;
	while (std::any_of (m.begin(), m.end(), [] (uint8_t v) { return v != 0; }))
	{
		std::vector<uint8_t> e (w * h, 0);
		for (long y = 0; y < (long)h; y++)
			for (long x = 0; x < (long)w; x++)
				e[y * w + x] = set(m, x, y) && set(m, x - 1, y) && set(m, x + 1, y) && set(m, x, y - 1) && set(m, x, y + 1);
		m.swap (e);
		k++;
	}
	return k;
}

// erosions_to_vanish counts what eroding one pass at a time counts: on every mask of a 4 x 4 image,
// on random masks of up to 24 x 24 pixels at several densities, and on the degenerate images. The cap
// bounds the count and nothing else.
inline void test_2d_erosion_count_mechanics()
{
	for (unsigned bits = 0; bits < (1u << 16); bits++)
	{
		std::vector<uint8_t> m (16);
		for (int i = 0; i < 16; i++)
			m[i] = (bits >> i) & 1;
		ASSERT_EQ (iterative_cross_erosions (m, 4, 4), Nyxus::erosions_to_vanish (m, 4, 4, 1000)) << "4x4 mask " << bits;
	}

	std::mt19937 rng (20261203);
	for (int trial = 0; trial < 400; trial++)
	{
		const size_t w = 1 + rng() % 24, h = 1 + rng() % 24;
		const unsigned density = 50 + rng() % 50;	// percent of pixels set
		std::vector<uint8_t> m (w * h);
		for (auto& v : m)
			v = (rng() % 100) < density;
		ASSERT_EQ (iterative_cross_erosions (m, w, h), Nyxus::erosions_to_vanish (m, w, h, 1000)) << "random " << w << "x" << h << " trial " << trial;
	}

	ASSERT_EQ (0, Nyxus::erosions_to_vanish ({}, 0, 0, 1000));
	ASSERT_EQ (0, Nyxus::erosions_to_vanish (std::vector<uint8_t> (12, 0), 4, 3, 1000));
	ASSERT_EQ (1, Nyxus::erosions_to_vanish ({ 1 }, 1, 1, 1000));
	ASSERT_EQ (5, Nyxus::erosions_to_vanish (std::vector<uint8_t> (81, 1), 9, 9, 1000));
	ASSERT_EQ (3, Nyxus::erosions_to_vanish (std::vector<uint8_t> (81, 1), 9, 9, 3));
}

// Makes 'r' a ROI over the '#' cells of 'rows', each pixel at intensity inten(x, y)
static void erosion_test_roi (LR& r, const std::vector<std::string>& rows, PixIntens (*inten)(int, int))
{
	bool first = true;
	for (int y = 0; y < (int)rows.size(); y++)
		for (int x = 0; x < (int)rows[y].size(); x++)
			if (rows[y][x] == '#')
			{
				const PixIntens v = inten (x, y);
				if (first)
					Nyxus::init_label_record_3 (r, x, y, v);
				else
					Nyxus::update_label_record_3 (r, x, y, v);
				first = false;
				r.raw_pixels.push_back (Pixel2 (x, y, v));
			}
	r.make_nonanisotropic_aabb();
	r.initialize_fvals();
}

static PixIntens erosion_test_graded (int x, int y) { return PixIntens (10 + 3 * x + 7 * y); }
static PixIntens erosion_test_constant (int, int) { return 5; }

// 'rows' turned by 90 degrees clockwise, and mirrored left to right
static std::vector<std::string> erosion_test_turn (const std::vector<std::string>& rows)
{
	const size_t h = rows.size(), w = rows[0].size();
	std::vector<std::string> t (w, std::string (h, '.'));
	for (size_t y = 0; y < h; y++)
		for (size_t x = 0; x < w; x++)
			t[x][h - 1 - y] = rows[y][x];
	return t;
}

static std::vector<std::string> erosion_test_mirror (std::vector<std::string> rows)
{
	for (auto& s : rows)
		std::reverse (s.begin(), s.end());
	return rows;
}

// Both erosion features of a ROI over the '#' cells of 'rows'
static std::pair<double, double> erosion_test_values (const std::vector<std::string>& rows, PixIntens (*inten)(int, int) = erosion_test_graded)
{
	LR r (1);
	erosion_test_roi (r, rows, inten);
	ErosionPixelsFeature f;
	f.calculate (r, make_shape2d_settings());
	f.save_value (r.fvals);
	return { r.fvals[(int)Nyxus::Feature2D::EROSIONS_2_VANISH][0], r.fvals[(int)Nyxus::Feature2D::EROSIONS_2_VANISH_COMPLEMENT][0] };
}

// Shapes whose counts follow from the definition. A filled h x w rectangle vanishes after
// ceil(min(h, w) / 2) erosions and is its own hull, so its complement is empty. A U's complement is
// the rectangle its arms enclose. Every count is the same in all eight orientations of the shape, and
// with the hull built before the erosion features or by them.
inline void test_2d_erosion_shapes_mechanics()
{
	// filled rectangles, the one-pixel ROI among them
	for (auto [h, w] : std::vector<std::pair<int, int>> { {1, 1}, {2, 5}, {3, 3}, {3, 9}, {4, 4}, {7, 9}, {12, 30} })
	{
		SCOPED_TRACE (std::to_string (h) + "x" + std::to_string (w) + " rectangle");
		const auto [vanish, complement] = erosion_test_values (std::vector<std::string> (h, std::string (w, '#')));
		ASSERT_EQ ((std::min (h, w) + 1) / 2, vanish);
		ASSERT_EQ (0, complement);
	}

	// a U with arms 3 pixels wide around a 7 x 7 notch: the arms vanish after 2 erosions, the notch after 4
	std::vector<std::string> u (10, std::string (13, '#'));
	for (int y = 0; y < 7; y++)
		for (int x = 3; x < 10; x++)
			u[y][x] = '.';

	// the worked example of the docs' erosion page: an irregular ROI with a hole
	const std::vector<std::string> worked {
		"..###....",
		".#####...",
		"#######..",
		"########.",
		"###.#####",
		".########",
		"..#####..",
		"...##...." };

	for (const auto& [rows, vanish, complement] : std::vector<std::tuple<std::vector<std::string>, double, double>> { { u, 2, 4 }, { worked, 3, 1 } })
	{
		std::vector<std::string> t = rows;
		for (int turn = 0; turn < 4; turn++, t = erosion_test_turn (t))
			for (const auto& v : { t, erosion_test_mirror (t) })
			{
				SCOPED_TRACE ("turn " + std::to_string (turn) + (v == t ? "" : ", mirrored") + ", first row " + v[0]);
				const auto got = erosion_test_values (v);
				ASSERT_EQ (vanish, got.first);
				ASSERT_EQ (complement, got.second);
			}
	}

	// the hull built by the hull feature first gives the complement the erosion's own hull gives
	LR r (1);
	erosion_test_roi (r, u, erosion_test_graded);
	ConvexHullFeature hull;
	hull.calculate (r, make_shape2d_settings());
	ASSERT_FALSE (r.convHull_CH.empty());
	ErosionPixelsFeature f;
	f.calculate (r, make_shape2d_settings());
	f.save_value (r.fvals);
	ASSERT_EQ (4, r.fvals[(int)Nyxus::Feature2D::EROSIONS_2_VANISH_COMPLEMENT][0]);
}

// The batch driver measures a ROI whose pixels all have one intensity like any other: the counts of
// a shape do not depend on its intensities.
inline void test_2d_erosion_single_intensity_mechanics()
{
	// a 7 x 9 rectangle with a one-pixel hole at its centre: 3 erosions, and the hole is the complement
	std::vector<std::string> rows (7, std::string (9, '#'));
	rows[3][4] = '.';
	std::unordered_map<int, LR> rois;
	erosion_test_roi (rois.try_emplace (1, 1).first->second, rows, erosion_test_constant);
	erosion_test_roi (rois.try_emplace (2, 2).first->second, rows, erosion_test_graded);
	ASSERT_EQ (rois.at(1).aux_min, rois.at(1).aux_max);
	ASSERT_NE (rois.at(2).aux_min, rois.at(2).aux_max);

	std::vector<int> labels { 1, 2 };
	const Fsettings s = make_shape2d_settings();
	const Dataset ds;
	ErosionPixelsFeature::parallel_process_1_batch (0, labels.size(), &labels, &rois, s, ds);

	for (int lab : labels)
	{
		SCOPED_TRACE ("ROI " + std::to_string (lab));
		ASSERT_EQ (3, rois.at(lab).fvals[(int)Nyxus::Feature2D::EROSIONS_2_VANISH][0]);
		ASSERT_EQ (1, rois.at(lab).fvals[(int)Nyxus::Feature2D::EROSIONS_2_VANISH_COMPLEMENT][0]);
	}
}

// The GPU erosion counts what the CPU counts, through a cache allocated for the ROI and through one
// reallocated for larger ROIs after an allocation for 3 x 3 ones, whose matrices then have the new
// size. With the GPU on and its cache not ready -- never allocated, or after an allocation or a free
// that failed part way -- the erosions are computed on the CPU.
void test_2d_morphology_gpu_erosion_mechanics()
{
#ifdef USE_GPU
	const Fsettings s = make_shape2d_settings();
	for (int radius : { 5, 20 })
	{
		SCOPED_TRACE("disk of radius " + std::to_string(radius));
		std::unordered_map<int, LR> rois;
		gpu_test_roi (rois, 1, gpu_test_disk_rows (radius), 2, 2);
		const size_t side = 2 * radius + 1;
		GpuCacheTestRig cache;
		ASSERT_FALSE(cache.allocate (1, 9, 3, 3, 6, true).has_value());
		ASSERT_FALSE(cache.allocate (1, side * side, side, side, 2 * side, true).has_value());
		const std::vector<int> labels { 1 };
		cache.send (labels, rois, 0, 1);
		ErosionPixelsFeature::gpu_process_all_rois (labels, rois, 0, 1, cache.g);
		const double gpu = rois[1].fvals[(int)Nyxus::Feature2D::EROSIONS_2_VANISH][0];
		ErosionPixelsFeature cpu;
		cpu.calculate (rois[1], s);
		cpu.save_value (rois[1].fvals);
		ASSERT_EQ(gpu, rois[1].fvals[(int)Nyxus::Feature2D::EROSIONS_2_VANISH][0]);
		ASSERT_GT(gpu, 0.0);
	}

	for (GpuUnready why : { GpuUnready::never_allocated, GpuUnready::allocation_failed_part_way, GpuUnready::free_failed_part_way })
	{
		SCOPED_TRACE(gpu_unready_name (why));
		std::vector<std::vector<double>> on, off;
		ASSERT_NO_FATAL_FAILURE(gpu_unready_vs_cpu ({ Nyxus::Feature2D::EROSIONS_2_VANISH, Nyxus::Feature2D::EROSIONS_2_VANISH_COMPLEMENT }, why, on, off));
		ASSERT_EQ(on[(int)Nyxus::Feature2D::EROSIONS_2_VANISH][0], off[(int)Nyxus::Feature2D::EROSIONS_2_VANISH][0]);
		ASSERT_GT(off[(int)Nyxus::Feature2D::EROSIONS_2_VANISH][0], 0.0);
	}
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// The calipers' hull rotation at the right angles: turned by 0 or 90 degrees, a hull of whole pixels
// is a hull of whole numbers, whatever its centroid, so its extents are exact in single precision.
// The right triangle (0,0), (6,0), (0,5) has a vertex mean of (2, 5/3); it is checked near the image
// origin and 50000 pixels out.
void test_2d_morphology_caliper_rotation_right_angle_mechanics()
{
	SCOPED_TRACE("MECHANICS__CALIPER_ROTATION__RIGHT_ANGLES");
	for (StatsInt origin : { 2, 50001 })
	{
		const std::vector<Pixel2> hull { Pixel2(origin, origin, 1), Pixel2(origin + 6, origin, 1), Pixel2(origin, origin + 5, 1) };
		for (float deg : { 0.f, 90.f })
		{
			std::vector<Point2f> rotated;
			Rotation::rotate_around_center_fp (hull, deg, rotated);
			ASSERT_EQ(rotated.size(), hull.size());
			float xmin = rotated[0].x, xmax = rotated[0].x, ymin = rotated[0].y, ymax = rotated[0].y;
			for (auto& p : rotated)
			{
				ASSERT_EQ(p.x, std::round(p.x)) << "x at " << deg << " degrees, origin " << origin;
				ASSERT_EQ(p.y, std::round(p.y)) << "y at " << deg << " degrees, origin " << origin;
				xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
				ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
			}
			ASSERT_EQ(xmax - xmin, deg == 0.f ? 6.f : 5.f) << deg << " degrees, origin " << origin;
			ASSERT_EQ(ymax - ymin, deg == 0.f ? 5.f : 6.f) << deg << " degrees, origin " << origin;
		}
	}
}

// A column that background splits, and a run that ends before the column's last row, keep the length
// of their longest run: the column x = 2 below holds a run of 1, a background pixel, then a run of 2
// that reaches the last row; x = 3 holds a run of 2 above two background rows.
void test_2d_morphology_chords_runs_split_by_background_mechanics()
{
	std::vector<Pixel2> cloud { Pixel2(2, 0, 1), Pixel2(2, 2, 1), Pixel2(2, 3, 1), Pixel2(3, 0, 1), Pixel2(3, 1, 1) };
	ImageMatrix im (cloud);	// 2 columns, 4 rows

	SCOPED_TRACE("MECHANICS__CHORDS__SPLIT_RUNS");
	ASSERT_EQ(im.height, 4);
	ASSERT_EQ(im.get_chlen(0), 2);
	ASSERT_EQ(im.get_chlen(1), 2);
}

// The rotated raster is nearest-neighbour point sampling: a raster pixel (X, Y)
// belongs to the ROI exactly when the inverse rotation about (3,3),
// (3 + (X-3) cos theta + (Y-3) sin theta, 3 + (Y-3) cos theta - (X-3) sin theta), rounds to a ROI
// pixel. Checked on a 7x7 square with one-pixel holes at (4,4) and (6,5) over every raster pixel
// near it at all 20 chord rotations.
//
// The definition's limit is pinned too: a ROI pixel whose rotated square holds no raster pixel's
// centre is not in the raster. Two pixels on a diagonal, (2,2) and (4,4), at 27 degrees both fall
// between the raster's centres, so that rotation has no ROI pixel at all, and the chord features
// of that ROI come from the other 19 rotations.
void test_2d_morphology_chords_raster_sampling_mechanics()
{
	const double PI = 3.14159265358979323846;
	std::set<std::pair<StatsInt, StatsInt>> roi;
	std::vector<Pixel2> cloud;
	for (int y = 0; y < 7; y++)
		for (int x = 0; x < 7; x++)
			if (!((x == 4 && y == 4) || (x == 6 && y == 5)))
			{
				roi.insert({ x, y });
				cloud.push_back(Pixel2(x, y, 1));
			}

	SCOPED_TRACE("MECHANICS__CHORDS__RASTER_SAMPLING");
	for (int k = 0; k < 20; k++)
	{
		const double theta = k * PI / 20.0;
		const double c = std::cos(theta), s = std::sin(theta);
		std::vector<Pixel2> rotated;
		Rotation::rotate_cloud (Rotation::CloudRaster (cloud), 3.0, 3.0, theta, rotated);
		std::set<std::pair<StatsInt, StatsInt>> raster;
		for (auto& p : rotated)
		{
			ASSERT_TRUE(p.x >= -4 && p.x <= 10 && p.y >= -4 && p.y <= 10) << p.x << "," << p.y;
			raster.insert({ p.x, p.y });
		}
		for (StatsInt Y = -4; Y <= 10; Y++)
			for (StatsInt X = -4; X <= 10; X++)
			{
				// the arithmetic in the order rotate_cloud does it, so a preimage at half a pixel rounds alike
				const double xo = double(X) - 3.0, yo = double(Y) - 3.0;
				const StatsInt x = (StatsInt) std::floor(xo * c + yo * s + 3.0 + 0.5),
					y = (StatsInt) std::floor(yo * c - xo * s + 3.0 + 0.5);
				ASSERT_EQ(raster.count({ X, Y }), roi.count({ x, y })) << "raster pixel (" << X << "," << Y << ") at " << k * 9 << " degrees";
			}
	}

	std::vector<Pixel2> rotated;
	Rotation::rotate_cloud (Rotation::CloudRaster ({ Pixel2(2, 2, 1), Pixel2(4, 4, 1) }), 3.0, 3.0, 3 * PI / 20.0, rotated);
	ASSERT_TRUE(rotated.empty());

	std::vector<std::vector<double>> fvals;
	ASSERT_NO_THROW(calculate_drawn_roi_shape_values ({ "X..", "...", "..X" }, 2, 2, fvals));
	ASSERT_GE(fvals[static_cast<int>(Nyxus::Feature2D::MAXCHORDS_MIN)][0], 1.0);
}

// A command line through parse_cmdline() and the feature preparation main() runs after it, ending in
// compile_feature_settings(). The directories exist and are empty: nothing is featurized, the run
// only has to reach the settings. They are named for this process and removed again. Returns
// parse_cmdline()'s verdict.
static bool prepare_2d_area_um2_cmdline (Environment& env, const std::vector<std::string>& extra)
{
	namespace fs = std::filesystem;
	const fs::path root = nyxus_ut_fixture_path ("area_um2", "");
	for (const char* d : { "int", "seg", "out" })
		fs::create_directories (root / d);
	struct RemoveRoot { fs::path p; ~RemoveRoot() { std::error_code ec; fs::remove_all (p, ec); } } cleanup { root };

	std::vector<std::string> args = { "nyxus",
		"--intDir=" + (root / "int").generic_string() + "/", "--segDir=" + (root / "seg").generic_string() + "/",
		"--outDir=" + (root / "out").generic_string() + "/", "--features=*ALL_MORPHOLOGY*",
		"--filePattern=.*\\.tif", "--outputType=separatecsv" };
	args.insert (args.end(), extra.begin(), extra.end());
	std::vector<char*> argv;
	for (auto& a : args)
		argv.push_back (a.data());

	if (! env.parse_cmdline ((int) argv.size(), argv.data()))
		return false;
	EXPECT_TRUE(env.theFeatureMgr.compile());
	env.theFeatureMgr.apply_user_selection (env.theFeatureSet);
	env.compile_feature_settings();
	return true;
}

// AREA_PIXELS_COUNT and AREA_UM2 of a 7x5 rectangle less one corner (34 pixels), computed in memory
// and out of core with the settings the environment gives BasicMorphologyFeatures.
static void calculate_2d_area_um2_values (const Environment& env, double& n_pixels, double& um2, double& um2_ooc)
{
	const Fsettings& s = env.get_feature_settings (typeid(BasicMorphologyFeatures));

	std::vector<std::string> rows (5, std::string(7, 'X'));
	rows[0][0] = '.';

	LR roi(5);
	bool first = true;
	for (int r = 0; r < (int)rows.size(); r++)
		for (int c = 0; c < (int)rows[r].size(); c++)
			if (rows[r][c] == 'X')
			{
				if (first) { init_label_record_3(roi, 3 + c, 4 + r, 1); first = false; }
				else update_label_record_3(roi, 3 + c, 4 + r, 1);
				roi.raw_pixels.push_back (Pixel2(3 + c, 4 + r, 1));
			}
	roi.make_nonanisotropic_aabb();
	roi.initialize_fvals();

	BasicMorphologyFeatures basic;
	basic.calculate (roi, s);
	basic.save_value (roi.fvals);
	n_pixels = roi.fvals[static_cast<int>(Nyxus::Feature2D::AREA_PIXELS_COUNT)][0];
	um2 = roi.fvals[static_cast<int>(Nyxus::Feature2D::AREA_UM2)][0];

	// the out-of-core pass reads the pixels from the ROI's out-of-RAM store
	roi.raw_pixels_NT.init (roi.label, std::filesystem::path(nyxus_ut_fixture_path ("area_um2_ooc", "")).filename().string());
	for (auto& px : roi.raw_pixels)
		roi.raw_pixels_NT.add_pixel (px);
	ImageLoader unused;
	BasicMorphologyFeatures basic_ooc;
	basic_ooc.osized_calculate (roi, s, unused);
	roi.initialize_fvals();
	basic_ooc.save_value (roi.fvals);
	um2_ooc = roi.fvals[static_cast<int>(Nyxus::Feature2D::AREA_UM2)][0];
}

// --pixelsPerCentimeter=p sets the pixel size to 1e4 / p micrometres, and AREA_UM2 is the pixel count
// times its square, in memory and out of core alike.
inline void test_2d_morphology_area_um2_cmdline_mechanics()
{
	for (auto [ppcm, um_per_px] : { std::pair<const char*, double>{ "10000", 1.0 }, { "5000", 2.0 }, { "40000", 0.25 },
		{ "2.5e3", 4.0 }, { "1e4 ", 1.0 } })
	{
		SCOPED_TRACE(std::string("--pixelsPerCentimeter=") + ppcm);
		Environment env;
		ASSERT_TRUE(prepare_2d_area_um2_cmdline (env, { std::string("--pixelsPerCentimeter=") + ppcm }));

		double n = 0, um2 = 0, um2_ooc = 0;
		ASSERT_NO_FATAL_FAILURE(calculate_2d_area_um2_values (env, n, um2, um2_ooc));
		ASSERT_EQ(34.0, n);
		ASSERT_NEAR(34.0 * um_per_px * um_per_px, um2, 1e-9 * 34.0 * um_per_px * um_per_px);
		ASSERT_EQ(um2, um2_ooc);
	}
}

// With no resolution on the command line AREA_UM2 cannot be computed and is the --noval substitute,
// 0 by default; a resolution that is not one number giving a pixel size from 1e-100 to 1e100
// micrometers stops the run at parsing, including a number followed by other characters.
inline void test_2d_morphology_area_um2_cmdline_no_resolution_mechanics()
{
	for (auto [noval, expected] : { std::pair<const char*, double>{ nullptr, 0.0 }, { "-999", -999.0 } })
	{
		SCOPED_TRACE(noval ? std::string("--noval=") + noval : std::string("default --noval"));
		Environment env;
		std::vector<std::string> extra;
		if (noval)
			extra.push_back (std::string("--noval=") + noval);
		ASSERT_TRUE(prepare_2d_area_um2_cmdline (env, extra));
		double n = 0, um2 = 1, um2_ooc = 1;
		ASSERT_NO_FATAL_FAILURE(calculate_2d_area_um2_values (env, n, um2, um2_ooc));
		ASSERT_EQ(34.0, n);
		ASSERT_EQ(expected, um2);
		ASSERT_EQ(expected, um2_ooc);
	}

	for (const char* bad : { "0", "-5000", "abc", "inf", "nan", "10,000", "20000px", "1e-310", "1e-97", "1e105",
		"0x2710", " 20000", "+20000" })
	{
		SCOPED_TRACE(std::string("--pixelsPerCentimeter=") + bad);
		Environment env;
		ASSERT_FALSE(prepare_2d_area_um2_cmdline (env, { std::string("--pixelsPerCentimeter=") + bad }));
	}
}

// The time DIAMETER_MIN_ENCLOSING_CIRCLE takes on a ROI whose contour is about 15,000 pixels long,
// the arms 3000/2000/2500 of test_2d_morphology_min_enclosing_circle_large_three_point_analytic,
// which checks the circle. The fit takes the contour in a fixed pseudo-random order, so its expected
// cost is linear in the contour length: about 0.1 s on this ROI in an optimised build, and the
// 2-second bound leaves a CI runner room. Unoptimised and sanitizer builds run the fit many times
// slower and do not check the time.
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
inline void test_2d_morphology_min_enclosing_circle_large_contour_time_mechanics()
{
#if defined(NYX_TEST_OPTIMISED_BUILD) && !defined(NYX_TEST_INSTRUMENTED_BUILD)
	std::vector<std::vector<double>> fvals;
	double seconds = 0;
	calculate_three_arm_circle_values (3000, 2000, 2500, fvals, seconds);
	ASSERT_LT(seconds, 2.0) << "the smallest enclosing circle of a 15,000-pixel contour took " << seconds << " s";
#else
	GTEST_SKIP() << "the time is checked in optimised, uninstrumented builds only";
#endif
}

// Martin and Nassenstein on a ROI whose convex hull has no area: every pixel centre on one line, so
// the hull is a segment. No horizontal chord halves an area and no vertical chord crosses one, and
// every statistic is the --noval substitute, -7777 here, as for an empty hull. Feret still measures
// such a ROI's projections, and a 2 x 13 bar, whose hull has area, keeps its Martin and Nassenstein
// chords; the closed forms of those are the analytic file's.
inline void test_2d_morphology_caliper_zero_area_hull_mechanics()
{
	const double noval = -7777.0;
	const std::vector<std::pair<const char*, std::vector<std::string>>> flat = {
		{ "1 x 13 bar", { std::string(13, 'X') } },
		{ "3-pixel horizontal line", { "XXX" } },
		{ "3-pixel vertical line", { "X", "X", "X" } },
		{ "3-pixel diagonal line", { "X..", ".X.", "..X" } } };

	for (const auto& [name, rows] : flat)
	{
		SCOPED_TRACE(name);
		std::vector<std::vector<double>> fvals;
		calculate_drawn_roi_shape_values (rows, 3, 3, fvals, noval);
		for (auto fset : { CaliperMartinFeature::featureset, CaliperNassensteinFeature::featureset })
			for (auto code : fset)
				ASSERT_EQ(fvals[static_cast<int>(code)][0], noval) << "feature code " << static_cast<int>(code);
		for (auto code : CaliperFeretFeature::featureset)
			ASSERT_NE(fvals[static_cast<int>(code)][0], noval) << "feature code " << static_cast<int>(code);
	}

	SCOPED_TRACE("2 x 13 bar");
	std::vector<std::vector<double>> fvals;
	calculate_drawn_roi_shape_values (std::vector<std::string>(2, std::string(13, 'X')), 3, 3, fvals, noval);
	for (auto fset : { CaliperMartinFeature::featureset, CaliperNassensteinFeature::featureset })
		for (auto code : fset)
			ASSERT_NE(fvals[static_cast<int>(code)][0], noval) << "feature code " << static_cast<int>(code);
}
