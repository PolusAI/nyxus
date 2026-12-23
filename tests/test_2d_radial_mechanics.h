#pragma once

// How the 2D radial intensity distribution picks its centre, measures its distances and reports a ROI
// it cannot measure: the tie rule and the independence from the pixels' order, ROIs of one and two
// pixels, a second fragment, fragments far apart, random pieces and pixel sizes against exhaustive
// scans, the ROIs that report the not-available value, the same values out of core within a fixed
// number of tiles, and a pixel outside the ROI's box. The file claims no oracle.

#include <gtest/gtest.h>

#include <algorithm>                           // std::reverse, std::shuffle, std::min
#include <cmath>
#include <filesystem>                          // the temporary files left
#include <limits>
#include <random>
#include <stdexcept>                           // std::out_of_range
#include <unordered_map>
#ifdef _WIN32
	#include <process.h>                       // _getpid
#else
	#include <unistd.h>                        // getpid
#endif

#include "../src/nyx/featureset.h"             // Feature2D
#include "../src/nyx/features/tiled_raster.h"
#include "../src/nyx/helpers/fsystem.h"        // get_temp_dir_path
#include "test_2d_radial_common.h"             // the ROI builders, LR, <vector>

// This process as the names of the radial temporary files have it. Test programs that run at the same
// time share the temporary directory, so a test looks at the files of its own process alone
static std::string radial_2d_pid ()
{
#ifdef _WIN32
	return "_pid" + std::to_string(_getpid());
#else
	return "_pid" + std::to_string(getpid());
#endif
}

// The 24 values, FRAC_AT_D, MEAN_FRAC and RADIAL_CV one after the other
static std::vector<double> radial_2d_values (const LR& r)
{
	std::vector<double> v;
	for (auto f : RadialDistributionFeature::featureset)
		v.insert(v.end(), r.fvals[(int)f].begin(), r.fvals[(int)f].end());
	return v;
}

// The three features by exhaustive scans, of pixel size (sx, sy): the distance to the background over
// every cell of the box one pixel wider than the ROI's, the path lengths by relaxing every pair of
// neighbours until none gets shorter. Distances are in units of length, and two that differ by less
// than 1 part in 1e12 are one distance to the tie rule.
static std::vector<double> radial_2d_by_exhaustive_scans (const LR& r, double sx, double sy)
{
	const int x0 = (int)r.aabb.get_xmin() - 1, y0 = (int)r.aabb.get_ymin() - 1,
		W = (int)r.aabb.get_width() + 2, H = (int)r.aabb.get_height() + 2;
	const double inf = std::numeric_limits<double>::infinity();
	std::vector<double> inten(W * H, -1.0), edge(W * H, inf), path(W * H, inf);
	for (const auto& p : r.raw_pixels)
		inten[(p.y - y0) * W + p.x - x0] = p.inten;

	int centre = -1;
	for (int i = 0; i < W * H; i++)
	{
		if (inten[i] < 0)
			continue;
		for (int j = 0; j < W * H; j++)
			if (inten[j] < 0)
				edge[i] = std::min(edge[i], std::hypot((i % W - j % W) * sx, (i / W - j / W) * sy));
		if (centre < 0 || edge[i] > edge[centre] * (1 + 1e-12))
			centre = i;
	}

	path[centre] = 0;
	for (bool shorter = true; shorter; )
	{
		shorter = false;
		for (int i = 0; i < W * H; i++)
			if (inten[i] >= 0)
				for (int dy = -1; dy <= 1; dy++)
					for (int dx = -1; dx <= 1; dx++)
					{
						const int j = i + dy * W + dx;
						const double d = path[j] + std::hypot(dx * sx, dy * sy);
						if (inten[j] >= 0 && d < path[i])
						{
							path[i] = d;
							shorter = true;
						}
					}
	}

	const int n = RadialDistributionFeature::num_bins;
	std::vector<std::vector<std::vector<double>>> wedges(n, std::vector<std::vector<double>>(8));
	double total = 0, count = 0;
	for (int i = 0; i < W * H; i++)
		if (path[i] < inf)
		{
			const double dx = (i % W - centre % W) * sx, dy = (i / W - centre / W) * sy;
			const int ring = int(n * path[i] / (path[i] + edge[i] + 0.001 * std::min(sx, sy)));
			wedges[ring][(dy > 0) + 2 * (dx > 0) + 4 * (std::abs(dy) > std::abs(dx) * (1 + 1e-12))].push_back(inten[i]);
			total += inten[i];
			count++;
		}

	std::vector<double> v(3 * n, 0.0);
	for (int k = 0; k < n; k++)
	{
		double sum = 0, m = 0, mean = 0, var = 0;
		std::vector<double> means;
		for (const auto& w : wedges[k])
			if (! w.empty())
			{
				double s = 0;
				for (double a : w)
					s += a;
				sum += s;
				m += double(w.size());
				means.push_back(s / double(w.size()));
			}
		if (means.empty())
			continue;
		for (double a : means)
			mean += a / double(means.size());
		for (double a : means)
			var += (a - mean) * (a - mean) / double(means.size());
		v[k] = sum / total;
		v[n + k] = (sum / m) / (total / count);
		v[2 * n + k] = std::sqrt(var) / mean;
	}
	return v;
}

static void expect_radial_2d_near (const LR& r, const std::vector<double>& want, const std::string& what)
{
	const std::vector<double> got = radial_2d_values(r);
	ASSERT_EQ(got.size(), want.size()) << what;
	for (size_t i = 0; i < want.size(); i++)
		EXPECT_NEAR(got[i], want[i], 1e-12) << what << ", value " << i;
}

// The values do not depend on the order of the ROI's pixels: on the shape2d ROI, 8 of whose 26 pixels
// are as far from the background as each other, and on the ROI with a single farthest pixel. Reversed,
// column by column and in 20 random orders, they equal the row by row ones bit for bit.
void test_2d_radial_pixel_order_mechanics()
{
	for (auto build : { build_radial_2d_roi, build_radial_2d_cp_roi })
	{
		LR r(101);
		build(r);
		const std::vector<double> want = radial_2d_values(r);
		auto& px = r.raw_pixels;

		std::reverse(px.begin(), px.end());
		calculate_radial_2d(r);
		EXPECT_EQ(radial_2d_values(r), want) << "reversed, " << px.size() << " pixels";

		std::sort(px.begin(), px.end(), [](const Pixel2& a, const Pixel2& b) { return a.x != b.x ? a.x < b.x : a.y < b.y; });
		calculate_radial_2d(r);
		EXPECT_EQ(radial_2d_values(r), want) << "column by column, " << px.size() << " pixels";

		std::mt19937 rng(20261222);
		for (int k = 0; k < 20; k++)
		{
			std::shuffle(px.begin(), px.end(), rng);
			calculate_radial_2d(r);
			EXPECT_EQ(radial_2d_values(r), want) << "order #" << k << ", " << px.size() << " pixels";
		}
	}
}

// Every pixel of a ROI 2 pixels high is 1 from the background, so all are tied for the centre and the
// top left one, the smallest (y, x), is it. It is alone in ring 0, whose share of the intensity is its
// own: 2^7 of the 2^12 - 1 the intensities 2^0 .. 2^11 sum to.
void test_2d_radial_tied_centre_mechanics()
{
	std::vector<NyxusPixel> px;
	const unsigned int bit[2][6] = { { 7, 3, 9, 0, 4, 11 }, { 1, 10, 6, 2, 8, 5 } };
	for (size_t x = 0; x < 6; x++)
		for (size_t y = 0; y < 2; y++)
			px.push_back({ 5 + x, 3 + y, 1u << bit[y][x] });
	LR r(102);
	load_radial_2d_pixels(r, px);
	calculate_radial_2d(r);
	EXPECT_DOUBLE_EQ(r.fvals[(int)Nyxus::Feature2D::FRAC_AT_D][0], 128.0 / 4095.0);
	EXPECT_DOUBLE_EQ(r.fvals[(int)Nyxus::Feature2D::MEAN_FRAC][0], 128.0 * 12 / 4095.0);
}

// A one-pixel ROI is its own centre, in ring 0. Of two pixels side by side the left one is the centre
// and the other, 1 from the centre and 1 from the background, has the radius 1 / 2.001, in ring 3.
void test_2d_radial_tiny_roi_mechanics()
{
	LR one(103), two(104);
	load_radial_2d_pixels(one, { { 5, 7, 42 } });
	load_radial_2d_pixels(two, { { 6, 7, 60 }, { 5, 7, 40 } });
	calculate_radial_2d(one);
	calculate_radial_2d(two);

	std::vector<double> want(24, 0.0);
	want[0] = want[8] = 1.0;
	expect_radial_2d_near(one, want, "one pixel");
	EXPECT_EQ(one.fvals[(int)Nyxus::Feature2D::RADIAL_CV], std::vector<double>(8, 0.0));
	want[0] = 0.4;
	want[3] = 0.6;
	want[8] = 0.8;
	want[8 + 3] = 1.2;
	expect_radial_2d_near(two, want, "two pixels");
}

// No path inside the ROI leads from one fragment to another, so the pixels of the fragment without the
// centre are in no ring: the features are those of the centre's fragment alone.
void test_2d_radial_two_fragments_mechanics()
{
	LR both(105), large(106);
	build_radial_2d_cp_roi(both);
	std::vector<NyxusPixel> px;
	for (const auto& p : both.raw_pixels)
		if (p.x < 20)
			px.push_back({ (size_t)p.x, (size_t)p.y, p.inten });
	ASSERT_EQ(both.raw_pixels.size(), (size_t)234);
	ASSERT_EQ(px.size(), (size_t)212);
	load_radial_2d_pixels(large, px);
	calculate_radial_2d(large);
	EXPECT_EQ(radial_2d_values(both), radial_2d_values(large));
}

// The memory taken follows the ROI's pixels, not its box: two disks at opposite corners of a box of
// 2^20 x 2^20, 12 TB at 12 bytes a cell, are measured, and as the larger of them alone.
void test_2d_radial_far_fragments_mechanics()
{
	std::vector<NyxusPixel> small, large;
	for (int y = -9; y <= 9; y++)
		for (int x = -9; x <= 9; x++)
		{
			if (x * x + y * y <= 25)
				small.push_back({ (size_t)(10 + x), (size_t)(10 + y), (unsigned int)(1 + (x + 9) * (y + 9)) });
			if (x * x + y * y <= 81)
				large.push_back({ (size_t)((1 << 20) + x), (size_t)((1 << 20) + y), (unsigned int)(1 + (x + 20) * (y + 10) % 97) });
		}
	std::vector<NyxusPixel> both = small;
	both.insert(both.end(), large.begin(), large.end());

	// the features read the pixels and the box alone; the fixtures' loader would fill the box with an image
	LR l(115), b(116);
	for (auto [r, px] : { std::pair<LR*, const std::vector<NyxusPixel>*>{ &l, &large }, { &b, &both } })
	{
		r->initialize_fvals();
		r->aabb.init_x((StatsInt)px->front().x);
		r->aabb.init_y((StatsInt)px->front().y);
		for (const NyxusPixel& p : *px)
		{
			r->raw_pixels.push_back(Pixel2((StatsInt)p.x, (StatsInt)p.y, p.intensity));
			r->aabb.update_x((StatsInt)p.x);
			r->aabb.update_y((StatsInt)p.y);
		}
		calculate_radial_2d(*r);
	}
	EXPECT_EQ(radial_2d_values(b), radial_2d_values(l));
}

// ROIs of random pixels, many pieces of every shape inside one another's boxes, against the exhaustive
// scans, which know nothing of pieces: at square pixels and at pixels wider than high.
void test_2d_radial_random_pieces_mechanics()
{
	std::mt19937 rng(20261223);
	for (int k = 0; k < 60; k++)
	{
		const int w = 3 + int(rng() % 16), h = 3 + int(rng() % 16);
		const unsigned int fill = 25 + rng() % 60;
		std::vector<NyxusPixel> px;
		for (int x = 0; x < w; x++)
			for (int y = 0; y < h; y++)
				if (rng() % 100 < fill)
					px.push_back({ (size_t)(3 + x), (size_t)(4 + y), 1 + (unsigned int)(rng() % 500) });
		if (px.empty())
			continue;
		LR r(117);
		load_radial_2d_pixels(r, px);
		for (double sx : { 1.0, 1.4 })
		{
			calculate_radial_2d(r, sx, 1.0);
			expect_radial_2d_near(r, radial_2d_by_exhaustive_scans(r, sx, 1.0),
				"ROI #" + std::to_string(k) + ", pixels of " + std::to_string(sx) + " x 1");
		}
	}
}

// The features equal those of exhaustive scans at square pixels and at pixels wider than high and
// higher than wide, on both ROIs. A spacing common to both axes changes nothing, bit for bit, whether
// or not it is a power of two, and the shape of a pixel gives one set of values however it is written:
// 0.3 / 0.1 is below 3 in doubles, which on a diagonal of the ROI must not decide the octant.
void test_2d_radial_pixel_size_mechanics()
{
	for (auto build : { build_radial_2d_roi, build_radial_2d_cp_roi })
	{
		LR r(107);
		build(r);
		const std::vector<double> unit = radial_2d_values(r);
		for (const auto& [sx, sy] : { std::pair<double, double>{ 1.0, 1.0 }, { 1.3, 0.7 }, { 1.0, 3.0 }, { 2.5, 1.0 } })
		{
			calculate_radial_2d(r, sx, sy);
			expect_radial_2d_near(r, radial_2d_by_exhaustive_scans(r, sx, sy),
				std::to_string(r.raw_pixels.size()) + " pixels of " + std::to_string(sx) + " x " + std::to_string(sy));
		}
		for (double k : { 0.3, 2.0, 7.0 })
		{
			calculate_radial_2d(r, k, k);
			EXPECT_EQ(radial_2d_values(r), unit) << "pixels of " << k << " x " << k;
		}
		calculate_radial_2d(r, 3.0, 1.0);
		const std::vector<double> wide = radial_2d_values(r);
		calculate_radial_2d(r, 0.3, 0.1);
		expect_radial_2d_near(r, wide, "pixels of 0.3 x 0.1");
	}
}

// A tie holds at a pixel size that makes the equal distances round apart. With pixels 1.4 wide, the
// middle of the upper fragment, 9 columns wide, is 5 * 1.4 from the background and that of the lower
// one, 13 rows high, 7 * 1: 7 both, though 1.4^2 * 25 comes out below 49 in doubles. The centre is in
// the upper fragment, so the features are its own.
void test_2d_radial_rounded_tie_mechanics()
{
	std::vector<NyxusPixel> upper, both;
	for (size_t y = 1; y <= 15; y++)
		for (size_t x = 1; x <= 9; x++)
			upper.push_back({ x, y, (unsigned int)(1 + (x * 7 + y * 13) % 50) });
	both = upper;
	for (size_t y = 20; y <= 32; y++)
		for (size_t x = 12; x <= 37; x++)
			both.push_back({ x, y, (unsigned int)(1 + (x * 5 + y * 11) % 70) });

	LR u(111), b(112);
	load_radial_2d_pixels(u, upper);
	load_radial_2d_pixels(b, both);
	calculate_radial_2d(u, 1.4, 1.0);
	calculate_radial_2d(b, 1.4, 1.0);
	EXPECT_EQ(radial_2d_values(b), radial_2d_values(u));
	expect_radial_2d_near(b, radial_2d_by_exhaustive_scans(b, 1.4, 1.0), "pixels of 1.4 x 1");
}

// The raster of tiles behind the radial features: what was written comes back whatever tiles were in
// memory, a tile is written to the file again only when it changed, and a raster that fits in memory
// makes no file.
void test_2d_radial_tiled_raster_mechanics()
{
	const std::string name = "radial_tiled_raster_test" + radial_2d_pid() + ".tiles.nyxus", path = Nyxus::get_temp_dir_path() + name;
	using Raster = TiledRaster<int32_t>;
	{
		Raster r(1000, 1000, -1, Raster::NO_LIMIT, name);
		for (size_t i = 0; i < 6; i++)
			r.touch({ i, i })[i] = int(i);
		EXPECT_EQ(r.peak_in_memory(), 6u);
		EXPECT_EQ(r.n_written(), 0u);
		EXPECT_FALSE(std::filesystem::exists(path));
	}
	{
		Raster r(1000, 1000, -1, 2, name);
		for (size_t i = 0; i < 6; i++)
			r.touch({ i, i })[i] = int(i);
		for (int pass = 0; pass < 3; pass++)
			for (size_t i = 0; i < 6; i++)
			{
				const int32_t* const cells = r.read({ i, i });
				EXPECT_EQ(cells[i], int(i));
				EXPECT_EQ(cells[i + 1], -1);
			}
		EXPECT_EQ(r.n_written(), 6u);
		r.touch({ 0, 0 })[0] = 77;
		EXPECT_NE(r.peek({ 0, 0 }), nullptr);
		r.read({ 1, 1 });
		r.read({ 2, 2 });
		EXPECT_EQ(r.peek({ 0, 0 }), nullptr);
		EXPECT_EQ(r.read({ 0, 0 })[0], 77);
		EXPECT_EQ(r.n_written(), 7u);
		EXPECT_EQ(r.peak_in_memory(), 2u);
		EXPECT_FALSE(r.exists({ 0, 1 }));
		EXPECT_TRUE(std::filesystem::exists(path));
	}
	EXPECT_FALSE(std::filesystem::exists(path));
}

// Out of core the ROI's rasters are tiles of 128 x 128, of which a set number is in memory. However few
// they are, a ROI over 3 x 4 tiles, of two disks joined by a winding strip, a grid of holes and loose
// pixels, has the values it has in memory, bit for bit, at square pixels and at pixels wider than high;
// and the temporary files are gone afterwards.
void test_2d_radial_ooc_tiles_mechanics()
{
	std::mt19937 rng(20261224);
	LR r(118);
	r.initialize_fvals();
	r.aabb.init_x(7);
	r.aabb.init_y(5);
	r.raw_pixels_NT.init(r.label, "radial_ooc_tiles");
	for (int y = 0; y < 490; y++)
		for (int x = 0; x < 370; x++)
		{
			const bool disk = std::hypot(x - 100, y - 110) < 100 || std::hypot(x - 260, y - 380) < 105,
				strip = std::abs(x - 185 - 150 * std::sin(y / 25.0)) < 6;
			if ((! disk && ! strip && rng() % 40) || (x % 61 < 4 && y % 47 < 4))
				continue;
			const Pixel2 p(7 + x, 5 + y, (PixIntens)(1 + rng() % 5000));
			r.raw_pixels.push_back(p);
			r.raw_pixels_NT.add_pixel(p);
			r.aabb.update_x(p.x);
			r.aabb.update_y(p.y);
		}

	auto files = []
	{
		size_t n = 0;
		for (const auto& f : std::filesystem::directory_iterator(Nyxus::get_temp_dir_path()))
			n += f.path().filename().string().find("_roi118" + radial_2d_pid() + "_") != std::string::npos;
		return n;
	};
	const size_t files_before = files();
	const Fsettings s = make_shape2d_settings();
	ImageLoader ldr;
	RadialDistributionFeature f;
	f.calculate(r, s);
	EXPECT_EQ(f.tiles_held, 12u);
	f.save_value(r.fvals);
	const std::vector<double> square = radial_2d_values(r);
	calculate_radial_2d(r, 1.4, 1.0);
	const std::vector<double> wide = radial_2d_values(r);
	EXPECT_NE(square, wide);

	for (size_t tiles : { 1, 2, 5, 0 })
	{
		r.initialize_fvals();
		f.ooc_tiles = tiles;
		f.osized_calculate(r, s, ldr);
		f.save_value(r.fvals);
		EXPECT_EQ(radial_2d_values(r), square) << tiles << " tiles";
		EXPECT_EQ(f.tiles_held, tiles ? tiles : 12u);
	}
	r.initialize_fvals();
	RadialDistributionFeature::extract_ooc(r, s, 1.4, 1.0);
	EXPECT_EQ(radial_2d_values(r), wide);
	EXPECT_EQ(files(), files_before);
	r.raw_pixels_NT.clear();
}

// A pixel outside the ROI's box is refused with std::out_of_range, in memory and out of core, rather
// than written outside a raster. The ROI is left with a value per ring, 0, as a run may go on to its
// output after a failed feature.
void test_2d_radial_pixel_outside_box_mechanics()
{
	LR r(113);
	build_radial_2d_cp_roi(r);
	const Fsettings s = make_shape2d_settings();
	for (const Pixel2& stray : { Pixel2(0, 0, 5u), Pixel2(r.aabb.get_xmax() + 1, r.aabb.get_ymin(), 5u) })
	{
		LR bad(114);
		bad.initialize_fvals();
		bad.aabb = r.aabb;
		bad.raw_pixels = r.raw_pixels;
		bad.raw_pixels.push_back(stray);
		RadialDistributionFeature f;
		EXPECT_THROW(f.calculate(bad, s), std::out_of_range) << stray.x << "," << stray.y;
		EXPECT_EQ(radial_2d_values(bad), std::vector<double>(24, 0.0)) << stray.x << "," << stray.y;

		bad.fvals.clear();
		bad.initialize_fvals();
		bad.raw_pixels_NT.init(bad.label, "radial_stray_pixel");
		for (const Pixel2& p : bad.raw_pixels)
			bad.raw_pixels_NT.add_pixel(p);
		ImageLoader ldr;
		EXPECT_THROW(f.osized_calculate(bad, s, ldr), std::out_of_range) << stray.x << "," << stray.y;
		EXPECT_EQ(radial_2d_values(bad), std::vector<double>(24, 0.0)) << stray.x << "," << stray.y;
		bad.raw_pixels_NT.clear();
	}
}

// A ROI that fails does not keep the ROIs after it in a batch from being measured, and the failure
// comes out of the batch.
void test_2d_radial_failed_roi_in_batch_mechanics()
{
	std::unordered_map<int, LR> rois;
	std::vector<int> labels = { 1, 2, 3 };
	for (int lab : labels)
	{
		LR& r = rois[lab];
		build_radial_2d_cp_roi(r);
		r.fvals.clear();
		r.initialize_fvals();
	}
	rois[2].raw_pixels.push_back(Pixel2(0, 0, 5u));
	LR want(118);
	build_radial_2d_cp_roi(want);

	const Dataset ds;
	EXPECT_THROW(RadialDistributionFeature::parallel_process_1_batch(0, 3, &labels, &rois, make_shape2d_settings(), ds), std::out_of_range);
	EXPECT_EQ(radial_2d_values(rois[1]), radial_2d_values(want));
	EXPECT_EQ(radial_2d_values(rois[2]), std::vector<double>(24, 0.0));
	EXPECT_EQ(radial_2d_values(rois[3]), radial_2d_values(want));
}

// With anisotropy the features are measured over the pixels as acquired. A ROI they fail on is left with
// a 0 per ring: a command-line build prints the failure and goes on, a Python build raises, and either
// names the feature and the ROI.
void test_2d_radial_failed_roi_as_acquired_mechanics()
{
	LR r(119);
	build_radial_2d_cp_roi(r);
	r.raw_pixels.push_back(Pixel2(0, 0, 5u));
	FeatureSet radial;
	radial.enableAll(false);
	radial.enableFeatures(RadialDistributionFeature::featureset);
	Environment e;
	e.compile_feature_settings();
	std::string said;
#ifdef WITH_PYTHON_H
	try
	{
		Nyxus::measure_as_acquired_2d(e, r, radial, 1.5, 1.0);
	}
	catch (const std::runtime_error& x)
	{
		said = x.what();
	}
#else
	testing::internal::CaptureStderr();
	EXPECT_NO_THROW(Nyxus::measure_as_acquired_2d(e, r, radial, 1.5, 1.0));
	said = testing::internal::GetCapturedStderr();
#endif
	EXPECT_NE(said.find("Error while computing feature"), std::string::npos) << said;
	EXPECT_NE(said.find("over ROI 119"), std::string::npos) << said;
	EXPECT_EQ(radial_2d_values(r), std::vector<double>(24, 0.0));
}

// A ROI without intensity has no share of it to report: FRAC_AT_D and MEAN_FRAC are the not-available
// value, and RADIAL_CV, a variation, is 0. A ROI without pixels, a pixel size that is not a positive
// number and one whose sides are so unlike that a squared distance is out of range give the
// not-available value in all three.
void test_2d_radial_unmeasurable_roi_mechanics()
{
	Fsettings s = make_shape2d_settings();
	s[(int)NyxSetting::SOFTNAN].rval = -99.0;
	auto expect_values = [](const LR& r, double frac, double cv, const std::string& what) {
		std::vector<double> want(16, frac);
		want.insert(want.end(), 8, cv);
		EXPECT_EQ(radial_2d_values(r), want) << what;
	};

	LR zero(108);
	build_radial_2d_cp_roi(zero);
	for (auto& p : zero.raw_pixels)
		p.inten = 0;
	RadialDistributionFeature::extract(zero, s);
	expect_values(zero, -99.0, 0.0, "no intensity");

	LR empty(109);
	empty.initialize_fvals();
	RadialDistributionFeature::extract(empty, s);
	expect_values(empty, -99.0, -99.0, "no pixels");

	LR r(110);
	build_radial_2d_cp_roi(r);
	const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
	for (const auto& [sx, sy] : { std::pair<double, double>{ 0.0, 1.0 }, { 1.0, 0.0 }, { -1.0, 1.0 }, { inf, 1.0 }, { 1.0, nan }, { nan, 1.0 }, { 1e-160, 1.0 }, { 1.0, 1e-160 }, { 1e153, 1.0 } })
	{
		RadialDistributionFeature::extract(r, s, sx, sy);
		expect_values(r, -99.0, -99.0, "pixels of " + std::to_string(sx) + " x " + std::to_string(sy));
	}
}
