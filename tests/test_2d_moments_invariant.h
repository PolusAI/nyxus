#pragma once

#include "test_2d_moments_common.h"
#include "../src/nyx/features/edt.h"

// Copies of one disk of radius 12, 50 pixels apart along x, under one label, with an intensity that
// depends only on a pixel's offset from its own disk's centre. Returns the feature values of the
// weighted shape and intensity moments.
static void calculate_2d_moments_disk_copies_values (int n_copies, std::vector<std::vector<double>>& fvals)
{
	const int R = 12, cx = 20, cy = 20, gap = 50;
	LR roidata(1402);
	for (int k = 0; k < n_copies; k++)
		for (int y = cy - R; y <= cy + R; y++)
			for (int x = cx - R + k * gap; x <= cx + R + k * gap; x++)
			{
				const int dx = x - (cx + k * gap), dy = y - cy;
				if (dx * dx + dy * dy > R * R)
					continue;
				const auto intensity = static_cast<PixIntens>(10 + (dx + R) + 2 * (dy + R));
				if (roidata.aux_area == 0)
					Nyxus::init_label_record_3(roidata, x, y, intensity);
				else
					Nyxus::update_label_record_3(roidata, x, y, intensity);
				roidata.raw_pixels.push_back(Pixel2(x, y, intensity));
			}
	roidata.make_nonanisotropic_aabb();
	roidata.aux_image_matrix.allocate(roidata.aabb.get_width(), roidata.aabb.get_height());
	roidata.aux_image_matrix.calculate_from_pixelcloud(roidata.raw_pixels, roidata.aabb);
	roidata.initialize_fvals();

	Fsettings s = make_2d_geomoment_settings();
	ContourFeature contour;
	contour.calculate(roidata, s);
	contour.save_value(roidata.fvals);
	ASSERT_EQ(roidata.multicontour_.size(), (size_t)n_copies);

	Smoms2D_feature shape_moments;
	shape_moments.calculate(roidata, s);
	shape_moments.save_value(roidata.fvals);

	Imoms2D_feature intensity_moments;
	intensity_moments.calculate(roidata, s);
	intensity_moments.save_value(roidata.fvals);

	fvals = roidata.fvals;
}

// The weighted moments weigh each pixel by ln(1 + d), d its distance to the ROI's contour
// (2d_geomoments_basic.cpp). For two copies of a disk far apart, the nearest border to every pixel
// is its own disk's and lies where it does in a lone disk, so every pixel carries the weight it
// carries in one copy, and the zeroth weighted moments -- the summed weights -- of the pair are twice
// those of one copy. The distance is to the nearest contour pixel of either border.
void test_2d_moments_weighted_disk_copies_invariant()
{
	std::vector<std::vector<double>> one, two;
	calculate_2d_moments_disk_copies_values(1, one);
	if (::testing::Test::HasFatalFailure())
		return;
	calculate_2d_moments_disk_copies_values(2, two);
	if (::testing::Test::HasFatalFailure())
		return;

	// the two sums add the same terms in a different order
	const double w1 = one[(int)Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00][0], i1 = one[(int)Nyxus::Feature2D::IMOM_WRM_00][0];
	ASSERT_NE(w1, 0.0);
	ASSERT_NE(i1, 0.0);
	ASSERT_NEAR(two[(int)Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00][0], 2.0 * w1, 1e-12 * std::abs(2.0 * w1));
	ASSERT_NEAR(two[(int)Nyxus::Feature2D::IMOM_WRM_00][0], 2.0 * i1, 1e-12 * std::abs(2.0 * i1));
}

// Nyxus::exact_sqdists_to_sites gives each pixel the smallest squared distance to any site that a scan
// over all of them finds, whichever way it takes: the same integer on the unit grid, equal to rounding
// for other pixel sizes. Its two ways are the row envelopes, which the holed disk takes, and the search of
// the rows near each pixel, which the one-pixel-wide diagonal takes, its rows being few beside the cells
// of its box; other sites lie outside the cloud's box. The cloud is also given in reverse, as the result
// follows the cloud's order.
void test_2d_moments_site_distance_exact_invariant()
{
	LR disk(1405);
	load_holed_disk_fixture(disk);
	ContourFeature contour;
	contour.calculate(disk, make_2d_geomoment_settings());

	std::vector<Pixel2> diagonal, far_sites;
	for (int i = 0; i < 60; i++)
		diagonal.push_back(Pixel2(i, i, 1));
	for (int i = 0; i < 300; i++)
		far_sites.push_back(Pixel2(-40 + (i * 7) % 150, i % 2 ? -12 : 75, 1));
	std::vector<Pixel2> reversed(disk.raw_pixels.rbegin(), disk.raw_pixels.rend());
	const std::vector<Pixel2> ends { diagonal.front(), diagonal.back() };

	for (const auto& [name, cloud, sites] : {
		std::tuple<const char*, const std::vector<Pixel2>*, const std::vector<Pixel2>*>
		{ "holed disk", &disk.raw_pixels, &disk.contour_pixels_ },
		{ "holed disk reversed", &reversed, &disk.contour_pixels_ },
		{ "sites outside the box", &disk.raw_pixels, &far_sites },
		{ "diagonal", &diagonal, &ends } })
		for (const auto& [sx, sy] : { std::pair<double, double>{ 1.0, 1.0 }, { 2.0, 3.0 }, { 0.37, 1.9 } })
		{
			SCOPED_TRACE(std::string(name) + " " + std::to_string(sx) + " x " + std::to_string(sy));
			std::vector<double> d2;
			Nyxus::exact_sqdists_to_sites(*cloud, *sites, sx, sy, d2);
			ASSERT_EQ(d2.size(), cloud->size());
			for (size_t i = 0; i < cloud->size(); i++)
			{
				double scan = std::numeric_limits<double>::max();
				for (const auto& site : *sites)
				{
					const double dx = double((*cloud)[i].x - site.x) * sx, dy = double((*cloud)[i].y - site.y) * sy;
					scan = std::min(scan, dx * dx + dy * dy);
				}
				if (sx == 1.0 && sy == 1.0)
					ASSERT_EQ(d2[i], scan) << i;
				else
					ASSERT_NEAR(d2[i], scan, 1e-12 * scan) << i;
			}
		}

	// no sites: distance 0 for every pixel; no pixels: nothing
	std::vector<double> d2 { 7.0 };
	Nyxus::exact_sqdists_to_sites(diagonal, {}, 1.0, 1.0, d2);
	ASSERT_EQ(d2, std::vector<double>(diagonal.size(), 0.0));
	Nyxus::exact_sqdists_to_sites({}, diagonal, 1.0, 1.0, d2);
	ASSERT_TRUE(d2.empty());
}

// A whole slide's weights do not depend on its orientation: the slide turned by 180 degrees has the same
// weighted moments with each coordinate mirrored, so the zeroth moments and the central ones of even
// order are equal and those of odd order change sign. The slide is 9 x 7 on the whole-slide workflow's
// box, which ends one past the last column and row (AABB::init_from_wh). The shape's zeroth moment is
// also the closed form: the sum of ln(1 + d), d = min(x, 8-x, y, 6-y).
void test_2d_moments_wholeslide_rotation_invariant()
{
	const int w = 9, h = 7;
	std::vector<std::vector<double>> upright, turned;
	for (auto* out : { &upright, &turned })
	{
		LR roidata(1406);
		for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				const int u = out == &turned ? w - 1 - x : x, v = out == &turned ? h - 1 - y : y;
				const auto intensity = static_cast<PixIntens>(geomoment_fixture_intensity(u, v));
				if (roidata.aux_area == 0)
					Nyxus::init_label_record_3(roidata, x, y, intensity);
				else
					Nyxus::update_label_record_3(roidata, x, y, intensity);
				roidata.raw_pixels.push_back(Pixel2(x, y, intensity));
			}
		roidata.aabb.init_from_wh(w, h);
		roidata.initialize_fvals();

		Fsettings s = make_2d_geomoment_settings();
		s[static_cast<int>(NyxSetting::SINGLEROI)].bval = true;
		ContourFeature contour;
		contour.calculate(roidata, s);
		Smoms2D_feature shape_moments;
		shape_moments.calculate(roidata, s);
		shape_moments.save_value(roidata.fvals);
		Imoms2D_feature intensity_moments;
		intensity_moments.calculate(roidata, s);
		intensity_moments.save_value(roidata.fvals);
		*out = roidata.fvals;
	}

	double expected = 0;
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			const int d = std::min({ x, w - 1 - x, y, h - 1 - y });
			expected += std::log(1.0 + d);
		}
	ASSERT_NEAR(upright[(int)Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00][0], expected, 1e-12 * expected);

	// the turned slide's value is 'sign' times the upright one's, which is not 0
	auto turns_with_sign = [&](Nyxus::Feature2D f, double sign) -> ::testing::AssertionResult
	{
		const double a = upright[(int)f][0], b = sign * turned[(int)f][0];
		if (a != 0.0 && std::abs(b - a) <= 1e-9 * std::abs(a))
			return ::testing::AssertionSuccess();
		return ::testing::AssertionFailure() << "upright " << a << ", turned " << sign * b;
	};
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00, 1));
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::IMOM_WRM_00, 1));
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_20, 1));
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_02, 1));
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::IMOM_WCM_20, 1));
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::IMOM_WCM_11, 1));
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::IMOM_WCM_02, 1));
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::IMOM_WCM_30, -1));
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::IMOM_WCM_21, -1));
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::IMOM_WCM_12, -1));
	ASSERT_TRUE(turns_with_sign(Nyxus::Feature2D::IMOM_WCM_03, -1));
}
