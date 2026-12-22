#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "../src/nyx/roi_cache.h"
#include "../src/nyx/features/2d_geomoments.h"
#include "../src/nyx/features/contour.h"
#include "test_main_nyxus.h"

struct GeomomentGoldenValue
{
	Nyxus::Feature2D feature;
	const char* name;
	double golden_value;
};

static Fsettings make_2d_geomoment_settings()
{
	Fsettings s;
	s.resize(static_cast<int>(NyxSetting::__COUNT__));
	s[static_cast<int>(NyxSetting::SOFTNAN)].rval = 0.0;
	s[static_cast<int>(NyxSetting::TINY)].rval = 0.0;
	s[static_cast<int>(NyxSetting::SINGLEROI)].bval = false;
	s[static_cast<int>(NyxSetting::GREYDEPTH)].ival = 256;
	s[static_cast<int>(NyxSetting::PIXELSIZEUM)].rval = 1.0;
	s[static_cast<int>(NyxSetting::PIXELDISTANCE)].ival = 1;
	s[static_cast<int>(NyxSetting::USEGPU)].bval = false;
	s[static_cast<int>(NyxSetting::VERBOSLVL)].ival = 0;
	s[static_cast<int>(NyxSetting::IBSI)].bval = false;
	return s;
}

static double geomoment_fixture_intensity(int x, int y)
{
	return 10.0 + 3.0 * x + 5.0 * y + static_cast<double>((x * y) % 7);
}

static void load_geomoment_fixture(LR& roidata)
{
	constexpr int width = 48;
	constexpr int height = 40;

	for (int y = 0; y < height; y++)
	{
		for (int x = 0; x < width; x++)
		{
			const auto intensity = static_cast<PixIntens>(geomoment_fixture_intensity(x, y));
			if (roidata.aux_area == 0)
				Nyxus::init_label_record_3(roidata, x, y, intensity);
			else
				Nyxus::update_label_record_3(roidata, x, y, intensity);
		}
	}

	for (int y = 0; y < height; y++)
	{
		for (int x = 0; x < width; x++)
		{
			const auto intensity = static_cast<PixIntens>(geomoment_fixture_intensity(x, y));
			roidata.raw_pixels.push_back(Pixel2(x, y, intensity));
		}
	}

	roidata.make_nonanisotropic_aabb();
	roidata.aux_image_matrix.allocate(
		roidata.aabb.get_width(),
		roidata.aabb.get_height());
	roidata.aux_image_matrix.calculate_from_pixelcloud(roidata.raw_pixels, roidata.aabb);
}

static void calculate_2d_geomoment_feature_values(std::vector<std::vector<double>>& fvals)
{
	Fsettings s = make_2d_geomoment_settings();

	LR roidata(1401);
	load_geomoment_fixture(roidata);
	roidata.initialize_fvals();

	ContourFeature contour;
	contour.calculate(roidata, s);
	contour.save_value(roidata.fvals);

	Smoms2D_feature shape_moments;
	shape_moments.calculate(roidata, s);
	shape_moments.save_value(roidata.fvals);

	Imoms2D_feature intensity_moments;
	intensity_moments.calculate(roidata, s);
	intensity_moments.save_value(roidata.fvals);

	fvals = roidata.fvals;
}

// Thin right wedge: pixels (x,y) with 0<=x<40, 0<=y<8, 5*y <= x. Elongated AND skewed, so the
// odd-order normalized central moments are large (eta30 ~ -0.23) and the Hu invariants h5/h6
// discriminate a correct h5/h6 from the two classic formula slips by ~440x / ~1900x
// the assertion tolerance -- the symmetric 48x40 rectangle fixture above cannot catch an h5/h6
// regression at all (its odd etas vanish). Goldens: tests/vetting/oracles/gen_moments_skimage.py.
static void load_wedge_fixture(LR& roidata)
{
	constexpr int width = 40;
	constexpr int height = 8;

	for (int y = 0; y < height; y++)
		for (int x = 0; x < width; x++)
		{
			if (5 * y > x)
				continue;
			if (roidata.aux_area == 0)
				Nyxus::init_label_record_3(roidata, x, y, 1);
			else
				Nyxus::update_label_record_3(roidata, x, y, 1);
		}

	for (int y = 0; y < height; y++)
		for (int x = 0; x < width; x++)
		{
			if (5 * y > x)
				continue;
			roidata.raw_pixels.push_back(Pixel2(x, y, 1));
		}

	roidata.make_nonanisotropic_aabb();
	roidata.aux_image_matrix.allocate(
		roidata.aabb.get_width(),
		roidata.aabb.get_height());
	roidata.aux_image_matrix.calculate_from_pixelcloud(roidata.raw_pixels, roidata.aabb);
}

static void calculate_2d_wedge_geomoment_feature_values(std::vector<std::vector<double>>& fvals)
{
	Fsettings s = make_2d_geomoment_settings();

	LR roidata(1402);
	load_wedge_fixture(roidata);
	roidata.initialize_fvals();

	ContourFeature contour;
	contour.calculate(roidata, s);
	contour.save_value(roidata.fvals);

	Smoms2D_feature shape_moments;
	shape_moments.calculate(roidata, s);
	shape_moments.save_value(roidata.fvals);

	fvals = roidata.fvals;
}

// A disk of radius 30 with a rectangular hole off its centre, I(x,y) = 5 + x + 2y. Its contour is two
// borders, and no moment of it vanishes by symmetry, so all 62 distance-weighted moments are non-zero
// and a tolerance relative to each value tests every one of them.
static void load_holed_disk_fixture(LR& roidata)
{
	constexpr int R = 30;

	for (int y = 0; y <= 2 * R; y++)
		for (int x = 0; x <= 2 * R; x++)
		{
			const bool in_hole = x >= 25 && x < 45 && y >= 22 && y < 36;
			if ((x - R) * (x - R) + (y - R) * (y - R) > R * R || in_hole)
				continue;
			const PixIntens intensity = 5 + x + 2 * y;
			if (roidata.aux_area == 0)
				Nyxus::init_label_record_3(roidata, x, y, intensity);
			else
				Nyxus::update_label_record_3(roidata, x, y, intensity);
			roidata.raw_pixels.push_back(Pixel2(x, y, intensity));
		}

	roidata.make_nonanisotropic_aabb();
	roidata.aux_image_matrix.allocate(
		roidata.aabb.get_width(),
		roidata.aabb.get_height());
	roidata.aux_image_matrix.calculate_from_pixelcloud(roidata.raw_pixels, roidata.aabb);
}

static void calculate_2d_holed_disk_geomoment_feature_values(std::vector<std::vector<double>>& fvals)
{
	Fsettings s = make_2d_geomoment_settings();

	LR roidata(1404);
	load_holed_disk_fixture(roidata);
	roidata.initialize_fvals();

	ContourFeature contour;
	contour.calculate(roidata, s);
	contour.save_value(roidata.fvals);
	ASSERT_EQ(roidata.multicontour_.size(), (size_t)2);

	Smoms2D_feature shape_moments;
	shape_moments.calculate(roidata, s);
	shape_moments.save_value(roidata.fvals);

	Imoms2D_feature intensity_moments;
	intensity_moments.calculate(roidata, s);
	intensity_moments.save_value(roidata.fvals);

	fvals = roidata.fvals;
}

// The tolerance is 1e-6 of the largest of the golden, the actual value and 'scale_floor'; a floor of 0
// makes it relative to the value however small that is. A golden of 0 is a moment that vanishes by symmetry
// but for rounding, which grows with the size of its terms: a central moment is held to 1e-6, a normalized
// one or a Hu invariant, whose terms are of order 1 or less, to 1e-12.
static void assert_2d_geomoment_features(
	const std::vector<std::vector<double>>& fvals,
	const std::vector<GeomomentGoldenValue>& golden_values,
	const std::string& trace_prefix,
	double scale_floor = 1.0)
{
	for (const auto& item : golden_values)
	{
		const double actual = fvals[static_cast<int>(item.feature)][0];
		const bool central = std::string(item.name).find("CENTRAL_MOMENT") != std::string::npos
			&& std::string(item.name).find("NORM_") == std::string::npos;
		const double floor = item.golden_value != 0.0 ? scale_floor : central ? 1.0 : 1e-6;
		const double scale = std::max({floor, std::abs(item.golden_value), std::abs(actual)});
		const double tolerance = 1e-6 * scale;
		const std::string trace_name = trace_prefix + item.name;
		SCOPED_TRACE(trace_name);
		ASSERT_TRUE(std::isfinite(actual)) << trace_name << " returned a non-finite value";
		ASSERT_NEAR(actual, item.golden_value, tolerance) << trace_name;
	}
}
