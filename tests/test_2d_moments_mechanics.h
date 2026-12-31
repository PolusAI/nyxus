#pragma once

#include <sstream>
#include "test_2d_moments_common.h"

// On a whole slide one pixel wide or high every pixel lies on the slide's edge, at distance 0, so every
// pixel weighs 0 (BasicGeomoms2D::apply_dist2contour_weighting_wholeslide) and so do the zeroth weighted
// moments. The slides here have their pixels' own extent as the box, as a caller building the ROI
// directly gives it (LR::make_nonanisotropic_aabb), where the whole-slide workflow's box ends one past
// the last column and row (AABB::init_from_wh). A slide's contour is the
// distinct corners of its box (ContourFeature::buildWholeSlideContour): 2 on a 1xN or Nx1 slide, 1 on a
// 1x1 slide, and EDGE_INTEGRATED_INTENSITY counts each once at the slide's maximum intensity.
void test_2d_moments_wholeslide_thin_slide_mechanics()
{
	for (const auto& [w, h] : { std::pair<int, int>{ 1, 1 }, { 1, 7 }, { 7, 1 } })
	{
		SCOPED_TRACE(std::to_string(w) + " x " + std::to_string(h) + " slide");
		LR roidata(1403);
		PixIntens maxI = 0;
		for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				const auto intensity = static_cast<PixIntens>(geomoment_fixture_intensity(x, y));
				maxI = std::max(maxI, intensity);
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
		s[static_cast<int>(NyxSetting::SINGLEROI)].bval = true;

		ContourFeature contour;
		contour.calculate(roidata, s);
		contour.save_value(roidata.fvals);
		const size_t n_corners = (w == 1 && h == 1) ? 1 : 2;
		ASSERT_EQ(roidata.contour_pixels_.size(), n_corners);
		const double edgeSum = roidata.fvals[(int)Nyxus::Feature2D::EDGE_INTEGRATED_INTENSITY][0];
		ASSERT_EQ(edgeSum, double(n_corners) * double(maxI));

		Smoms2D_feature shape_moments;
		shape_moments.calculate(roidata, s);
		shape_moments.save_value(roidata.fvals);
		Imoms2D_feature intensity_moments;
		intensity_moments.calculate(roidata, s);
		intensity_moments.save_value(roidata.fvals);

		ASSERT_EQ(roidata.fvals[(int)Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00][0], 0.0);
		ASSERT_EQ(roidata.fvals[(int)Nyxus::Feature2D::IMOM_WRM_00][0], 0.0);
	}
}

// The weighted features by what they are on a ROI whose weights sum to 0
static const std::vector<Nyxus::Feature2D> moments_weighted_raw_features
{
	Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00, Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_01, Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_02,
	Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_03, Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_10, Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_11,
	Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_12, Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_20, Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_21,
	Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_30,
	Nyxus::Feature2D::IMOM_WRM_00, Nyxus::Feature2D::IMOM_WRM_01, Nyxus::Feature2D::IMOM_WRM_02, Nyxus::Feature2D::IMOM_WRM_03,
	Nyxus::Feature2D::IMOM_WRM_10, Nyxus::Feature2D::IMOM_WRM_11, Nyxus::Feature2D::IMOM_WRM_12, Nyxus::Feature2D::IMOM_WRM_20,
	Nyxus::Feature2D::IMOM_WRM_21, Nyxus::Feature2D::IMOM_WRM_30
};
static const std::vector<Nyxus::Feature2D> moments_weighted_centroid_features
{
	Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_02, Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_03, Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_11,
	Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_12, Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_20, Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_21,
	Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_30,
	Nyxus::Feature2D::WT_NORM_CTR_MOM_02, Nyxus::Feature2D::WT_NORM_CTR_MOM_03, Nyxus::Feature2D::WT_NORM_CTR_MOM_11,
	Nyxus::Feature2D::WT_NORM_CTR_MOM_12, Nyxus::Feature2D::WT_NORM_CTR_MOM_20, Nyxus::Feature2D::WT_NORM_CTR_MOM_21,
	Nyxus::Feature2D::WT_NORM_CTR_MOM_30,
	Nyxus::Feature2D::WEIGHTED_HU_M1, Nyxus::Feature2D::WEIGHTED_HU_M2, Nyxus::Feature2D::WEIGHTED_HU_M3, Nyxus::Feature2D::WEIGHTED_HU_M4,
	Nyxus::Feature2D::WEIGHTED_HU_M5, Nyxus::Feature2D::WEIGHTED_HU_M6, Nyxus::Feature2D::WEIGHTED_HU_M7,
	Nyxus::Feature2D::IMOM_WCM_02, Nyxus::Feature2D::IMOM_WCM_03, Nyxus::Feature2D::IMOM_WCM_11, Nyxus::Feature2D::IMOM_WCM_12,
	Nyxus::Feature2D::IMOM_WCM_20, Nyxus::Feature2D::IMOM_WCM_21, Nyxus::Feature2D::IMOM_WCM_30,
	Nyxus::Feature2D::IMOM_WNCM_02, Nyxus::Feature2D::IMOM_WNCM_03, Nyxus::Feature2D::IMOM_WNCM_11, Nyxus::Feature2D::IMOM_WNCM_12,
	Nyxus::Feature2D::IMOM_WNCM_20, Nyxus::Feature2D::IMOM_WNCM_21, Nyxus::Feature2D::IMOM_WNCM_30,
	Nyxus::Feature2D::IMOM_WHU1, Nyxus::Feature2D::IMOM_WHU2, Nyxus::Feature2D::IMOM_WHU3, Nyxus::Feature2D::IMOM_WHU4,
	Nyxus::Feature2D::IMOM_WHU5, Nyxus::Feature2D::IMOM_WHU6, Nyxus::Feature2D::IMOM_WHU7
};

// ROIs all of whose pixels lie on their contour: one pixel, lines one and two pixels wide, a diagonal, and
// a ring one pixel wide around a hole
static const std::vector<std::vector<std::string>> moments_all_contour_rois
{
	{ "1" }, { "11111" }, { "1", "1", "1" }, { "111111", "111111" }, { "100", "010", "001" }, { "111", "101", "111" }
};

// What the weighted moments of an all-contour ROI are: every weight is 0, so the raw ones are 0, and the
// others, which take the centroid 0/0, are the output's missing value and no number of their own
static void expect_all_contour_weighted_moments (const LR& r, const std::string& what)
{
	ASSERT_EQ(moments_weighted_raw_features.size() + moments_weighted_centroid_features.size(), (size_t)62);
	const double noval = -12345.0;
	for (auto f : moments_weighted_raw_features)
		EXPECT_EQ(Nyxus::force_finite_number (r.fvals[(int)f][0], noval), 0.0) << what << " feature " << (int)f;
	for (auto f : moments_weighted_centroid_features)
		EXPECT_EQ(Nyxus::force_finite_number (r.fvals[(int)f][0], noval), noval) << what << " feature " << (int)f << " is " << r.fvals[(int)f][0];
}

// An all-contour ROI, in memory and out of core. The smallest ROI with a weight, the 3 x 3 square, whose
// middle pixel alone lies off the contour at distance 1, has all 62: its weights sum to ln 2 (times the
// pixel's intensity), and with all the weight at one point the central ones and those made of them are 0.
void test_2d_moments_all_contour_roi_mechanics()
{
	const Fsettings s = make_2d_geomoment_settings();
	ImageLoader ldr;
	for (bool ooc : { false, true })
	{
		auto weigh = [&] (LR& r)
		{
			Smoms2D_feature shape;
			Imoms2D_feature inten;
			if (ooc)
			{
				// the disk-backed cloud is where the out-of-core path takes the pixels from
				r.raw_pixels_NT.init (r.label, "nyxus_ut_moments_ooc");
				for (const auto& p : r.raw_pixels)
					r.raw_pixels_NT.add_pixel (p);
				r.raw_pixels.clear();
				shape.osized_calculate (r, s, ldr);
				inten.osized_calculate (r, s, ldr);
				r.raw_pixels_NT.clear();
			}
			else
			{
				shape.calculate (r, s);
				inten.calculate (r, s);
			}
			shape.save_value (r.fvals);
			inten.save_value (r.fvals);
		};

		for (size_t i = 0; i < moments_all_contour_rois.size(); i++)
		{
			std::unordered_map<int, LR> rois;
			LR& r = gpu_test_roi (rois, 1, moments_all_contour_rois[i], 3, 4);
			ASSERT_EQ(r.contour_pixels_.size(), r.raw_pixels.size());
			weigh (r);
			expect_all_contour_weighted_moments (r, "ROI #" + std::to_string (i) + (ooc ? " out of core" : " in memory"));
		}

		std::unordered_map<int, LR> rois;
		LR& r = gpu_test_roi (rois, 1, { "111", "111", "111" }, 3, 4);
		weigh (r);
		const double I = r.raw_pixels[4].inten;
		ASSERT_EQ(r.raw_pixels[4].x, 4);
		ASSERT_EQ(r.raw_pixels[4].y, 5);
		ASSERT_NEAR(r.fvals[(int)Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00][0], std::log (2.0), 1e-15);
		ASSERT_NEAR(r.fvals[(int)Nyxus::Feature2D::IMOM_WRM_00][0], I * std::log (2.0), 1e-15 * I);
		for (auto f : moments_weighted_centroid_features)
			ASSERT_NEAR(r.fvals[(int)f][0], 0.0, 1e-12) << "3 x 3 feature " << (int)f;
	}
}

// An all-contour ROI on the GPU, whose central moments round the centroid down to whole pixels: with no
// centroid they have no value either
void test_2d_moments_gpu_all_contour_roi_mechanics()
{
#ifdef USE_GPU
	std::unordered_map<int, LR> rois;
	std::vector<int> labels;
	for (size_t i = 0; i < moments_all_contour_rois.size(); i++)
	{
		labels.push_back ((int)i + 1);
		gpu_test_roi (rois, labels.back(), moments_all_contour_rois[i], 3, 4);
	}
	GpuCacheTestRig cache;
	auto err = cache.allocate (labels.size(), 12, 6, 6);
	ASSERT_FALSE(err.has_value()) << err.value_or("");
	cache.send (labels, rois, 0, labels.size());
	Smoms2D_feature::gpu_process_all_rois (labels, rois, 0, labels.size(), false, cache.g);
	Imoms2D_feature::gpu_process_all_rois (labels, rois, 0, labels.size(), false, cache.g);
	for (int lab : labels)
		expect_all_contour_weighted_moments (rois[lab], "ROI #" + std::to_string (lab - 1) + " on the GPU");
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// Whole-slide mode measures to the slide's edge without tracing a contour, and a ROI that covers the
// slide has the slide's edge pixels as its contour, so the two give the same 62 weighted moments. The
// slide's box ends one past its last column and row, as the whole-slide workflow's does.
void test_2d_moments_wholeslide_full_mask_parity_mechanics()
{
	std::vector<std::vector<double>> mask;
	calculate_2d_geomoment_feature_values (mask);

	LR slide(1407);
	load_geomoment_fixture (slide);
	slide.aabb.init_from_wh (48, 40);
	slide.initialize_fvals();
	Fsettings s = make_2d_geomoment_settings();
	s[static_cast<int>(NyxSetting::SINGLEROI)].bval = true;
	ContourFeature contour;
	contour.calculate (slide, s);
	ASSERT_EQ(slide.contour_pixels_.size(), (size_t)4);
	Smoms2D_feature shape;
	shape.calculate (slide, s);
	shape.save_value (slide.fvals);
	Imoms2D_feature inten;
	inten.calculate (slide, s);
	inten.save_value (slide.fvals);

	ASSERT_GT(mask[(int)Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00][0], 0.0);
	for (const auto* features : { &moments_weighted_raw_features, &moments_weighted_centroid_features })
		for (auto f : *features)
			ASSERT_EQ(slide.fvals[(int)f][0], mask[(int)f][0]) << "feature " << (int)f;
}

// GpuCache::clear() frees each buffer that is set on its own. The buffers are allocated device side
// first, so after a failed host allocation the device buffers are set while the host ones are not,
// and clear() still frees them.
void test_2d_moments_gpu_cache_clear_mechanics()
{
#ifdef USE_GPU
	GpuCache<size_t> c;
	ASSERT_TRUE(GpusideCache::allocate_on_device((void**)&c.devbuffer, 16 * sizeof(size_t)));
	ASSERT_TRUE(GpusideCache::allocate_on_device((void**)&c.dev_offsets, 2 * sizeof(size_t)));
	ASSERT_EQ(c.hobuffer, nullptr);
	ASSERT_EQ(c.ho_offsets, nullptr);
	ASSERT_TRUE(c.clear());
	ASSERT_EQ(c.devbuffer, nullptr);
	ASSERT_EQ(c.dev_offsets, nullptr);

	// a cache with nothing allocated clears too
	GpuCache<size_t> empty;
	ASSERT_TRUE(empty.clear());
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// A batch fills the cloud buffer with ROIs batch_offset .. batch_offset + batch_len - 1: the second batch
// of one ROI each carries the second ROI's pixels, in the ROI's frame. A batch with more pixels than the
// buffer holds is refused.
void test_2d_moments_gpu_batch_upload_mechanics()
{
#ifdef USE_GPU
	std::unordered_map<int, LR> rois;
	gpu_test_roi (rois, 1, { "111", "111", "111" }, 2, 2);
	LR& two = gpu_test_roi (rois, 2, { "111....111", "111....111", "111....111" }, 2, 10);
	const std::vector<int> labels { 1, 2 };

	GpuCacheTestRig cache;
	auto err = cache.allocate (2, 30, 10, 3);
	ASSERT_FALSE(err.has_value()) << err.value_or("");
	GpusideCache& g = cache.g;
	const size_t unset = 12345;
	g.gpu_roiclouds_2d.ho_lengths[0] = unset;
	g.gpu_roiclouds_2d.ho_offsets[0] = unset;
	cache.send (labels, rois, 1, 1);
	ASSERT_EQ(g.gpu_roiclouds_2d.ho_lengths[0], two.raw_pixels.size());
	ASSERT_EQ(g.gpu_roiclouds_2d.ho_offsets[0], (size_t)0);
	// the ROI's box starts at (2, 10)
	for (size_t i = 0; i < two.raw_pixels.size(); i++)
		ASSERT_EQ(g.gpu_roiclouds_2d.hobuffer[i], Pixel2(two.raw_pixels[i].x - 2, two.raw_pixels[i].y - 10, two.raw_pixels[i].inten)) << i;

	GpuCacheTestRig small;
	err = small.allocate (2, 13, 10, 3);
	ASSERT_FALSE(err.has_value()) << err.value_or("");
	ASSERT_THROW(small.send (labels, rois, 0, 2), std::runtime_error);	// 9 + 18 pixels into 26
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// The GPU sums the CPU's weights: a ROI of two separate 3 x 3 squares and a 1 x 7 whole slide, every pixel
// of which lies on the edge and weighs 0, give the CPU's zeroth weighted moments.
void test_2d_moments_gpu_cpu_parity_mechanics()
{
#ifdef USE_GPU
	for (bool wholeslide : { false, true })
	{
		SCOPED_TRACE(wholeslide ? "1 x 7 whole slide" : "two squares");
		Fsettings s = make_2d_geomoment_settings();
		s[static_cast<int>(NyxSetting::SINGLEROI)].bval = wholeslide;

		// the same ROI twice: one computed on the CPU, one on the GPU
		std::unordered_map<int, LR> cpu, gpu;
		for (auto* rois : { &cpu, &gpu })
		{
			if (!wholeslide)
			{
				gpu_test_roi (*rois, 1, { "111....111", "111....111", "111....111" }, 0, 0);
				continue;
			}
			LR& r = (*rois)[1];
			r.label = 1;
			for (int x = 0; x < 7; x++)
			{
				const auto intensity = static_cast<PixIntens>(geomoment_fixture_intensity(x, 0));
				if (r.aux_area == 0)
					Nyxus::init_label_record_3(r, x, 0, intensity);
				else
					Nyxus::update_label_record_3(r, x, 0, intensity);
				r.raw_pixels.push_back(Pixel2(x, 0, intensity));
			}
			r.make_nonanisotropic_aabb();
			r.aux_image_matrix.allocate(r.aabb.get_width(), r.aabb.get_height());
			r.aux_image_matrix.calculate_from_pixelcloud(r.raw_pixels, r.aabb);
			r.initialize_fvals();
			ContourFeature contour;
			contour.calculate(r, s);
			ASSERT_EQ(r.contour_pixels_.size(), (size_t)2);
		}

		LR& c = cpu[1];
		Smoms2D_feature shape;
		shape.calculate(c, s);
		shape.save_value(c.fvals);
		Imoms2D_feature inten;
		inten.calculate(c, s);
		inten.save_value(c.fvals);

		LR& g = gpu[1];
		GpuCacheTestRig cache;
		auto err = cache.allocate (1, g.raw_pixels.size(), g.aabb.get_width(), g.aabb.get_height());
		ASSERT_FALSE(err.has_value()) << err.value_or("");
		const std::vector<int> labels { 1 };
		cache.send (labels, gpu, 0, 1);
		Smoms2D_feature::gpu_process_all_rois(labels, gpu, 0, 1, wholeslide, cache.g);
		Imoms2D_feature::gpu_process_all_rois(labels, gpu, 0, 1, wholeslide, cache.g);

		for (auto f : { Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00, Nyxus::Feature2D::IMOM_WRM_00 })
		{
			const double cv = c.fvals[(int)f][0], gv = g.fvals[(int)f][0];
			ASSERT_NEAR(gv, cv, 1e-6 * std::abs(cv)) << "feature " << (int)f;
		}
	}
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// A GPU batch's weights are computed for n_threads ROIs at a time and used before the next ROIs' are, so
// a batch holds the weights of n_threads ROIs, not of all. Each ROI here is one pixel 3 pixels from the
// one pixel given as its contour, and weighs I ln 4. While the first of 5 ROIs is used on 2 threads, the
// intensities of the third to the fifth change, and their weights are those of the changed intensities.
// The order is the batch's, which starts at the labels' second ROI, and a refusal to go on ends it.
void test_2d_moments_batch_weights_by_groups_mechanics()
{
	struct Weigher : BasicGeomoms2D
	{
		static void run (const std::vector<int>& labels, std::unordered_map<int, LR>& rois, int n_threads,
			const std::function<bool (size_t, const reintenvec&)>& use)
		{
			for_batch_weights (labels, rois, 1, 5, false, [] (double i) { return i; }, n_threads, use);
		}
	};

	std::vector<int> labels { 20, 21, 22, 23, 24, 25 };
	std::unordered_map<int, LR> rois;
	for (int lab : labels)
	{
		rois[lab].raw_pixels = { Pixel2(lab, 0, lab) };
		rois[lab].contour_pixels_ = { Pixel2(lab, 3, 1) };
	}

	std::vector<size_t> order;
	std::vector<double> got;
	Weigher::run (labels, rois, 2, [&] (size_t i, const reintenvec& w)
	{
		if (i == 0)
			for (size_t k = 2; k < 5; k++)
				rois[labels[1 + k]].raw_pixels[0].inten += 100;
		order.push_back (i);
		got.push_back (w.at (0));
		return true;
	});
	ASSERT_EQ(order, (std::vector<size_t>{ 0, 1, 2, 3, 4 }));
	const std::vector<double> intensities { 21, 22, 123, 124, 125 };
	for (size_t i = 0; i < 5; i++)
		ASSERT_DOUBLE_EQ(got[i], intensities[i] * std::log1p (3.0)) << "ROI " << i;

	size_t n_used = 0;
	Weigher::run (labels, rois, 2, [&] (size_t, const reintenvec&) { return ++n_used < 3; });
	ASSERT_EQ(n_used, (size_t)3);
}

// The weights of a batch are computed on several host threads: each of 6 disks of different sizes, sent as
// the second to the seventh ROI of the labels, gets its own CPU values.
void test_2d_moments_gpu_batch_weights_threads_mechanics()
{
#ifdef USE_GPU
	std::unordered_map<int, LR> cpu, gpu;
	std::vector<int> labels;
	size_t area = 0;
	for (int k = 0; k < 7; k++)
	{
		const int label = 10 + k, radius = 14 + (k * 5) % 7;
		labels.push_back (label);
		gpu_test_roi (cpu, label, gpu_test_disk_rows (radius), 3 * k, k);
		area = std::max (area, gpu_test_roi (gpu, label, gpu_test_disk_rows (radius), 3 * k, k).raw_pixels.size());
	}

	GpuCacheTestRig cache;
	auto err = cache.allocate (6, area, 41, 41);
	ASSERT_FALSE(err.has_value()) << err.value_or("");
	cache.send (labels, gpu, 1, 6);
	Smoms2D_feature::gpu_process_all_rois(labels, gpu, 1, 6, false, cache.g, 4);
	Imoms2D_feature::gpu_process_all_rois(labels, gpu, 1, 6, false, cache.g, 4);

	const Fsettings s = make_2d_geomoment_settings();
	for (int k = 1; k < 7; k++)
	{
		LR& c = cpu[labels[k]];
		Smoms2D_feature shape;
		shape.calculate(c, s);
		shape.save_value(c.fvals);
		Imoms2D_feature inten;
		inten.calculate(c, s);
		inten.save_value(c.fvals);
		for (auto f : { Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00, Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_10,
			Nyxus::Feature2D::IMOM_WRM_00, Nyxus::Feature2D::IMOM_WRM_10 })
		{
			const double cv = c.fvals[(int)f][0], gv = gpu[labels[k]].fvals[(int)f][0];
			ASSERT_NE(cv, 0.0) << "ROI " << k << " feature " << (int)f;
			ASSERT_NEAR(gv, cv, 1e-5 * std::abs(cv)) << "ROI " << k << " feature " << (int)f;
		}
	}
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// The GPU path weighs a pixel by the CPU's exact distance to the contour, on the 48 x 40 rectangle, whose
// border of 172 pixels is long enough that a search visiting only some of them misses the nearest one,
// and by the CPU's distance to a whole slide's edges, on the whole-slide workflow's box, which ends one
// past the last column and row. The distance of both is min(x, 47-x, y, 39-y), so the GPU's sum of the
// shape weights is also compared with its closed form, which needs no search: ln(1 + d). The GPU stores
// the weights as float.
void test_2d_moments_gpu_weighted_distance_parity_mechanics()
{
#ifdef USE_GPU
	for (bool wholeslide : { false, true })
	{
		SCOPED_TRACE(wholeslide ? "whole slide" : "rectangle");
		Fsettings s = make_2d_geomoment_settings();
		s[static_cast<int>(NyxSetting::SINGLEROI)].bval = wholeslide;
		std::unordered_map<int, LR> cpu, gpu;
		for (auto* rois : { &cpu, &gpu })
		{
			LR& r = (*rois)[1];
			r.label = 1;
			load_geomoment_fixture(r);
			if (wholeslide)
				r.aabb.init_from_wh(48, 40);
			r.initialize_fvals();
			ContourFeature contour;
			contour.calculate(r, s);
		}

		LR& c = cpu[1];
		Smoms2D_feature shape;
		shape.calculate(c, s);
		shape.save_value(c.fvals);
		Imoms2D_feature inten;
		inten.calculate(c, s);
		inten.save_value(c.fvals);

		LR& g = gpu[1];
		GpuCacheTestRig cache;
		auto err = cache.allocate (1, g.raw_pixels.size(), g.aabb.get_width(), g.aabb.get_height());
		ASSERT_FALSE(err.has_value()) << err.value_or("");
		const std::vector<int> labels { 1 };
		cache.send (labels, gpu, 0, 1);
		Smoms2D_feature::gpu_process_all_rois(labels, gpu, 0, 1, wholeslide, cache.g);
		Imoms2D_feature::gpu_process_all_rois(labels, gpu, 0, 1, wholeslide, cache.g);

		double expected = 0;
		for (int y = 0; y < 40; y++)
			for (int x = 0; x < 48; x++)
			{
				const int d = std::min({ x, 47 - x, y, 39 - y });
				expected += std::log(1.0 + d);
			}
		ASSERT_NEAR(g.fvals[(int)Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00][0], expected, 1e-6 * expected);

		for (auto f : { Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00, Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_10,
			Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_03, Nyxus::Feature2D::IMOM_WRM_00, Nyxus::Feature2D::IMOM_WRM_21 })
		{
			const double cv = c.fvals[(int)f][0], gv = g.fvals[(int)f][0];
			ASSERT_NE(cv, 0.0) << "feature " << (int)f;
			ASSERT_NEAR(gv, cv, 1e-6 * std::abs(cv)) << "feature " << (int)f;
		}
	}
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// gpu_cache_sizes() sizes the GPU cache for the ROIs as the trivial pipeline holds them. Custom
// anisotropy resamples each pixel to at most ceil(ax) x ceil(ay) pixels, so the largest ROI and a
// batch's pixels grow by that. A factor below 1 adds no pixel. The physical pixel size does not
// resample a 2D ROI, so it changes nothing.
void test_2d_moments_gpu_cache_sizes_mechanics()
{
	auto sizes = [] (bool whole, double ax, double ay, bool physical)
	{
		Environment e;
		e.singleROI = whole;
		e.anisoOptions.set_aniso_x (ax);
		e.anisoOptions.set_aniso_y (ay);
		e.use_physical_spacing_ = physical;
		SlideProps& p = e.dataset.dataset_props.emplace_back ("i.tif", "m.tif");
		p.max_roi_area = 100;
		p.n_rois = 3;
		p.phys_x = 1.0;
		p.phys_y = 3.0;
		p.phys_z = 1.0;
		e.dataset.update_dataset_props_extrema();
		const Nyxus::GpuCacheSizes s = Nyxus::gpu_cache_sizes (e);
		return std::vector<size_t>{ s.roi_area, s.roicloud_len };
	};
	ASSERT_EQ(sizes (false, 1.0, 1.0, false), (std::vector<size_t>{ 100, 300 }));
	ASSERT_EQ(sizes (false, 2.0, 1.5, false), (std::vector<size_t>{ 400, 1200 }));
	ASSERT_EQ(sizes (false, 0.5, 0.5, false), (std::vector<size_t>{ 100, 300 }));
	ASSERT_EQ(sizes (false, 1.0, 1.0, true), (std::vector<size_t>{ 100, 300 }));
	ASSERT_EQ(sizes (true, 2.0, 1.5, false), (std::vector<size_t>{ 400, 1200 }));
}

// A ROI resampled by the factors fits a cache sized for it, and overflows one sized for the ROI as
// acquired: a 3 x 3 ROI at --anisox=2 --anisoy=2 is a 6 x 6 one, 36 pixels, not 9.
void test_2d_moments_gpu_anisotropic_batch_mechanics()
{
#ifdef USE_GPU
	std::unordered_map<int, LR> rois;
	gpu_test_roi (rois, 1, { "111111", "111111", "111111", "111111", "111111", "111111" }, 0, 0);
	const std::vector<int> labels { 1 };

	GpuCacheTestRig resampled;
	ASSERT_FALSE(resampled.allocate (1, 9 * 2 * 2, 6, 6).has_value());
	ASSERT_NO_THROW(resampled.send (labels, rois, 0, 1));

	GpuCacheTestRig acquired;
	ASSERT_FALSE(acquired.allocate (1, 9, 6, 6).has_value());
	ASSERT_THROW(acquired.send (labels, rois, 0, 1), std::runtime_error);
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// allocate_gpu_cache() over a cache that a failed run left allocated frees what it allocates again,
// so the device memory does not grow: a batch whose upload throws, then a second allocation, leave
// the free memory where the first allocation left it. free_gpu_cache() forgets every buffer it
// frees, the erosion ones included.
void test_2d_moments_gpu_cache_reallocate_mechanics()
{
#ifdef USE_GPU
	std::unordered_map<int, LR> rois;
	LR& r = gpu_test_roi (rois, 1, { "111", "111", "111" }, 2, 2);
	const std::vector<int> labels { 1 };
	const size_t area = size_t(1) << 20;	// a moments buffer of this many pixels shows in the free memory

	GpuCacheTestRig cache;
	ASSERT_FALSE(cache.allocate (1, area, 1024, 1024, true).has_value());
	size_t free1 = 0, free2 = 0;
	ASSERT_TRUE(GpusideCache::gpu_get_free_mem (free1));

	r.raw_pixels.resize (area + 1, r.raw_pixels[0]);	// more than the cloud buffer holds: the upload throws
	ASSERT_THROW(cache.send (labels, rois, 0, 1), std::runtime_error);
	ASSERT_FALSE(cache.allocate (1, area, 1024, 1024, true).has_value());
	ASSERT_TRUE(GpusideCache::gpu_get_free_mem (free2));
	ASSERT_GE(free2 + (size_t(16) << 20), free1) << "the second allocation leaked " << (free1 - free2) << " bytes";

	ASSERT_TRUE(cache.free());
	GpusideCache& g = cache.g;
	ASSERT_EQ(g.dev_realintens, nullptr);
	ASSERT_EQ(g.dev_prereduce, nullptr);
	ASSERT_EQ(g.dev_devicereduce_temp_storage, nullptr);
	ASSERT_EQ(g.dev_imat1, nullptr);
	ASSERT_EQ(g.dev_imat2, nullptr);
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// A freed cache holds nothing and has no capacity, so an upload into it is refused rather than
// copied through a null buffer.
void test_2d_moments_gpu_upload_after_free_mechanics()
{
#ifdef USE_GPU
	std::unordered_map<int, LR> rois;
	gpu_test_roi (rois, 1, { "111", "111", "111" }, 2, 2);
	const std::vector<int> labels { 1 };

	GpuCacheTestRig cache;
	ASSERT_FALSE(cache.allocate (1, 9, 3, 3).has_value());
	ASSERT_NO_THROW(cache.send (labels, rois, 0, 1));
	ASSERT_TRUE(cache.free());
	ASSERT_EQ(cache.g.gpu_roiclouds_2d.total_len, (size_t)0);
	ASSERT_THROW(cache.send (labels, rois, 0, 1), std::runtime_error);
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// allocate_gpu_cache() allocates every buffer the families it is asked for need, and says so.
void test_2d_moments_gpu_cache_families_mechanics()
{
#ifdef USE_GPU
	GpuCacheTestRig cache;
	ASSERT_FALSE(cache.allocate (1, 121, 11, 11, true, true).has_value());
	GpusideCache& g = cache.g;
	ASSERT_TRUE(g.is_ready());
	for (const void* p : { (const void*) g.gpu_roiclouds_2d.devbuffer, (const void*) g.dev_realintens, (const void*) g.dev_prereduce,
		(const void*) g.gpu_featurestatebuf.devbuffer, (const void*) g.dev_devicereduce_temp_storage,
		(const void*) g.dev_imat1, (const void*) g.dev_imat2, (const void*) g.gabor_linear_image.devbuffer,
		(const void*) g.gabor_result.devbuffer, (const void*) g.gabor_linear_kernel.devbuffer, (const void*) g.gabor_energy_image.devbuffer })
		ASSERT_NE(p, nullptr);
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// A second allocation for larger ROIs gives the Gabor buffers the new size, rather than keeping those
// of the first (the erosion matrices' size shows in test_2d_morphology_gpu_erosion_mechanics).
void test_2d_moments_gpu_cache_regrow_mechanics()
{
#ifdef USE_GPU
	GpuCacheTestRig cache;
	ASSERT_FALSE(cache.allocate (1, 9, 3, 3, true, true).has_value());
	ASSERT_FALSE(cache.allocate (1, 41 * 41, 41, 41, true, true).has_value());
	ASSERT_EQ(cache.g.gabor_linear_image.total_len, (size_t)(41 + 16 - 1) * (41 + 16 - 1) * (4 + 1));
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// An allocation frees every buffer an earlier one left, whichever families the new one needs: after
// an allocation with every family, one with none of them leaves only the clouds, which every
// allocation has, and a free then leaves all 11 buffers null.
void test_2d_moments_gpu_cache_drops_families_mechanics()
{
#ifdef USE_GPU
	GpuCacheTestRig cache;
	GpusideCache& g = cache.g;
	auto family_buffers = [&g] ()
	{
		return std::vector<const void*> { g.dev_realintens, g.dev_prereduce,
			g.gpu_featurestatebuf.devbuffer, g.dev_devicereduce_temp_storage,
			g.dev_imat1, g.dev_imat2, g.gabor_linear_image.devbuffer,
			g.gabor_result.devbuffer, g.gabor_linear_kernel.devbuffer, g.gabor_energy_image.devbuffer };
	};
	ASSERT_FALSE(cache.allocate (1, 121, 11, 11, true, true).has_value());
	for (const void* p : family_buffers())
		ASSERT_NE(p, nullptr);
	ASSERT_FALSE(cache.allocate (1, 121, 11, 11, false, false, false).has_value());
	const std::vector<const void*> after_no_families = family_buffers();
	ASSERT_TRUE(g.is_ready());
	ASSERT_NE(g.gpu_roiclouds_2d.devbuffer, nullptr);
	for (size_t i = 0; i < after_no_families.size(); i++)
		ASSERT_EQ(after_no_families[i], nullptr) << "family buffer " << i << " kept after an allocation with no families";
	ASSERT_TRUE(cache.free());
	ASSERT_FALSE(g.is_ready());
	ASSERT_EQ(g.gpu_roiclouds_2d.devbuffer, nullptr);
	for (const void* p : family_buffers())
		ASSERT_EQ(p, nullptr);
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// With the GPU on and its cache never allocated, as on the 2.5D, 3D and array paths, the trivial-ROI
// reduction says at verbosity 1 that it computes the GPU-enabled features on the CPU; it says nothing
// when silent, or when the GPU is off.
void test_2d_moments_gpu_unready_cache_message_mechanics()
{
#ifdef USE_GPU
	const std::string message = "the GPU cache is not allocated on this path";
	for (const auto& [gpu, verbosity] : { std::pair<bool, int>{ true, 1 }, { true, 0 }, { false, 1 } })
	{
		SCOPED_TRACE(std::string("GPU ") + (gpu ? "on" : "off") + ", verbosity " + std::to_string(verbosity));
		Environment e;
		e.set_dim (2);
		e.theFeatureSet.enableAll (false);
		e.theFeatureSet.enableFeatures ({ Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00 }, true);
		ASSERT_TRUE(e.theFeatureMgr.compile());
		e.theFeatureMgr.apply_user_selection (e.theFeatureSet);
		ASSERT_TRUE(e.theFeatureMgr.init_feature_classes (e.using_gpu(), e.gaborOptions.params));
		e.compile_feature_settings();
		e.set_using_gpu (gpu);
		e.set_verbosity_level (verbosity);
		gpu_test_roi (e.roiData, 1, gpu_test_disk_rows (5), 2, 2);
		std::vector<int> labels { 1 };

		std::ostringstream out;
		std::streambuf* saved = std::cout.rdbuf (out.rdbuf());
		struct Restore { std::streambuf* b; ~Restore() { std::cout.rdbuf (b); } } restore { saved };
		ASSERT_NO_THROW(Nyxus::reduce_trivial_rois_manual (labels, e));

		const bool said = out.str().find (message) != std::string::npos;
		ASSERT_EQ(said, gpu && verbosity >= 1) << out.str();
	}
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// processDataset_2D_segmented frees the GPU cache it allocated on every way out, an error return
// included. Here the CSV cannot be written, because the output directory does not exist, so the run
// returns 2 after the cache was allocated and the slide's ROIs were computed on the GPU.
void test_2d_moments_gpu_cache_freed_on_error_return_mechanics()
{
#ifdef USE_GPU
	const fs::path root = fs::temp_directory_path() / "nyxus_2d_moments_gpu_error_return";
	std::error_code ec;
	fs::remove_all (root, ec);
	fs::create_directories (root);
	const fs::path ip = root / "int.tif", sp = root / "seg.tif";
	auto in_disk = [] (uint32_t x, uint32_t y) { const int dx = int(x) - 16, dy = int(y) - 16; return dx * dx + dy * dy <= 100; };
	ASSERT_NO_FATAL_FAILURE(write_tiled_plane_u16 (ip, 32, 32, 32, [&] (uint32_t x, uint32_t y) { return (uint16_t) (in_disk(x, y) ? 10 + x + 3 * y : 0); }));
	ASSERT_NO_FATAL_FAILURE(write_tiled_plane_u16 (sp, 32, 32, 32, [&] (uint32_t x, uint32_t y) { return (uint16_t) (in_disk(x, y) ? 1 : 0); }));

	Environment e;
	e.set_dim (2);
	e.theFeatureSet.enableAll (false);
	e.theFeatureSet.enableFeatures ({ Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00 }, true);
	ASSERT_TRUE(e.theFeatureMgr.compile());
	e.theFeatureMgr.apply_user_selection (e.theFeatureSet);
	ASSERT_TRUE(e.theFeatureMgr.init_feature_classes (e.using_gpu(), e.gaborOptions.params));
	e.compile_feature_settings();
	e.set_using_gpu (true);
	e.set_verbosity_level (0);

	const std::string missing_dir = (root / "no_such_dir").string();
	ASSERT_FALSE(fs::exists (missing_dir));
	e.output_dir = missing_dir;	// the CSV sink names its file from the environment's output directory
	const int rc = Nyxus::processDataset_2D_segmented (e, { ip.string() }, { sp.string() }, 1, Nyxus::SaveOption::saveCSV, missing_dir);
	ASSERT_EQ(rc, 2);
	ASSERT_FALSE(e.devCache.is_ready());
	fs::remove_all (root, ec);
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// A GpuCache allocation that fails frees what it had allocated, the device buffers included, and
// clear() frees each buffer that is set on its own, nulls it, and goes on after a device free that
// fails, reporting it: GpusideCache::is_ready() reads the clouds' host buffer, and an allocation of
// the cache relies on a failed or cleared GpuCache holding nothing.
void test_2d_moments_gpu_cache_alloc_clear_mechanics()
{
#ifdef USE_GPU
	struct Reset { ~Reset() { GpusideCache::test_fail_next_host_alloc = false; } } reset;

	// a plain cache and one with per-ROI offsets, whose first host allocation fails
	{
		GpuCache<float> c;
		GpusideCache::test_fail_next_host_alloc = true;
		ASSERT_FALSE(c.alloc (16, 2));
		ASSERT_FALSE(GpusideCache::test_fail_next_host_alloc);
		ASSERT_EQ(c.hobuffer, nullptr);
		ASSERT_EQ(c.devbuffer, nullptr);
		ASSERT_EQ(c.total_len, 0u);
		ASSERT_TRUE(c.alloc (16, 2));	// the next allocation succeeds
		ASSERT_NE(c.hobuffer, nullptr);
		ASSERT_NE(c.devbuffer, nullptr);
		ASSERT_EQ(c.total_len, 32u);
	}
	{
		GpuCache<Pixel2> c;
		GpusideCache::test_fail_next_host_alloc = true;
		ASSERT_FALSE(c.alloc (16, 2));
		for (const void* p : { (const void*) c.hobuffer, (const void*) c.devbuffer, (const void*) c.ho_lengths,
			(const void*) c.ho_offsets, (const void*) c.dev_offsets })
			ASSERT_EQ(p, nullptr);
	}

	// only the device buffer set, as a failed allocation could leave it
	{
		GpuCache<float> c;
		ASSERT_TRUE(GpusideCache::allocate_on_device ((void**)&c.devbuffer, 64 * sizeof(float)));
		ASSERT_TRUE(c.clear());
		ASSERT_EQ(c.devbuffer, nullptr);
	}

	// a device free that fails: reported, and the host buffer freed and both pointers nulled all the same
	{
		GpuCache<float> c;
		static float not_on_device;
		c.hobuffer = (float*) std::malloc (sizeof(float));
		c.devbuffer = &not_on_device;
		ASSERT_FALSE(c.clear());
		cudaGetLastError();	// the refused free is CUDA's last error, which a later CUB call would report
		ASSERT_EQ(c.hobuffer, nullptr);
		ASSERT_EQ(c.devbuffer, nullptr);
	}
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}

// With the GPU on and its cache not ready -- never allocated, as on the paths other than the
// segmented 2D workflow, or after an allocation or a free that failed part way -- the moments are
// computed on the CPU, with the CPU's values.
void test_2d_moments_gpu_unready_cache_mechanics()
{
#ifdef USE_GPU
	for (GpuUnready why : { GpuUnready::never_allocated, GpuUnready::allocation_failed_part_way, GpuUnready::free_failed_part_way })
	{
		SCOPED_TRACE(gpu_unready_name (why));
		std::vector<std::vector<double>> on, off;
		ASSERT_NO_FATAL_FAILURE(gpu_unready_vs_cpu ({ Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00, Nyxus::Feature2D::IMOM_WRM_00 }, why, on, off));
		for (auto f : { Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00, Nyxus::Feature2D::IMOM_WRM_00 })
		{
			ASSERT_EQ(on[(int)f][0], off[(int)f][0]) << "feature " << (int)f;
			ASSERT_NE(off[(int)f][0], 0.0) << "feature " << (int)f;
		}
	}
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}
