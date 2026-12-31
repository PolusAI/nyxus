#pragma once

#include <gtest/gtest.h>

#include "../src/nyx/features/gabor.h"
#include "test_main_nyxus.h"   // load_test_roi_data, and the dsb_data / roi_cache.h / featureset.h it includes

// A one-tap kernel reads inside the convolution buffer: its single normalized tap is 1, so every
// response, the baseline included, is the image itself. Each filter therefore counts the pixels above
// GRAYthr times the largest intensity, over the pixels above the smallest one.
//
// The fixture is a 5 x 4 image whose first six pixels in row-major order are bright, one is zero and
// the other 13 are dim (below GRAYthr times the bright level), which gives 6/19 for every filter.
// What this assertion discriminates: a response read from row and column 1 of the convolution misses
// the six bright pixels and takes six values from past the buffer. It gives 6/19 only if all six of
// those are above the threshold, and an address sanitizer stops at the first of them.
inline void test_2d_gabor_kernel_size_1_mechanics()
{
    const unsigned int levels[4][5] = {
        {200, 200, 200, 200, 200},
        {200,   4,   4,   4,   4},
        {  4,   4,   0,   4,   4},
        {  4,   4,   4,   4,   4} };
    std::vector<NyxusPixel> intensity, mask;
    for (size_t y = 0; y < 4; y++)
        for (size_t x = 0; x < 5; x++)
        {
            intensity.push_back (NyxusPixel {x, y, levels[y][x]});
            mask.push_back (NyxusPixel {x, y, 1u});
        }

    LR roidata;
    roidata.initialize_fvals();
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());

    Environment e;
    e.gaborOptions.params.n = 1;
    e.compile_feature_settings();

    GaborFeature f;
    f.calculate(roidata, e.get_feature_settings (typeid(GaborFeature)));
    f.save_value(roidata.fvals);

    const std::vector<double> expected (e.gaborOptions.params.f0_theta_pairs.size(), 6.0 / 19.0);
    EXPECT_EQ(expected, roidata.fvals[(int)Nyxus::Feature2D::GABOR]);
}

// Plumbing guard for the GPU Gabor path (SPEC 2 mechanics tier -- no oracle claim).
//
// GaborFeature::calculate_gpu convolves through an FFT rather than directly, and on the DSB2018
// fixture its filter responses diverge from the CPU path, so the skimage goldens in
// tests/test_2d_gabor_skimage.cc do not describe it. What can be asserted is that the CUDA
// kernels build, launch, and hand back one score per configured filter -- which is what this
// checks, on the same four ROIs, at the default pairs of GaborParams.
//
// The value comparison the GPU path does get is GPU-vs-CPU equality in tests/python/test_nyxus.py
// (test_gabor_gpu, skip_ci); that too claims no oracle.
inline void test_2d_gabor_gpu_runs_mechanics()
{
#ifdef USE_GPU
    Environment e;
    e.compile_feature_settings();
    const size_t n_filters = e.gaborOptions.params.f0_theta_pairs.size();

    for (size_t i = 0; i < dsb_data.size(); ++i)
    {
        LR roidata;
        roidata.initialize_fvals();
        load_test_roi_data(roidata, (int)i);
        roidata.make_nonanisotropic_aabb();

        GaborFeature f;
        ASSERT_NO_THROW(f.calculate_gpu(roidata, e.get_feature_settings (typeid(GaborFeature))));   // single-filter GPU path

        f.save_value(roidata.fvals);

        ASSERT_EQ(n_filters, roidata.fvals[(int)Nyxus::Feature2D::GABOR].size())
            << "ROI " << i << ": the GPU path returned "
            << roidata.fvals[(int)Nyxus::Feature2D::GABOR].size() << " scores for "
            << n_filters << " configured filters";
    }
#else
    GTEST_SKIP() << "built without USE_GPU";
#endif
}

// With the GPU on and its cache not ready -- never allocated, or after an allocation or a free that
// failed part way -- the Gabor scores are computed on the CPU, with the CPU's values.
void test_2d_gabor_gpu_unready_cache_mechanics()
{
#ifdef USE_GPU
	for (GpuUnready why : { GpuUnready::never_allocated, GpuUnready::allocation_failed_part_way, GpuUnready::free_failed_part_way })
	{
		SCOPED_TRACE(gpu_unready_name (why));
		std::vector<std::vector<double>> on, off;
		ASSERT_NO_FATAL_FAILURE(gpu_unready_vs_cpu ({ Nyxus::Feature2D::GABOR }, why, on, off));
		const std::vector<double>& scores = off[(int)Nyxus::Feature2D::GABOR];
		ASSERT_TRUE(std::any_of (scores.begin(), scores.end(), [] (double v) { return v != 0.0; }))
			<< "the CPU gave " << scores.size() << " Gabor scores, none of them non-zero";
		ASSERT_EQ(on[(int)Nyxus::Feature2D::GABOR], scores);
	}
#else
	GTEST_SKIP() << "built without USE_GPU";
#endif
}
