#pragma once

// The 2D first-order percentiles against their closed form, on ROIs small enough to work by hand. The
// rule is numpy.percentile's default ('linear'): the q-quantile of n sorted samples x_0..x_{n-1} sits
// at rank h = (n-1) q and is x_floor(h) + (h - floor(h)) (x_floor(h)+1 - x_floor(h)). PyRadiomics and
// MIRP take their percentiles with it, and it gives the IBSI phantom's reference values. The ROIs run
// through PixelIntensityFeatures, the calculator the production path runs, so each value is asserted
// as the feature reports it.
//
// What this discriminates: an estimator read off a binned histogram lands inside the right bin but
// not on the interpolated rank, and a rank taken as n q instead of (n-1) q moves every percentile
// between samples. Both miss these goldens by far more than the 1e-12 band. P01 and P10 share the
// lower rank 0 on five samples, so a single pass that resolves the ranks out of order is caught too.

#include "test_2d_firstorder_common.h"

// A one-row ROI carrying 'values' in that order; the order is not the sorted one, so nothing the
// test sees is already ranked.
static std::vector<std::vector<double>> firstorder_2d_analytic_values (const std::vector<unsigned int>& values)
{
	std::vector<NyxusPixel> pixels;
	for (size_t k = 0; k < values.size(); k++)
		pixels.push_back ({ k, 0, values[k] });

	Dataset ds;
	ds.dataset_props.push_back (SlideProps ("", ""));
	LR r (100);
	load_test_roi_data (r, pixels.data(), pixels.size());
	r.make_nonanisotropic_aabb();

	PixelIntensityFeatures f;
	EXPECT_NO_THROW (f.calculate (r, Fsettings(), ds));
	r.initialize_fvals();
	f.save_value (r.fvals);
	return r.fvals;
}

// Five distinct samples with one far from the rest, so the upper percentiles interpolate across a
// wide gap: {1, 2, 3, 4, 10}, h = 4q. The robust window [P10, P90] = [1.4, 7.6] holds 2, 3 and 4, whose
// mean is 3 and mean absolute deviation from it 2/3.
void test_2d_firstorder_percentiles_distinct_analytic()
{
	const auto v = firstorder_2d_analytic_values ({ 4, 10, 1, 3, 2 });
	EXPECT_NEAR (v[(int)Feature2D::P01][0], 1.04, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::P10][0], 1.4, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::P25][0], 2.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::P75][0], 4.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::P90][0], 7.6, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::P99][0], 9.76, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::INTERQUARTILE_RANGE][0], 2.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::QCOD][0], 1. / 3., 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::ROBUST_MEAN_ABSOLUTE_DEVIATION][0], 2. / 3., 1e-12);
}

// Repeated values, which the frequencies hold as one entry each: {5, 5, 5, 9}, h = 3q. Every rank up
// to 2 lands on a 5, so P01 through P25 are 5; P75 sits a quarter of the way from the third 5 to the 9
// and P90 seven tenths of it. The robust window [5, 7.8] holds only the 5s, so their deviation is 0.
void test_2d_firstorder_percentiles_repeated_analytic()
{
	const auto v = firstorder_2d_analytic_values ({ 5, 9, 5, 5 });
	EXPECT_NEAR (v[(int)Feature2D::P01][0], 5.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::P10][0], 5.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::P25][0], 5.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::P75][0], 6.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::P90][0], 7.8, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::P99][0], 8.88, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::INTERQUARTILE_RANGE][0], 1.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::QCOD][0], 1. / 11., 1e-12);
	EXPECT_NEAR (v[(int)Feature2D::ROBUST_MEAN_ABSOLUTE_DEVIATION][0], 0.0, 1e-12);
}

// ENERGY is the sum of the squared grey levels and ROOT_MEAN_SQUARED the root of their mean, in RAM
// and out of core. The squares of levels above 65535 exceed 32 bits, so each is asserted exactly
// against the sum taken in double. The 16-bit ROI is the negative case: every square fits in 32 bits.
static void assert_2d_energy_exact (const std::vector<unsigned int>& values)
{
	double energy = 0;
	for (auto x : values)
		energy += double(x) * double(x);
	const double rms = std::sqrt (energy / double(values.size()));

	Dataset ds;
	auto [in_ram, ooc] = firstorder_2d_both_paths (values, ds, -1);
	for (const auto* v : { &in_ram, &ooc })
	{
		EXPECT_EQ ((*v)[(int)Feature2D::ENERGY][0], energy);
		EXPECT_NEAR ((*v)[(int)Feature2D::ROOT_MEAN_SQUARED][0], rms, 1e-12 * rms);
	}
}

void test_2d_firstorder_energy_wide_analytic()
{
	assert_2d_energy_exact ({ 100000, 70000, 65536, 3, 3000000 });
}

void test_2d_firstorder_energy_16bit_analytic()
{
	assert_2d_energy_exact ({ 65535, 40000, 3, 1 });
}

// COV is the sample (n-1) standard deviation over the mean and COV_BIASED the population (n) one,
// IBSI's coefficient of variation. On {2, 4, 4, 4, 5, 5, 7, 9} the mean is 5 and the squared deviations
// sum to 32, so COV_BIASED is 2/5 and COV sqrt(32/7)/5, 7% apart. The same set scaled by 1000 on the
// quantized slide (x = 24.5 + 0.005 u) reads 24.5 + 5 {2, 4, ...} in the slide's own units: mean 49.5,
// population standard deviation 10. That run recomputes both ratios from the mapped parts.
void test_2d_firstorder_cov_biased_analytic()
{
	Dataset ds;
	ds.dataset_props.push_back (covered_range_quantized_slide());

	auto [ram, ooc] = firstorder_2d_both_paths ({ 2, 4, 4, 4, 5, 5, 7, 9 }, ds, -1);
	for (const auto* v : { &ram, &ooc })
	{
		EXPECT_NEAR ((*v)[(int)Feature2D::COV_BIASED][0], 0.4, 1e-12 * 0.4);
		EXPECT_NEAR ((*v)[(int)Feature2D::COV][0], std::sqrt (32. / 7.) / 5., 1e-12 * std::sqrt (32. / 7.) / 5.);
	}

	auto [ram_mapped, ooc_mapped] = firstorder_2d_both_paths ({ 2000, 4000, 4000, 4000, 5000, 5000, 7000, 9000 }, ds, 0);
	for (const auto* v : { &ram_mapped, &ooc_mapped })
	{
		EXPECT_NEAR ((*v)[(int)Feature2D::COV_BIASED][0], 10. / 49.5, 1e-12 * 10. / 49.5);
		EXPECT_NEAR ((*v)[(int)Feature2D::COV][0], 5. * std::sqrt (32. / 7.) / 49.5, 1e-12 * 5. * std::sqrt (32. / 7.) / 49.5);
	}
}

// MEDIAN_ABSOLUTE_DEVIATION is the mean of |x - median| and ROBUST_MEAN the mean of the samples in
// [P10, P90], ends included. On {1, ..., 9, 31, 101} the ranks h = 10q put P10 = 2 and P90 = 31 on
// samples, so the window's ends count: 2 to 9 and 31 sum to 75 over 9 samples (without the ends the
// mean is 6). The median is 6 and the deviations from it sum to 141 over 11 samples (their median is 3).
// On {1, 2, 3, 4, 10} the window [1.4, 7.6] falls between samples and holds 2, 3 and 4; the median is 3
// and the deviations sum to 11. The first set scaled by 1000 on the quantized slide (x = 24.5 + 0.005 u)
// reads 24.5 + 5 {1, ...} in the slide's own units: the mean moves with the offset and the scale, the
// deviation with the scale alone.
void test_2d_firstorder_robust_stats_analytic()
{
	const double tol = 1e-12;
	Dataset ds;
	ds.dataset_props.push_back (covered_range_quantized_slide());

	auto [ram_ends, ooc_ends] = firstorder_2d_both_paths ({ 31, 4, 9, 1, 101, 6, 2, 8, 3, 7, 5 }, ds, -1);
	for (const auto* v : { &ram_ends, &ooc_ends })
	{
		EXPECT_NEAR ((*v)[(int)Feature2D::ROBUST_MEAN][0], 25. / 3., tol * 25. / 3.);
		EXPECT_NEAR ((*v)[(int)Feature2D::MEDIAN_ABSOLUTE_DEVIATION][0], 141. / 11., tol * 141. / 11.);
	}

	auto [ram_between, ooc_between] = firstorder_2d_both_paths ({ 4, 10, 1, 3, 2 }, ds, -1);
	for (const auto* v : { &ram_between, &ooc_between })
	{
		EXPECT_NEAR ((*v)[(int)Feature2D::ROBUST_MEAN][0], 3., tol * 3.);
		EXPECT_NEAR ((*v)[(int)Feature2D::MEDIAN_ABSOLUTE_DEVIATION][0], 11. / 5., tol * 11. / 5.);
	}

	auto [ram_mapped, ooc_mapped] = firstorder_2d_both_paths (
		{ 31000, 4000, 9000, 1000, 101000, 6000, 2000, 8000, 3000, 7000, 5000 }, ds, 0);
	for (const auto* v : { &ram_mapped, &ooc_mapped })
	{
		EXPECT_NEAR ((*v)[(int)Feature2D::ROBUST_MEAN][0], 24.5 + 125. / 3., tol * (24.5 + 125. / 3.));
		EXPECT_NEAR ((*v)[(int)Feature2D::MEDIAN_ABSOLUTE_DEVIATION][0], 705. / 11., tol * 705. / 11.);
	}
}

// COVERED_IMAGE_INTENSITY_RANGE is the ROI's grey-level range over the slide's, both taken on the map
// the loader stored the slide with (see covered_range_offset_slide and covered_range_quantized_slide).
// A ROI from level 0 to 101 spans the whole offset-mapped slide and covers it exactly once, although
// rounding made that span 101 against the slide's 100.5 in its own units. A ROI over [24.5, 74.5] of
// the quantized slide stores levels 0 and 10000, the ends of the map's span over the mask, and covers
// half of the slide, whose ends lie at -5000 and 15000 on the same grid.
void test_2d_firstorder_covered_range_analytic()
{
	Dataset ds;
	ds.dataset_props.push_back (covered_range_offset_slide());
	ds.dataset_props.push_back (covered_range_quantized_slide());

	auto [ram_whole, ooc_whole] = firstorder_2d_both_paths ({ 0, 50, 101 }, ds, 0);
	EXPECT_DOUBLE_EQ (ram_whole[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
	EXPECT_DOUBLE_EQ (ooc_whole[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);

	auto [ram_half, ooc_half] = firstorder_2d_both_paths ({ 0, 5000, 10000 }, ds, 1);
	EXPECT_DOUBLE_EQ (ram_half[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 0.5);
	EXPECT_DOUBLE_EQ (ooc_half[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0], 0.5);
}

// ENTROPY and UNIFORMITY read the histogram of coarse-grey-depth bins over the ROI's range. {10, 38,
// 39, 110} at 100 bins spans 100 units, one per bin, so 39 lies exactly on the edge that opens bin 29
// (0-based), floor(100 * 29 / 100), and 38 is alone in bin 28; 110 is the maximum and folds into the
// last bin. Four samples in four bins: ENTROPY = log2 4 = 2, UNIFORMITY = 4 (1/4)^2 = 1/4. In RAM and
// out of core alike. The bins themselves are HISTOGRAM's, asserted in test_2d_intensity_histogram_analytic.h.
static void assert_2d_firstorder_four_bins (const std::vector<unsigned int>& values)
{
	Dataset ds;
	auto [in_ram, ooc] = firstorder_2d_both_paths (values, ds, -1, 100);
	for (const auto& [path, v] : { std::pair ("in RAM", &in_ram), std::pair ("out of core", &ooc) })
	{
		EXPECT_NEAR ((*v)[(int)Feature2D::ENTROPY][0], 2.0, 1e-12) << path;
		EXPECT_NEAR ((*v)[(int)Feature2D::UNIFORMITY][0], 0.25, 1e-12) << path;
	}
}

void test_2d_firstorder_histogram_bin_edge_analytic()
{
	assert_2d_firstorder_four_bins ({ 10, 38, 39, 110 });
}

// Negative case: over 103 units no level but the ends lies on an edge of 100 bins, so nothing hinges on
// the rounding at an edge. 38 and 39 fall in bins floor(2800 / 103) = 27 and floor(2900 / 103) = 28.
void test_2d_firstorder_histogram_between_edges_analytic()
{
	assert_2d_firstorder_four_bins ({ 10, 38, 39, 113 });
}
