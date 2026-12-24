#pragma once

// The 3D first-order percentiles against their closed form, on the same hand-worked samples as
// test_2d_firstorder_analytic.h, laid out as a one-row volume. The rule is numpy.percentile's default
// ('linear'): the q-quantile of n sorted samples x_0..x_{n-1} sits at rank h = (n-1) q and is
// x_floor(h) + (h - floor(h)) (x_floor(h)+1 - x_floor(h)). The ROIs run through
// D3_VoxelIntensityFeatures, the calculator the production path runs.
//
// What this discriminates: an estimator read off a binned histogram lands inside the right bin but
// not on the interpolated rank, and a rank taken as n q instead of (n-1) q moves every percentile
// between samples. Both miss these goldens by far more than the 1e-12 band.
//
// The ROI is built by hand rather than loaded from a volume. The 3D grey-level pass reads only
// raw_pixels_3D, aux_min, aux_max, aux_area and slide_idx, and an LR's slide_idx of -1 names no
// scanned slide, so the values are reported as they are.

#include "../src/nyx/featureset.h"
#include "test_2d_firstorder_common.h"
#include "test_3d_firstorder_common.h"

static std::vector<std::vector<double>> firstorder_3d_analytic_values (const std::vector<PixIntens>& values)
{
	LR r (100);
	r.aux_min = values[0];
	r.aux_max = values[0];
	for (size_t k = 0; k < values.size(); k++)
	{
		r.raw_pixels_3D.push_back (Pixel3 ((int) k, 0, 0, values[k]));
		r.aux_min = std::min (r.aux_min, values[k]);
		r.aux_max = std::max (r.aux_max, values[k]);
	}
	r.aux_area = (decltype(r.aux_area)) r.raw_pixels_3D.size();

	Dataset ds;
	ds.dataset_props.push_back (SlideProps ("", ""));
	D3_VoxelIntensityFeatures f;
	EXPECT_NO_THROW (f.calculate (r, Fsettings(), ds));
	r.initialize_fvals();
	f.save_value (r.fvals);
	return r.fvals;
}

// {1, 2, 3, 4, 10}, h = 4q. The robust window [P10, P90] = [1.4, 7.6] holds 2, 3 and 4, whose mean is 3
// and mean absolute deviation from it 2/3.
void test_3d_firstorder_percentiles_distinct_analytic()
{
	const auto v = firstorder_3d_analytic_values ({ 4, 10, 1, 3, 2 });
	EXPECT_NEAR (v[(int)Feature3D::P01][0], 1.04, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::P10][0], 1.4, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::P25][0], 2.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::P75][0], 4.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::P90][0], 7.6, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::P99][0], 9.76, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::INTERQUARTILE_RANGE][0], 2.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::QCOD][0], 1. / 3., 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::ROBUST_MEAN_ABSOLUTE_DEVIATION][0], 2. / 3., 1e-12);
}

// {5, 5, 5, 9}, h = 3q: P01 through P25 are 5, P75 sits a quarter of the way from the third 5 to the 9
// and P90 seven tenths of it. The robust window [5, 7.8] holds only the 5s.
void test_3d_firstorder_percentiles_repeated_analytic()
{
	const auto v = firstorder_3d_analytic_values ({ 5, 9, 5, 5 });
	EXPECT_NEAR (v[(int)Feature3D::P01][0], 5.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::P10][0], 5.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::P25][0], 5.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::P75][0], 6.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::P90][0], 7.8, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::P99][0], 8.88, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::INTERQUARTILE_RANGE][0], 1.0, 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::QCOD][0], 1. / 11., 1e-12);
	EXPECT_NEAR (v[(int)Feature3D::ROBUST_MEAN_ABSOLUTE_DEVIATION][0], 0.0, 1e-12);
}

// 3ENERGY is the sum of the squared grey levels and 3ROOT_MEAN_SQUARED the root of their mean, in RAM
// and out of core. The squares of levels above 65535 exceed 32 bits, so each is asserted exactly
// against the sum taken in double. The 16-bit ROI is the negative case: every square fits in 32 bits.
static void assert_3d_energy_exact (const std::vector<PixIntens>& values)
{
	double energy = 0;
	for (auto x : values)
		energy += double(x) * double(x);
	const double rms = std::sqrt (energy / double(values.size()));

	Dataset ds;
	auto [in_ram, ooc] = firstorder_3d_both_paths (values, ds, -1);
	for (const auto* v : { &in_ram, &ooc })
	{
		EXPECT_EQ ((*v)[(int)Feature3D::ENERGY][0], energy);
		EXPECT_NEAR ((*v)[(int)Feature3D::ROOT_MEAN_SQUARED][0], rms, 1e-12 * rms);
	}
}

void test_3d_firstorder_energy_wide_analytic()
{
	assert_3d_energy_exact ({ 100000, 70000, 65536, 3, 3000000 });
}

void test_3d_firstorder_energy_16bit_analytic()
{
	assert_3d_energy_exact ({ 65535, 40000, 3, 1 });
}

// 3COV is the sample (n-1) standard deviation over the mean and 3COV_BIASED the population (n) one,
// IBSI's coefficient of variation, with the closed forms of test_2d_firstorder_cov_biased_analytic:
// 2/5 and sqrt(32/7)/5 on {2, 4, 4, 4, 5, 5, 7, 9}, and 10/49.5 and 5 sqrt(32/7)/49.5 on the same set
// scaled by 1000 on the quantized volume, where both ratios are recomputed from the mapped parts.
void test_3d_firstorder_cov_biased_analytic()
{
	Dataset ds;
	ds.dataset_props.push_back (covered_range_quantized_slide());

	auto [ram, ooc] = firstorder_3d_both_paths ({ 2, 4, 4, 4, 5, 5, 7, 9 }, ds, -1);
	for (const auto* v : { &ram, &ooc })
	{
		EXPECT_NEAR ((*v)[(int)Feature3D::COV_BIASED][0], 0.4, 1e-12 * 0.4);
		EXPECT_NEAR ((*v)[(int)Feature3D::COV][0], std::sqrt (32. / 7.) / 5., 1e-12 * std::sqrt (32. / 7.) / 5.);
	}

	auto [ram_mapped, ooc_mapped] = firstorder_3d_both_paths ({ 2000, 4000, 4000, 4000, 5000, 5000, 7000, 9000 }, ds, 0);
	for (const auto* v : { &ram_mapped, &ooc_mapped })
	{
		EXPECT_NEAR ((*v)[(int)Feature3D::COV_BIASED][0], 10. / 49.5, 1e-12 * 10. / 49.5);
		EXPECT_NEAR ((*v)[(int)Feature3D::COV][0], 5. * std::sqrt (32. / 7.) / 49.5, 1e-12 * 5. * std::sqrt (32. / 7.) / 49.5);
	}
}

// 3MEDIAN_ABSOLUTE_DEVIATION is the mean of |x - median| and 3ROBUST_MEAN the mean of the samples in
// [P10, P90], ends included. On {1, ..., 9, 31, 101} the ranks h = 10q put P10 = 2 and P90 = 31 on
// samples, so the window's ends count: 2 to 9 and 31 sum to 75 over 9 samples (without the ends the
// mean is 6). The median is 6 and the deviations from it sum to 141 over 11 samples (their median is 3).
// On {1, 2, 3, 4, 10} the window [1.4, 7.6] falls between samples and holds 2, 3 and 4; the median is 3
// and the deviations sum to 11. The first set scaled by 1000 on the quantized slide (x = 24.5 + 0.005 u)
// reads 24.5 + 5 {1, ...} in the slide's own units: the mean moves with the offset and the scale, the
// deviation with the scale alone.
void test_3d_firstorder_robust_stats_analytic()
{
	const double tol = 1e-12;
	Dataset ds;
	ds.dataset_props.push_back (covered_range_quantized_slide());

	auto [ram_ends, ooc_ends] = firstorder_3d_both_paths ({ 31, 4, 9, 1, 101, 6, 2, 8, 3, 7, 5 }, ds, -1);
	for (const auto* v : { &ram_ends, &ooc_ends })
	{
		EXPECT_NEAR ((*v)[(int)Feature3D::ROBUST_MEAN][0], 25. / 3., tol * 25. / 3.);
		EXPECT_NEAR ((*v)[(int)Feature3D::MEDIAN_ABSOLUTE_DEVIATION][0], 141. / 11., tol * 141. / 11.);
	}

	auto [ram_between, ooc_between] = firstorder_3d_both_paths ({ 4, 10, 1, 3, 2 }, ds, -1);
	for (const auto* v : { &ram_between, &ooc_between })
	{
		EXPECT_NEAR ((*v)[(int)Feature3D::ROBUST_MEAN][0], 3., tol * 3.);
		EXPECT_NEAR ((*v)[(int)Feature3D::MEDIAN_ABSOLUTE_DEVIATION][0], 11. / 5., tol * 11. / 5.);
	}

	auto [ram_mapped, ooc_mapped] = firstorder_3d_both_paths (
		{ 31000, 4000, 9000, 1000, 101000, 6000, 2000, 8000, 3000, 7000, 5000 }, ds, 0);
	for (const auto* v : { &ram_mapped, &ooc_mapped })
	{
		EXPECT_NEAR ((*v)[(int)Feature3D::ROBUST_MEAN][0], 24.5 + 125. / 3., tol * (24.5 + 125. / 3.));
		EXPECT_NEAR ((*v)[(int)Feature3D::MEDIAN_ABSOLUTE_DEVIATION][0], 705. / 11., tol * 705. / 11.);
	}
}

// 3COVERED_IMAGE_INTENSITY_RANGE is the ROI's grey-level range over the volume's, both taken on the
// map the loader stored the volume with (see covered_range_offset_slide and
// covered_range_quantized_slide). A ROI from level 0 to 101 spans the whole offset-mapped volume and
// covers it exactly once. One stored at levels 0 and 10000 of the quantized volume, the ends of the
// map's span over the mask, covers half of the volume, whose ends lie at -5000 and 15000.
void test_3d_firstorder_covered_range_analytic()
{
	Dataset ds;
	ds.dataset_props.push_back (covered_range_offset_slide());
	ds.dataset_props.push_back (covered_range_quantized_slide());

	auto [ram_whole, ooc_whole] = firstorder_3d_both_paths ({ 0, 50, 101 }, ds, 0);
	EXPECT_DOUBLE_EQ (ram_whole[(int)Feature3D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);
	EXPECT_DOUBLE_EQ (ooc_whole[(int)Feature3D::COVERED_IMAGE_INTENSITY_RANGE][0], 1.0);

	auto [ram_half, ooc_half] = firstorder_3d_both_paths ({ 0, 5000, 10000 }, ds, 1);
	EXPECT_DOUBLE_EQ (ram_half[(int)Feature3D::COVERED_IMAGE_INTENSITY_RANGE][0], 0.5);
	EXPECT_DOUBLE_EQ (ooc_half[(int)Feature3D::COVERED_IMAGE_INTENSITY_RANGE][0], 0.5);
}

// 3ENTROPY and 3UNIFORMITY read the histogram of coarse-grey-depth bins over the ROI's range.
// {10, 38, 39, 110} at 100 bins spans 100 units, one per bin, so 39 lies exactly on the edge that opens
// bin 29 (0-based) and 38 is alone in bin 28: four samples in four bins, 3ENTROPY = 2 and
// 3UNIFORMITY = 1/4. In RAM and out of core alike.
static void assert_3d_firstorder_four_bins (const std::vector<PixIntens>& values)
{
	Dataset ds;
	auto [in_ram, ooc] = firstorder_3d_both_paths (values, ds, -1, 100);
	for (const auto& [path, v] : { std::pair ("in RAM", &in_ram), std::pair ("out of core", &ooc) })
	{
		EXPECT_NEAR ((*v)[(int)Feature3D::ENTROPY][0], 2.0, 1e-12) << path;
		EXPECT_NEAR ((*v)[(int)Feature3D::UNIFORMITY][0], 0.25, 1e-12) << path;
	}
}

void test_3d_firstorder_histogram_bin_edge_analytic()
{
	assert_3d_firstorder_four_bins ({ 10, 38, 39, 110 });
}

// Negative case: over 103 units no level but the ends lies on an edge of 100 bins; 38 and 39 fall in
// bins 27 and 28.
void test_3d_firstorder_histogram_between_edges_analytic()
{
	assert_3d_firstorder_four_bins ({ 10, 38, 39, 113 });
}
