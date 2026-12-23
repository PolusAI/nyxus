#pragma once

// SPEC 2 invariants for the 2D radial intensity distribution: properties the three features satisfy
// for every ROI of positive intensities, wherever the rings fall, so they hold independently of the
// values pinned in test_2d_radial_{cellprofiler,regression}.h. They claim no oracle.

#include <gtest/gtest.h>

#include "../src/nyx/featureset.h"   // Feature2D
#include "test_2d_radial_common.h"   // build_radial_2d_roi, LR, RadialDistributionFeature
#include "test_main_nyxus.h"         // <cmath> for std::sqrt

// FRAC_AT_D partitions the intensity of the ROI over the radial bins, so every entry is a fraction and
// the entries sum to one.
void test_2d_radial_frac_at_d_is_a_partition_invariant()
{
	LR roidata(101);
	build_radial_2d_roi(roidata);
	const auto& frac = roidata.fvals[(int)Nyxus::Feature2D::FRAC_AT_D];

	ASSERT_EQ(frac.size(), (size_t)RadialDistributionFeature::num_bins) << "FRAC_AT_D";

	double sum = 0.0;
	for (size_t i = 0; i < frac.size(); i++)
	{
		ASSERT_GE(frac[i], 0.0) << "FRAC_AT_D[" << i << "]";
		ASSERT_LE(frac[i], 1.0) << "FRAC_AT_D[" << i << "]";
		sum += frac[i];
	}
	ASSERT_NEAR(sum, 1.0, 1e-9) << "FRAC_AT_D does not sum to one";
}

// A radial bin holding no pixels carries no intensity and no dispersion, so an empty bin is exactly
// zero in all three tables. On a ROI of positive intensities the bins without intensity are the empty
// ones.
void test_2d_radial_empty_bins_are_zero_invariant()
{
	LR roidata(101);
	build_radial_2d_roi(roidata);
	const auto& frac = roidata.fvals[(int)Nyxus::Feature2D::FRAC_AT_D];
	const auto& mean = roidata.fvals[(int)Nyxus::Feature2D::MEAN_FRAC];
	const auto& cv = roidata.fvals[(int)Nyxus::Feature2D::RADIAL_CV];

	ASSERT_EQ(mean.size(), frac.size()) << "MEAN_FRAC";
	ASSERT_EQ(cv.size(), frac.size()) << "RADIAL_CV";

	for (size_t i = 0; i < frac.size(); i++)
	{
		if (frac[i] != 0.0)
			continue;
		ASSERT_EQ(mean[i], 0.0) << "MEAN_FRAC[" << i << "] is an empty bin (FRAC_AT_D is 0)";
		ASSERT_EQ(cv[i], 0.0) << "RADIAL_CV[" << i << "] is an empty bin (FRAC_AT_D is 0)";
	}
}

// RADIAL_CV is a coefficient of variation of the mean intensities of up to 8 wedges, computed with the
// population (biased) standard deviation. Over m non-negative values that is bounded above by
// sqrt(m - 1), attained when a single one is not zero. A CV is never negative.
void test_2d_radial_cv_is_within_its_bound_invariant()
{
	LR roidata(101);
	build_radial_2d_roi(roidata);
	const auto& cv = roidata.fvals[(int)Nyxus::Feature2D::RADIAL_CV];

	ASSERT_EQ(cv.size(), (size_t)RadialDistributionFeature::num_bins) << "RADIAL_CV";
	const double bound = std::sqrt(double(RadialDistributionFeature::num_bins - 1));

	for (size_t i = 0; i < cv.size(); i++)
	{
		ASSERT_GE(cv[i], 0.0) << "RADIAL_CV[" << i << "]";
		ASSERT_LE(cv[i], bound * (1.0 + 1e-9)) << "RADIAL_CV[" << i << "]";
	}
}

// A ROI of one intensity: every ring's share of the intensity is its share of the pixels, so MEAN_FRAC
// is 1 in every ring that holds pixels, and no wedge differs from another, so RADIAL_CV is 0. And a
// factor common to all intensities cancels out of the three features.
void test_2d_radial_intensity_scale_invariant()
{
	LR given(105), flat(106), tripled(107);
	build_radial_2d_cp_roi(given);
	for (const auto& p : given.raw_pixels)
	{
		flat.raw_pixels.push_back(Pixel2(p.x, p.y, (PixIntens)7));
		tripled.raw_pixels.push_back(Pixel2(p.x, p.y, (PixIntens)(3 * p.inten)));
	}
	for (LR* r : { &flat, &tripled })
	{
		r->aabb = given.aabb;
		calculate_radial_2d(*r);
	}

	for (int i = 0; i < RadialDistributionFeature::num_bins; i++)
	{
		EXPECT_NEAR(flat.fvals[(int)Nyxus::Feature2D::MEAN_FRAC][i], 1.0, 1e-12) << "MEAN_FRAC[" << i << "]";
		EXPECT_NEAR(flat.fvals[(int)Nyxus::Feature2D::RADIAL_CV][i], 0.0, 1e-12) << "RADIAL_CV[" << i << "]";
		for (auto f : RadialDistributionFeature::featureset)
			EXPECT_NEAR(tripled.fvals[(int)f][i], given.fvals[(int)f][i], 1e-12) << "feature " << (int)f << "[" << i << "]";
	}
}
