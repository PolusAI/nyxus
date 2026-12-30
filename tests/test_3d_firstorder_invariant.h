#pragma once

// Invariants of the 3D first-order family: relations between two Nyxus code paths. Claims no oracle
// (SPEC 2).

#include "../src/nyx/featureset.h"
#include "test_3d_firstorder_common.h"	// firstorder_3d_both_paths(), covered_range_quantized_slide()

// 3HYPERSKEWNESS and 3HYPERFLATNESS are the fifth and sixth central moments over the fifth and sixth
// powers of the standard deviation, and calculate() and osized_calculate() each sum those powers
// themselves, so the two paths must give one value. Recipe firstorder3d.ooc_parity.
//
// The samples are {2, 4, 4, 4, 5, 5, 7, 9}, skewed so that neither moment is zero, and the same set
// scaled by 1000 on the quantized slide, where the values are reported in the slide's own units and
// both standardized moments stay what they are on the grey levels.
//
// What this discriminates: a path that takes either power sum from a fourth-moment accumulator
// (Moments4) gets another number altogether, far outside rel=1e-12.
void test_3d_firstorder_ooc_higher_moments_invariant()
{
	Dataset ds;
	ds.dataset_props.push_back (covered_range_quantized_slide());

	auto [ram, ooc] = firstorder_3d_both_paths ({ 2, 4, 4, 4, 5, 5, 7, 9 }, ds, -1);
	auto [ram_mapped, ooc_mapped] = firstorder_3d_both_paths ({ 2000, 4000, 4000, 4000, 5000, 5000, 7000, 9000 }, ds, 0);

	for (auto fc : { Feature3D::HYPERSKEWNESS, Feature3D::HYPERFLATNESS })
	{
		SCOPED_TRACE ("feature " + std::to_string ((int) fc));
		const double want = ram[(int) fc][0];
		ASSERT_GT (std::abs (want), 0.1) << "a zero value would agree with anything that also reports 0";
		EXPECT_NEAR (ooc[(int) fc][0], want, 1e-12 * std::abs (want));
		EXPECT_NEAR (ram_mapped[(int) fc][0], want, 1e-12 * std::abs (want));
		EXPECT_NEAR (ooc_mapped[(int) fc][0], want, 1e-12 * std::abs (want));
	}
}

// Negative case: a constant ROI has no spread to standardize by, and both paths report 0 rather than
// a quotient of zeros.
void test_3d_firstorder_ooc_higher_moments_constant_roi_invariant()
{
	Dataset ds;
	auto [ram, ooc] = firstorder_3d_both_paths ({ 7, 7, 7, 7, 7, 7, 7, 7 }, ds, -1);

	for (auto fc : { Feature3D::HYPERSKEWNESS, Feature3D::HYPERFLATNESS })
	{
		SCOPED_TRACE ("feature " + std::to_string ((int) fc));
		EXPECT_EQ (ram[(int) fc][0], 0.0);
		EXPECT_EQ (ooc[(int) fc][0], 0.0);
	}
}
