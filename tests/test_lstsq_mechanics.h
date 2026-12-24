#pragma once

// The least-squares solver of helpers/lstsq.h. power_spectrum.cpp includes the header as well, so this
// file is the second translation unit that defines lstsq(): the test program links only while the
// definition is inline.

#include <gtest/gtest.h>
#include "../src/nyx/helpers/lstsq.h"

// Four points off a line by residuals orthogonal to it: the fit is y = 2 x - 3 exactly
void test_lstsq_line_fit_mechanics()
{
	const std::vector<std::vector<double>> A = { {0., 1.}, {1., 1.}, {2., 1.}, {3., 1.} };
	const std::vector<double> b = { -3. + 0.5, -1. - 0.5, 1. - 0.5, 3. + 0.5 };

	const std::vector<double> x = lstsq (A, b);
	ASSERT_EQ (x.size(), (size_t) 2);
	EXPECT_NEAR (x[0], 2., 1e-12);
	EXPECT_NEAR (x[1], -3., 1e-12);
}
