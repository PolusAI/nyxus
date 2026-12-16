#pragma once

// Mechanics of the bin index a grey level takes among n equal bins (helpers.h), which the first-order
// histogram of both dimensions, the IBSI intensity histogram (IH_*) and NGLDM's positive grey depth share.
// Claims no oracle (SPEC 2): the reference is floor(n (v - lo) / span) in integers.

#include <gtest/gtest.h>
#include <cstdint>
#include <iterator>
#include "../src/nyx/helpers/helpers.h"

// The 77 levels that lie exactly on an inner edge of 100 bins over a range of 1 to 1999 units and whose
// quotient level / range, rounded to double and multiplied by 100, comes out just under the bin the edge
// opens: { range, level above the minimum }. Each opens bin 100 * level / range.
static const unsigned int grey_bin_index_low_edges_100[][2] = {
	{50, 29}, {100, 29}, {100, 57}, {100, 58}, {150, 87}, {200, 58}, {200, 114}, {200, 116}, {250, 145},
	{300, 87}, {300, 171}, {300, 174}, {350, 203}, {400, 116}, {400, 228}, {400, 232}, {450, 261},
	{500, 145}, {500, 285}, {500, 290}, {550, 319}, {600, 174}, {600, 342}, {600, 348}, {650, 377},
	{700, 203}, {700, 399}, {700, 406}, {750, 435}, {800, 232}, {800, 456}, {800, 464}, {850, 493},
	{900, 261}, {900, 513}, {900, 522}, {950, 551}, {1000, 290}, {1000, 570}, {1000, 580}, {1050, 609},
	{1100, 319}, {1100, 627}, {1100, 638}, {1150, 667}, {1200, 348}, {1200, 684}, {1200, 696},
	{1250, 725}, {1300, 377}, {1300, 741}, {1300, 754}, {1350, 783}, {1400, 406}, {1400, 798},
	{1400, 812}, {1450, 841}, {1500, 435}, {1500, 855}, {1500, 870}, {1550, 899}, {1600, 464},
	{1600, 912}, {1600, 928}, {1650, 957}, {1700, 493}, {1700, 969}, {1700, 986}, {1750, 1015},
	{1800, 522}, {1800, 1026}, {1800, 1044}, {1850, 1073}, {1900, 551}, {1900, 1083}, {1900, 1102},
	{1950, 1131}
};

// A level on an inner bin edge lands in the bin that edge opens. The minimum is 7 so that the
// subtraction is exercised too.
void test_grey_bin_index_low_edges_mechanics()
{
	const unsigned int lo = 7, n = 100;
	ASSERT_EQ (std::size (grey_bin_index_low_edges_100), 77u);
	for (const auto& e : grey_bin_index_low_edges_100)
	{
		const unsigned int span = e[0], d = e[1], k = n * d / span;
		ASSERT_EQ (n * d % span, 0u) << "range " << span << ", level " << d << " is not on an edge";
		// the entry is one the rounded quotient misses, so the table keeps covering that rounding
		ASSERT_EQ ((unsigned int) (double(d) / double(span) * double(n)), k - 1) << "range " << span << ", level " << d;
		EXPECT_EQ (Nyxus::fixed_bin_index (lo + d, lo, span, n), k) << "range " << span << ", level " << d;
		EXPECT_EQ (Nyxus::to_grayscale (lo + d, lo, span, n), k) << "range " << span << ", level " << d;
	}
}

// The bin stays exact where a double no longer holds n (v - lo): 3,179,805 bins over [1, 3615438286], a
// range of 3179805 * 1137, so every 1137th level opens a bin. 2877798166 is 2531045 * 1137 above the
// minimum, on the edge that opens bin 2531045, and n (v - lo) is about 9.2e15, past 2^53. At the widest
// 32-bit arguments the product is (2^32 - 1)^2, still below 2^64.
void test_grey_bin_index_wide_mechanics()
{
	EXPECT_EQ (Nyxus::fixed_bin_index (2877798166u, 1u, 3615438285u, 3179805u), 2531045u);
	EXPECT_EQ (Nyxus::fixed_bin_index (2877798165u, 1u, 3615438285u, 3179805u), 2531044u);
	EXPECT_EQ (Nyxus::fixed_bin_index (UINT32_MAX, 0u, UINT32_MAX, UINT32_MAX), std::uint64_t(UINT32_MAX));
	EXPECT_EQ (Nyxus::fixed_bin_index (UINT32_MAX - 1, 0u, UINT32_MAX, UINT32_MAX), std::uint64_t(UINT32_MAX) - 1);
}

// A range of zero width is one bin, and a level at or below the minimum is bin 0: neither divides.
void test_grey_bin_index_zero_span_mechanics()
{
	EXPECT_EQ (Nyxus::fixed_bin_index (7, 7, 0, 100), 0u);
	EXPECT_EQ (Nyxus::fixed_bin_index (9, 7, 0, 100), 0u);
	EXPECT_EQ (Nyxus::fixed_bin_index (5, 7, 10, 100), 0u);
	EXPECT_EQ (Nyxus::to_grayscale (7, 7, 0, 100), 0u);
}

// Every exact inner edge of 2 to 256 bins over a range of 1 to 1999 units, 1,429,220 of them, opens its
// bin, and the level just below each edge stays below it.
void test_grey_bin_index_all_edges_mechanics()
{
	const unsigned int lo = 3;
	std::size_t n_edges = 0, n_wrong = 0;
	for (unsigned int span = 1; span < 2000; span++)
		for (unsigned int n = 2; n <= 256; n++)
			for (unsigned int k = 1; k < n; k++)
			{
				if (k * span % n)
					continue;
				const unsigned int d = k * span / n;
				n_edges++;
				if (Nyxus::to_grayscale (lo + d, lo, span, n) != k
					|| Nyxus::to_grayscale (lo + d - 1, lo, span, n) != n * (d - 1) / span)
					n_wrong++;
			}
	EXPECT_EQ (n_edges, 1429220u);
	EXPECT_EQ (n_wrong, 0u);
}

// Negative case: a level between two edges keeps the bin below it, the minimum is bin 0 and the
// maximum is bin n, one past the last bin, which the callers fold or keep as a level of their own.
void test_grey_bin_index_between_edges_mechanics()
{
	EXPECT_EQ (Nyxus::fixed_bin_index (39, 10, 103, 100), 28u);
	EXPECT_EQ (Nyxus::to_grayscale (10, 10, 103, 100), 0u);
	EXPECT_EQ (Nyxus::to_grayscale (38, 10, 103, 100), 27u);	// 2800 / 103 = 27.18
	EXPECT_EQ (Nyxus::to_grayscale (39, 10, 103, 100), 28u);	// 2900 / 103 = 28.16
	EXPECT_EQ (Nyxus::to_grayscale (113, 10, 103, 100), 100u);
}
