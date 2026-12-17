#pragma once

// Mechanics of the bin index a grey level takes among n equal bins (helpers.h), which the first-order
// histogram of both dimensions, the IBSI intensity histogram (IH_*) and NGLDM's positive grey depth share.
// Claims no oracle (SPEC 2): the reference is floor(n (v - lo) / span) in integers.

#include <gtest/gtest.h>
#include <cstdint>
#include "../src/nyx/helpers/helpers.h"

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
