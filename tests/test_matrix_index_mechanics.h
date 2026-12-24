#pragma once

// The cell count and flat offset of the row-major buffers every feature reads through:
// SimpleMatrix (every texture matrix), the pixel plane of an ImageMatrix, and SimpleCube (3D).
//
// The buffers are sized in size_t, and the offset of cell (x, y), W * y + x (W * H * z + W * y + x
// in 3D), is taken in size_t as well, so a buffer of more than INT_MAX cells is sized whole and its
// last cell can be addressed.
//
// The fixtures are bool buffers: std::vector<bool> packs a cell into one bit, so the 2^31 + 2 cells
// these tests need take 256 MB. The smallest buffer whose offset passes INT_MAX has 2^31 cells
// whatever its shape, so no element type wider than a bit keeps the test small. A bool buffer has
// no writable cell reference, so the tests write through the vector and read through the accessor.

#include <gtest/gtest.h>
#include <climits>
#include <stdexcept>
#include "../src/nyx/features/image_matrix.h"
#include "../src/nyx/features/image_cube.h"
#include "../src/nyx/roi_cache.h"

// 2 x (2^30 + 1): the last row starts at 2^31, past INT_MAX
static const int matrix_index_w = 2, matrix_index_h = (1 << 30) + 1;

// 2 x 2 x (2^29 + 1): the last slice starts at 2^31, past INT_MAX
static const int matrix_index_cube_w = 2, matrix_index_cube_h = 2, matrix_index_cube_d = (1 << 29) + 1;

// The cell count and offset at sizes that pass INT_MAX, taken without allocating. 46,341 is the
// smallest number of grey levels whose square co-occurrence matrix passes INT_MAX cells, and 1300^3
// voxels is a whole volume of ordinary size. The
// sizes are read through volatile so the compiler cannot fold the arithmetic.
void test_matrix_index_cells_and_offsets_past_int_max_mechanics()
{
	volatile int levels = 46341, two = 2, rows = matrix_index_h, side = 1300;

	EXPECT_EQ (matrix_cells (levels, levels), 2147488281ull);
	EXPECT_EQ (matrix_offset (levels, levels - 1, levels - 1), 2147488280ull);
	EXPECT_EQ (matrix_cells (two, rows), 2147483650ull);
	EXPECT_EQ (matrix_offset (two, 1, rows - 1), 2147483649ull);

	EXPECT_EQ (cube_cells (side, side, side), 2197000000ull);
	EXPECT_EQ (cube_offset (side, side, side - 1, side - 1, side - 1), 2196999999ull);
	EXPECT_EQ (cube_offset (side, side, 0, 0, side - 1), 2195310000ull);
}

// A bounding box from (0, 0, 0) with the given sides
static AABB matrix_index_box (StatsInt w, StatsInt h, StatsInt d)
{
	AABB b;
	b.init_x (0); b.update_x (w - 1);
	b.init_y (0); b.update_y (h - 1);
	b.init_z (0); b.update_z (d - 1);
	return b;
}

// The area of a box past INT_MAX cells, which EXTENT divides by, and the memory estimates that send
// a ROI out of core. StatsInt is 32 bits wide on Windows, where a product of the sides taken in it
// wraps: 65536 x 65537 to 65536, and 2048^3 to 0. No buffer is allocated.
void test_matrix_index_box_area_and_ram_footprint_past_int_max_mechanics()
{
	EXPECT_EQ (matrix_index_box (65536, 65537, 1).get_area(), 4295032832ull);
	EXPECT_EQ (matrix_index_box (12, 7, 3).get_area(), 84ull);

	// two ROIs that differ in their box only, so the estimates differ by the cells of the box
	LR one (1), flat (1), cube (1);
	one.aux_area = flat.aux_area = cube.aux_area = 10;
	one.aabb = matrix_index_box (1, 1, 1);
	flat.aabb = matrix_index_box (65536, 65537, 1);
	cube.aabb = matrix_index_box (2048, 2048, 2048);

	EXPECT_EQ (flat.get_ram_footprint_estimate (1) - one.get_ram_footprint_estimate (1), (4295032832ull - 1) * sizeof(Pixel2));
	EXPECT_EQ (cube.get_ram_footprint_estimate_3D (1) - one.get_ram_footprint_estimate_3D (1), (8589934592ull - 1) * sizeof(Pixel2));

	// with a 1 GB budget both go out of core, and the one-pixel ROI stays in memory
	const size_t budget = size_t(1) << 30;
	EXPECT_TRUE (flat.nontrivial_roi (1, budget));
	EXPECT_GE (cube.get_ram_footprint_estimate_3D (1), budget);
	EXPECT_FALSE (one.nontrivial_roi (1, budget));
}

// The constructor sizes the matrix in size_t
void test_matrix_index_simple_matrix_constructor_past_int_max_mechanics()
{
	const int W = matrix_index_w, H = matrix_index_h;
	SimpleMatrix<bool> m (W, H);
	ASSERT_EQ (m.size(), size_t(W) * size_t(H));
	ASSERT_GT (m.size(), size_t(INT_MAX));
}

// Every cell of a matrix past INT_MAX cells can be read, and each read lands on its own cell
void test_matrix_index_simple_matrix_reads_last_cell_mechanics()
{
	const int W = matrix_index_w, H = matrix_index_h;
	SimpleMatrix<bool> m;
	m.allocate (W, H);
	ASSERT_EQ (m.size(), size_t(W) * size_t(H));

	std::vector<bool>& cells = m;
	cells [size_t(W) * size_t(H - 1) + 1] = true;	// cell (1, H - 1), the last one

	const SimpleMatrix<bool>& M = m;
	EXPECT_TRUE (M.xy (1, H - 1));
	EXPECT_TRUE (M.yx (H - 1, 1));
	EXPECT_TRUE (M.matlab (H, 2));
	EXPECT_FALSE (M.xy (0, H - 1));
	EXPECT_FALSE (M.xy (1, H - 2));
}

// The constructor sizes the cube in size_t
void test_matrix_index_simple_cube_constructor_past_int_max_mechanics()
{
	const int W = matrix_index_cube_w, H = matrix_index_cube_h, D = matrix_index_cube_d;
	SimpleCube<bool> c (W, H, D);
	ASSERT_EQ (c.size(), size_t(W) * size_t(H) * size_t(D));
	ASSERT_GT (c.size(), size_t(INT_MAX));
}

// Every voxel of a cube past INT_MAX voxels can be read, and each read lands on its own voxel
void test_matrix_index_simple_cube_reads_last_voxel_mechanics()
{
	const int W = matrix_index_cube_w, H = matrix_index_cube_h, D = matrix_index_cube_d;
	SimpleCube<bool> c;
	c.allocate (W, H, D);
	ASSERT_EQ (c.size(), size_t(W) * size_t(H) * size_t(D));

	std::vector<bool>& cells = c;
	cells [size_t(W) * size_t(H) * size_t(D - 1) + size_t(W) * size_t(H - 1) + 1] = true;	// voxel (1, H - 1, D - 1), the last one

	const SimpleCube<bool>& C = c;
	EXPECT_TRUE (C.xyz (1, H - 1, D - 1));
	EXPECT_TRUE (C.zyx (D - 1, H - 1, 1));
	EXPECT_TRUE (C.matlab (D, H, 2));
	EXPECT_FALSE (C.xyz (0, H - 1, D - 1));
	EXPECT_FALSE (C.xyz (1, H - 2, D - 1));
	EXPECT_FALSE (C.xyz (1, H - 1, D - 2));
}

// A row or slice past the end of the buffer, or before its start, is refused, below and past INT_MAX
// cells alike
void test_matrix_index_refuses_cell_outside_buffer_mechanics()
{
	SimpleMatrix<int> m (3, 2);
	const SimpleMatrix<int>& M = m;
	EXPECT_THROW (m.xy (0, 2), std::out_of_range);
	EXPECT_THROW (M.xy (0, 2), std::out_of_range);
	EXPECT_THROW (M.xy (0, -1), std::out_of_range);

	pixData p (0, 0);
	p.allocate_and_initialize (3, 2, 0);
	const pixData& P = p;
	EXPECT_THROW (p.yx (2, 0), std::out_of_range);
	EXPECT_THROW (P.yx (2, 0), std::out_of_range);
	EXPECT_THROW (P.yx (-1, 0), std::out_of_range);

	SimpleCube<int> c (2, 2, 2);
	const SimpleCube<int>& C = c;
	EXPECT_THROW (c.xyz (0, 0, 2), std::out_of_range);
	EXPECT_THROW (C.xyz (0, 0, 2), std::out_of_range);
	EXPECT_THROW (C.xyz (0, 0, -1), std::out_of_range);

	// One row past the last of a matrix of 2^31 + 2 cells
	SimpleMatrix<bool> big;
	big.allocate (matrix_index_w, matrix_index_h);
	const SimpleMatrix<bool>& B = big;
	EXPECT_THROW (B.xy (0, matrix_index_h), std::out_of_range);
}
