#pragma once

// Mechanics of the grey binning every 2D and 3D texture family shares (texture_feature.h). Claims no
// oracle (SPEC 2).

#include <gtest/gtest.h>
#include <stdexcept>
#include "../src/nyx/features/3d_ooc_volume.h"	// bin_roi_3d, and through it texture_feature.h and LR

// PyRadiomics-style binning divides by the ROI's range, and a ROI of one intensity has a range of zero
// width. That range is one bin: every ROI voxel lands in bin 1, and the background, intensity 0, stays
// at 0. Every texture family but 2D GLCM computes such a ROI, and a negative coarse grey depth sends it
// here.
void test_texture_binning_zero_width_range_mechanics()
{
	EXPECT_EQ (TextureFeature::to_grayscale_radiomix (7, 7, 7, 8), 1u);
	EXPECT_EQ (TextureFeature::to_grayscale_radiomix (7, 7, 7, 1), 1u);
	EXPECT_EQ (TextureFeature::to_grayscale_radiomix (0, 7, 7, 8), 0u);

	// through the cube-wide binning, at a negative grey depth
	SimpleCube<PixIntens> I, D;
	I.allocate (3, 2, 2);
	I.fill (7);
	I.zyx (0, 0, 0) = 0;	// one background cell
	D.allocate (3, 2, 2);
	TextureFeature tf;
	tf.bin_intensities_3d (D, I, 7, 7, -8);
	EXPECT_EQ (D.zyx (0, 0, 0), 0u);
	for (size_t i = 1; i < D.size(); i++)
		EXPECT_EQ (D[i], 1u) << "cell " << i;
}

// The 3D families' in-RAM binning writes each ROI voxel's level at its offset from the box corner and
// leaves every other cell at 0. The box corner is not the origin here, so an offset taken from the
// wrong corner lands a voxel in the wrong cell. The cube takes its shape from the box the voxels are
// checked against, whatever r.aux_image_cube holds: here that is a larger cube, so a binning sized
// from it has 36 cells and a row stride of 4.
void test_texture_binning_roi_cube_places_voxels_mechanics()
{
	LR r;
	r.aux_image_cube.allocate (4, 3, 3);
	r.aabb.init_x (10);	r.aabb.update_x (12);
	r.aabb.init_y (20);	r.aabb.update_y (21);
	r.aabb.init_z (5);	r.aabb.update_z (6);
	r.raw_pixels_3D = { Pixel3 (10, 20, 5, 1), Pixel3 (12, 21, 6, 64), Pixel3 (11, 20, 6, 33) };
	r.aux_min = 1;
	r.aux_max = 64;

	SimpleCube<PixIntens> D;
	Nyxus::bin_roi_3d (D, r, 4);	// MATLAB, 4 levels over [0, 64]: floor(4 x / 64 + 1), clipped to 4
	ASSERT_EQ (D.size(), 12u);
	ASSERT_EQ (D.width(), 3);
	ASSERT_EQ (D.height(), 2);
	ASSERT_EQ (D.depth(), 2);
	EXPECT_EQ (D.zyx (0, 0, 0), 1u);
	EXPECT_EQ (D.zyx (1, 1, 2), 4u);
	EXPECT_EQ (D.zyx (1, 0, 1), 3u);
	size_t background = 0;
	for (auto v : D)
		background += (v == 0);
	EXPECT_EQ (background, 9u);
}

// A ROI voxel stored as 0 -- the volume's lowest intensity, which the loader offsets every intensity
// by -- is a ROI voxel like any other: PyRadiomics-style binning puts it in bin 1 and MATLAB-style
// binning at level 1, and only the cells that are not the ROI's keep level 0. With no binning its
// level is its raw value, 0. What this discriminates: a binning that treats a stored 0 as background
// leaves the voxel at 0 under PyRadiomics-style binning, where the families read 0 as background.
void test_texture_binning_roi_cube_voxel_at_zero_mechanics()
{
	LR r;
	r.aabb.init_x (0);	r.aabb.update_x (2);
	r.aabb.init_y (0);	r.aabb.update_y (0);
	r.aabb.init_z (0);	r.aabb.update_z (0);
	r.raw_pixels_3D = { Pixel3 (0, 0, 0, 0), Pixel3 (2, 0, 0, 64) };	// x = 1 is background
	r.aux_min = 0;
	r.aux_max = 64;

	struct { int greydepth; PixIntens at_zero, at_max; } cases[] = {
		{ -4, 1, 4 },	// PyRadiomics-style: floor(4 (x - 0) / 64) + 1, the top clipped into bin 4
		{  4, 1, 4 },	// MATLAB-style: floor(4 x / 64 + 1), clipped to 1..4
		{  0, 0, 64 },	// no binning: the raw values
	};
	for (const auto& c : cases)
	{
		SCOPED_TRACE ("greydepth " + std::to_string (c.greydepth));
		SimpleCube<PixIntens> D;
		Nyxus::bin_roi_3d (D, r, c.greydepth);
		ASSERT_EQ (D.size(), 3u);
		EXPECT_EQ (D.zyx (0, 0, 0), c.at_zero);
		EXPECT_EQ (D.zyx (0, 0, 1), 0u) << "the background cell";
		EXPECT_EQ (D.zyx (0, 0, 2), c.at_max);
	}
}

// The refusal path: a voxel outside the box has no cell in the cube, and is refused rather than
// written past it
void test_texture_binning_roi_cube_refuses_voxel_outside_box_mechanics()
{
	LR r;
	r.aux_image_cube.allocate (3, 2, 2);
	r.aabb.init_x (10);	r.aabb.update_x (12);
	r.aabb.init_y (20);	r.aabb.update_y (21);
	r.aabb.init_z (5);	r.aabb.update_z (6);
	r.raw_pixels_3D = { Pixel3 (10, 20, 5, 1), Pixel3 (13, 20, 5, 9) };	// x = 13 is one past the box
	r.aux_min = 1;
	r.aux_max = 9;

	SimpleCube<PixIntens> D;
	EXPECT_THROW (Nyxus::bin_roi_3d (D, r, 4), std::out_of_range);
}

// Negative case: a range of nonzero width still bins by IBSI's fixed bin number,
// floor(n (x - min) / (max - min)) + 1, the top level clipped into bin n.
void test_texture_binning_nonzero_range_unchanged_mechanics()
{
	EXPECT_EQ (TextureFeature::to_grayscale_radiomix (1, 1, 8, 8), 1u);
	EXPECT_EQ (TextureFeature::to_grayscale_radiomix (4, 1, 8, 8), 4u);	// floor(8 * 3 / 7) + 1
	EXPECT_EQ (TextureFeature::to_grayscale_radiomix (8, 1, 8, 8), 8u);
}

// NGLDM's positive grey depth n puts intensity x of a ROI whose maximum is 'max' on level
// floor(n x / max), 0..n. At n = 100 over a maximum of 100 every level is on an edge, and 29, 57 and 58
// keep their own level; the maximum takes level n. The negative case is a maximum of 103, where no
// level but 0 and the maximum lies on an edge: 29 and 58 take floor(2900 / 103) = 28 and 56.
void test_texture_binning_ngldm_level_on_edge_mechanics()
{
	for (PixIntens x : { 29u, 57u, 58u, 100u })
		EXPECT_EQ (TextureFeature::ngldm_grey_level (x, 1, 100, 100, false), x) << x;
	EXPECT_EQ (TextureFeature::ngldm_grey_level (29, 1, 103, 100, false), 28u);
	EXPECT_EQ (TextureFeature::ngldm_grey_level (58, 1, 103, 100, false), 56u);
}

// MATLAB-style binning at n levels puts intensity x of a ROI whose maximum is 'max' on level
// floor(n x / max) + 1. Here x is on a level edge, n x being a multiple of max, and takes the level the
// edge opens, while the intensity just below it keeps the level below. What this discriminates: a level
// computed as floor((n / max) x + 1) in double lands each of these one level low. Every route a family
// bins by is held to it: one pixel, one ROI voxel, a 2D matrix and a 3D cube.
void test_texture_binning_matlab_level_on_edge_mechanics()
{
	struct { int n; PixIntens max, x, level; } cases[] = {
		{ 64, 196, 147, 49 },	// 64 * 147 / 196 = 48, at the default grey depth
		{ 64, 392, 343, 57 },	// 64 * 343 / 392 = 56
		{ 20, 154, 77, 11 },	// 20 * 77 / 154 = 10
	};
	for (const auto& c : cases)
	{
		SCOPED_TRACE ("n " + std::to_string (c.n) + " max " + std::to_string (c.max));
		const PixIntens x[] = { c.x, c.x - 1, 0, c.max }, want[] = { c.level, c.level - 1, 1, PixIntens(c.n) };

		ImageMatrix I2, D2;
		I2.allocate (2, 2);
		D2.allocate (2, 2);
		SimpleCube<PixIntens> I3, D3;
		I3.allocate (2, 2, 1);
		D3.allocate (2, 2, 1);
		for (size_t i = 0; i < 4; i++)
			I2.WriteablePixels()[i] = I3[i] = x[i];
		TextureFeature tf;
		tf.bin_intensities (D2.WriteablePixels(), I2.ReadablePixels(), 1, c.max, c.n);
		tf.bin_intensities_3d (D3, I3, 1, c.max, c.n);
		for (size_t i = 0; i < 4; i++)
		{
			EXPECT_EQ (TextureFeature::bin_pixel (x[i], 1, c.max, c.n), want[i]) << x[i];
			EXPECT_EQ (TextureFeature::bin_roi_voxel (x[i], 1, c.max, c.n), want[i]) << x[i];
			EXPECT_EQ (D2.ReadablePixels()[i], want[i]) << x[i];
			EXPECT_EQ (D3[i], want[i]) << x[i];
		}
	}
}

// Every exact inner edge of 2 to 256 MATLAB-style levels over ROI maxima of 1 to 1999, 1,429,220 of
// them, opens its level, and the intensity just below each edge stays below it.
void test_texture_binning_matlab_all_edges_mechanics()
{
	size_t n_edges = 0, n_wrong = 0;
	for (unsigned int mx = 1; mx < 2000; mx++)
		for (unsigned int n = 2; n <= 256; n++)
			for (unsigned int k = 1; k < n; k++)
			{
				if (k * mx % n)
					continue;
				const unsigned int x = k * mx / n;
				n_edges++;
				if (TextureFeature::bin_roi_voxel (x, 0, mx, (int) n) != k + 1
					|| TextureFeature::bin_roi_voxel (x - 1, 0, mx, (int) n) != n * (x - 1) / mx + 1)
					n_wrong++;
			}
	EXPECT_EQ (n_edges, 1429220u);
	EXPECT_EQ (n_wrong, 0u);
}

// The bounds: intensities between edges keep the level below, a ROI of zeros is level 1, and the
// widest 32-bit intensities and level count neither wrap nor pass the last level.
void test_texture_binning_matlab_level_bounds_mechanics()
{
	EXPECT_EQ (TextureFeature::bin_roi_voxel (146, 0, 196, 64), 48u);	// 64 * 146 / 196 = 47.67
	EXPECT_EQ (TextureFeature::bin_roi_voxel (148, 0, 196, 64), 49u);	// 64 * 148 / 196 = 48.33
	EXPECT_EQ (TextureFeature::bin_roi_voxel (0, 0, 0, 64), 1u);
	EXPECT_EQ (TextureFeature::bin_roi_voxel (UINT32_MAX, 0, UINT32_MAX, 64), 64u);
	EXPECT_EQ (TextureFeature::bin_roi_voxel (UINT32_MAX - 1, 0, UINT32_MAX, INT32_MAX), PixIntens(INT32_MAX));
}
