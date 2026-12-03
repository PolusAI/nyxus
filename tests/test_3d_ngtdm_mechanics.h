#pragma once

// Mechanics of the 3D NGTDM family: the settings a run reaches the feature with, rather than the
// values it computes. Claims no oracle (SPEC 2).

// gtest, <cmath> for std::isfinite and std::abs, <algorithm>, <string> for to_string, the phantom,
// the mock workflow and the Environment graph all arrive with the common header. <utility> is for
// the 2D/3D feature-code pairs, and ngtdm.h for the 2D family the one-plane comparison runs.
#include <utility>

#include "../src/nyx/features/ngtdm.h"   // NGTDMFeature
#include "test_3d_ngtdm_common.h"  // gtest, <algorithm>, <cmath>, <string>, the phantom, extract_3d_ngtdm, the edge volumes

// NGTDM_RADIUS is the Chebyshev radius of the neighbourhood a voxel's dependency is measured over,
// and the family is undefined at 0: gather_zones() then visits only the centre voxel, skips it, and
// no voxel is recorded as having a neighbour, so the matrix stays empty and every feature is reported
// as the soft-NaN value. This asserts that a run which calls no set_metaparam("3ngtdm/radius=...") reaches the
// feature at exactly 1, which is the same guarantee compile_feature_settings() already gives
// GLCM_OFFSET a few lines up, for the identical reason.
//
// The radius is pinned rather than bounded below. Every radius from 1 up is finite, so a >= 1 check
// would pass on a default that had drifted to 2 -- a different neighbourhood, and different values
// for all five features, which is what ngtdm3d.pyradiomics_binwidth1_r2 measures.
void test_3d_ngtdm_default_radius_mechanics()
{
	Environment e;
	e.compile_feature_settings();
	ASSERT_EQ (STNGS_NGTDM_RADIUS (e.fsett_D3_NGTDM), 1);

	auto [ipath, mpath, label] = get_3d_compat_ngtdm_phantom();
	std::vector<std::vector<double>> fvals;
	SimpleCube<PixIntens> cube;
	ASSERT_NO_FATAL_FAILURE(extract_3d_ngtdm (fvals, cube, ipath, mpath, label, e.fsett_D3_NGTDM));

	for (auto fc : D3_NGTDM_feature::featureset)
	{
		SCOPED_TRACE ("3D feature code " + std::to_string ((int)fc));
		ASSERT_TRUE (std::isfinite (fvals[(int)fc][0]));
	}
}

// A ROI none of whose voxels has a ROI neighbour has an empty NGTDM, and the family reports every
// feature as the soft-NaN value rather than a number. This is the IBSI convention, which MIRP follows
// as well (it reports NaN for the same ROI): a voxel with no ROI neighbour is in no matrix row and
// counts towards none of n_i, Nvp or Ngp. PyRadiomics instead keeps such a voxel as a row with
// s_i = 0, so any ROI holding one -- not only one made of nothing else -- differs from PyRadiomics on
// all five features; test_3d_ngtdm_mirp.h holds a ROI that mixes the two kinds of voxel to MIRP.
//
// Label 58 of the ball phantom is two voxels at
// opposite corners of a 9x9x9 box, at two different levels, so it gets past the single-level check
// and reaches the neighbourhood scan; its bounding box is the whole volume, and every cell of it but
// those two is background. A neighbourhood that counted background cells would find neighbours for
// both voxels -- and for the background cells themselves, if those were taken for centres -- and
// hand back five finite values.
//
// The sentinel is a value no NGTDM feature of a real ROI takes, so equality with it is the refusal
// path having run, not a feature that happened to come out at the default soft-NaN of 0.
void test_3d_ngtdm_isolated_voxels_mechanics()
{
	const double sentinel = -12345.0;
	auto [ipath, mpath, label, isolated_label] = get_3d_ngtdm_ball_phantom();
	Fsettings s = make_ngtdm3d_settings (100/*greydepth*/, 0/*no ngtdm binning*/, 1/*radius*/);
	s[(int)NyxSetting::SOFTNAN].rval = sentinel;

	std::vector<std::vector<double>> fvals;
	SimpleCube<PixIntens> cube;
	Ngtdm3dMatrix m;
	ASSERT_NO_FATAL_FAILURE(extract_3d_ngtdm (fvals, cube, ipath, mpath, isolated_label, s, &m));
	ASSERT_EQ (cube.size(), size_t(9 * 9 * 9));
	ASSERT_EQ (m.I.size(), size_t(2));		// the two levels of its two voxels, nothing from the background

	for (auto fc : D3_NGTDM_feature::featureset)
	{
		SCOPED_TRACE ("3D feature code " + std::to_string ((int)fc));
		ASSERT_EQ (fvals[(int)fc][0], sentinel);
	}

	// At radius 8 the two corners are within reach of each other, so the same ROI has a matrix and
	// five values -- the sentinel above came from the empty matrix, not from the ROI being refused for
	// being two voxels.
	s[(int)NyxSetting::NGTDM_RADIUS].ival = 8;
	ASSERT_NO_FATAL_FAILURE(extract_3d_ngtdm (fvals, cube, ipath, mpath, isolated_label, s));
	for (auto fc : D3_NGTDM_feature::featureset)
	{
		SCOPED_TRACE ("radius 8, 3D feature code " + std::to_string ((int)fc));
		ASSERT_NE (fvals[(int)fc][0], sentinel);
	}
}

// The same empty matrix through osized_calculate(), which streams the ROI from its disk-backed voxel
// cloud. The ROI is label 58's layout -- two voxels at opposite corners of a 9x9x9 box, levels 1 and
// 3 -- built straight into the cloud, so the out-of-core pass runs without a ROI large enough to be
// sent there by a featurisation. Through the Python API the soft-NaN value cannot be told from a NaN,
// since the output stage writes any non-finite value as the soft-NaN value, so this is where the
// out-of-core empty-matrix return is observed. At radius 8 the corners reach each other and the same
// pass gives five values, equal to calculate()'s on the same ROI.
void test_3d_ngtdm_ooc_empty_matrix_mechanics()
{
	const double sentinel = -12345.0;
	const int n = 9;

	LR r (1);
	r.aabb.init_x (0); r.aabb.update_x (n - 1);
	r.aabb.init_y (0); r.aabb.update_y (n - 1);
	r.aabb.init_z (0); r.aabb.update_z (n - 1);
	r.raw_voxels_NT.init (r.label, "ngtdm3d_ooc_empty_matrix");
	for (int z = 0; z < n; z++)
	{
		r.raw_voxels_NT.begin_slab (z);
		if (z == 0 || z == n - 1)
		{
			Pixel3 p (z, z, z, (PixIntens) (z == 0 ? 1 : 3));
			r.raw_pixels_3D.push_back (p);
			r.raw_voxels_NT.add_voxel (p);
		}
	}
	r.aux_min = 1;
	r.aux_max = 3;
	r.aux_area = 2;
	r.aux_image_cube.calculate_from_pixelcloud (r.raw_pixels_3D, r.aabb);

	Fsettings s = make_ngtdm3d_settings (100/*greydepth*/, 0/*no ngtdm binning*/, 1/*radius*/);
	s[(int)NyxSetting::SOFTNAN].rval = sentinel;

	auto run = [&r, &s](bool ooc) -> std::vector<std::vector<double>>
	{
		D3_NGTDM_feature f;
		r.initialize_fvals();
		if (ooc)
		{
			ImageLoader dummy;	// osized_calculate reads the cloud, not the loader
			f.osized_calculate (r, s, dummy);
		}
		else
			f.calculate (r, s);
		f.save_value (r.fvals);
		return r.fvals;
	};

	auto ooc = run (true);
	for (auto fc : D3_NGTDM_feature::featureset)
	{
		SCOPED_TRACE ("radius 1, 3D feature code " + std::to_string ((int)fc));
		EXPECT_EQ (ooc[(int)fc][0], sentinel);
	}

	s[(int)NyxSetting::NGTDM_RADIUS].ival = 8;
	ooc = run (true);
	auto in_ram = run (false);
	r.raw_voxels_NT.clear();
	for (auto fc : D3_NGTDM_feature::featureset)
	{
		SCOPED_TRACE ("radius 8, 3D feature code " + std::to_string ((int)fc));
		EXPECT_TRUE (std::isfinite (ooc[(int)fc][0]));
		EXPECT_NE (ooc[(int)fc][0], sentinel);
		EXPECT_DOUBLE_EQ (ooc[(int)fc][0], in_ram[(int)fc][0]);
	}
}

// A ROI of one grey level reaches the formulas in every binning mode, in RAM and out of core, and gets
// IBSI's values: coarseness 10^6, the other four 0. ngtdm3d.mirp_edges and ngtdm3d.pyradiomics_edges
// pin those values for the constant volume with no binning and in IBSI mode; this checks that the
// default MATLAB-style bins and PyRadiomics-style bins do not stop it before them.
void test_3d_ngtdm_single_level_every_binning_mechanics()
{
	const double sentinel = -12345.0;
	for (int greydepth : { 64, -8 })
		for (bool ooc : { false, true })
		{
			Fsettings s = make_ngtdm3d_settings (100/*greydepth*/, greydepth, 1/*radius*/);
			s[(int)NyxSetting::SOFTNAN].rval = sentinel;
			const auto fvals = ngtdm_3d_edge_roi_values (ngtdm_3d_edge_roi_constant, 0, s, ooc);
			SCOPED_TRACE ("greydepth " + std::to_string (greydepth) + (ooc ? " ooc" : " ram"));
			ASSERT_EQ (fvals[(int)Nyxus::Feature3D::NGTDM_COARSENESS][0], 1e6);
			ASSERT_EQ (fvals[(int)Nyxus::Feature3D::NGTDM_CONTRAST][0], 0.0);
			ASSERT_EQ (fvals[(int)Nyxus::Feature3D::NGTDM_BUSYNESS][0], 0.0);
			ASSERT_EQ (fvals[(int)Nyxus::Feature3D::NGTDM_COMPLEXITY][0], 0.0);
			ASSERT_EQ (fvals[(int)Nyxus::Feature3D::NGTDM_STRENGTH][0], 0.0);
		}
}

// Busyness is 0 where every i p_i is equal, decided on the integer products i n_i; in double the
// products can round apart and the quotient reach about 10^16 (test_2d_ngtdm_busyness_equal_products_
// mechanics drives the shared formula directly). One plane "111" over "115" has levels 1 and 5 at
// counts 5 and 1 and busyness 0; "111" over "1.5" has counts 4 and 1 and busyness 8 (sum p_i s_i =
// 3.2 over a denominator of 0.4). At radius 1 a single plane's 26-neighbourhood is the
// 8-neighbourhood, so these are the 2D values, here with no binning and in IBSI mode, at the ROI's own
// levels and raised by 9, through calculate() and osized_calculate().
void test_3d_ngtdm_busyness_equal_products_mechanics()
{
	for (const auto& c : ngtdm_3d_edge_configs())
	{
		SCOPED_TRACE ("busyness_equal_products " + c.name);
		const auto equal = ngtdm_3d_edge_roi_values ({ { "111", "115" } }, c.offset, c.s, c.out_of_core);
		ASSERT_EQ (equal[(int)Nyxus::Feature3D::NGTDM_BUSYNESS][0], 0.0);
		const auto apart = ngtdm_3d_edge_roi_values ({ { "111", "1.5" } }, c.offset, c.s, c.out_of_core);
		ASSERT_NEAR (apart[(int)Nyxus::Feature3D::NGTDM_BUSYNESS][0], 8.0, 1e-12);
	}
}

// The 2D family (ngtdm.cpp) and this one (3d_ngtdm.cpp) build their matrices in separate code. On a
// single plane at radius 1 the 26-neighbourhood holds the same voxels as the 8-neighbourhood, so the
// two must give the same five values, in IBSI mode and with no binning, at the ROI's own intensities
// and raised by 9. The planes are the edge volumes that have one, and plane 0 of the shape volume.
void test_3d_ngtdm_matches_2d_on_one_plane_mechanics()
{
	const std::vector<std::string> planes[] =
	{
		ngtdm_3d_edge_roi_shape[0],
		ngtdm_3d_edge_roi_single_active_level[0],
		ngtdm_3d_edge_roi_equal_weighted_levels[0]
	};
	const std::pair<Nyxus::Feature2D, Nyxus::Feature3D> codes[] =
	{
		{ Nyxus::Feature2D::NGTDM_COARSENESS, Nyxus::Feature3D::NGTDM_COARSENESS },
		{ Nyxus::Feature2D::NGTDM_CONTRAST, Nyxus::Feature3D::NGTDM_CONTRAST },
		{ Nyxus::Feature2D::NGTDM_BUSYNESS, Nyxus::Feature3D::NGTDM_BUSYNESS },
		{ Nyxus::Feature2D::NGTDM_COMPLEXITY, Nyxus::Feature3D::NGTDM_COMPLEXITY },
		{ Nyxus::Feature2D::NGTDM_STRENGTH, Nyxus::Feature3D::NGTDM_STRENGTH }
	};

	for (const auto& rows : planes)
		for (bool ibsi : { false, true })
			for (unsigned int offset : { 0u, 9u })
			{
				// 2D: the plane as a masked ROI, background at 0
				std::vector<NyxusPixel> intensity, mask;
				for (size_t y = 0; y < rows.size(); y++)
					for (size_t x = 0; x < rows[y].size(); x++)
					{
						const bool in_roi = rows[y][x] != '.';
						intensity.push_back (NyxusPixel {x, y, in_roi ? (unsigned int) (rows[y][x] - '0') + offset : 0u});
						mask.push_back (NyxusPixel {x, y, in_roi ? 1u : 0u});
					}
				Fsettings s2 = make_ngtdm3d_settings (0/*greydepth*/, 0, 1);
				s2[(int)NyxSetting::IBSI].bval = ibsi;
				const int saved_n_levels = NGTDMFeature::n_levels;
				NGTDMFeature::n_levels = 0;
				LR r2;
				Nyxus::load_masked_test_roi_data (r2, intensity.data(), mask.data(), intensity.size());
				NGTDMFeature f2;
				f2.calculate (r2, s2);
				r2.initialize_fvals();
				f2.save_value (r2.fvals);
				NGTDMFeature::n_levels = saved_n_levels;

				// 3D: the same plane as a one-plane volume
				Fsettings s3 = make_ngtdm3d_settings (100/*greydepth*/, 0/*no ngtdm binning*/, 1/*radius*/);
				s3[(int)NyxSetting::IBSI].bval = ibsi;
				const auto f3 = ngtdm_3d_edge_roi_values ({ rows }, offset, s3, false);

				for (const auto& c : codes)
				{
					SCOPED_TRACE (rows[0] + (ibsi ? " ibsi" : " greydepth0") + " +" + std::to_string (offset)
						+ " feature " + std::to_string ((int)c.second));
					ASSERT_NEAR (r2.fvals[(int)c.first][0], f3[(int)c.second][0], 1e-12 * (std::max) (1.0, std::abs (f3[(int)c.second][0])));
				}
			}
}
