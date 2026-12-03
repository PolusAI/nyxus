#pragma once

#include <gtest/gtest.h>

#include "../src/nyx/featureset.h"         // Feature3D
#include "test_3d_glcm_common.h"           // D3_GLCM_feature, LR, Fsettings, make_3d_glcm_settings, run_3d_glcm_both_paths

// Every 3D GLCM value is 'noval': all 13 directions of a plain code, and the one value of an _AVE code.
static void assert_3d_glcm_all_noval (const std::vector<std::vector<double>>& fv, double noval)
{
    const std::vector<Nyxus::Feature3D> ave (D3_GLCM_feature::nonAngledFeatures);
    for (auto fc : D3_GLCM_feature::featureset)
    {
        SCOPED_TRACE ("3D feature code " + std::to_string ((int)fc));
        const auto& v = fv[(int)fc];
        if (std::find (ave.begin(), ave.end(), fc) != ave.end())
        {
            ASSERT_FALSE (v.empty());
            ASSERT_EQ (v[0], noval);
        }
        else
        {
            ASSERT_EQ (v.size(), 13u);
            for (double x : v)
                ASSERT_EQ (x, noval);
        }
    }
}

// A ROI of one grey level has no co-occurrence statistics, and every 3D GLCM feature reports the
// soft-NaN substitute there, as a 2D ROI does, under each of the three binning schemes and on both
// paths. The substitute is -999 so that it cannot be mistaken for a computed value.
void test_3d_glcm_constant_roi_reports_noval_mechanics()
{
    const double noval = -999.;
    const std::vector<PixIntens> cube (27, 7);   // 3 x 3 x 3, every voxel 7

    struct Binning { int greydepth; bool ibsi; };
    for (const Binning& b : { Binning {0, true}, Binning {64, false}, Binning {-20, false} })
    {
        SCOPED_TRACE ("grey depth " + std::to_string (b.greydepth) + (b.ibsi ? ", IBSI" : ""));
        std::vector<std::vector<double>> in_ram, ooc;
        run_3d_glcm_both_paths (cube, 3, 3, 3, make_3d_glcm_settings (b.greydepth, b.ibsi, noval),
            "glcm3d_constant_roi", in_ram, ooc);
        assert_3d_glcm_all_noval (in_ram, noval);
        assert_3d_glcm_all_noval (ooc, noval);
    }
}

// A ROI of two grey levels whose voxels are two apart has no voxel pair in any direction, so every
// direction reports the substitute and so does every _AVE code, the mean over no direction.
void test_3d_glcm_no_pairs_reports_noval_mechanics()
{
    const double noval = -999.;
    const std::vector<PixIntens> row { 2, 0, 5 };   // 3 x 1 x 1, the middle voxel is background

    std::vector<std::vector<double>> in_ram, ooc;
    run_3d_glcm_both_paths (row, 3, 1, 1, make_3d_glcm_settings (0, true, noval), "glcm3d_no_pairs", in_ram, ooc);
    assert_3d_glcm_all_noval (in_ram, noval);
    assert_3d_glcm_all_noval (ooc, noval);
}

// Every _AVE code equals its plain code's value in the one direction 'fv' has pairs in, 'only'.
static void assert_3d_glcm_ave_is_direction (const std::vector<std::vector<double>>& fv, size_t only, double noval)
{
    const auto& contrast = fv[(int)Nyxus::Feature3D::GLCM_CONTRAST];
    ASSERT_EQ (contrast.size(), 13u);
    for (size_t d = 0; d < 13; d++)
        if (d != only)
            ASSERT_EQ (contrast[d], noval) << "direction " << d;

    int n_checked = 0;
    for (const auto& [name, code] : Nyxus::UserFacing_3D_featureNames)
    {
        if (name.rfind ("3GLCM_", 0) != 0 || name.size() < 4 || name.compare (name.size() - 4, 4, "_AVE") != 0)
            continue;
        auto plain = Nyxus::UserFacing_3D_featureNames.find (name.substr (0, name.size() - 4));
        if (plain == Nyxus::UserFacing_3D_featureNames.end())
            continue;
        SCOPED_TRACE (name);
        const auto& per_direction = fv[(int)plain->second];
        ASSERT_EQ (per_direction.size(), 13u);
        EXPECT_DOUBLE_EQ (fv[(int)code][0], per_direction[only]);
        n_checked++;
    }
    ASSERT_EQ (n_checked, (int) D3_GLCM_feature::nonAngledFeatures.size());
}

// A ROI one voxel thick along y and z, levels 2 5 2 along x, has voxel pairs in the direction (1,0,0)
// only. The other twelve directions report the substitute and stay out of the average, so every _AVE
// code equals its value in that one direction, on both paths, not a mean taken with twelve
// substitutes in it. The substitute is -999 so that such a mean could not pass for that value.
void test_3d_glcm_ave_skips_directions_without_pairs_mechanics()
{
    const double noval = -999.;
    const std::vector<PixIntens> row { 2, 5, 2 };   // 3 x 1 x 1

    std::vector<std::vector<double>> in_ram, ooc;
    run_3d_glcm_both_paths (row, 3, 1, 1, make_3d_glcm_settings (0, true, noval), "glcm3d_one_direction", in_ram, ooc);

    // the direction with pairs is the one whose contrast is computed
    const auto& contrast = in_ram[(int)Nyxus::Feature3D::GLCM_CONTRAST];
    ASSERT_EQ (contrast.size(), 13u);
    const size_t only = std::find_if (contrast.begin(), contrast.end(), [=] (double c) { return c != noval; }) - contrast.begin();
    ASSERT_LT (only, 13u) << "no direction has pairs";

    { SCOPED_TRACE ("in RAM"); assert_3d_glcm_ave_is_direction (in_ram, only, noval); }
    { SCOPED_TRACE ("out of core"); assert_3d_glcm_ave_is_direction (ooc, only, noval); }
}

// The average the _AVE codes take counts a direction only when a flag says it has pairs: a value with
// no flag, past the end of the flags, stays out of the mean, and with no flags at all the mean is the
// substitute, as it is with no values at all. A full set of true flags is the control, the plain
// mean of every value.
void test_3d_glcm_ave_unflagged_direction_excluded_mechanics()
{
    const double noval = -999.;
    D3_GLCM_feature f;
    EXPECT_DOUBLE_EQ (f.calc_ave_populated ({1., 2., 3.}, {true, true, true}, noval), 2.);
    EXPECT_DOUBLE_EQ (f.calc_ave_populated ({1., 2., 3.}, {true, true}, noval), 1.5);
    EXPECT_DOUBLE_EQ (f.calc_ave_populated ({4., 5.}, {}, noval), noval);
    EXPECT_DOUBLE_EQ (f.calc_ave_populated ({}, {}, noval), noval);
}

// Information correlation 1 is undefined where both marginals of a direction hold one grey level
// (HX = HY = 0), and reports the soft-NaN substitute there rather than NaN. The ROI is two voxels of
// level 7 side by side in x and one voxel of level 3 two slices away, so the direction (1, 0, 0),
// the fifth of the 13, pairs only 7 with 7 while the ROI itself has two levels. The substitute is -999
// so that it cannot be mistaken for a computed value.
void test_3d_glcm_infomeas1_single_level_reports_noval_mechanics()
{
    LR r (1);
    r.slide_idx = -1;
    r.aabb.init_x (0); r.aabb.update_x (1);
    r.aabb.init_y (0); r.aabb.update_y (0);
    r.aabb.init_z (0); r.aabb.update_z (2);
    r.raw_pixels_3D.push_back (Pixel3 (0, 0, 0, 7));
    r.raw_pixels_3D.push_back (Pixel3 (1, 0, 0, 7));
    r.raw_pixels_3D.push_back (Pixel3 (0, 0, 2, 3));
    r.aux_min = 3;
    r.aux_max = 7;
    r.aux_area = 3;

    const double noval = -999.;
    Fsettings s;
    s.resize ((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::SOFTNAN].rval = noval;
    s[(int)NyxSetting::IBSI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = 64;
    s[(int)NyxSetting::GLCM_GREYDEPTH].ival = 64;
    s[(int)NyxSetting::GLCM_OFFSET].ival = 1;

    D3_GLCM_feature::symmetric_glcm = false;
    D3_GLCM_feature f;
    f.calculate (r, s);
    r.initialize_fvals();
    f.save_value (r.fvals);

    // the direction has pairs, so the value comes from the quotient's own guard
    const int x_dir = 4;
    ASSERT_GT (r.fvals[(int)Nyxus::Feature3D::GLCM_ASM][x_dir], 0.);
    ASSERT_EQ (r.fvals[(int)Nyxus::Feature3D::GLCM_INFOMEAS1][x_dir], noval);
}
