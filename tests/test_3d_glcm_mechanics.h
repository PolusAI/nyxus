#pragma once

#include <gtest/gtest.h>
#include <climits>

#include "../src/nyx/featureset.h"         // Feature3D
#include "test_3d_glcm_common.h"           // D3_GLCM_feature, LR, Fsettings, make_3d_glcm_settings, run_3d_glcm_both_paths
#include "../src/nyx/environment.h"       // Environment
#include "../src/nyx/features/glcm.h"     // GLCMFeature
#include "../src/nyx/features/3d_ooc_volume.h"   // OocPlanePair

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

// A ROI of one grey level is computed, not replaced by the substitute: each direction that has voxel
// pairs holds them all in one matrix cell, so ASM and IDM are 1, contrast is 0 and the joint average is
// the level. A cube has pairs in all 13 directions and a plane in the 4 in-plane ones, over which the
// _AVE codes average. Holds under each of the three binning schemes and on both paths. The substitute
// is -999 so that it cannot be mistaken for a computed value.
void test_3d_glcm_constant_roi_is_computed_mechanics()
{
    const double noval = -999.;

    struct Binning { int greydepth; bool ibsi; double level; };   // 'level' is what intensity 7 bins to
    struct Shape { int depth; int n_directions; };
    for (const Binning& b : { Binning {0, true, 7.}, Binning {64, false, 64.}, Binning {-20, false, 1.} })
        for (const Shape& shape : { Shape {3, 13}, Shape {1, 4} })
        {
            SCOPED_TRACE ("grey depth " + std::to_string (b.greydepth) + (b.ibsi ? ", IBSI" : "") + ", planes " + std::to_string (shape.depth));
            const std::vector<PixIntens> voxels (9 * shape.depth, 7);   // 3 x 3 x depth, every voxel 7
            std::vector<std::vector<double>> in_ram, ooc;
            ASSERT_NO_FATAL_FAILURE (run_3d_glcm_both_paths (voxels, 3, 3, shape.depth, make_3d_glcm_settings (b.greydepth, b.ibsi, noval),
                "glcm3d_constant_roi", in_ram, ooc));

            const std::vector<std::pair<std::string, double>> expected { {"ASM", 1.}, {"IDM", 1.}, {"CONTRAST", 0.}, {"JAVE", b.level} };
            for (const auto* fv : { &in_ram, &ooc })
                for (const auto& [name, value] : expected)
                {
                    SCOPED_TRACE (name + (fv == &in_ram ? ", in RAM" : ", out of core"));
                    const auto& v = (*fv)[(int)Nyxus::UserFacing_3D_featureNames.at ("3GLCM_" + name)];
                    ASSERT_EQ (v.size(), 13u);
                    EXPECT_EQ (std::count (v.begin(), v.end(), value), shape.n_directions);
                    EXPECT_EQ (std::count (v.begin(), v.end(), noval), 13 - shape.n_directions);
                    EXPECT_DOUBLE_EQ ((*fv)[(int)Nyxus::UserFacing_3D_featureNames.at ("3GLCM_" + name + "_AVE")][0], value);
                }
        }
}

// A ROI of two grey levels whose voxels are two apart has no voxel pair in any direction, so every
// direction reports the substitute and so does every _AVE code, the mean over no direction.
void test_3d_glcm_no_pairs_reports_noval_mechanics()
{
    const double noval = -999.;
    const std::vector<PixIntens> row { 2, 0, 5 };   // 3 x 1 x 1, the middle voxel is background

    std::vector<std::vector<double>> in_ram, ooc;
    ASSERT_NO_FATAL_FAILURE (run_3d_glcm_both_paths (row, 3, 1, 1, make_3d_glcm_settings (0, true, noval), "glcm3d_no_pairs", in_ram, ooc));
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
    ASSERT_NO_FATAL_FAILURE (run_3d_glcm_both_paths (row, 3, 1, 1, make_3d_glcm_settings (0, true, noval), "glcm3d_one_direction", in_ram, ooc));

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
// level 7 side by side in x and one voxel of level 3 two slices away, so the direction along x,
// the last of the 13, pairs only 7 with 7 while the ROI itself has two levels. The substitute is -999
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
    const int x_dir = 12;
    ASSERT_GT (r.fvals[(int)Nyxus::Feature3D::GLCM_ASM][x_dir], 0.);
    ASSERT_EQ (r.fvals[(int)Nyxus::Feature3D::GLCM_INFOMEAS1][x_dir], noval);
}

// A direction with voxel pairs and an undefined correlation (its matrix holds one grey level on a
// side) or information correlation 1 (one on both sides) enters the _AVE mean with the substitute; a direction without pairs
// stays out. PyRadiomics and MIRP also average a value of their own for such a direction and drop only
// empty ones. The ROI is one plane, two voxels of level 7 along x and levels 7, 3, 5 down y, so
// (1,0,0) pairs 7 with 7 only and (0,1,0) is defined. The substitute is -999 so that its share of the
// mean is unmistakable. Holds in RAM and out of core.
void test_3d_glcm_ave_keeps_undefined_directions_mechanics()
{
    const double noval = -999.;
    const std::vector<PixIntens> voxels { 7, 7,  3, 0,  7, 0,  5, 0 };   // 2 x 4 x 1

    std::vector<std::vector<double>> in_ram, ooc;
    ASSERT_NO_FATAL_FAILURE (run_3d_glcm_both_paths (voxels, 2, 4, 1, make_3d_glcm_settings (64, false, noval), "glcm3d_undefined_direction", in_ram, ooc));

    using F = Nyxus::Feature3D;
    const int x_dir = 12, y_dir = 10;    // (1,0,0) and (0,1,0) in the slot order of GLCM_NEIGHBORS_3D
    for (const auto* fv : { &in_ram, &ooc })
    {
        SCOPED_TRACE (fv == &in_ram ? "in RAM" : "out of core");
        const auto& contrast = (*fv)[(int)F::GLCM_CONTRAST];
        ASSERT_EQ (contrast.size(), 13u);
        for (const auto& [angled, ave] : { std::pair {F::GLCM_CORRELATION, F::GLCM_CORRELATION_AVE}, std::pair {F::GLCM_INFOMEAS1, F::GLCM_INFOMEAS1_AVE} })
        {
            SCOPED_TRACE ("feature code " + std::to_string ((int)angled));
            const auto& v = (*fv)[(int)angled];
            ASSERT_EQ (v.size(), 13u);
            ASSERT_EQ (v[x_dir], noval);
            ASSERT_NE (v[y_dir], noval);

            double sum = 0;
            int with_pairs = 0;
            for (int d = 0; d < 13; d++)
                if (contrast[d] != noval)
                {
                    sum += v[d];
                    with_pairs++;
                }
            ASSERT_LT (with_pairs, 13);
            EXPECT_DOUBLE_EQ ((*fv)[(int)ave][0], sum / with_pairs);
        }
    }
}

// The grey64 drift table of test_3d_glcm_regression.h tells a definition reading one marginal from one
// reading the other only while the box's marginals differ. Sum average is mu_x + mu_y and joint average
// is mu_x, so a direction where the first is not twice the second has marginals that differ. That holds
// in 12 directions. The fifth, (0,0,1), pairs slices that are rearrangements of one image, so its two
// marginals hold the same values.
void test_3d_glcm_asymmetric_fixture_grey64_mechanics()
{
    const auto fv = run_3d_glcm_asym (false, 0.);
    const auto& sum_average = fv[(int)Nyxus::Feature3D::GLCM_SUMAVERAGE];
    const auto& joint_average = fv[(int)Nyxus::Feature3D::GLCM_JAVE];
    ASSERT_EQ (sum_average.size(), 13u);
    ASSERT_EQ (joint_average.size(), 13u);

    const int z_dir = 4;    // (0,0,1) in the slot order of GLCM_NEIGHBORS_3D
    for (int k = 0; k < 13; k++)
        if (k != z_dir)
            EXPECT_GT (std::abs (sum_average[k] - 2. * joint_average[k]), 1e-6) << "direction " << k;
    EXPECT_NEAR (sum_average[z_dir], 2. * joint_average[z_dir], 1e-9);
}

// Slot k of a per-direction value is the line of DIRECTIONS_3D[k], on both paths: on the volume of
// lines along that direction the co-occurrence contrast is 0 in slot k only. 3D GLRLM's mechanics
// hold the same of its own slot k, so a slot number is one line in both families
void test_3d_glcm_direction_slots_mechanics()
{
    const int side = 4;
    const Fsettings s = make_3d_glcm_settings (0, true, -999.);
    for (int k = 0; k < N_DIRECTIONS_3D; k++)
    {
        SCOPED_TRACE ("direction slot " + std::to_string (k));
        std::vector<std::vector<double>> in_ram, ooc;
        ASSERT_NO_FATAL_FAILURE (run_3d_glcm_both_paths (make_3d_lines_volume (side, DIRECTIONS_3D[k]), side, side, side, s, "glcm3d_direction", in_ram, ooc));
        for (const auto* fv : { &in_ram, &ooc })
        {
            const auto& contrast = (*fv)[(int)Nyxus::Feature3D::GLCM_CONTRAST];
            ASSERT_EQ (contrast.size(), (size_t)N_DIRECTIONS_3D);
            for (int j = 0; j < N_DIRECTIONS_3D; j++)
                if (j == k)
                    EXPECT_EQ (contrast[j], 0.) << "slot " << j;
                else
                    EXPECT_GT (contrast[j], 0.) << "slot " << j;
        }
    }
}

// The GLCM_OFFSET setting is the distance, in voxels along each axis of a direction, between the two
// voxels of a pair. In IBSI mode a level is the voxel's intensity, so each direction's contrast is the
// mean squared intensity difference over the pairs that distance apart, counted here independently of
// the co-occurrence matrix. Holds in RAM and out of core. A distance of the ROI's extent or more pairs
// nothing, INT_MAX included.
void test_3d_glcm_offset_sets_pair_distance_mechanics()
{
    const double noval = -999.;
    const int w = 5, h = 4, d = 4;
    std::vector<PixIntens> voxels;
    for (int z = 0; z < d; z++)
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                voxels.push_back (1 + (x * x + 3 * y + 5 * z + x * y * z) % 11);

    // 4 is the height and the depth, so only the direction along x has pairs there
    for (int offset : { 1, 2, 3, 4 })
    {
        SCOPED_TRACE ("offset " + std::to_string (offset));
        Fsettings s = make_3d_glcm_settings (0, true, noval);
        s[(int)NyxSetting::GLCM_OFFSET].ival = offset;
        std::vector<std::vector<double>> in_ram, ooc;
        ASSERT_NO_FATAL_FAILURE (run_3d_glcm_both_paths (voxels, w, h, d, s, "glcm3d_offset", in_ram, ooc));

        for (int k = 0; k < N_DIRECTIONS_3D; k++)
        {
            SCOPED_TRACE ("direction slot " + std::to_string (k));
            const AngleShift& a = DIRECTIONS_3D[k];
            double sum = 0;
            int n = 0;
            for (int z = 0; z < d; z++)
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        const int x2 = x + offset * a.dx, y2 = y + offset * a.dy, z2 = z + offset * a.dz;
                        if (x2 < 0 || x2 >= w || y2 < 0 || y2 >= h || z2 < 0 || z2 >= d)
                            continue;
                        const double diff = double (voxels[(z * h + y) * w + x]) - double (voxels[(z2 * h + y2) * w + x2]);
                        sum += diff * diff;
                        n++;
                    }
            // a direction leaving the box along an axis no longer than the distance has no pairs
            const bool fits = (a.dx == 0 || offset < w) && (a.dy == 0 || offset < h) && (a.dz == 0 || offset < d);
            ASSERT_EQ (n > 0, fits);
            const double expected = n > 0 ? sum / n : noval;
            EXPECT_NEAR (in_ram[(int)Nyxus::Feature3D::GLCM_CONTRAST][k], expected, 1e-9);
            EXPECT_NEAR (ooc[(int)Nyxus::Feature3D::GLCM_CONTRAST][k], expected, 1e-9);
        }
    }

    Fsettings s = make_3d_glcm_settings (0, true, noval);
    s[(int)NyxSetting::GLCM_OFFSET].ival = INT_MAX;
    std::vector<std::vector<double>> in_ram, ooc;
    ASSERT_NO_FATAL_FAILURE (run_3d_glcm_both_paths (voxels, w, h, d, s, "glcm3d_offset_past_extent", in_ram, ooc));
    assert_3d_glcm_all_noval (in_ram, noval);
    assert_3d_glcm_all_noval (ooc, noval);
}

// A ROI that needs more than 46340 grey levels has no co-occurrence matrix: every direction and every
// _AVE code report the substitute, and stderr names the ROI. That holds for an integer level of IBSI
// mode, one past the int range included, and for a MATLAB-style grey depth, in RAM and out of core.
void test_3d_glcm_too_many_levels_refused_mechanics()
{
    const double noval = -999.;
    struct Case { PixIntens high; int greydepth; bool ibsi; };
    for (const Case& c : { Case {46341, 0, true}, Case {4294967295u, 0, true}, Case {9, 46341, false} })
    {
        SCOPED_TRACE ("intensity " + std::to_string (c.high) + ", grey depth " + std::to_string (c.greydepth));
        const std::vector<PixIntens> row { 1, c.high, 1 };
        std::vector<std::vector<double>> in_ram, ooc;
        testing::internal::CaptureStderr();
        run_3d_glcm_both_paths (row, 3, 1, 1, make_3d_glcm_settings (c.greydepth, c.ibsi, noval), "glcm3d_too_many_levels", in_ram, ooc);
        const std::string err = testing::internal::GetCapturedStderr();
        ASSERT_FALSE (testing::Test::HasFatalFailure());
        EXPECT_NE (err.find ("Error: ROI 1: 3D GLCM features not calculated"), std::string::npos) << err;
        EXPECT_NE (err.find ("exceeds the limit of 46340"), std::string::npos) << err;
        assert_3d_glcm_all_noval (in_ram, noval);
        assert_3d_glcm_all_noval (ooc, noval);
    }
}

// The out-of-core pass holds at most the two planes a pair spans, whatever the distance, and they are
// planes 'lz' and 'lz - offset' of the volume
void test_3d_glcm_ooc_plane_pair_mechanics()
{
    const int depth = 6;
    std::vector<PixIntens> column;
    for (int z = 0; z < depth; z++)
        column.push_back (10 + z);
    LR r (1);
    ASSERT_NO_FATAL_FAILURE (make_3d_roi_both_clouds (r, column, 1, 1, depth, "glcm3d_plane_pair"));
    const auto as_is = [] (PixIntens v) { return v; };

    for (int offset : { 1, 2, 4, 6, 9 })
    {
        SCOPED_TRACE ("offset " + std::to_string (offset));
        Nyxus::OocPlanePair planes (r, as_is, 0, offset);
        for (int lz = 0; lz < depth; lz++)
        {
            const std::vector<PixIntens>& current = planes.near_plane (lz);
            const std::vector<PixIntens>* behind = planes.far_plane (lz);
            EXPECT_EQ (current, std::vector<PixIntens> { PixIntens (10 + lz) });
            ASSERT_EQ (behind != nullptr, lz >= offset);
            if (behind)
                EXPECT_EQ (*behind, std::vector<PixIntens> { PixIntens (10 + lz - offset) });
            EXPECT_LE (planes.resident_planes(), 2u);
        }
    }
    r.raw_voxels_NT.clear();
}

// The refusal is the ROI's own: the same feature object, as the out-of-core pass reuses it, computes
// the next ROI as a fresh one does.
void test_3d_glcm_refused_roi_leaves_next_roi_mechanics()
{
    const Fsettings s = make_3d_glcm_settings (0, true, -999.);
    LR big (1), next (2);
    ASSERT_NO_FATAL_FAILURE (make_3d_roi_both_clouds (big, { 1, 46341, 1 }, 3, 1, 1, "glcm3d_refused_first"));
    ASSERT_NO_FATAL_FAILURE (make_3d_roi_both_clouds (next, { 2, 5, 2 }, 3, 1, 1, "glcm3d_refused_next"));

    D3_GLCM_feature reused, fresh;
    ImageLoader dummy;
    testing::internal::CaptureStderr();
    reused.osized_calculate (big, s, dummy);
    testing::internal::GetCapturedStderr();

    auto values = [&] (D3_GLCM_feature& f)
    {
        f.osized_calculate (next, s, dummy);
        next.fvals.clear();
        next.initialize_fvals();
        f.save_value (next.fvals);
        return next.fvals;
    };
    const auto after_refusal = values (reused), expected = values (fresh);
    for (auto fc : D3_GLCM_feature::featureset)
        EXPECT_EQ (after_refusal[(int)fc], expected[(int)fc]) << "3D feature code " << (int)fc;
    big.raw_voxels_NT.clear();
    next.raw_voxels_NT.clear();
}

// --glcmOff and the 3glcm/offset metaparameter set the distance the 3D GLCM calculations read: the
// command-line value reaches the settings, and the family's own metaparameter overrides it. 3glcm/numang
// takes 13 alone.
void test_3d_glcm_offset_options_reach_settings_mechanics()
{
    Environment e;
    e.glcmOptions.rawOffs = "3";
    ASSERT_TRUE (e.glcmOptions.parse_input());
    e.compile_feature_settings();
    const Fsettings& s3 = e.get_feature_settings (typeid(D3_GLCM_feature));
    EXPECT_EQ (STNGS_GLCM_OFFSET(s3), 3);

    ASSERT_FALSE (e.set_metaparam ("3glcm/offset=2").has_value());
    EXPECT_EQ (STNGS_GLCM_OFFSET(s3), 2);

    ASSERT_FALSE (e.set_metaparam ("3glcm/numang=13").has_value());
    for (const char* refused : { "3glcm/offset=0", "3glcm/offset=-2", "3glcm/offset=2147483648", "3glcm/numang=4", "3glcm/numang=14", "3glcm/numang=4294967309" })
        EXPECT_TRUE (e.set_metaparam (refused).has_value()) << refused;
    EXPECT_EQ (STNGS_GLCM_OFFSET(s3), 2);
    EXPECT_EQ (STNGS_GLCM_NUMANG(s3), 13);
}
