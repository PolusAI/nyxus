#pragma once

#include <gtest/gtest.h>
#include <algorithm>
#include <climits>
#include <map>
#include <set>
#include <typeinfo>
#include <utility>

#include "../src/nyx/environment.h"
#include "../src/nyx/feature_settings.h"
#include "../src/nyx/features/glcm.h"
#include "test_2d_glcm_common.h"	// the dense phantom and its settings, load_masked_test_roi_data

// The production path (CLI and Python featurize) builds GLCM settings via
// Environment::compile_feature_settings(), which must initialise the GLCM-specific settings
// (GLCM_OFFSET / GLCM_GREYDEPTH / GLCM_NUMANG) and not just the COMMON ones. A zero GLCM_OFFSET
// makes the co-occurrence shift dx = dy = 0, so every pixel co-occurs with itself -> a purely
// diagonal matrix -> CONTRAST = 0 and CORRELATION = 1 for any image. The oracle tests cannot catch
// that because they set GLCM_OFFSET = 1 explicitly; this one exercises the real default.
inline void test_2d_glcm_bug_offset_default_is_one_mechanics()
{
    Environment e;
    e.set_coarse_gray_depth(64);
    e.compile_feature_settings();

    const Fsettings& s = e.get_feature_settings(typeid(GLCMFeature));

    // co-occurrence distance must default to 1 (IBSI delta = 1), NOT 0
    ASSERT_EQ(STNGS_GLCM_OFFSET(s), 1);
    // the GLCM-specific grey depth and angle count must be initialised, not left at 0
    ASSERT_GT(STNGS_GLCM_GREYDEPTH(s), 0);
    ASSERT_GT(STNGS_GLCM_NUMANG(s), 0);
}

// 2D GLCM bins at its own grey depth, GLCM_GREYDEPTH -- what glcm/greydepth sets -- and not at the
// common GREYDEPTH the other 2D families read. Measured on the dense phantom's eight levels with
// MATLAB binning, where 4 levels merge them and 64 keep them apart: a run at GLCM_GREYDEPTH=4 under a
// common depth of 64 has to equal the run with both at 4, value for value on every feature and
// angle, and differ from the run with both at 64.
static std::vector<std::vector<double>> run_2d_glcm_dense (int greydepth, int glcm_greydepth)
{
    std::vector<NyxusPixel> intensity, mask;
    make_2d_glcm_dense_phantom (intensity, mask);

    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::IBSI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = greydepth;
    s[(int)NyxSetting::GLCM_GREYDEPTH].ival = glcm_greydepth;

    LR roidata;
    GLCMFeature f;
    GLCMFeature::angles = {0, 45, 90, 135};
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    f.calculate (roidata, s);
    roidata.initialize_fvals();
    f.save_value (roidata.fvals);
    return roidata.fvals;
}

inline void test_2d_glcm_own_greydepth_bins_the_matrix_mechanics()
{
    const auto own = run_2d_glcm_dense (64, 4),
        both4 = run_2d_glcm_dense (4, 4),
        both64 = run_2d_glcm_dense (64, 64);

    bool any_differs = false;
    for (auto fc : GLCMFeature::featureset)
    {
        SCOPED_TRACE ("2D feature code " + std::to_string ((int)fc));
        const auto& a = own[(int)fc];
        ASSERT_EQ (a, both4[(int)fc]);
        any_differs = any_differs || a != both64[(int)fc];
    }
    ASSERT_TRUE (any_differs);
}

// Runs 2D GLCM through extract(), the entry point the trivial-ROI pass calls, which is calculate()
// followed by save_value(), on a w x h ROI that fills its frame, at the default grey depth and the
// given soft-NaN substitute.
template <class Inten>
static std::vector<std::vector<double>> run_2d_glcm_extract (unsigned int w, unsigned int h, Inten inten, double softnan)
{
    std::vector<NyxusPixel> intensity, mask;
    for (unsigned int y = 0; y < h; y++)
        for (unsigned int x = 0; x < w; x++)
        {
            intensity.push_back (NyxusPixel {x, y, (unsigned int) inten (x, y)});
            mask.push_back (NyxusPixel {x, y, 1u});
        }

    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::IBSI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = 64;
    s[(int)NyxSetting::GLCM_GREYDEPTH].ival = 64;
    s[(int)NyxSetting::SOFTNAN].rval = softnan;

    LR roidata;
    GLCMFeature::symmetric_glcm = false;
    GLCMFeature::angles = {0, 45, 90, 135};
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.initialize_fvals();
    GLCMFeature::extract (roidata, s);
    return roidata.fvals;
}

// A ROI of one grey level has no co-occurrence statistics, and every GLCM feature reports the soft-NaN
// substitute (--noval) there: one value per angle for an angled feature, one for an _AVE feature. The
// substitute is -999 so that it cannot be mistaken for a computed 0.
inline void test_2d_glcm_constant_roi_reports_noval_mechanics()
{
    const double noval = -999.;
    const auto fv = run_2d_glcm_extract (4, 4, [](unsigned int, unsigned int) { return 7; }, noval);

    const std::vector<Nyxus::Feature2D> non_angled (GLCMFeature::nonAngledFeatures);
    for (auto fc : GLCMFeature::featureset)
    {
        SCOPED_TRACE ("2D feature code " + std::to_string ((int)fc));
        const bool ave = std::find (non_angled.begin(), non_angled.end(), fc) != non_angled.end();
        const auto& v = fv[(int)fc];
        if (ave)
            ASSERT_FALSE (v.empty());
        else
            ASSERT_EQ (v.size(), GLCMFeature::angles.size());
        for (double x : v)
            ASSERT_EQ (x, noval);
        if (ave)
            ASSERT_EQ (v[0], noval);
    }
}

// A ROI of two grey levels whose pixels are two apart has no pixel pair at any angle, so every angle
// reports the substitute and so does every _AVE feature, the mean over no angle.
inline void test_2d_glcm_no_pairs_reports_noval_mechanics()
{
    const double noval = -999.;
    std::vector<NyxusPixel> intensity, mask;
    for (unsigned int x = 0; x < 3; x++)
    {
        const bool in_roi = x != 1;
        intensity.push_back (NyxusPixel {x, 0, in_roi ? (x == 0 ? 2u : 5u) : 0u});
        mask.push_back (NyxusPixel {x, 0, in_roi ? 1u : 0u});
    }

    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::SOFTNAN].rval = noval;

    // the angle set is a static; restore it however this test exits
    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };
    GLCMFeature::angles = {0, 45, 90, 135};
    LR roidata;
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.initialize_fvals();
    GLCMFeature::extract (roidata, s);

    const std::vector<Nyxus::Feature2D> non_angled (GLCMFeature::nonAngledFeatures);
    for (auto fc : GLCMFeature::featureset)
    {
        SCOPED_TRACE ("2D feature code " + std::to_string ((int)fc));
        const auto& v = roidata.fvals[(int)fc];
        if (std::find (non_angled.begin(), non_angled.end(), fc) != non_angled.end())
        {
            ASSERT_FALSE (v.empty());
            ASSERT_EQ (v[0], noval);
        }
        else
        {
            ASSERT_EQ (v.size(), GLCMFeature::angles.size());
            for (double x : v)
                ASSERT_EQ (x, noval);
        }
    }
}

// A ROI one pixel tall, levels 2 5 2 along a row, has pixel pairs at 0 degrees only. The other three
// angles report the substitute and stay out of the average, so every _AVE feature equals its 0-degree
// value, not a mean taken with three substitutes in it. The substitute is -999 so that such a mean
// could not pass for the 0-degree value.
inline void test_2d_glcm_ave_skips_angles_without_pairs_mechanics()
{
    const double noval = -999.;
    const PixIntens levels[] = {2, 5, 2};
    std::vector<NyxusPixel> intensity, mask;
    for (unsigned int x = 0; x < 3; x++)
    {
        intensity.push_back (NyxusPixel {x, 0, levels[x]});
        mask.push_back (NyxusPixel {x, 0, 1u});
    }

    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::SOFTNAN].rval = noval;

    // the angle set is a static; restore it however this test exits
    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };
    GLCMFeature::angles = {0, 45, 90, 135};
    LR roidata;
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.initialize_fvals();
    GLCMFeature::extract (roidata, s);

    // only 0 degrees has pairs: a two-level row has contrast there and the substitute elsewhere
    const auto& contrast = roidata.fvals[(int)Nyxus::Feature2D::GLCM_CONTRAST];
    ASSERT_EQ (contrast.size(), 4u);
    ASSERT_NE (contrast[0], noval);
    for (size_t a = 1; a < 4; a++)
        ASSERT_EQ (contrast[a], noval) << "angle " << GLCMFeature::angles[a];

    int n_checked = 0;
    for (const auto& [name, code] : Nyxus::UserFacingFeatureNames)
    {
        if (name.rfind ("GLCM_", 0) != 0 || name.size() < 4 || name.compare (name.size() - 4, 4, "_AVE") != 0)
            continue;
        auto plain = Nyxus::UserFacingFeatureNames.find (name.substr (0, name.size() - 4));
        if (plain == Nyxus::UserFacingFeatureNames.end())
            continue;
        SCOPED_TRACE (name);
        const auto& per_angle = roidata.fvals[(int)plain->second];
        ASSERT_EQ (per_angle.size(), 4u);
        EXPECT_DOUBLE_EQ (roidata.fvals[(int)code][0], per_angle[0]);
        n_checked++;
    }
    ASSERT_EQ (n_checked, (int) GLCMFeature::nonAngledFeatures.size());
}

// An angle can have pixel pairs and still leave a feature undefined: correlation divides by zero where
// the angle's matrix holds one grey level on a side, information correlation 1 where it holds one on
// both sides. Such an angle
// reports the substitute and, having pairs, enters the _AVE mean with it; an angle without pairs stays
// out. PyRadiomics and MIRP also average a value of their own for such an angle and drop only empty
// ones. The ROI below pairs 7 with 7 only at 0 degrees, has one pair at 135, none at 45, and levels
// 7, 3, 5 down its column at 90. The substitute is -999 so that its share of the mean is unmistakable.
inline void test_2d_glcm_ave_keeps_undefined_angles_mechanics()
{
    const double noval = -999.;
    const unsigned int image[4][2] = { {7, 7}, {3, 0}, {7, 0}, {5, 0} };
    std::vector<NyxusPixel> intensity, mask;
    for (unsigned int y = 0; y < 4; y++)
        for (unsigned int x = 0; x < 2; x++)
        {
            intensity.push_back (NyxusPixel {x, y, image[y][x]});
            mask.push_back (NyxusPixel {x, y, image[y][x] ? 1u : 0u});
        }

    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::IBSI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = 64;
    s[(int)NyxSetting::GLCM_GREYDEPTH].ival = 64;
    s[(int)NyxSetting::SOFTNAN].rval = noval;

    // the angle set is a static; restore it however this test exits
    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };
    GLCMFeature::symmetric_glcm = false;
    GLCMFeature::angles = {0, 45, 90, 135};
    LR roidata;
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.initialize_fvals();
    GLCMFeature::extract (roidata, s);

    using F = Nyxus::Feature2D;
    const auto& contrast = roidata.fvals[(int)F::GLCM_CONTRAST];
    ASSERT_EQ (contrast.size(), 4u);
    ASSERT_EQ (contrast[1], noval) << "45 degrees has no pairs";
    for (int a : {0, 2, 3})
        ASSERT_NE (contrast[a], noval) << "angle index " << a << " has pairs";

    for (const auto& [angled, ave] : { std::pair {F::GLCM_CORRELATION, F::GLCM_CORRELATION_AVE}, std::pair {F::GLCM_INFOMEAS1, F::GLCM_INFOMEAS1_AVE} })
    {
        SCOPED_TRACE ("feature code " + std::to_string ((int)angled));
        const auto& v = roidata.fvals[(int)angled];
        ASSERT_EQ (v.size(), 4u);
        ASSERT_EQ (v[0], noval);
        ASSERT_NE (v[2], noval);
        EXPECT_DOUBLE_EQ (roidata.fvals[(int)ave][0], (v[0] + v[2] + v[3]) / 3.);
    }
}

// An empty angle list computes no angle at all, so every _AVE feature is the mean over no angle and
// reports the substitute, as it does when no angle has pairs. The ROI has two grey levels and pairs at
// 0 degrees, so only the angle list keeps it from being computed. The substitute is -999 so that it
// cannot be mistaken for a computed value or a default of 0.
inline void test_2d_glcm_ave_no_angles_reports_noval_mechanics()
{
    const double noval = -999.;
    const PixIntens levels[] = {2, 5, 2};
    std::vector<NyxusPixel> intensity, mask;
    for (unsigned int x = 0; x < 3; x++)
    {
        intensity.push_back (NyxusPixel {x, 0, levels[x]});
        mask.push_back (NyxusPixel {x, 0, 1u});
    }

    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::SOFTNAN].rval = noval;

    // the angle set is a static; restore it however this test exits
    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };
    GLCMFeature::angles = {};
    LR roidata;
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.initialize_fvals();
    GLCMFeature::extract (roidata, s);

    // no angle is computed, so the angled features hold no value and every _AVE feature the substitute
    const std::vector<Nyxus::Feature2D> non_angled (GLCMFeature::nonAngledFeatures);
    for (auto fc : GLCMFeature::featureset)
    {
        SCOPED_TRACE ("2D feature code " + std::to_string ((int)fc));
        const auto& v = roidata.fvals[(int)fc];
        if (std::find (non_angled.begin(), non_angled.end(), fc) != non_angled.end())
        {
            ASSERT_FALSE (v.empty());
            EXPECT_EQ (v[0], noval);
        }
        else
            ASSERT_TRUE (v.empty());
    }
}

// Parses a command line whose optional arguments are --glcmAngles=<raw> and any of 'more'; the
// directories are the temp directory, which exists, so those are the only things that can refuse it
static bool parse_glcm_angles_cmdline (Environment& e, const std::string& raw, std::string* err = nullptr,
    const std::vector<std::string>& more = {})
{
    const std::string tmp = fs::temp_directory_path().generic_string() + "/";
    std::vector<std::string> args = { "nyxus", "--intDir=" + tmp, "--segDir=" + tmp, "--outDir=" + tmp,
        "--features=*ALL_GLCM*", "--filePattern=.*\\.tif", "--outputType=singlecsv", "--glcmAngles=" + raw };
    args.insert (args.end(), more.begin(), more.end());
    std::vector<char*> argv;
    for (auto& a : args)
        argv.push_back (a.data());
    testing::internal::CaptureStderr();
    bool ok = e.parse_cmdline ((int) argv.size(), argv.data());
    std::string captured = testing::internal::GetCapturedStderr();
    if (err)
        *err = captured;
    return ok;
}

// Every column of a GLCM feature is named by an entry of the angle list and holds that angle's value,
// so an angle the matrix does not support stops the command line, naming the angle and the angles
// allowed, and leaves the angle list as it was
inline void test_2d_glcm_cli_unsupported_angle_refused_mechanics()
{
    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };
    const std::vector<int> all4 = {0, 45, 90, 135};

    for (const auto& [raw, angle] : std::vector<std::pair<std::string, std::string>> {
        {"0,30,90", "30"}, {"30", "30"}, {"0,45,90,180", "180"}, {"-45", "-45"}, {"360", "360"} })
    {
        SCOPED_TRACE ("--glcmAngles=" + raw);
        GLCMFeature::angles = all4;
        Environment e;
        std::string err;
        ASSERT_FALSE (parse_glcm_angles_cmdline (e, raw, &err));
        EXPECT_NE (err.find ("unsupported GLCM angle " + angle + ":"), std::string::npos) << err;
        EXPECT_NE (err.find ("{0, 45, 90, 135}"), std::string::npos) << err;
        EXPECT_EQ (GLCMFeature::angles, all4);
        EXPECT_EQ (e.glcmOptions.glcmAngles, all4);
    }
}

// A repeated angle would name two columns the same and count that angle twice in every _AVE feature,
// so it stops the command line too, naming the angle
inline void test_2d_glcm_cli_duplicate_angle_refused_mechanics()
{
    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };
    const std::vector<int> all4 = {0, 45, 90, 135};

    for (const auto& [raw, angle] : std::vector<std::pair<std::string, std::string>> {
        {"0,0,90", "0"}, {"90,45,90", "90"}, {"135,135", "135"} })
    {
        SCOPED_TRACE ("--glcmAngles=" + raw);
        GLCMFeature::angles = all4;
        Environment e;
        std::string err;
        ASSERT_FALSE (parse_glcm_angles_cmdline (e, raw, &err));
        EXPECT_NE (err.find ("GLCM angle " + angle + " is listed more than once"), std::string::npos) << err;
        EXPECT_EQ (GLCMFeature::angles, all4);
    }
}

// A list that is not integers, or holds one past the int range, stops the command line with a message
// naming the option and the list: an out-of-range entry is never wrapped into an angle such as 0 or 45.
// A valid list on a line refused for another GLCM option is not applied either.
inline void test_2d_glcm_cli_angles_refused_line_leaves_list_mechanics()
{
    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };
    const std::vector<int> all4 = {0, 45, 90, 135};

    for (const std::string raw : { "0,abc", "45.0", "0,,90", "4294967296", "0,4294967341", "-2147483649", "99999999999999999999" })
    {
        SCOPED_TRACE ("--glcmAngles=" + raw);
        GLCMFeature::angles = all4;
        Environment e;
        std::string err;
        ASSERT_FALSE (parse_glcm_angles_cmdline (e, raw, &err));
        EXPECT_NE (err.find ("Error in --glcmAngles=" + raw + ": expecting comma-separated integers"), std::string::npos) << err;
        EXPECT_EQ (GLCMFeature::angles, all4);
    }

    GLCMFeature::angles = all4;
    Environment e;
    std::string err;
    ASSERT_FALSE (parse_glcm_angles_cmdline (e, "90", &err, { "--glcmOff=0" }));
    EXPECT_NE (err.find ("expecting a positive integer value"), std::string::npos) << err;
    EXPECT_EQ (GLCMFeature::angles, all4);
    EXPECT_EQ (e.glcmOptions.glcmAngles, all4);
}

// Any subset of the four angles, in any order, is accepted and becomes the angle list in that order
inline void test_2d_glcm_cli_angles_accepted_mechanics()
{
    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };

    for (const auto& [raw, expected] : std::vector<std::pair<std::string, std::vector<int>>> {
        {"0", {0}}, {"135", {135}}, {"45,135", {45, 135}}, {"0,45,90,135", {0, 45, 90, 135}},
        {"135,90,45,0", {135, 90, 45, 0}}, {"90,0,135,45", {90, 0, 135, 45}} })
    {
        SCOPED_TRACE ("--glcmAngles=" + raw);
        GLCMFeature::angles = {0, 45, 90, 135};
        Environment e;
        std::string err;
        ASSERT_TRUE (parse_glcm_angles_cmdline (e, raw, &err)) << err;
        EXPECT_EQ (GLCMFeature::angles, expected);
        EXPECT_EQ (e.glcmOptions.glcmAngles, expected);
    }
}

// The angle list in any order gives each position the value of its own angle: every angled feature at
// position i of a reordered list equals the run of angle i alone. The dense phantom has a different
// contrast at each angle, so a value landing at the wrong position cannot pass.
static std::vector<std::vector<double>> run_2d_glcm_dense_angles (const std::vector<int>& angles)
{
    std::vector<NyxusPixel> intensity, mask;
    make_2d_glcm_dense_phantom (intensity, mask);

    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::IBSI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = 64;
    s[(int)NyxSetting::GLCM_GREYDEPTH].ival = 64;

    LR roidata;
    GLCMFeature::angles = angles;
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.initialize_fvals();
    GLCMFeature::extract (roidata, s);
    return roidata.fvals;
}

inline void test_2d_glcm_angle_order_keeps_values_with_their_angle_mechanics()
{
    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };

    std::map<int, std::vector<std::vector<double>>> single;
    for (int a : {0, 45, 90, 135})
        single[a] = run_2d_glcm_dense_angles ({a});

    // the fixture discriminates: the four single-angle contrasts differ from one another
    std::set<double> contrasts;
    for (const auto& [a, fv] : single)
        contrasts.insert (fv[(int)Nyxus::Feature2D::GLCM_CONTRAST].at(0));
    ASSERT_EQ (contrasts.size(), 4u);

    const std::vector<Nyxus::Feature2D> non_angled (GLCMFeature::nonAngledFeatures);
    for (const std::vector<int>& order : std::vector<std::vector<int>> {
        {0, 45, 90, 135}, {135, 90, 45, 0}, {90, 0, 135, 45}, {45, 135} })
    {
        const auto fv = run_2d_glcm_dense_angles (order);
        for (auto fc : GLCMFeature::featureset)
        {
            if (std::find (non_angled.begin(), non_angled.end(), fc) != non_angled.end())
                continue;
            SCOPED_TRACE ("2D feature code " + std::to_string ((int)fc));
            ASSERT_EQ (fv[(int)fc].size(), order.size());
            for (size_t i = 0; i < order.size(); i++)
                EXPECT_EQ (fv[(int)fc][i], single[order[i]][(int)fc].at(0)) << "position " << i << ", angle " << order[i];
        }
    }
}

// The matrix is defined at 0, 45, 90 and 135 degrees only. check_angles() keeps any other angle out of
// GLCMFeature::angles wherever the list is set, so a list that holds one anyway is an internal error:
// the ROI is refused, and every angle, the supported ones too, reports the substitute. Each angled
// feature keeps one value per entry of the list, so no value sits under another angle's column.
inline void test_2d_glcm_unsupported_angle_refuses_roi_mechanics()
{
    EXPECT_FALSE (GLCMFeature::check_angles ({0, 45, 90, 135}).has_value());
    EXPECT_FALSE (GLCMFeature::check_angles ({}).has_value());
    ASSERT_TRUE (GLCMFeature::check_angles ({0, 30}).has_value());

    const double noval = -999.;
    std::vector<NyxusPixel> intensity, mask;
    make_2d_glcm_dense_phantom (intensity, mask);
    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::SOFTNAN].rval = noval;

    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };
    GLCMFeature::angles = {0, 30, 90};
    LR roidata;
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.initialize_fvals();
    testing::internal::CaptureStderr();
    ASSERT_NO_THROW (GLCMFeature::extract (roidata, s));
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_NE (err.find ("unsupported angle 30"), std::string::npos) << err;

    const std::vector<Nyxus::Feature2D> non_angled (GLCMFeature::nonAngledFeatures);
    for (auto fc : GLCMFeature::featureset)
    {
        SCOPED_TRACE ("2D feature code " + std::to_string ((int)fc));
        const auto& v = roidata.fvals[(int)fc];
        if (std::find (non_angled.begin(), non_angled.end(), fc) == non_angled.end())
            ASSERT_EQ (v.size(), GLCMFeature::angles.size());
        else
            ASSERT_FALSE (v.empty());
        for (double x : v)
            ASSERT_EQ (x, noval);
    }
}

// The same pass on a ROI of two grey levels computes the features: no angle of any GLCM feature
// reports the substitute, so it is the constant ROI, not the substitute setting, that selects it.
inline void test_2d_glcm_two_level_roi_computes_mechanics()
{
    const double noval = -999.;
    const auto fv = run_2d_glcm_extract (4, 4, [](unsigned int x, unsigned int y) { return (x + y) % 2 ? 7 : 3; }, noval);

    for (auto fc : GLCMFeature::featureset)
    {
        SCOPED_TRACE ("2D feature code " + std::to_string ((int)fc));
        ASSERT_FALSE (fv[(int)fc].empty());
        for (double x : fv[(int)fc])
            ASSERT_NE (x, noval);
    }
}

// GLCM_HOM2_AVE is the mean of the per-angle GLCM_HOM2 values, like every _AVE feature; homogeneity 2
// and the inverse difference moment are the same sum, so it equals GLCM_IDM_AVE as well.
inline void test_2d_glcm_hom2_ave_mechanics()
{
    // looked up by its user-facing name, which is what --features and the output columns go by
    auto it = Nyxus::UserFacingFeatureNames.find ("GLCM_HOM2_AVE");
    ASSERT_TRUE (it != Nyxus::UserFacingFeatureNames.end());
    const int hom2_ave = (int) it->second;
    ASSERT_TRUE (std::find (GLCMFeature::featureset.begin(), GLCMFeature::featureset.end(), it->second) != GLCMFeature::featureset.end());

    const auto fv = run_2d_glcm_dense (64, 64);
    const auto& hom2 = fv[(int)Nyxus::Feature2D::GLCM_HOM2];
    ASSERT_EQ (hom2.size(), 4u);
    const double mean = (hom2[0] + hom2[1] + hom2[2] + hom2[3]) / 4.;
    ASSERT_GT (mean, 0.);
    ASSERT_NEAR (fv[hom2_ave][0], mean, mean * 1e-12);
    ASSERT_NEAR (fv[hom2_ave][0], fv[(int)Nyxus::Feature2D::GLCM_IDM_AVE][0], mean * 1e-12);
}

// Information correlation 1 is undefined where both marginals hold one grey level (HX = HY = 0). On
// this ROI the horizontal pairs all join level 7 to level 7, while the ROI itself has two levels: the
// third row is a single pixel of level 3 with no horizontal neighbour. The 0-degree value is the
// soft-NaN substitute rather than NaN.
inline void test_2d_glcm_infomeas1_single_level_reports_noval_mechanics()
{
    const double noval = -999.;
    std::vector<NyxusPixel> intensity, mask;
    for (unsigned int y = 0; y < 3; y++)
        for (unsigned int x = 0; x < 3; x++)
        {
            const bool in_roi = y == 0 || (y == 2 && x == 0);
            intensity.push_back (NyxusPixel {x, y, in_roi ? (y == 0 ? 7u : 3u) : 0u});
            mask.push_back (NyxusPixel {x, y, in_roi ? 1u : 0u});
        }

    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::IBSI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = 64;
    s[(int)NyxSetting::GLCM_GREYDEPTH].ival = 64;
    s[(int)NyxSetting::SOFTNAN].rval = noval;

    LR roidata;
    GLCMFeature::symmetric_glcm = false;
    GLCMFeature::angles = {0, 45, 90, 135};
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.initialize_fvals();
    GLCMFeature::extract (roidata, s);

    // the 0-degree matrix has pairs, so the value comes from the quotient's own guard
    ASSERT_GT (roidata.fvals[(int)Nyxus::Feature2D::GLCM_ASM][0], 0.);
    ASSERT_EQ (roidata.fvals[(int)Nyxus::Feature2D::GLCM_INFOMEAS1][0], noval);
}

static std::vector<std::vector<double>> extract_2d_glcm_ibsi (unsigned int top_level, double noval)
{
    std::vector<NyxusPixel> intensity, mask;
    make_2d_glcm_dense_phantom (intensity, mask);
    for (auto& px : intensity)
        if (px.intensity == 8)
            px.intensity = top_level;

    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::SOFTNAN].rval = noval;

    LR roidata;
    GLCMFeature::angles = {0, 45, 90, 135};
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.initialize_fvals();
    GLCMFeature::extract (roidata, s);
    return roidata.fvals;
}

// 46340 levels is the documented limit of the matrix, so 46341 is refused before anything is
// allocated, and every value of the ROI carries the caller's no-value substitute.
inline void test_2d_glcm_ibsi_refused_roi_gets_noval_mechanics()
{
    const double noval = -7.5;
    const auto fvals = extract_2d_glcm_ibsi (46341, noval);

    for (auto fc : GLCMFeature::featureset)
    {
        SCOPED_TRACE ("2D feature code " + std::to_string ((int)fc));
        const auto& v = fvals[(int)fc];
        ASSERT_FALSE (v.empty());
        for (double x : v)
            ASSERT_EQ (x, noval);
    }
}

inline void test_2d_glcm_ibsi_small_roi_not_refused_mechanics()
{
    const double noval = -7.5;
    const auto fvals = extract_2d_glcm_ibsi (8, noval);

    for (auto fc : GLCMFeature::featureset)
    {
        SCOPED_TRACE ("2D feature code " + std::to_string ((int)fc));
        const auto& v = fvals[(int)fc];
        ASSERT_FALSE (v.empty());
        for (double x : v)
            ASSERT_NE (x, noval);
    }
}

// A distance of the ROI's extent or more pairs nothing in any direction, INT_MAX included: every angle and
// every _AVE feature report the substitute.
inline void test_2d_glcm_offset_past_extent_reports_noval_mechanics()
{
    const double noval = -999.;
    std::vector<NyxusPixel> intensity, mask;
    make_2d_glcm_dense_phantom (intensity, mask);
    Fsettings s = make_2d_glcm_dense_settings();
    s[(int)NyxSetting::SOFTNAN].rval = noval;
    s[(int)NyxSetting::GLCM_OFFSET].ival = INT_MAX;

    struct Restore { std::vector<int> a; ~Restore() { GLCMFeature::angles = a; } } restore { GLCMFeature::angles };
    GLCMFeature::angles = {0, 45, 90, 135};
    LR roidata;
    Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
    roidata.initialize_fvals();
    GLCMFeature::extract (roidata, s);

    for (auto fc : GLCMFeature::featureset)
    {
        SCOPED_TRACE ("2D feature code " + std::to_string ((int)fc));
        const auto& v = roidata.fvals[(int)fc];
        ASSERT_FALSE (v.empty());
        for (double x : v)
            EXPECT_EQ (x, noval);
    }
}

// --glcmOff and the glcm/offset metaparameter set the distance the 2D GLCM calculation reads: the
// command-line value reaches the settings, the metaparameter overrides it, and a value that is no
// positive int, one past the int range included, is refused rather than wrapped.
inline void test_2d_glcm_offset_options_reach_settings_mechanics()
{
    Environment e;
    e.glcmOptions.rawOffs = "3";
    ASSERT_TRUE (e.glcmOptions.parse_input());
    e.compile_feature_settings();
    const Fsettings& s = e.get_feature_settings (typeid(GLCMFeature));
    EXPECT_EQ (STNGS_GLCM_OFFSET(s), 3);

    for (const char* refused : { "4294967298", "2147483648" })
    {
        GLCMoptions o;
        o.rawOffs = refused;
        EXPECT_FALSE (o.parse_input()) << refused;
        EXPECT_EQ (o.offset_, 1) << refused;
    }

    ASSERT_FALSE (e.set_metaparam ("glcm/offset=2").has_value());
    for (const char* refused : { "glcm/offset=0", "glcm/offset=-1", "glcm/offset=4294967298" })
        EXPECT_TRUE (e.set_metaparam (refused).has_value()) << refused;
    EXPECT_EQ (STNGS_GLCM_OFFSET(s), 2);
}
