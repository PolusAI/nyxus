#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "../src/nyx/environment.h"
#include "../src/nyx/featureset.h"
#include "../src/nyx/features/gabor.h"
#include "../src/nyx/features/glcm.h"
#include "../src/nyx/features/intensity.h"
#include "../src/nyx/features/sharpness.h"

// Feature selection: Environment::expand_featuregroups turns the requested names into the enabled
// feature codes, left to right. A leading '-' disables, '+' or no prefix enables, for features and
// groups of every dimension, including the code-0 names COV and *ALL*.

static void fsel_expand (Environment& e, const std::vector<std::string>& names, int dim = 2, bool imq = false)
{
    e.set_dim (dim);
    e.set_imq (imq);
    e.recognizedFeatureNames = names;
    e.expand_featuregroups();
}

static int fsel_count (const FeatureSet& fs, int first, int last)
{
    int n = 0;
    for (int i = first; i < last; i++)
        if (fs.isEnabled ((Nyxus::Feature2D) i) || fs.isEnabled ((Nyxus::Feature3D) i) || fs.isEnabled ((Nyxus::FeatureIMQ) i))
            n++;
    return n;
}

static int fsel_count_all (const FeatureSet& fs)
{
    return fsel_count (fs, (int) Nyxus::Feature2D::_FIRST_, (int) Nyxus::FeatureIMQ::_COUNT_);
}

// HISTOGRAM requested on its own starts the intensity calculation that produces it
void test_feature_selection_histogram_alone_mechanics()
{
    Environment e;
    fsel_expand (e, { "HISTOGRAM" });
    EXPECT_TRUE(e.theFeatureSet.isEnabled (Nyxus::Feature2D::HISTOGRAM));
    EXPECT_TRUE(PixelIntensityFeatures::required (e.theFeatureSet));
    EXPECT_EQ(fsel_count_all (e.theFeatureSet), 1);
}

// *ALL_INTENSITY* includes HISTOGRAM; a request without it, here MEAN alone, does not
void test_feature_selection_all_intensity_histogram_mechanics()
{
    Environment e;
    fsel_expand (e, { "*ALL_INTENSITY*" });
    EXPECT_TRUE(e.theFeatureSet.isEnabled (Nyxus::Feature2D::HISTOGRAM));
    for (auto f : PixelIntensityFeatures::featureset)
        EXPECT_TRUE(e.theFeatureSet.isEnabled (f)) << (int) f;
    EXPECT_EQ(fsel_count_all (e.theFeatureSet), (int) PixelIntensityFeatures::featureset.size());

    Environment e2;
    fsel_expand (e2, { "MEAN" });
    EXPECT_FALSE(e2.theFeatureSet.isEnabled (Nyxus::Feature2D::HISTOGRAM));
}

// *ALL_BUT_<family>* enables what *ALL* enables except that family's codes
static void fsel_check_all_but (const std::string& group, const std::initializer_list<Nyxus::Feature2D>& family)
{
    Environment all, but;
    fsel_expand (all, { "*ALL*" });
    fsel_expand (but, { group });
    int n_family = 0;
    for (int i = (int) Nyxus::Feature2D::_FIRST_; i < (int) Nyxus::Feature2D::_COUNT_; i++)
    {
        auto f = (Nyxus::Feature2D) i;
        bool in_family = std::find (family.begin(), family.end(), f) != family.end();
        n_family += in_family;
        EXPECT_EQ(but.theFeatureSet.isEnabled (f), in_family ? false : all.theFeatureSet.isEnabled (f)) << group << ", code " << i;
    }
    ASSERT_GT(n_family, 0);
    EXPECT_EQ(fsel_count_all (but.theFeatureSet), fsel_count_all (all.theFeatureSet) - n_family);
}

void test_feature_selection_all_but_glcm_mechanics()
{
    fsel_check_all_but ("*ALL_BUT_GLCM*", GLCMFeature::featureset);
}

void test_feature_selection_all_but_gabor_mechanics()
{
    fsel_check_all_but ("*ALL_BUT_GABOR*", GaborFeature::featureset);
}

// The code-0 names COV and *ALL* can be disabled
void test_feature_selection_disable_code_zero_mechanics()
{
    Environment a;
    fsel_expand (a, { "*ALL*", "-COV" });
    EXPECT_FALSE(a.theFeatureSet.isEnabled (Nyxus::Feature2D::COV));
    EXPECT_TRUE(a.theFeatureSet.isEnabled (Nyxus::Feature2D::MEAN));

    Environment b;
    fsel_expand (b, { "MEAN", "-COV" });
    EXPECT_FALSE(b.theFeatureSet.isEnabled (Nyxus::Feature2D::COV));
    EXPECT_EQ(fsel_count_all (b.theFeatureSet), 1);

    Environment c;
    fsel_expand (c, { "*ALL*", "-*ALL*" });
    EXPECT_EQ(fsel_count_all (c.theFeatureSet), 0);

    Environment d;
    fsel_expand (d, { "MEAN", "-*ALL*" });
    EXPECT_EQ(fsel_count_all (d.theFeatureSet), 0);

    // a disabled group can be re-enabled by a later name
    Environment f;
    fsel_expand (f, { "*ALL*", "-*ALL*", "+COV" });
    EXPECT_TRUE(f.theFeatureSet.isEnabled (Nyxus::Feature2D::COV));
    EXPECT_EQ(fsel_count_all (f.theFeatureSet), 1);
}

// A group minus one of its features, in 2D and 3D, enables the rest of the group; '+' and unprefixed
// names enable exactly the codes they name
void test_feature_selection_prefix_unchanged_mechanics()
{
    Environment a;
    fsel_expand (a, { "*ALL_INTENSITY*", "-MEAN" });
    EXPECT_FALSE(a.theFeatureSet.isEnabled (Nyxus::Feature2D::MEAN));
    EXPECT_EQ(fsel_count_all (a.theFeatureSet), (int) PixelIntensityFeatures::featureset.size() - 1);

    Environment b;
    fsel_expand (b, { "*3D_ALL_INTENSITY*", "-3MEAN" }, 3);
    EXPECT_FALSE(b.theFeatureSet.isEnabled (Nyxus::Feature3D::MEAN));
    EXPECT_TRUE(b.theFeatureSet.isEnabled (Nyxus::Feature3D::MEDIAN));

    Environment c;
    fsel_expand (c, { "+MEAN", "MEDIAN" });
    EXPECT_EQ(fsel_count_all (c.theFeatureSet), 2);
}

// An image quality name prefixed with '-' disables, as a 2D or 3D name does
void test_feature_selection_imq_disable_mechanics()
{
    Environment a;
    fsel_expand (a, { "FOCUS_SCORE", "-SHARPNESS" }, 2, true);
    EXPECT_TRUE(a.theFeatureSet.isEnabled (Nyxus::FeatureIMQ::FOCUS_SCORE));
    EXPECT_FALSE(a.theFeatureSet.isEnabled (Nyxus::FeatureIMQ::SHARPNESS));
    EXPECT_EQ(fsel_count_all (a.theFeatureSet), 1);

    Environment b;
    fsel_expand (b, { "*ALL_IMQ*", "-SHARPNESS" }, 2, true);
    EXPECT_FALSE(b.theFeatureSet.isEnabled (Nyxus::FeatureIMQ::SHARPNESS));
    EXPECT_EQ(fsel_count_all (b.theFeatureSet), (int) Nyxus::FeatureIMQ::_COUNT_ - (int) Nyxus::FeatureIMQ::_FIRST_ - 1);

    Environment c;
    fsel_expand (c, { "*ALL_IMQ*", "-*ALL_IMQ*" }, 2, true);
    EXPECT_EQ(fsel_count_all (c.theFeatureSet), 0);
}

// *ALL_IMQ* does not end the list: a name after it is expanded too, and one that is not an image
// quality name raises wherever it is in the list
void test_feature_selection_all_imq_not_last_mechanics()
{
    Environment a, b;
    EXPECT_THROW(fsel_expand (a, { "*ALL_IMQ*", "MEAN" }, 2, true), std::invalid_argument);
    EXPECT_THROW(fsel_expand (b, { "MEAN", "*ALL_IMQ*" }, 2, true), std::invalid_argument);
}

// Every group name declared in the 2D, 3D and image quality maps expands to at least one feature
void test_feature_selection_every_group_expands_mechanics()
{
    for (const auto& g : Nyxus::UserFacing2dFeaturegroupNames)
    {
        Environment e;
        e.set_ibsi_compliance (true);	// *ALL_IH* is empty outside IBSI mode
        EXPECT_NO_THROW(fsel_expand (e, { g.first })) << g.first;
        EXPECT_GT(fsel_count_all (e.theFeatureSet), 0) << g.first;
    }
    for (const auto& g : Nyxus::UserFacing3dFeaturegroupNames)
    {
        Environment e;
        EXPECT_NO_THROW(fsel_expand (e, { g.first }, 3)) << g.first;
        EXPECT_GT(fsel_count_all (e.theFeatureSet), 0) << g.first;
    }
    for (const auto& g : Nyxus::UserFacingIMQFeaturegroupNames)
    {
        Environment e;
        EXPECT_NO_THROW(fsel_expand (e, { g.first }, 2, true)) << g.first;
        EXPECT_GT(fsel_count_all (e.theFeatureSet), 0) << g.first;
    }
}

// An unknown group name is rejected, and so are the 3D group names not compiled in
void test_feature_selection_unknown_group_refused_mechanics()
{
    Environment a, b, c, d;
    EXPECT_THROW(fsel_expand (a, { "*ALL_NOT_A_GROUP*" }), std::invalid_argument);
    EXPECT_THROW(fsel_expand (b, { "-*ALL_NOT_A_GROUP*" }), std::invalid_argument);
    EXPECT_THROW(fsel_expand (c, { "*3D_ALL_NEIGHBOR*" }, 3), std::invalid_argument);
    EXPECT_THROW(fsel_expand (d, { "*3D_MOMENTS*" }, 3), std::invalid_argument);
}

// check_feature_names() resolves a list without selecting it, whichever way it comes out
void test_feature_selection_check_leaves_selection_mechanics()
{
    Environment e;
    fsel_expand (e, { "MEAN", "MAX" });
    const int verbosity = e.get_verbosity_level();
    EXPECT_NO_THROW(e.check_feature_names ({ "*ALL_GLCM*" }));
    EXPECT_THROW(e.check_feature_names ({ "MIN", "NO_SUCH_FEATURE" }), std::invalid_argument);
    EXPECT_EQ(e.recognizedFeatureNames, (std::vector<std::string> { "MEAN", "MAX" }));
    EXPECT_TRUE(e.theFeatureSet.isEnabled (Nyxus::Feature2D::MEAN));
    EXPECT_EQ(fsel_count_all (e.theFeatureSet), 2);
    EXPECT_EQ(e.get_verbosity_level(), verbosity);
}

// select_features() replaces the selection and the feature methods computing it; a refused list
// leaves both, and the current list may itself be the argument
void test_feature_selection_select_features_mechanics()
{
    Environment e;
    ASSERT_TRUE(e.theFeatureMgr.compile());
    e.select_features ({ "MEAN" });
    ASSERT_EQ(e.theFeatureMgr.get_num_requested_features(), 1);
    FeatureMethod* intensity = e.theFeatureMgr.get_feature_method (0);

    EXPECT_THROW(e.select_features ({ "*ALL_GLCM*", "NO_SUCH_FEATURE" }), std::invalid_argument);
    EXPECT_EQ(e.recognizedFeatureNames, std::vector<std::string> { "MEAN" });
    ASSERT_EQ(e.theFeatureMgr.get_num_requested_features(), 1);
    EXPECT_EQ(e.theFeatureMgr.get_feature_method (0), intensity);

    e.select_features (e.recognizedFeatureNames);
    EXPECT_EQ(e.recognizedFeatureNames, std::vector<std::string> { "MEAN" });
    EXPECT_EQ(fsel_count_all (e.theFeatureSet), 1);

    e.select_features ({ "*ALL_GLCM*" });
    EXPECT_FALSE(e.theFeatureSet.isEnabled (Nyxus::Feature2D::MEAN));
    EXPECT_EQ(fsel_count_all (e.theFeatureSet), (int) GLCMFeature::featureset.size());
    ASSERT_EQ(e.theFeatureMgr.get_num_requested_features(), 1);
    EXPECT_NE(e.theFeatureMgr.get_feature_method (0), intensity);
}
