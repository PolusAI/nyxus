#pragma once

#include <algorithm>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include "../src/nyx/feature_mgr.h"
#include "../src/nyx/features/2d_geomoments.h"
#include "../src/nyx/features/3d_glcm.h"
#include "../src/nyx/features/3d_gldm.h"
#include "../src/nyx/features/3d_gldzm.h"
#include "../src/nyx/features/3d_glrlm.h"
#include "../src/nyx/features/3d_glszm.h"
#include "../src/nyx/features/3d_intensity.h"
#include "../src/nyx/features/3d_ngldm.h"
#include "../src/nyx/features/3d_ngtdm.h"
#include "../src/nyx/features/3d_surface.h"
#include "../src/nyx/features/basic_morphology.h"
#include "../src/nyx/features/caliper.h"
#include "../src/nyx/features/chords.h"
#include "../src/nyx/features/circle.h"
#include "../src/nyx/features/contour.h"
#include "../src/nyx/features/convex_hull.h"
#include "../src/nyx/features/ellipse_fitting.h"
#include "../src/nyx/features/erosion.h"
#include "../src/nyx/features/euler_number.h"
#include "../src/nyx/features/extrema.h"
#include "../src/nyx/features/focus_score.h"
#include "../src/nyx/features/fractal_dim.h"
#include "../src/nyx/features/gabor.h"
#include "../src/nyx/features/geodetic_len_thickness.h"
#include "../src/nyx/features/glcm.h"
#include "../src/nyx/features/gldm.h"
#include "../src/nyx/features/gldzm.h"
#include "../src/nyx/features/glrlm.h"
#include "../src/nyx/features/glszm.h"
#include "../src/nyx/features/hexagonality_polygonality.h"
#include "../src/nyx/features/intensity.h"
#include "../src/nyx/features/intensity_histogram.h"
#include "../src/nyx/features/neighbors.h"
#include "../src/nyx/features/ngldm.h"
#include "../src/nyx/features/ngtdm.h"
#include "../src/nyx/features/power_spectrum.h"
#include "../src/nyx/features/radial_distribution.h"
#include "../src/nyx/features/roi_radius.h"
#include "../src/nyx/features/saturation.h"
#include "../src/nyx/features/sharpness.h"
#include "../src/nyx/features/zernike.h"

// FeatureManager::compile() runs check_11_correspondence() (every registered Feature2D, Feature3D
// and FeatureIMQ code has exactly one provider) then gather_dependencies() (no cyclic dependency).
// Registration itself happens in the FeatureManager constructor (feature_mgr_init.cpp), so a bare
// instance is already fully populated -- no phantom, no image I/O, no ROI setup needed to exercise
// this.
// History: tests/vetting/audit/glcm_3d_golden_regen.md, "grey64 table and the retired Wave-9 sweep".
void test_feature_manager_mechanics()
{
    FeatureManager fm;
    ASSERT_TRUE(fm.compile());
}

// A second provider of an image quality code makes compile() fail, as one of a 2D or 3D code does
void test_feature_manager_imq_ambiguous_provider_refused_mechanics()
{
    FeatureManager fm;
    fm.register_feature (new SharpnessFeature());
    EXPECT_FALSE(fm.compile());
}

template <class E>
static std::vector<int> fm_codes (const std::initializer_list<E>& F)
{
    std::vector<int> v;
    for (auto f : F)
        v.push_back ((int) f);
    return v;
}

// Every class's static featureset, which the groups (env_features.cpp) and the in-memory dispatch
// gates (X::required) read
static std::vector<std::pair<std::string, std::vector<int>>> fm_class_featuresets()
{
    return {
        { "PixelIntensityFeatures", fm_codes (PixelIntensityFeatures::featureset) },
        { "IntensityHistogramFeatures", fm_codes (IntensityHistogramFeatures::featureset) },
        { "BasicMorphologyFeatures", fm_codes (BasicMorphologyFeatures::featureset) },
        { "NeighborsFeature", fm_codes (NeighborsFeature::featureset) },
        { "ContourFeature", fm_codes (ContourFeature::featureset) },
        { "ConvexHullFeature", fm_codes (ConvexHullFeature::featureset) },
        { "EllipseFittingFeature", fm_codes (EllipseFittingFeature::featureset) },
        { "ExtremaFeature", fm_codes (ExtremaFeature::featureset) },
        { "EulerNumberFeature", fm_codes (EulerNumberFeature::featureset) },
        { "CaliperFeretFeature", fm_codes (CaliperFeretFeature::featureset) },
        { "CaliperMartinFeature", fm_codes (CaliperMartinFeature::featureset) },
        { "CaliperNassensteinFeature", fm_codes (CaliperNassensteinFeature::featureset) },
        { "ChordsFeature", fm_codes (ChordsFeature::featureset) },
        { "HexagonalityPolygonalityFeature", fm_codes (HexagonalityPolygonalityFeature::featureset) },
        { "EnclosingInscribingCircumscribingCircleFeature", fm_codes (EnclosingInscribingCircumscribingCircleFeature::featureset) },
        { "GeodeticLengthThicknessFeature", fm_codes (GeodeticLengthThicknessFeature::featureset) },
        { "RoiRadiusFeature", fm_codes (RoiRadiusFeature::featureset) },
        { "ErosionPixelsFeature", fm_codes (ErosionPixelsFeature::featureset) },
        { "FractalDimensionFeature", fm_codes (FractalDimensionFeature::featureset) },
        { "GLCMFeature", fm_codes (GLCMFeature::featureset) },
        { "GLRLMFeature", fm_codes (GLRLMFeature::featureset) },
        { "GLDZMFeature", fm_codes (GLDZMFeature::featureset) },
        { "GLSZMFeature", fm_codes (GLSZMFeature::featureset) },
        { "GLDMFeature", fm_codes (GLDMFeature::featureset) },
        { "NGLDMfeature", fm_codes (NGLDMfeature::featureset) },
        { "NGTDMFeature", fm_codes (NGTDMFeature::featureset) },
        { "Imoms2D_feature", fm_codes (Imoms2D_feature::featureset) },
        { "Smoms2D_feature", fm_codes (Smoms2D_feature::featureset) },
        { "GaborFeature", fm_codes (GaborFeature::featureset) },
        { "ZernikeFeature", fm_codes (ZernikeFeature::featureset) },
        { "RadialDistributionFeature", fm_codes (RadialDistributionFeature::featureset) },
        { "D3_VoxelIntensityFeatures", fm_codes (D3_VoxelIntensityFeatures::featureset) },
        { "D3_SurfaceFeature", fm_codes (D3_SurfaceFeature::featureset) },
        { "D3_GLCM_feature", fm_codes (D3_GLCM_feature::featureset) },
        { "D3_GLDM_feature", fm_codes (D3_GLDM_feature::featureset) },
        { "D3_GLDZM_feature", fm_codes (D3_GLDZM_feature::featureset) },
        { "D3_NGLDM_feature", fm_codes (D3_NGLDM_feature::featureset) },
        { "D3_NGTDM_feature", fm_codes (D3_NGTDM_feature::featureset) },
        { "D3_GLSZM_feature", fm_codes (D3_GLSZM_feature::featureset) },
        { "D3_GLRLM_feature", fm_codes (D3_GLRLM_feature::featureset) },
        { "FocusScoreFeature", fm_codes (FocusScoreFeature::featureset) },
        { "PowerSpectrumFeature", fm_codes (PowerSpectrumFeature::featureset) },
        { "SaturationFeature", fm_codes (SaturationFeature::featureset) },
        { "SharpnessFeature", fm_codes (SharpnessFeature::featureset) },
    };
}

// Every Feature2D, Feature3D and FeatureIMQ code is in exactly one class's featureset, and that
// featureset is exactly what its registered provider provides. A code its provider computes but no
// featureset lists is in no group but *ALL* and does not start the in-memory calculation when
// requested on its own.
void test_feature_manager_featureset_one_owner_mechanics()
{
    FeatureManager fm;
    const auto sets = fm_class_featuresets();

    const int first = (int) Nyxus::Feature2D::_FIRST_, last = (int) Nyxus::FeatureIMQ::_COUNT_;
    ASSERT_EQ((int) Nyxus::Feature3D::_FIRST_, (int) Nyxus::Feature2D::_COUNT_);
    ASSERT_EQ((int) Nyxus::FeatureIMQ::_FIRST_, (int) Nyxus::Feature3D::_COUNT_);
    for (int c = first; c < last; c++)
    {
        std::vector<std::string> owners;
        for (const auto& s : sets)
            if (std::find (s.second.begin(), s.second.end(), c) != s.second.end())
                owners.push_back (s.first);
        EXPECT_EQ(owners.size(), 1u) << "feature code " << c << " is in " << owners.size() << " featuresets";
    }

    std::set<const FeatureMethod*> providers;
    for (const auto& s : sets)
    {
        ASSERT_FALSE(s.second.empty()) << s.first;
        const FeatureMethod* m = fm.get_feature_method_by_code (s.second.front());
        ASSERT_NE(m, nullptr) << s.first;
        providers.insert (m);
        for (int c = first; c < last; c++)
        {
            bool listed = std::find (s.second.begin(), s.second.end(), c) != s.second.end();
            EXPECT_EQ(m->provides (c), listed) << s.first << ", feature code " << c;
        }
    }
    EXPECT_EQ(providers.size(), sets.size()) << "two featuresets name the same provider";
}

static std::vector<FeatureMethod*> fm_requested_methods (FeatureManager& fm, const std::initializer_list<Nyxus::Feature2D>& F)
{
    FeatureSet fs;
    fs.enableAll (false);
    fs.enableFeatures (F);
    fm.apply_user_selection (fs);
    std::vector<FeatureMethod*> v;
    for (int i = 0; i < fm.get_num_requested_features(); i++)
        v.push_back (fm.get_feature_method (i));
    return v;
}

template <class T>
static int fm_position (const std::vector<FeatureMethod*>& v)
{
    for (size_t i = 0; i < v.size(); i++)
        if (dynamic_cast<T*> (v[i]))
            return (int) i;
    return -1;
}

// The requested methods include every dependency, also a dependency of a dependency, each listed
// before the method that reads it: the Feret calipers depend on CONVEX_HULL_AREA, and the convex hull
// on PERIMETER (the contour)
void test_feature_manager_dependencies_transitive_mechanics()
{
    FeatureManager fm;
    ASSERT_TRUE(fm.compile());
    auto v = fm_requested_methods (fm, { Nyxus::Feature2D::STAT_FERET_DIAM_MAX });

    int contour = fm_position<ContourFeature> (v), hull = fm_position<ConvexHullFeature> (v), feret = fm_position<CaliperFeretFeature> (v);
    ASSERT_GE(feret, 0);
    ASSERT_GE(hull, 0) << "a direct dependency is requested";
    ASSERT_GE(contour, 0) << "a dependency's dependency is requested";
    EXPECT_LT(contour, hull);
    EXPECT_LT(hull, feret);
    EXPECT_EQ(v.size(), 3u);
}

// A method with no dependencies brings in no other method
void test_feature_manager_no_dependency_adds_nothing_mechanics()
{
    FeatureManager fm;
    ASSERT_TRUE(fm.compile());
    auto v = fm_requested_methods (fm, { Nyxus::Feature2D::MEAN });
    ASSERT_EQ(v.size(), 1u);
    EXPECT_GE(fm_position<PixelIntensityFeatures> (v), 0);
}

// A method providing one code past the feature enums, to build dependency graphs no shipped class has
class FmStubFeature : public FeatureMethod
{
public:
    FmStubFeature (int provided) : FeatureMethod ("FmStubFeature")
    {
        provide_features ({ (Nyxus::FeatureIMQ) provided });
    }
    void calculate (LR&, const Fsettings&) override {}
    void osized_add_online_pixel (size_t, size_t, uint32_t) override {}
    void osized_calculate (LR&, const Fsettings&, ImageLoader&) override {}
    void save_value (std::vector<std::vector<double>>&) override {}
};

// compile() of the shipped classes plus stubs, stub i providing code _COUNT_ + i and depending on the
// stubs listed for it
static bool fm_compile_with (const std::vector<std::vector<int>>& stub_deps)
{
    const int base = (int) Nyxus::FeatureIMQ::_COUNT_;
    FeatureManager fm;
    for (size_t i = 0; i < stub_deps.size(); i++)
    {
        auto* f = new FmStubFeature (base + (int) i);
        for (int d : stub_deps[i])
            f->add_dependencies ({ (Nyxus::FeatureIMQ) (base + d) });
        fm.register_feature (f);
    }
    return fm.compile();
}

// compile() refuses a dependency cycle of any length: a method that depends on its own feature, two
// that depend on each other, and a cycle behind a method that is not part of it
void test_feature_manager_cycle_refused_mechanics()
{
    EXPECT_FALSE(fm_compile_with ({ { 0 } }));
    EXPECT_FALSE(fm_compile_with ({ { 1 }, { 0 } }));
    EXPECT_FALSE(fm_compile_with ({ { 1 }, { 2 }, { 0 } }));
    EXPECT_FALSE(fm_compile_with ({ { 1 }, { 2 }, { 1 } }));
}

// A dependency reached along two paths is not a cycle, whichever path is listed first
void test_feature_manager_shared_dependency_accepted_mechanics()
{
    EXPECT_TRUE(fm_compile_with ({ { 1 }, { 2 }, {} }));
    EXPECT_TRUE(fm_compile_with ({ { 1, 2 }, { 2 }, {} }));
    EXPECT_TRUE(fm_compile_with ({ { 2, 1 }, { 2 }, {} }));
    EXPECT_TRUE(fm_compile_with ({ { 1, 2 }, { 3 }, { 3 }, {} }));
}
