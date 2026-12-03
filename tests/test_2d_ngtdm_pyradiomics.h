#pragma once

// PyRadiomics goldens for the 2D NGTDM family, on the edge ROIs of bench_ngtdm2d_edge_rois
// (SPEC 6.4 provenance).
// tool=PyRadiomics 3.0.1; env=nyxus_oracle (conda); recipe=ngtdm.pyradiomics_edges, i.e. RadiomicsNGTDM
// on each ROI of test_2d_ngtdm_common.h with binWidth=1, distances=[1], force2D=True, at the ROI's own
// levels and raised by 9; generator=tests/vetting/oracles/gen_ngtdm_pyradiomics.py, which checks that
// the two give the same five values.
//
// PyRadiomics numbers its bins from 1 at the ROI's lowest intensity, so binWidth=1 gives the levels
// IBSI mode and no binning give in Nyxus, wherever the ROI's intensities start. It keeps a pixel with
// no ROI neighbour as a row with s_i = 0, where IBSI and Nyxus leave it out, so the ROIs here have
// none (shape is shape_isolated of the mirp file without its isolated pixel).
//
// The degenerate values are PyRadiomics' and IBSI's alike: coarseness 10^6 where sum p_i s_i = 0,
// contrast and busyness 0 where N_g,p = 1, strength 0 where sum s_i = 0, and busyness 0 where its
// denominator is 0 with N_g,p = 2, a case IBSI gives no value for.
//
// Values are keyed <feature>__<roi>.

#include <utility>                  // std::pair

#include "test_2d_ngtdm_common.h"   // gtest, <string>, <vector>, the edge ROIs and their configs
#include "test_ref_vals.h"          // ref_vals_map

static const ref_vals_map<double> ngtdm_2d_pyradiomics_edges_ref_vals
{
    {"NGTDM_COARSENESS__shape", 0.19270876783181778},
    {"NGTDM_CONTRAST__shape", 0.16146952479338844},
    {"NGTDM_BUSYNESS__shape", 0.5596171802054155},
    {"NGTDM_COMPLEXITY__shape", 9.550924801509217},
    {"NGTDM_STRENGTH__shape", 1.5058477541628654},

    {"NGTDM_COARSENESS__constant", 1000000.0},
    {"NGTDM_CONTRAST__constant", 0.0},
    {"NGTDM_BUSYNESS__constant", 0.0},
    {"NGTDM_COMPLEXITY__constant", 0.0},
    {"NGTDM_STRENGTH__constant", 0.0},

    {"NGTDM_COARSENESS__equal_weighted_levels", 1.2857142857142856},
    {"NGTDM_CONTRAST__equal_weighted_levels", 0.06172839506172839},
    {"NGTDM_BUSYNESS__equal_weighted_levels", 0.0},
    {"NGTDM_COMPLEXITY__equal_weighted_levels", 0.25925925925925924},
    {"NGTDM_STRENGTH__equal_weighted_levels", 1.2}
};

// SPEC 7's exact tier, an absolute band: the two tools build the same matrix and differ only in
// summation order. The measured worst residual is 2.2e-16.
static const double ngtdm_2d_pyradiomics_edges_abs_tolerance = 1e-9;

static void assert_ngtdm_feature_edges_pyradiomics (const Feature2D& feature_, const std::string& feature_name)
{
    const std::pair<std::string, const std::vector<std::string>*> rois[] =
    {
        { "shape", &ngtdm_2d_edge_roi_shape },
        { "constant", &ngtdm_2d_edge_roi_constant },
        { "equal_weighted_levels", &ngtdm_2d_edge_roi_equal_weighted_levels }
    };

    for (const auto& roi : rois)
    {
        const std::string key = feature_name + "__" + roi.first;
        ASSERT_TRUE (ngtdm_2d_pyradiomics_edges_ref_vals.count(key) > 0) << key;
        const double want = ngtdm_2d_pyradiomics_edges_ref_vals.at(key);

        for (const auto& cfg : ngtdm_2d_edge_configs())
        {
            SCOPED_TRACE ("pyradiomics " + key + " " + cfg.name);
            const auto fvals = ngtdm_2d_edge_roi_values (*roi.second, cfg.offset, cfg.s);
            ASSERT_NEAR (fvals[(int)feature_][0], want, ngtdm_2d_pyradiomics_edges_abs_tolerance) << key;
        }
    }
}

void test_2d_ngtdm_coarseness_edges_pyradiomics()
{
    assert_ngtdm_feature_edges_pyradiomics (Nyxus::Feature2D::NGTDM_COARSENESS, "NGTDM_COARSENESS");
}

void test_2d_ngtdm_contrast_edges_pyradiomics()
{
    assert_ngtdm_feature_edges_pyradiomics (Nyxus::Feature2D::NGTDM_CONTRAST, "NGTDM_CONTRAST");
}

void test_2d_ngtdm_busyness_edges_pyradiomics()
{
    assert_ngtdm_feature_edges_pyradiomics (Nyxus::Feature2D::NGTDM_BUSYNESS, "NGTDM_BUSYNESS");
}

void test_2d_ngtdm_complexity_edges_pyradiomics()
{
    assert_ngtdm_feature_edges_pyradiomics (Nyxus::Feature2D::NGTDM_COMPLEXITY, "NGTDM_COMPLEXITY");
}

void test_2d_ngtdm_strength_edges_pyradiomics()
{
    assert_ngtdm_feature_edges_pyradiomics (Nyxus::Feature2D::NGTDM_STRENGTH, "NGTDM_STRENGTH");
}
