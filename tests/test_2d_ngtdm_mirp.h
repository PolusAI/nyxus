#pragma once

#include <utility>                  // std::pair

#include "test_2d_ngtdm_common.h"   // gtest, <string>, <vector>, the fixtures and the mean helper
#include "test_ref_vals.h"          // ref_vals_map

// mirp goldens for the 2D NGTDM family (SPEC 6.4 provenance).
// tool=mirp 2.6.0; env=nyxus_mirp (conda); recipe=ngtdm.ibsi_phantom_2d, i.e. the four IBSI
// digital-phantom slices from test_data.h featurised one at a time, with by_slice=True and
// base_discretisation_method="none" (the phantom is already discrete 1..6), which is what Nyxus
// computes in IBSI mode; generator=tests/vetting/oracles/gen_ngtdm_mirp.py.
//
// mirp and Nyxus discretise the phantom the same way and walk the same d=1 8-neighbourhood, so
// nothing but floating-point summation order separates them: the values agree to a worst residual of
// 3.6e-15 absolute and 3.2e-16 relative, they are not bit-identical. That is why all five features
// assert at SPEC 7's "exact" tier -- an ABSOLUTE 1e-9 band -- rather than at a cross-tool relative
// one. PyRadiomics 3.0.1 was run on the same fixture and recipe and agrees with these goldens to
// 1.6e-16; it is not pinned separately because a second table identical to this one is redundancy
// rather than coverage. See tests/vetting/audit/ngtdm_2d_mirp_vetting_report.md.
//
// test_2d_ngtdm_ibsi.h pins the same quantities as published IBSI consensus values, quoted to three
// significant figures, and therefore asserts at rel=1e-2: IBSI fixes the definition, mirp fixes the
// digits.
//
// TWO TABLES, because a mean cannot vet the four values behind it: errors in two slices that cancel
// leave the average unmoved, and a discrepancy confined to one slice reaches it quartered.
// ngtdm_2d_mirp_slice_ref_vals holds mirp's value for each phantom slice on its own,
// ngtdm_2d_mirp_ref_vals the four-slice mean, and every assertion below checks both.
static const ref_vals_map<double> ngtdm_2d_mirp_ref_vals
{
    {"NGTDM_COARSENESS", 0.12051055470374192},
    {"NGTDM_CONTRAST", 0.9252630132885581},
    {"NGTDM_BUSYNESS", 2.9887939543849873},
    {"NGTDM_COMPLEXITY", 10.400131856837582},
    {"NGTDM_STRENGTH", 2.8763659173789415}
};

// mirp's value for each phantom slice on its own, keyed <feature>_z<slice>, from the same run and
// at the same config as the means above.
static const ref_vals_map<double> ngtdm_2d_mirp_slice_ref_vals
{
    {"NGTDM_COARSENESS_z1", 0.1003260596940055}, {"NGTDM_COARSENESS_z2", 0.1063128234847425},
    {"NGTDM_COARSENESS_z3", 0.13481363996827916}, {"NGTDM_COARSENESS_z4", 0.14058969566794052},

    {"NGTDM_CONTRAST_z1", 1.6362843750000002}, {"NGTDM_CONTRAST_z2", 0.691729844000583},
    {"NGTDM_CONTRAST_z3", 0.7298857259166641}, {"NGTDM_CONTRAST_z4", 0.6431521082369848},

    {"NGTDM_BUSYNESS_z1", 2.1668478260869564}, {"NGTDM_BUSYNESS_z2", 2.2912545787545793},
    {"NGTDM_BUSYNESS_z3", 3.940625}, {"NGTDM_BUSYNESS_z4", 3.556448412698413},

    {"NGTDM_COMPLEXITY_z1", 10.750942513368985}, {"NGTDM_COMPLEXITY_z2", 14.882002533807048},
    {"NGTDM_COMPLEXITY_z3", 8.37328431372549}, {"NGTDM_COMPLEXITY_z4", 7.594298066448804},

    {"NGTDM_STRENGTH_z1", 1.7958446251129176}, {"NGTDM_STRENGTH_z2", 2.5242791143458305},
    {"NGTDM_STRENGTH_z3", 3.5422771781859765}, {"NGTDM_STRENGTH_z4", 3.6430627518710423}
};

// SPEC 7's exact tier verbatim: an absolute band, so ASSERT_NEAR rather than the relative agrees_gt
// the looser-tiered files use. Measured worst residual over the 25 comparisons this band covers
// (5 features x 4 slices, plus 5 means) is 3.6e-15, on NGTDM_COMPLEXITY slice 2 -- six orders inside
// the band. The relative worst is 3.2e-16, on NGTDM_CONTRAST slice 2, so neither reading of
// "agreement" is anywhere near 1e-9.
static const double ngtdm_2d_mirp_abs_tolerance = 1e-9;

static void assert_ngtdm_feature_mirp (const Feature2D& feature_, const std::string& feature_name)
{
    const Fsettings s = make_ngtdm2d_settings (true);

    // per slice first: this is what a mean cannot check. n_levels is irrelevant in IBSI mode and is
    // passed as the default 0 rather than the regression file's 100, which the assertions confirm.
    const std::vector<double> per_slice = ngtdm_2d_phantom_slice_values (feature_, s, 0);
    ASSERT_EQ (per_slice.size(), 4u) << feature_name;

    for (size_t z = 0; z < per_slice.size(); z++)
    {
        const std::string key = feature_name + "_z" + std::to_string (z + 1);
        SCOPED_TRACE ("mirp " + key);
        ASSERT_TRUE (ngtdm_2d_mirp_slice_ref_vals.count(key) > 0) << key;
        ASSERT_NEAR (per_slice[z], ngtdm_2d_mirp_slice_ref_vals.at(key),
                     ngtdm_2d_mirp_abs_tolerance) << key;
    }

    // then the four-slice mean, the quantity IBSI publishes -- averaged from the very values just
    // asserted, so the mean covers those and not a second run of the same four featurisations
    SCOPED_TRACE ("mirp " + feature_name);
    ASSERT_TRUE (ngtdm_2d_mirp_ref_vals.count(feature_name) > 0) << feature_name;
    ASSERT_NEAR (ngtdm_2d_phantom_slice_mean (per_slice), ngtdm_2d_mirp_ref_vals.at(feature_name),
                 ngtdm_2d_mirp_abs_tolerance) << feature_name;
}

// mirp goldens for the 2D NGTDM edge ROIs (SPEC 6.4 provenance).
// tool=mirp 2.6.0; env=nyxus_mirp (conda); recipe=ngtdm.mirp_edges, i.e. the bench_ngtdm2d_edge_rois
// ROIs of test_2d_ngtdm_common.h, each featurised on its own with by_slice=True and
// base_discretisation_method="none" at the ROI's own levels; generator=tests/vetting/oracles/
// gen_ngtdm_mirp.py, which also runs every ROI raised by 9 under fixed_bin_number (one bin per
// level from the ROI's lowest) and checks that it gives the same five values.
//
// Each ROI reaches one edge of the IBSI definitions (ibsi.readthedocs.io, "Neighbourhood grey tone
// difference based features", IPET), which the assertions below quote:
//   shape_isolated        N_g,p counts only the levels with p_i > 0 (65HE, contrast): the isolated
//                         level 6 is not one of them.
//   constant              "Because sum p_i s_i potentially evaluates to 0, the maximum coarseness value
//                         is set to an arbitrary number of 10^6" (QCDE); "If N_g,p = 1, F_ngt.contrast
//                         = 0" (65HE); "If N_g,p = 1, F_ngt.busyness = 0" (NQ30); "If sum s_i = 0,
//                         F_ngt.strength = 0" (1X9X).
//   single_active_level   the same rules with a second level in the ROI whose only pixel has no
//                         neighbour: N_g,p is still 1.
//   equal_weighted_levels busyness divides by sum |i p_i - j p_j| = 0 with N_g,p = 2. IBSI gives no
//                         value for that case; mirp and PyRadiomics both return 0, and so does Nyxus.
//
// Values are keyed <feature>__<roi>.
static const ref_vals_map<double> ngtdm_2d_mirp_edges_ref_vals
{
    {"NGTDM_COARSENESS__shape_isolated", 0.1927087678318178},
    {"NGTDM_CONTRAST__shape_isolated", 0.1614695247933884},
    {"NGTDM_BUSYNESS__shape_isolated", 0.5596171802054154},
    {"NGTDM_COMPLEXITY__shape_isolated", 9.550924801509217},
    {"NGTDM_STRENGTH__shape_isolated", 1.5058477541628659},

    {"NGTDM_COARSENESS__constant", 1000000.0},
    {"NGTDM_CONTRAST__constant", 0.0},
    {"NGTDM_BUSYNESS__constant", 0.0},
    {"NGTDM_COMPLEXITY__constant", 0.0},
    {"NGTDM_STRENGTH__constant", 0.0},

    {"NGTDM_COARSENESS__single_active_level", 1000000.0},
    {"NGTDM_CONTRAST__single_active_level", 0.0},
    {"NGTDM_BUSYNESS__single_active_level", 0.0},
    {"NGTDM_COMPLEXITY__single_active_level", 0.0},
    {"NGTDM_STRENGTH__single_active_level", 0.0},

    {"NGTDM_COARSENESS__equal_weighted_levels", 1.2857142857142856},
    {"NGTDM_CONTRAST__equal_weighted_levels", 0.06172839506172839},
    {"NGTDM_BUSYNESS__equal_weighted_levels", 0.0},
    {"NGTDM_COMPLEXITY__equal_weighted_levels", 0.25925925925925924},
    {"NGTDM_STRENGTH__equal_weighted_levels", 1.2}
};

// SPEC 7's exact tier: an absolute band. The measured worst residual is 2.2e-16 on these
// ROIs; the values that are 0 or 10^6 are exact.
static const double ngtdm_2d_mirp_edges_abs_tolerance = 1e-9;

static void assert_ngtdm_feature_edges_mirp (const Feature2D& feature_, const std::string& feature_name)
{
    const std::pair<std::string, const std::vector<std::string>*> rois[] =
    {
        { "shape_isolated", &ngtdm_2d_edge_roi_shape_isolated },
        { "constant", &ngtdm_2d_edge_roi_constant },
        { "single_active_level", &ngtdm_2d_edge_roi_single_active_level },
        { "equal_weighted_levels", &ngtdm_2d_edge_roi_equal_weighted_levels }
    };

    for (const auto& roi : rois)
    {
        const std::string key = feature_name + "__" + roi.first;
        ASSERT_TRUE (ngtdm_2d_mirp_edges_ref_vals.count(key) > 0) << key;
        const double want = ngtdm_2d_mirp_edges_ref_vals.at(key);

        for (const auto& cfg : ngtdm_2d_edge_configs())
        {
            SCOPED_TRACE ("mirp " + key + " " + cfg.name);
            const auto fvals = ngtdm_2d_edge_roi_values (*roi.second, cfg.offset, cfg.s);
            ASSERT_NEAR (fvals[(int)feature_][0], want, ngtdm_2d_mirp_edges_abs_tolerance) << key;
        }
    }
}

void test_2d_ngtdm_coarseness_edges_mirp()
{
    assert_ngtdm_feature_edges_mirp (Nyxus::Feature2D::NGTDM_COARSENESS, "NGTDM_COARSENESS");
}

void test_2d_ngtdm_contrast_edges_mirp()
{
    assert_ngtdm_feature_edges_mirp (Nyxus::Feature2D::NGTDM_CONTRAST, "NGTDM_CONTRAST");
}

void test_2d_ngtdm_busyness_edges_mirp()
{
    assert_ngtdm_feature_edges_mirp (Nyxus::Feature2D::NGTDM_BUSYNESS, "NGTDM_BUSYNESS");
}

void test_2d_ngtdm_complexity_edges_mirp()
{
    assert_ngtdm_feature_edges_mirp (Nyxus::Feature2D::NGTDM_COMPLEXITY, "NGTDM_COMPLEXITY");
}

void test_2d_ngtdm_strength_edges_mirp()
{
    assert_ngtdm_feature_edges_mirp (Nyxus::Feature2D::NGTDM_STRENGTH, "NGTDM_STRENGTH");
}

void test_2d_ngtdm_coarseness_mirp()
{
    assert_ngtdm_feature_mirp (Nyxus::Feature2D::NGTDM_COARSENESS, "NGTDM_COARSENESS");
}

void test_2d_ngtdm_contrast_mirp()
{
    assert_ngtdm_feature_mirp (Nyxus::Feature2D::NGTDM_CONTRAST, "NGTDM_CONTRAST");
}

void test_2d_ngtdm_busyness_mirp()
{
    assert_ngtdm_feature_mirp (Nyxus::Feature2D::NGTDM_BUSYNESS, "NGTDM_BUSYNESS");
}

void test_2d_ngtdm_complexity_mirp()
{
    assert_ngtdm_feature_mirp (Nyxus::Feature2D::NGTDM_COMPLEXITY, "NGTDM_COMPLEXITY");
}

void test_2d_ngtdm_strength_mirp()
{
    assert_ngtdm_feature_mirp (Nyxus::Feature2D::NGTDM_STRENGTH, "NGTDM_STRENGTH");
}
