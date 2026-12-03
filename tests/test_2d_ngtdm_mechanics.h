#pragma once

#include <utility>                  // std::make_pair

#include "../src/nyx/features/ngtdm_formulas.h"   // Nyxus::NgtdmFormulas
#include "test_2d_ngtdm_common.h"   // gtest, <string>, <vector>, the fixtures

// Machinery checks for the 2D NGTDM feature class. SPEC 2 mechanics tier: these assert how the code
// behaves, not what a feature value should be, so they establish no vetting and carry no oracle
// token and no reference table.

// NGTDMFeature::n_levels is a STATIC, shared by every test in the binary and by every caller in a
// process. In IBSI mode it must not matter: ngtdm.cpp forces the grey-binning info to 0 whenever
// IBSI compliance is on, so the phantom's own levels are used whatever the static says.
//
// That immunity is the only reason the IBSI and mirp assertions are safe to run in a binary where
// another test sets the static to 100 -- so it is checked rather than assumed. Outside IBSI mode the
// static is decisive: the same fixture gives NGTDM_CONTRAST 3169.93 at 100 levels and 6634.50 at the
// default 0.
void test_2d_ngtdm_ibsi_mode_ignores_n_levels_mechanics()
{
    const Fsettings s = make_ngtdm2d_settings (true);

    // the feature is named in the loop's own list rather than hidden in a parallel array: the
    // coverage scanners read feature coverage off assertion and loop lines, so an array of enum
    // values with the names kept somewhere else makes this file look like it tests nothing
    for (const auto& f : { std::make_pair (Nyxus::Feature2D::NGTDM_COARSENESS, "NGTDM_COARSENESS"),
                           std::make_pair (Nyxus::Feature2D::NGTDM_CONTRAST, "NGTDM_CONTRAST"),
                           std::make_pair (Nyxus::Feature2D::NGTDM_BUSYNESS, "NGTDM_BUSYNESS"),
                           std::make_pair (Nyxus::Feature2D::NGTDM_COMPLEXITY, "NGTDM_COMPLEXITY"),
                           std::make_pair (Nyxus::Feature2D::NGTDM_STRENGTH, "NGTDM_STRENGTH") })
    {
        const std::vector<double> unset = ngtdm_2d_phantom_slice_values (f.first, s, 0);
        const std::vector<double> polluted = ngtdm_2d_phantom_slice_values (f.first, s, 100);

        ASSERT_EQ (unset.size(), polluted.size()) << f.second;
        for (size_t z = 0; z < unset.size(); z++)
        {
            SCOPED_TRACE (std::string ("MECHANICS__n_levels__") + f.second + "__z"
                          + std::to_string (z + 1));
            // bit-exact, not merely close: the setting is either read or it is not
            ASSERT_DOUBLE_EQ (unset[z], polluted[z]) << f.second;
        }
    }
}

// A ROI none of whose pixels has a ROI neighbour has an empty matrix. IBSI defines a feature only
// over pixels with a valid neighbourhood, so all five are undefined and every one is reported as the
// soft-NaN value, in IBSI mode and with no binning alike; MIRP reports NaN for the same ROI. The
// sentinel is a value no NGTDM feature takes, so equality with it is the empty-matrix path having
// run for that feature, not a value that came out at 0.
void test_2d_ngtdm_empty_matrix_mechanics()
{
    const double sentinel = -12345.0;
    for (Fsettings s : { make_ngtdm2d_settings (true), make_ngtdm2d_settings_greydepth (0) })
    {
        s[(int)NyxSetting::SOFTNAN].rval = sentinel;
        const auto fvals = ngtdm_2d_edge_roi_values (ngtdm_2d_edge_roi_no_neighbours, 0, s);
        for (const auto& f : { std::make_pair (Nyxus::Feature2D::NGTDM_COARSENESS, "NGTDM_COARSENESS"),
                               std::make_pair (Nyxus::Feature2D::NGTDM_CONTRAST, "NGTDM_CONTRAST"),
                               std::make_pair (Nyxus::Feature2D::NGTDM_BUSYNESS, "NGTDM_BUSYNESS"),
                               std::make_pair (Nyxus::Feature2D::NGTDM_COMPLEXITY, "NGTDM_COMPLEXITY"),
                               std::make_pair (Nyxus::Feature2D::NGTDM_STRENGTH, "NGTDM_STRENGTH") })
        {
            SCOPED_TRACE (std::string ("MECHANICS__empty_matrix__") + f.second
                          + (s[(int)NyxSetting::IBSI].bval ? "__ibsi" : "__greydepth0"));
            ASSERT_EQ (fvals[(int)f.first][0], sentinel) << f.second;
        }
    }

    // The same four pixels side by side do reach each other, so the sentinel above came from the
    // empty matrix and not from the ROI being refused for its size or its single level.
    Fsettings s = make_ngtdm2d_settings (true);
    s[(int)NyxSetting::SOFTNAN].rval = sentinel;
    const auto fvals = ngtdm_2d_edge_roi_values ({ "11", "11" }, 0, s);
    ASSERT_NE (fvals[(int)Nyxus::Feature2D::NGTDM_COARSENESS][0], sentinel);
}

// A ROI of one grey level reaches the formulas in every binning mode, not only in IBSI mode, so it
// gets IBSI's values (coarseness 10^6, the other four 0) with the default MATLAB-style bins, with
// PyRadiomics-style bins and with none. The ROI fills its bounding box: with the default bins a ROI
// that does not would gain the background as a second level. The values are those the
// ngtdm.mirp_edges and ngtdm.pyradiomics_edges recipes pin for the constant ROI; this checks that
// the binning mode does not stop a single-level ROI before them.
void test_2d_ngtdm_single_level_every_binning_mechanics()
{
    const double sentinel = -12345.0;
    for (int greydepth : { 128, -8, 0 })
    {
        Fsettings s = make_ngtdm2d_settings_greydepth (greydepth);
        s[(int)NyxSetting::SOFTNAN].rval = sentinel;
        const auto fvals = ngtdm_2d_edge_roi_values ({ "777", "777" }, 0, s);
        SCOPED_TRACE ("MECHANICS__single_level__greydepth" + std::to_string (greydepth));
        ASSERT_EQ (fvals[(int)Nyxus::Feature2D::NGTDM_COARSENESS][0], 1e6);
        ASSERT_EQ (fvals[(int)Nyxus::Feature2D::NGTDM_CONTRAST][0], 0.0);
        ASSERT_EQ (fvals[(int)Nyxus::Feature2D::NGTDM_BUSYNESS][0], 0.0);
        ASSERT_EQ (fvals[(int)Nyxus::Feature2D::NGTDM_COMPLEXITY][0], 0.0);
        ASSERT_EQ (fvals[(int)Nyxus::Feature2D::NGTDM_STRENGTH][0], 0.0);
    }
}

// Contrast divides by N_g,p (N_g,p - 1), which exceeds INT_MAX from N_g,p = 46,342; a 16-bit ROI read
// without binning can hold that many levels. A ROI that does would cost each pairwise feature about
// 4e9 iterations, so this drives the shared formula (ngtdm_formulas.h, which the 3D family calls too)
// with a two-row matrix and the level count set directly: the normaliser is the only place N_g,p
// enters, so the expected value is 0.5 / (N_g,p (N_g,p - 1)) exactly. 46,341 is the largest count whose
// product fits in an int and is the control. N_g,p goes through a volatile so no compiler can fold
// the product at compile time; UBSan, in the sanitizer gate, reports a signed product that overflows.
void test_2d_ngtdm_contrast_normaliser_mechanics()
{
    const std::vector<PixIntens> I = { 1, 2 };
    const std::vector<double> P = { 0.5, 0.5 }, S = { 1.0, 1.0 };
    const double Nvc = 2.0;     // so the second factor, sum s_i / Nvc, is 1

    for (int n : { 46341, 46342, 65536, 100000 })
    {
        volatile int Ngp = n;
        const double want = 0.5 / (double (n) * double (n - 1));
        SCOPED_TRACE ("MECHANICS__contrast_normaliser__Ngp" + std::to_string (n));
        ASSERT_DOUBLE_EQ (Nyxus::NgtdmFormulas::contrast (I, P, S, Ngp, Nvc), want);
    }
}

// Busyness is 0 where every i p_i is equal, a zero denominator (ngtdm_formulas.h). Levels 1 and 5 at
// counts 5 and 1 are such a matrix, but in double 1 * (5/6) - 5 * (1/6) is 1.1e-16, so a denominator
// summed in double is not 0 and the quotient is about 10^16. Levels 1 and 5 at counts 4 and 1 have
// i n_i one apart, so the denominator is truly not 0: 2 |4/5 - 5/5| = 0.4, and with S = {0.5, 2} the
// numerator is 4/5 * 0.5 + 1/5 * 2 = 0.8, so busyness is 2. This drives the shared formula, which
// the 3D family calls too, with the matrix set directly.
void test_2d_ngtdm_busyness_equal_products_mechanics()
{
    const std::vector<PixIntens> I = { 1, 5 };
    const std::vector<double> S = { 0.5, 2.0 };

    const std::vector<int> N_equal = { 5, 1 };
    const std::vector<double> P_equal = { 5.0 / 6.0, 1.0 / 6.0 };
    ASSERT_EQ (Nyxus::NgtdmFormulas::busyness (I, N_equal, P_equal, S, 2), 0.0);

    const std::vector<int> N_apart = { 4, 1 };
    const std::vector<double> P_apart = { 4.0 / 5.0, 1.0 / 5.0 };
    ASSERT_NEAR (Nyxus::NgtdmFormulas::busyness (I, N_apart, P_apart, S, 2), 2.0, 1e-12);
}

// The same two matrices built from ROIs, in IBSI mode and with no binning, at the ROI's own levels
// and raised by 9. "111" over "115": every pixel has a ROI neighbour, so levels 1 and 5 have counts
// 5 and 1 and busyness is 0. MIRP 2.6.0 and PyRadiomics 3.0.1 both give about 1.4e16 for this ROI:
// they compare the denominator summed in double with 0. "111" over "1.5": counts 4 and 1, s_1 = 3 and
// s_5 = 4 (the 8-neighbourhood means are 1, 2, 3, 1 for the level-1 pixels and 1 for the level-5
// one), so sum p_i s_i = 3.2, the denominator is 0.4 and busyness is 8, which both tools give too.
void test_2d_ngtdm_busyness_equal_products_roi_mechanics()
{
    for (const auto& c : ngtdm_2d_edge_configs())
    {
        SCOPED_TRACE ("MECHANICS__busyness_equal_products__" + c.name);
        const auto equal = ngtdm_2d_edge_roi_values ({ "111", "115" }, c.offset, c.s);
        ASSERT_EQ (equal[(int)Nyxus::Feature2D::NGTDM_BUSYNESS][0], 0.0);
        const auto apart = ngtdm_2d_edge_roi_values ({ "111", "1.5" }, c.offset, c.s);
        ASSERT_NEAR (apart[(int)Nyxus::Feature2D::NGTDM_BUSYNESS][0], 8.0, 1e-12);
    }
}

// The fixture helper restores the static it borrows. Without this, the order tests happen to run in
// would decide what a later non-IBSI NGTDM test computes.
void test_2d_ngtdm_slice_helper_restores_n_levels_mechanics()
{
    const int before = NGTDMFeature::n_levels;
    ngtdm_2d_phantom_slice_values (Nyxus::Feature2D::NGTDM_CONTRAST,
                                   make_ngtdm2d_settings (false), 100);
    ASSERT_EQ (NGTDMFeature::n_levels, before);
}
