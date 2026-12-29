#pragma once

#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <tuple>
#include "../src/nyx/environment.h"
#include "../src/nyx/featureset.h"
#include "../src/nyx/roi_cache.h"
#include "../src/nyx/features/3d_glcm.h"
#include "../src/nyx/helpers/fsystem.h"
#include "test_ref_vals.h"   // ref_vals_map, and the <string> / <vector> it already includes
#include "test_3d_glcm_common.h"     // run_3d_glcm_asym, the asymmetric 5 x 5 x 3 box

// Drift guards on the segmented phantom (ut_inten.nii + ut_mask57.nii, label 57), at GLCM grey depth
// -100 (PyRadiomics-style binning, binCount 100), offset 1, averaged over the 13 3D angles. That
// binning counts every voxel pair in both orders, so the co-occurrence matrices are symmetric and no
// value of this table depends on which marginal a definition reads; the grey64 table below guards the
// asymmetric matrices. Nyxus' own output, so these claim no oracle (SPEC 1); the implementation is
// vetted against PyRadiomics on the compat phantom in test_3d_glcm_pyradiomics.h.
//
// Regenerate with test_3d_glcm_dump_regression() below.
//
// Two properties any regenerated set must keep, both checkable by eye: ID, IDM, IDN, IDMN and JMAX
// are bounded in [0,1] by construction, and SUMVARIANCE == CLUTEND / DIS == DIFAVE hold exactly (to
// ~1e-15). Why these values replaced the ones this file used to carry:
// tests/vetting/audit/glcm_3d_pyradiomics_vetting_report.md.
static const ref_vals_map<double> glcm_3d_regression_ref_vals
{
    {"3GLCM_ACOR", 2864.4036927337511},
    {"3GLCM_ASM", 0.00075632811401173821},
    {"3GLCM_CLUPROM", 17176172.731148321},
    {"3GLCM_CLUSHADE", 16474.460141543663},
    {"3GLCM_CLUTEND", 3070.5732092569574},
    {"3GLCM_CONTRAST", 105.49729387931679},
    {"3GLCM_CORRELATION", 0.93322047637351058},
    {"3GLCM_DIFAVE", 6.8734913176894725},
    {"3GLCM_DIFENTRO", 4.1849916431761667},
    {"3GLCM_DIFVAR", 55.221738206074143},
    {"3GLCM_DIS", 6.8734913176894974},
    {"3GLCM_ID", 0.27705716404219871},
    {"3GLCM_IDN", 0.939846148626171},
    {"3GLCM_IDM", 0.1933066324730974},
    {"3GLCM_IDMN", 0.99018160227583252},
    {"3GLCM_INFOMEAS1", -0.2870083573469876},
    {"3GLCM_INFOMEAS2", 0.9835240244988358},
    {"3GLCM_IV", 0.17398242245108428},
    {"3GLCM_JAVE", 46.073699428746984},
    {"3GLCM_JE", 11.316979486142573},
    {"3GLCM_JMAX", 0.0082741381486977333},
    {"3GLCM_JVAR", 794.01762578407022},
    {"3GLCM_SUMAVERAGE", 92.147398857493954},
    {"3GLCM_SUMENTROPY", 7.578343299408516},
    {"3GLCM_SUMVARIANCE", 3070.5732092569574}
};

// Defined once, in test_3d_glcm_pyradiomics.h. Every 3D header that needs the segmented phantom
// forward-declares it instead of carrying its own copy -- two definitions in the single
// test_all.cc translation unit is a redefinition error, which is what kept this file out of the
// build (and with it, the 25 assertions below).
static std::tuple<std::string, std::string, int> get_3d_segmented_phantom();

// Computes one feature on the segmented phantom for the -100/binCount regression assert helper
// below. ASSERT_* needs void return, so callers must check ::testing::Test::HasFatalFailure()
// before touching fvals.
static void run_3d_glcm_feature_pipeline (Environment& e, const std::string& fname,
    const Nyxus::Feature3D& expecting_fcode, int grey_depth, int glcm_grey_depth,
    int& label_out, int& fcode_out)
{
    // get segment info
    auto [ipath, mpath, label] = get_3d_segmented_phantom();
    ASSERT_TRUE(fs::exists(ipath));
    ASSERT_TRUE(fs::exists(mpath));

    // slide -> dataset -> prescan
    e.dataset.dataset_props.reserve(1);
    SlideProps& sp = e.dataset.dataset_props.emplace_back(ipath, mpath);
    ASSERT_TRUE(scan_slide_props(sp, 3, e.anisoOptions, e.use_physical_spacing(), e.fpimageOptions, e.resultOptions.need_annotation()));
    e.dataset.update_dataset_props_extrema();

    // properties of specific ROIs sitting in 'e.uniqueLabels'
    clear_slide_rois(e.uniqueLabels, e.roiData);
    ASSERT_TRUE(gatherRoisMetrics_3D(e, 0/*slide_index*/, ipath, mpath, 0/*t_index*/, 0/*channel*/));

    // voxel clouds
    std::vector<int> batch = { label };   // expecting this roi label after metrics gathering
    ASSERT_TRUE(scanTrivialRois_3D(e, batch, ipath, mpath, 0/*t_index*/, 0/*channel*/));

    // buffers
    ASSERT_NO_THROW(allocateTrivialRoisBuffers_3D(batch, e.roiData, e.hostCache));

    // common feature extraction settings
    Fsettings s;
    s.resize((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::SOFTNAN].rval = 0.0;
    s[(int)NyxSetting::TINY].rval = 0.0;
    s[(int)NyxSetting::SINGLEROI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = grey_depth;
    s[(int)NyxSetting::PIXELSIZEUM].rval = 100;
    s[(int)NyxSetting::PIXELDISTANCE].ival = 5;
    s[(int)NyxSetting::USEGPU].bval = false;
    s[(int)NyxSetting::VERBOSLVL].ival = 0;
    s[(int)NyxSetting::IBSI].bval = false;

    // GLCM-specific feature settings
    s[(int)NyxSetting::GLCM_GREYDEPTH].ival = glcm_grey_depth;   // sign selects binCount (-) vs fixed-level (+) grey-binning
    s[(int)NyxSetting::GLCM_OFFSET].ival = 1;
    s[(int)NyxSetting::GLCM_SPARSEINTENS].bval = true;

    // make it find the feature code by name
    int fcode = -1;
    ASSERT_TRUE(e.theFeatureSet.find_3D_FeatureByString(fname, fcode));
    // ... and that it's the feature we expect
    ASSERT_TRUE((int)expecting_fcode == fcode);

    // extract the feature
    LR& r = e.roiData[label];
    ASSERT_NO_THROW(r.initialize_fvals());
    D3_GLCM_feature f;
    ASSERT_NO_THROW(f.calculate(r, s));
    f.save_value(r.fvals);

    label_out = label;
    fcode_out = fcode;
}

void assert_3d_glcm_feature_regression (const Nyxus::Feature3D& expecting_fcode, const std::string& fname)
{
    // check that requested feature exists
    auto iter = glcm_3d_regression_ref_vals.find(fname);
    ASSERT_TRUE(iter != glcm_3d_regression_ref_vals.end());

    Environment e;
    int label = -1, fcode = -1;
    run_3d_glcm_feature_pipeline(e, fname, expecting_fcode, 100, -100, label, fcode);
    if (::testing::Test::HasFatalFailure()) return;

    // aggregate angled subfeatures (13 angles for 3D)
    D3_GLCM_feature f;
    double atot = f.calc_ave(e.roiData[label].fvals[fcode]);

    // verdict, at rel=1e-8: a full-precision drift guard on Nyxus' own values, with headroom over
    // the fast_log10-derived (3d_glcm.cpp) compiler-rounding residuals measured on INFOMEAS1/2 and
    // DIFENTRO (up to rel 3.6e-9).
    ASSERT_TRUE(agrees_gt(atot, glcm_3d_regression_ref_vals.at(fname), 1.e8)) << fname;
}

// Regenerates every golden in glcm_3d_regression_ref_vals at full precision, in the exact shape the
// table wants. Run it with
//     runAllTests --gtest_filter=*3D_GLCM_DUMP_REGRESSION*
// and paste the output over the table above. These are Nyxus' own values on the ut_ phantom, so the
// only honest way to refresh them is to read them out of the same code path the assertions use --
// which is what this does, via the shared assert helper's settings.
void test_3d_glcm_dump_regression()
{
    auto [ipath, mpath, label] = get_3d_segmented_phantom();
    ASSERT_TRUE(fs::exists(ipath));
    ASSERT_TRUE(fs::exists(mpath));

    Environment e;
    e.dataset.dataset_props.reserve(1);
    SlideProps& sp = e.dataset.dataset_props.emplace_back(ipath, mpath);
    ASSERT_TRUE(scan_slide_props(sp, 3, e.anisoOptions, e.use_physical_spacing(), e.fpimageOptions, e.resultOptions.need_annotation()));
    e.dataset.update_dataset_props_extrema();

    clear_slide_rois(e.uniqueLabels, e.roiData);
    ASSERT_TRUE(gatherRoisMetrics_3D(e, 0/*slide_index*/, ipath, mpath, 0/*t_index*/, 0/*channel*/));

    std::vector<int> batch = { label };
    ASSERT_TRUE(scanTrivialRois_3D(e, batch, ipath, mpath, 0/*t_index*/, 0/*channel*/));
    ASSERT_NO_THROW(allocateTrivialRoisBuffers_3D(batch, e.roiData, e.hostCache));

    Fsettings s;
    s.resize((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::SOFTNAN].rval = 0.0;
    s[(int)NyxSetting::TINY].rval = 0.0;
    s[(int)NyxSetting::SINGLEROI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = 100;
    s[(int)NyxSetting::PIXELSIZEUM].rval = 100;
    s[(int)NyxSetting::PIXELDISTANCE].ival = 5;
    s[(int)NyxSetting::USEGPU].bval = false;
    s[(int)NyxSetting::VERBOSLVL].ival = 0;
    s[(int)NyxSetting::IBSI].bval = false;
    s[(int)NyxSetting::GLCM_GREYDEPTH].ival = -100;
    s[(int)NyxSetting::GLCM_OFFSET].ival = 1;
    s[(int)NyxSetting::GLCM_SPARSEINTENS].bval = true;

    LR& r = e.roiData[label];
    ASSERT_NO_THROW(r.initialize_fvals());
    D3_GLCM_feature f;
    ASSERT_NO_THROW(f.calculate(r, s));
    f.save_value(r.fvals);

    std::cout << "[3DGLCM-REGEN]\n";
    for (const auto& nv : glcm_3d_regression_ref_vals)
    {
        int fcode = -1;
        ASSERT_TRUE(e.theFeatureSet.find_3D_FeatureByString(nv.first, fcode));
        std::cout << "[3DGLCM-REGEN]    {\"" << nv.first << "\", "
                  << std::setprecision(17) << f.calc_ave(r.fvals[fcode]) << "},\n";
    }
}

void test_3d_glcm_acor_regression()
{
    assert_3d_glcm_feature_regression (Nyxus::Feature3D::GLCM_ACOR, "3GLCM_ACOR");
}

void test_3d_glcm_asm_regression()
{
    assert_3d_glcm_feature_regression (Nyxus::Feature3D::GLCM_ASM, "3GLCM_ASM");
}

void test_3d_glcm_cluprom_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_CLUPROM, "3GLCM_CLUPROM");
}

void test_3d_glcm_clushade_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_CLUSHADE, "3GLCM_CLUSHADE");
}

void test_3d_glcm_clutend_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_CLUTEND, "3GLCM_CLUTEND");
}

void test_3d_glcm_contrast_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_CONTRAST, "3GLCM_CONTRAST");
}

void test_3d_glcm_correlation_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_CORRELATION, "3GLCM_CORRELATION");
}

void test_3d_glcm_difference_average_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_DIFAVE, "3GLCM_DIFAVE");
}

void test_3d_glcm_difference_entropy_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_DIFENTRO, "3GLCM_DIFENTRO");
}

void test_3d_glcm_difference_variance_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_DIFVAR, "3GLCM_DIFVAR");
}

void test_3d_glcm_dis_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_DIS, "3GLCM_DIS");
}

void test_3d_glcm_id_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_ID, "3GLCM_ID");
}

void test_3d_glcm_idn_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_IDN, "3GLCM_IDN");
}

void test_3d_glcm_idm_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_IDM, "3GLCM_IDM");
}

void test_3d_glcm_idmn_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_IDMN, "3GLCM_IDMN");
}

void test_3d_glcm_infomeas1_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_INFOMEAS1, "3GLCM_INFOMEAS1");
}

void test_3d_glcm_infomeas2_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_INFOMEAS2, "3GLCM_INFOMEAS2");
}

void test_3d_glcm_iv_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_IV, "3GLCM_IV");
}

void test_3d_glcm_jave_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_JAVE, "3GLCM_JAVE");
}

void test_3d_glcm_je_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_JE, "3GLCM_JE");
}

void test_3d_glcm_jmax_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_JMAX, "3GLCM_JMAX");
}

void test_3d_glcm_jvar_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_JVAR, "3GLCM_JVAR");
}

void test_3d_glcm_sum_average_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_SUMAVERAGE, "3GLCM_SUMAVERAGE");
}

void test_3d_glcm_sum_entropy_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_SUMENTROPY, "3GLCM_SUMENTROPY");
}

void test_3d_glcm_sum_variance_regression()
{
    assert_3d_glcm_feature_regression(Nyxus::Feature3D::GLCM_SUMVARIANCE, "3GLCM_SUMVARIANCE");
}

// -----------------------------------------------------------------------------------------------
// "grey64" profile: the asymmetric 5 x 5 x 3 box of test_3d_glcm_common.h at the default binning,
// GLCM_GREYDEPTH=+64 -- a positive value, which bin_roi_3d (3d_ooc_volume.h) routes through
// matlab_grey_binning (a FIXED 64-level count). Each ordered pair is counted once, so the matrices
// are asymmetric; test_3d_glcm_asymmetric_fixture_grey64_mechanics holds the box's marginals apart.
//
// Every one of these 36 features is independently oracle-vetted against PyRadiomics in
// test_3d_glcm_pyradiomics.h, under PyRadiomics-style binning (some directly, some by the
// same-value identity trick documented there). This table claims no vetting of its own (SPEC 1):
// it is a drift guard on the default configuration's asymmetric matrices.
// History: tests/vetting/audit/glcm_3d_golden_regen.md, "grey64 table and the retired Wave-9 sweep".
static const ref_vals_map<std::vector<double>> glcm_3d_regression_grey64_ref_vals
{
	{ "3GLCM_ACOR_AVE", { 929.65298076923079 } },
	{ "3GLCM_ASM_AVE", { 0.078593776709401722 } },
	{ "3GLCM_CLUPROM_AVE", { 909461.35931910062 } },
	{ "3GLCM_CLUSHADE_AVE", { 5732.9431130090088 } },
	{ "3GLCM_CLUTEND_AVE", { 597.02166781517087 } },
	{ "3GLCM_CONTRAST_AVE", { 740.86230769230758 } },
	{ "3GLCM_CORRELATION_AVE", { -0.10473817024873613 } },
	{ "3GLCM_DIFAVE_AVE", { 21.435192307692304 } },
	{ "3GLCM_DIFENTRO_AVE", { 2.4949139169240606 } },
	{ "3GLCM_DIFVAR_AVE", { 275.80135077457265 } },
	{ "3GLCM_DIS", { 21.65625, 21.175000000000001, 21.5625, 19.224999999999998, 18.52, 16.699999999999996, 24.0625, 20.5, 23.21875, 25.104166666666664, 22.25, 24.583333333333332, 20.100000000000001 } },
	{ "3GLCM_DIS_AVE", { 21.435192307692304 } },
	{ "3GLCM_ENERGY", { 0.078125, 0.078750000000000014, 0.078125, 0.080000000000000016, 0.075200000000000017, 0.07375000000000001, 0.08203125, 0.081250000000000017, 0.080078125, 0.080729166666666671, 0.083888888888888902, 0.078125, 0.07166666666666667 } },
	{ "3GLCM_ENERGY_AVE", { 0.078593776709401722 } },
	{ "3GLCM_ENTROPY", { 3.8642145618796349, 3.8128993511199951, 3.7772860825061798, 3.9217309296131124, 3.871458263397217, 3.981908375024795, 3.7772860825061798, 3.8235354363918299, 3.850571520626545, 3.7621563076972953, 3.7665186444918319, 3.8251151343186689, 4.0227514624595644 } },
	{ "3GLCM_ENTROPY_AVE", { 3.8505717040025265 } },
	{ "3GLCM_HOM1", { 0.25357619810744814, 0.26166488603988602, 0.25283533017908016, 0.33192918192918186, 0.31377635327635328, 0.29013456450956449, 0.19113470441595437, 0.33028439153439149, 0.2515888914326414, 0.16368220899470898, 0.23459740876407539, 0.16463611619861615, 0.23734856193189524 } },
	{ "3GLCM_HOM1_AVE", { 0.25209144594721516 } },
	{ "3GLCM_HOM2_AVE", { 0.21894518933660267 } },
	{ "3GLCM_HOM2", { 0.22090504393546026, 0.22743392458764447, 0.22078827804004642, 0.30202863607175534, 0.28214096834667679, 0.25283242858745308, 0.15821245105620252, 0.30188022104293427, 0.22070869716861352, 0.12743047468005866, 0.20205255608015399, 0.12753860616794793, 0.20233517561088718 } },
	{ "3GLCM_ID_AVE", { 0.25209144594721516 } },
	{ "3GLCM_IDM_AVE", { 0.21894518933660267 } },
	{ "3GLCM_IDMN_AVE", { 0.87064388581287544 } },
	{ "3GLCM_IDN_AVE", { 0.77780105138589184 } },
	{ "3GLCM_INFOMEAS1_AVE", { -0.12914863540054025 } },
	{ "3GLCM_INFOMEAS2_AVE", { 0.64551724700150259 } },
	{ "3GLCM_IV_AVE", { 0.0022252753386956389 } },
	{ "3GLCM_JAVE_AVE", { 30.909967948717949 } },
	{ "3GLCM_JE_AVE", { 3.8505717040025265 } },
	{ "3GLCM_JMAX_AVE", { 0.13006410256410256 } },
	{ "3GLCM_JVAR_AVE", { 331.40984987980767 } },
	{ "3GLCM_SUMAVERAGE_AVE", { 62.141730769230769 } },
	{ "3GLCM_SUMENTROPY_AVE", { 2.9091346042507733 } },
	{ "3GLCM_SUMVARIANCE", { 606.1083984375, 528.39437500000008, 630.9375, 661.44937499999992, 704.31359999999995, 839.94999999999982, 541.74609375, 554.62749999999994, 506.1083984375, 471.74956597222217, 548.93638888888893, 455.83159722222229, 711.12888888888892 } },
	{ "3GLCM_SUMVARIANCE_AVE", { 597.02166781517087 } },
	{ "3GLCM_VARIANCE", { 343.83984375, 308.38999999999999, 336.52734375, 335.2193749999999, 327.31839999999994, 326.11937499999999, 337.6240234375, 320.83749999999998, 343.83984375, 349.82638888888886, 316.78222222222223, 333.41623263888891, 328.58749999999998 } },
	{ "3GLCM_VARIANCE_AVE", { 331.40984987980767 } },
};

// Regenerates glcm_3d_regression_grey64_ref_vals at full precision, in the table's own shape: one
// value for an _AVE feature, the 13 angled values otherwise.
//     runAllTests --gtest_filter=*3D_GLCM_GREY64_DUMP_REGRESSION*
void test_3d_glcm_grey64_dump_regression()
{
    const auto fv = run_3d_glcm_asym (false, 0.);

    for (const auto& kv : glcm_3d_regression_grey64_ref_vals)
    {
        const auto& v = fv[(int)Nyxus::UserFacing_3D_featureNames.at (kv.first)];
        const std::size_t n = kv.second.size() == 1 ? 1 : v.size();
        std::cout << "[3DGLCM-GREY64-REGEN]\t{ \"" << kv.first << "\", { ";
        for (std::size_t i = 0; i < n; i++)
            std::cout << (i ? ", " : "") << std::setprecision(17) << v[i];
        std::cout << " } },\n";
    }
}

// Every value of the feature on the box, one per direction or the one _AVE value, against the table.
static void assert_3d_glcm_feature_grey64_regression (const Nyxus::Feature3D& expecting_fcode, const std::string& fname)
{
    auto iter = glcm_3d_regression_grey64_ref_vals.find(fname);
    ASSERT_TRUE(iter != glcm_3d_regression_grey64_ref_vals.end()) << fname;
    ASSERT_EQ((int)Nyxus::UserFacing_3D_featureNames.at(fname), (int)expecting_fcode);

    const auto fv = run_3d_glcm_asym (false, 0.);
    const auto& actual = fv[(int)expecting_fcode];
    const auto& expected = iter->second;
    ASSERT_EQ(expected.size(), actual.size()) << fname;
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_TRUE(agrees_gt(actual[i], expected[i], 1.e8)) << fname << "[" << i << "]";
}

void test_3d_glcm_acor_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_ACOR_AVE, "3GLCM_ACOR_AVE"); }
void test_3d_glcm_asm_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_ASM_AVE, "3GLCM_ASM_AVE"); }
void test_3d_glcm_cluprom_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_CLUPROM_AVE, "3GLCM_CLUPROM_AVE"); }
void test_3d_glcm_clushade_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_CLUSHADE_AVE, "3GLCM_CLUSHADE_AVE"); }
void test_3d_glcm_clutend_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_CLUTEND_AVE, "3GLCM_CLUTEND_AVE"); }
void test_3d_glcm_contrast_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_CONTRAST_AVE, "3GLCM_CONTRAST_AVE"); }
void test_3d_glcm_correlation_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_CORRELATION_AVE, "3GLCM_CORRELATION_AVE"); }
void test_3d_glcm_difave_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_DIFAVE_AVE, "3GLCM_DIFAVE_AVE"); }
void test_3d_glcm_difentro_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_DIFENTRO_AVE, "3GLCM_DIFENTRO_AVE"); }
void test_3d_glcm_difvar_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_DIFVAR_AVE, "3GLCM_DIFVAR_AVE"); }
void test_3d_glcm_dis_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_DIS, "3GLCM_DIS"); }
void test_3d_glcm_dis_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_DIS_AVE, "3GLCM_DIS_AVE"); }
void test_3d_glcm_energy_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_ENERGY, "3GLCM_ENERGY"); }
void test_3d_glcm_energy_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_ENERGY_AVE, "3GLCM_ENERGY_AVE"); }
void test_3d_glcm_entropy_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_ENTROPY, "3GLCM_ENTROPY"); }
void test_3d_glcm_entropy_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_ENTROPY_AVE, "3GLCM_ENTROPY_AVE"); }
void test_3d_glcm_hom1_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_HOM1, "3GLCM_HOM1"); }
void test_3d_glcm_hom1_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_HOM1_AVE, "3GLCM_HOM1_AVE"); }
void test_3d_glcm_hom2_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_HOM2, "3GLCM_HOM2"); }
void test_3d_glcm_hom2_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_HOM2_AVE, "3GLCM_HOM2_AVE"); }
void test_3d_glcm_idmn_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_IDMN_AVE, "3GLCM_IDMN_AVE"); }
void test_3d_glcm_idm_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_IDM_AVE, "3GLCM_IDM_AVE"); }
void test_3d_glcm_idn_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_IDN_AVE, "3GLCM_IDN_AVE"); }
void test_3d_glcm_id_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_ID_AVE, "3GLCM_ID_AVE"); }
void test_3d_glcm_infomeas1_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_INFOMEAS1_AVE, "3GLCM_INFOMEAS1_AVE"); }
void test_3d_glcm_infomeas2_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_INFOMEAS2_AVE, "3GLCM_INFOMEAS2_AVE"); }
void test_3d_glcm_iv_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_IV_AVE, "3GLCM_IV_AVE"); }
void test_3d_glcm_jave_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_JAVE_AVE, "3GLCM_JAVE_AVE"); }
void test_3d_glcm_je_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_JE_AVE, "3GLCM_JE_AVE"); }
void test_3d_glcm_jmax_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_JMAX_AVE, "3GLCM_JMAX_AVE"); }
void test_3d_glcm_jvar_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_JVAR_AVE, "3GLCM_JVAR_AVE"); }
void test_3d_glcm_sumaverage_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_SUMAVERAGE_AVE, "3GLCM_SUMAVERAGE_AVE"); }
void test_3d_glcm_sumentropy_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_SUMENTROPY_AVE, "3GLCM_SUMENTROPY_AVE"); }
void test_3d_glcm_sumvariance_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_SUMVARIANCE, "3GLCM_SUMVARIANCE"); }
void test_3d_glcm_sumvariance_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_SUMVARIANCE_AVE, "3GLCM_SUMVARIANCE_AVE"); }
void test_3d_glcm_variance_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_VARIANCE, "3GLCM_VARIANCE"); }
void test_3d_glcm_variance_ave_grey64_regression() { assert_3d_glcm_feature_grey64_regression(Nyxus::Feature3D::GLCM_VARIANCE_AVE, "3GLCM_VARIANCE_AVE"); }

