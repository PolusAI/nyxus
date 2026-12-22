#pragma once

#include "test_2d_moments_common.h"
#include "test_ref_vals.h"

static const ref_vals_list<GeomomentGoldenValue> moments_2d_skimage_shape_ref_vals{
	{Nyxus::Feature2D::SPAT_MOMENT_00, "SPAT_MOMENT_00", 1920},
	{Nyxus::Feature2D::SPAT_MOMENT_01, "SPAT_MOMENT_01", 37440},
	{Nyxus::Feature2D::SPAT_MOMENT_02, "SPAT_MOMENT_02", 985920},
	{Nyxus::Feature2D::SPAT_MOMENT_03, "SPAT_MOMENT_03", 29203200},
	{Nyxus::Feature2D::SPAT_MOMENT_10, "SPAT_MOMENT_10", 45120},
	{Nyxus::Feature2D::SPAT_MOMENT_11, "SPAT_MOMENT_11", 879840},
	{Nyxus::Feature2D::SPAT_MOMENT_12, "SPAT_MOMENT_12", 23169120},
	{Nyxus::Feature2D::SPAT_MOMENT_13, "SPAT_MOMENT_13", 686275200},
	{Nyxus::Feature2D::SPAT_MOMENT_20, "SPAT_MOMENT_20", 1428800},
	{Nyxus::Feature2D::SPAT_MOMENT_21, "SPAT_MOMENT_21", 27861600},
	{Nyxus::Feature2D::SPAT_MOMENT_22, "SPAT_MOMENT_22", 733688800},
	{Nyxus::Feature2D::SPAT_MOMENT_23, "SPAT_MOMENT_23", 21732048000},
	{Nyxus::Feature2D::SPAT_MOMENT_30, "SPAT_MOMENT_30", 50895360},
	{Nyxus::Feature2D::CENTRAL_MOMENT_00, "CENTRAL_MOMENT_00", 1920},
	{Nyxus::Feature2D::CENTRAL_MOMENT_01, "CENTRAL_MOMENT_01", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_02, "CENTRAL_MOMENT_02", 255840},
	{Nyxus::Feature2D::CENTRAL_MOMENT_03, "CENTRAL_MOMENT_03", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_10, "CENTRAL_MOMENT_10", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_11, "CENTRAL_MOMENT_11", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_12, "CENTRAL_MOMENT_12", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_13, "CENTRAL_MOMENT_13", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_20, "CENTRAL_MOMENT_20", 368480},
	{Nyxus::Feature2D::CENTRAL_MOMENT_21, "CENTRAL_MOMENT_21", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_22, "CENTRAL_MOMENT_22", 49099960},
	{Nyxus::Feature2D::CENTRAL_MOMENT_23, "CENTRAL_MOMENT_23", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_30, "CENTRAL_MOMENT_30", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_31, "CENTRAL_MOMENT_31", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_32, "CENTRAL_MOMENT_32", 0},
	{Nyxus::Feature2D::CENTRAL_MOMENT_33, "CENTRAL_MOMENT_33", 0},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_02, "NORM_CENTRAL_MOMENT_02", 0.06940104166666666},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_03, "NORM_CENTRAL_MOMENT_03", 0},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_11, "NORM_CENTRAL_MOMENT_11", 0},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_12, "NORM_CENTRAL_MOMENT_12", 0},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_20, "NORM_CENTRAL_MOMENT_20", 0.09995659722222222},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_21, "NORM_CENTRAL_MOMENT_21", 0},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_30, "NORM_CENTRAL_MOMENT_30", 0},
	{Nyxus::Feature2D::HU_M1, "HU_M1", 0.16935763888888888},
	{Nyxus::Feature2D::HU_M2, "HU_M2", 0.0009336419753086421},
	{Nyxus::Feature2D::HU_M3, "HU_M3", 0},
	{Nyxus::Feature2D::HU_M4, "HU_M4", 0},
	{Nyxus::Feature2D::HU_M5, "HU_M5", 0},	// exactly 0: the odd etas vanish on this symmetric fixture
	{Nyxus::Feature2D::HU_M6, "HU_M6", 0},
	{Nyxus::Feature2D::HU_M7, "HU_M7", -2.3604559630908652e-10},
};

static const ref_vals_list<GeomomentGoldenValue> moments_2d_skimage_intensity_ref_vals{
	{Nyxus::Feature2D::IMOM_RM_00, "IMOM_RM_00", 346635},
	{Nyxus::Feature2D::IMOM_RM_01, "IMOM_RM_01", 8040325},
	{Nyxus::Feature2D::IMOM_RM_02, "IMOM_RM_02", 227941125},
	{Nyxus::Feature2D::IMOM_RM_03, "IMOM_RM_03", 7040124229},
	{Nyxus::Feature2D::IMOM_RM_10, "IMOM_RM_10", 9253494},
	{Nyxus::Feature2D::IMOM_RM_11, "IMOM_RM_11", 210545686},
	{Nyxus::Feature2D::IMOM_RM_12, "IMOM_RM_12", 5925377592},
	{Nyxus::Feature2D::IMOM_RM_13, "IMOM_RM_13", 182290179472},
	{Nyxus::Feature2D::IMOM_RM_20, "IMOM_RM_20", 310000126},
	{Nyxus::Feature2D::IMOM_RM_21, "IMOM_RM_21", 6998259834},
	{Nyxus::Feature2D::IMOM_RM_22, "IMOM_RM_22", 196352705268},
	{Nyxus::Feature2D::IMOM_RM_23, "IMOM_RM_23", 6030684350556},
	{Nyxus::Feature2D::IMOM_RM_30, "IMOM_RM_30", 11405788056},
	{Nyxus::Feature2D::IMOM_CM_00, "IMOM_CM_00", 346635},
	{Nyxus::Feature2D::IMOM_CM_01, "IMOM_CM_01", -5.129550117999315e-10},
	{Nyxus::Feature2D::IMOM_CM_02, "IMOM_CM_02", 41442859.94994739},
	{Nyxus::Feature2D::IMOM_CM_03, "IMOM_CM_03", -169617579.29906213},
	{Nyxus::Feature2D::IMOM_CM_10, "IMOM_CM_10", 5.011315806768835e-10},
	{Nyxus::Feature2D::IMOM_CM_11, "IMOM_CM_11", -4092475.5980786635},
	{Nyxus::Feature2D::IMOM_CM_12, "IMOM_CM_12", 30294392.627443444},
	{Nyxus::Feature2D::IMOM_CM_13, "IMOM_CM_13", -1149919776.8029833},
	{Nyxus::Feature2D::IMOM_CM_20, "IMOM_CM_20", 62976163.595638104},
	{Nyxus::Feature2D::IMOM_CM_21, "IMOM_CM_21", 26193059.735960968},
	{Nyxus::Feature2D::IMOM_CM_22, "IMOM_CM_22", 7335096618.144124},
	{Nyxus::Feature2D::IMOM_CM_23, "IMOM_CM_23", -23452202622.584995},
	{Nyxus::Feature2D::IMOM_CM_30, "IMOM_CM_30", -232054083.1110376},
	{Nyxus::Feature2D::IMOM_CM_31, "IMOM_CM_31", -1540518263.574806},
	{Nyxus::Feature2D::IMOM_CM_32, "IMOM_CM_32", -16335606634.088764},
	{Nyxus::Feature2D::IMOM_CM_33, "IMOM_CM_33", -319341398857.8106},
	{Nyxus::Feature2D::IMOM_NCM_02, "IMOM_NCM_02", 0.0003449092922641194},
	{Nyxus::Feature2D::IMOM_NCM_03, "IMOM_NCM_03", -2.3976723321608506e-06},
	{Nyxus::Feature2D::IMOM_NCM_11, "IMOM_NCM_11", -3.405973583498507e-05},
	{Nyxus::Feature2D::IMOM_NCM_12, "IMOM_NCM_12", 4.282340741013065e-07},
	{Nyxus::Feature2D::IMOM_NCM_20, "IMOM_NCM_20", 0.0005241207783805112},
	{Nyxus::Feature2D::IMOM_NCM_21, "IMOM_NCM_21", 3.7025864231218435e-07},
	{Nyxus::Feature2D::IMOM_NCM_30, "IMOM_NCM_30", -3.280259374880525e-06},
	{Nyxus::Feature2D::IMOM_HU1, "IMOM_HU1", 0.0008690300706446306},
	{Nyxus::Feature2D::IMOM_HU2, "IMOM_HU2", 3.7112807351259333e-08},
	{Nyxus::Feature2D::IMOM_HU3, "IMOM_HU3", 2.6788774435431954e-11},
	{Nyxus::Feature2D::IMOM_HU4, "IMOM_HU4", 2.8991603200922661e-12},
	{Nyxus::Feature2D::IMOM_HU5, "IMOM_HU5", -1.9898126265836865e-22},
	{Nyxus::Feature2D::IMOM_HU6, "IMOM_HU6", -6.66827346717698e-17},	// distinct from IMOM_NCM_03; a value equal to it means h6 lost the (eta21+eta03) grouping
	{Nyxus::Feature2D::IMOM_HU7, "IMOM_HU7", 2.3835594243218353e-23},
};

// Asymmetric wedge fixture (see load_wedge_fixture in test_2d_moments_common.h): the ONLY fixture in
// this file whose odd-order etas are big enough to vet Hu h5/h6 against skimage above the assertion
// tolerance. Provenance: scikit-image 0.26.0 / numpy 2.4.6, generator
// tests/vetting/oracles/gen_moments_skimage.py (section C), 2026-07-16.
static const ref_vals_list<GeomomentGoldenValue> moments_2d_skimage_wedge_hu_ref_vals{
	{Nyxus::Feature2D::SPAT_MOMENT_00, "SPAT_MOMENT_00", 180},
	{Nyxus::Feature2D::SPAT_MOMENT_10, "SPAT_MOMENT_10", 4560},
	{Nyxus::Feature2D::SPAT_MOMENT_01, "SPAT_MOMENT_01", 420},
	{Nyxus::Feature2D::CENTRAL_MOMENT_20, "CENTRAL_MOMENT_20", 17860},
	{Nyxus::Feature2D::CENTRAL_MOMENT_02, "CENTRAL_MOMENT_02", 699.9999999999999},
	{Nyxus::Feature2D::CENTRAL_MOMENT_11, "CENTRAL_MOMENT_11", 1750},
	{Nyxus::Feature2D::CENTRAL_MOMENT_30, "CENTRAL_MOMENT_30", -99166.66666666698},
	{Nyxus::Feature2D::CENTRAL_MOMENT_03, "CENTRAL_MOMENT_03", 793.3333333333339},
	{Nyxus::Feature2D::CENTRAL_MOMENT_21, "CENTRAL_MOMENT_21", -9916.666666666686},
	{Nyxus::Feature2D::CENTRAL_MOMENT_12, "CENTRAL_MOMENT_12", 1983.3333333333285},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_20, "NORM_CENTRAL_MOMENT_20", 0.5512345679012346},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_02, "NORM_CENTRAL_MOMENT_02", 0.021604938271604934},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_11, "NORM_CENTRAL_MOMENT_11", 0.05401234567901234},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_30, "NORM_CENTRAL_MOMENT_30", -0.22813107795136814},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_03, "NORM_CENTRAL_MOMENT_03", 0.0018250486236109408},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_21, "NORM_CENTRAL_MOMENT_21", -0.022813107795136785},
	{Nyxus::Feature2D::NORM_CENTRAL_MOMENT_12, "NORM_CENTRAL_MOMENT_12", 0.004562621559027338},
	{Nyxus::Feature2D::HU_M1, "HU_M1", 0.5728395061728395},
	{Nyxus::Feature2D::HU_M2, "HU_M2", 0.2921768785246152},
	{Nyxus::Feature2D::HU_M3, "HU_M3", 0.06341348298776381},
	{Nyxus::Feature2D::HU_M4, "HU_M4", 0.05042335332144146},
	{Nyxus::Feature2D::HU_M5, "HU_M5", 0.002851264767850148},	// a 3*(eta30+eta12)^2 -> (3*(eta30+eta12))^2 slip gives 0.0032935269006466807, 442x the tolerance
	{Nyxus::Feature2D::HU_M6, "HU_M6", 0.027252861297278195},	// dropping the (eta21+eta03) grouping gives 0.02916606310377036, 1913x the tolerance
	{Nyxus::Feature2D::HU_M7, "HU_M7", 5.616461607732461e-06},
};

// Vets Hu h5/h6 (and the full moment chain) against scikit-image on an asymmetric fixture, where
// the odd-order etas are large enough that a mis-bracketed h5 or an h6 missing the (eta21+eta03)
// grouping misses by hundreds of times the tolerance. The symmetric rectangle cannot: its odd etas
// vanish, so both formulas agree there.
void test_2d_moments_hu_wedge_skimage()
{
	std::vector<std::vector<double>> fvals;
	calculate_2d_wedge_geomoment_feature_values(fvals);
	assert_2d_geomoment_features(fvals, moments_2d_skimage_wedge_hu_ref_vals, "SKIMAGE_ORACLE__");
}

void test_2d_moments_shape_skimage()
{
	std::vector<std::vector<double>> fvals;
	calculate_2d_geomoment_feature_values(fvals);
	assert_2d_geomoment_features(fvals, moments_2d_skimage_shape_ref_vals, "SKIMAGE_ORACLE__");
}

void test_2d_moments_intensity_skimage()
{
	std::vector<std::vector<double>> fvals;
	calculate_2d_geomoment_feature_values(fvals);
	assert_2d_geomoment_features(fvals, moments_2d_skimage_intensity_ref_vals, "SKIMAGE_ORACLE__");
}

// Normalized RAW moments: NORM_SPAT_MOMENT_pq = m_pq / m_00^((p+q)/2 + 1), and IMOM_NRM_pq the
// same over the intensity-weighted raw moments. skimage has no native function for this - its
// moments_normalized() applies that exponent to the CENTRAL moments, which is a different
// quantity Nyxus exposes separately as NORM_CENTRAL_MOMENT_pq / IMOM_NCM_pq. So the oracle here
// is skimage's raw moments carried through skimage's own normalization exponent; the generator
// asserts the two are distinct so a future edit cannot quietly swap one for the other.
// Goldens: tests/vetting/oracles/gen_moments_skimage.py section D.
static const ref_vals_list<GeomomentGoldenValue> moments_2d_skimage_normraw_shape_ref_vals{
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_00, "NORM_SPAT_MOMENT_00", 1.0},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_01, "NORM_SPAT_MOMENT_01", 0.4450245779729475},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_02, "NORM_SPAT_MOMENT_02", 0.2674479166666667},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_03, "NORM_SPAT_MOMENT_03", 0.1807912348015099},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_10, "NORM_SPAT_MOMENT_10", 0.5363116708904752},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_11, "NORM_SPAT_MOMENT_11", 0.238671875},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_12, "NORM_SPAT_MOMENT_12", 0.14343543906367653},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_13, "NORM_SPAT_MOMENT_13", 0.09696044921875},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_20, "NORM_SPAT_MOMENT_20", 0.3875868055555556},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_21, "NORM_SPAT_MOMENT_21", 0.17248565457024395},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_22, "NORM_SPAT_MOMENT_22", 0.10365928367332176},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_23, "NORM_SPAT_MOMENT_23", 0.07007229716916162},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_30, "NORM_SPAT_MOMENT_30", 0.31508310664815414},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_31, "NORM_SPAT_MOMENT_31", 0.1402197265625},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_32, "NORM_SPAT_MOMENT_32", 0.08426832044990999},
	{Nyxus::Feature2D::NORM_SPAT_MOMENT_33, "NORM_SPAT_MOMENT_33", 0.056964263916015626},
};

static const ref_vals_list<GeomomentGoldenValue> moments_2d_skimage_normraw_intensity_ref_vals{
	{Nyxus::Feature2D::IMOM_NRM_00, "IMOM_NRM_00", 1.0},
	{Nyxus::Feature2D::IMOM_NRM_01, "IMOM_NRM_01", 0.039397166363954135},
	{Nyxus::Feature2D::IMOM_NRM_02, "IMOM_NRM_02", 0.001897046009773198},
	{Nyxus::Feature2D::IMOM_NRM_03, "IMOM_NRM_03", 9.951746245055554e-05},
	{Nyxus::Feature2D::IMOM_NRM_10, "IMOM_NRM_10", 0.04534163016617505},
	{Nyxus::Feature2D::IMOM_NRM_11, "IMOM_NRM_11", 0.0017522720110346945},
	{Nyxus::Feature2D::IMOM_NRM_12, "IMOM_NRM_12", 8.375967849944927e-05},
	{Nyxus::Feature2D::IMOM_NRM_13, "IMOM_NRM_13", 4.3766925283775395e-06},
	{Nyxus::Feature2D::IMOM_NRM_20, "IMOM_NRM_20", 0.002579984204506706},
	{Nyxus::Feature2D::IMOM_NRM_21, "IMOM_NRM_21", 9.892567767206171e-05},
	{Nyxus::Feature2D::IMOM_NRM_22, "IMOM_NRM_22", 4.7143264687233126e-06},
	{Nyxus::Feature2D::IMOM_NRM_23, "IMOM_NRM_23", 2.459309328437938e-07},
	{Nyxus::Feature2D::IMOM_NRM_30, "IMOM_NRM_30", 0.0001612294112519097},
	{Nyxus::Feature2D::IMOM_NRM_31, "IMOM_NRM_31", 6.155292790140729e-06},
	{Nyxus::Feature2D::IMOM_NRM_32, "IMOM_NRM_32", 2.928338360295916e-07},
	{Nyxus::Feature2D::IMOM_NRM_33, "IMOM_NRM_33", 1.5262053460086997e-08},
};

void test_2d_moments_normraw_shape_skimage()
{
	std::vector<std::vector<double>> fvals;
	calculate_2d_geomoment_feature_values(fvals);
	assert_2d_geomoment_features(fvals, moments_2d_skimage_normraw_shape_ref_vals, "SKIMAGE_ORACLE__");
}

void test_2d_moments_normraw_intensity_skimage()
{
	std::vector<std::vector<double>> fvals;
	calculate_2d_geomoment_feature_values(fvals);
	assert_2d_geomoment_features(fvals, moments_2d_skimage_normraw_intensity_ref_vals, "SKIMAGE_ORACLE__");
}

// Distance-weighted moments of the holed disk: each pixel weighs I*ln(1 + d), d its exact distance
// to the nearest contour pixel. Goldens: scikit-image moments of the image weighted by scipy's exact
// Euclidean distance transform (tests/vetting/oracles/gen_moments_skimage.py, section B; scikit-image
// 0.26.0, scipy 1.17.1, numpy 2.4.6; recipe moments.weighted_edt). A distance
// search that misses the nearest contour pixel makes d too large and fails here.
static const ref_vals_list<GeomomentGoldenValue> moments_2d_skimage_weighted_shape_ref_vals{
	{Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_00, "WEIGHTED_SPAT_MOMENT_00", 3867.7697217147847},
	{Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_01, "WEIGHTED_SPAT_MOMENT_01", 118067.99513994987},
	{Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_02, "WEIGHTED_SPAT_MOMENT_02", 4488484.891329815},
	{Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_03, "WEIGHTED_SPAT_MOMENT_03", 189895253.97389877},
	{Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_10, "WEIGHTED_SPAT_MOMENT_10", 110375.18494427609},
	{Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_11, "WEIGHTED_SPAT_MOMENT_11", 3379344.470183384},
	{Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_12, "WEIGHTED_SPAT_MOMENT_12", 129741825.64017221},
	{Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_20, "WEIGHTED_SPAT_MOMENT_20", 3978085.548545586},
	{Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_21, "WEIGHTED_SPAT_MOMENT_21", 121748944.56651127},
	{Nyxus::Feature2D::WEIGHTED_SPAT_MOMENT_30, "WEIGHTED_SPAT_MOMENT_30", 163259345.9864978},
	{Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_02, "WEIGHTED_CENTRAL_MOMENT_02", 884327.333007839},
	{Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_03, "WEIGHTED_CENTRAL_MOMENT_03", -1110926.8488626778},
	{Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_11, "WEIGHTED_CENTRAL_MOMENT_11", 10018.544079855084},
	{Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_12, "WEIGHTED_CENTRAL_MOMENT_12", 1041534.6086567044},
	{Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_20, "WEIGHTED_CENTRAL_MOMENT_20", 828290.6207126202},
	{Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_21, "WEIGHTED_CENTRAL_MOMENT_21", -258366.22916391492},
	{Nyxus::Feature2D::WEIGHTED_CENTRAL_MOMENT_30, "WEIGHTED_CENTRAL_MOMENT_30", 2461926.8561087847},
	{Nyxus::Feature2D::WT_NORM_CTR_MOM_02, "WT_NORM_CTR_MOM_02", 0.05911420182009726},
	{Nyxus::Feature2D::WT_NORM_CTR_MOM_03, "WT_NORM_CTR_MOM_03", -0.0011940814172839579},
	{Nyxus::Feature2D::WT_NORM_CTR_MOM_11, "WT_NORM_CTR_MOM_11", 0.0006697047739842326},
	{Nyxus::Feature2D::WT_NORM_CTR_MOM_12, "WT_NORM_CTR_MOM_12", 0.0011194950620991083},
	{Nyxus::Feature2D::WT_NORM_CTR_MOM_20, "WT_NORM_CTR_MOM_20", 0.055368342796733874},
	{Nyxus::Feature2D::WT_NORM_CTR_MOM_21, "WT_NORM_CTR_MOM_21", -0.00027770533533706546},
	{Nyxus::Feature2D::WT_NORM_CTR_MOM_30, "WT_NORM_CTR_MOM_30", 0.0026462058348858926},
	{Nyxus::Feature2D::WEIGHTED_HU_M1, "WEIGHTED_HU_M1", 0.11448254461683113},
	{Nyxus::Feature2D::WEIGHTED_HU_M2, "WEIGHTED_HU_M2", 1.582547776010198e-05},
	{Nyxus::Feature2D::WEIGHTED_HU_M3, "WEIGHTED_HU_M3", 6.376379025824044e-07},
	{Nyxus::Feature2D::WEIGHTED_HU_M4, "WEIGHTED_HU_M4", 1.634665949074438e-05},
	{Nyxus::Feature2D::WEIGHTED_HU_M5, "WEIGHTED_HU_M5", -4.205496730561579e-11},
	{Nyxus::Feature2D::WEIGHTED_HU_M6, "WEIGHTED_HU_M6", -5.985089248757394e-08},
	{Nyxus::Feature2D::WEIGHTED_HU_M7, "WEIGHTED_HU_M7", -3.1884328777591104e-11},
};

static const ref_vals_list<GeomomentGoldenValue> moments_2d_skimage_weighted_intensity_ref_vals{
	{Nyxus::Feature2D::IMOM_WRM_00, "IMOM_WRM_00", 365850.0238327498},
	{Nyxus::Feature2D::IMOM_WRM_01, "IMOM_WRM_01", 12946654.228542762},
	{Nyxus::Feature2D::IMOM_WRM_02, "IMOM_WRM_02", 531974758.0446188},
	{Nyxus::Feature2D::IMOM_WRM_03, "IMOM_WRM_03", 23517937145.463337},
	{Nyxus::Feature2D::IMOM_WRM_10, "IMOM_WRM_10", 11288650.413633732},
	{Nyxus::Feature2D::IMOM_WRM_11, "IMOM_WRM_11", 398129318.1977725},
	{Nyxus::Feature2D::IMOM_WRM_12, "IMOM_WRM_12", 16356531163.787899},
	{Nyxus::Feature2D::IMOM_WRM_20, "IMOM_WRM_20", 426647662.86224836},
	{Nyxus::Feature2D::IMOM_WRM_21, "IMOM_WRM_21", 14842940183.03518},
	{Nyxus::Feature2D::IMOM_WRM_30, "IMOM_WRM_30", 18018128806.262863},
	{Nyxus::Feature2D::IMOM_WCM_02, "IMOM_WCM_02", 73820200.72779155},
	{Nyxus::Feature2D::IMOM_WCM_03, "IMOM_WCM_03", -532197897.161232},
	{Nyxus::Feature2D::IMOM_WCM_11, "IMOM_WCM_11", -1352010.4655419588},
	{Nyxus::Feature2D::IMOM_WCM_12, "IMOM_WCM_12", 37633638.85308838},
	{Nyxus::Feature2D::IMOM_WCM_20, "IMOM_WCM_20", 78325618.6917935},
	{Nyxus::Feature2D::IMOM_WCM_21, "IMOM_WCM_21", -171778044.78834343},
	{Nyxus::Feature2D::IMOM_WCM_30, "IMOM_WCM_30", 19886514.108581543},
	{Nyxus::Feature2D::IMOM_WNCM_02, "IMOM_WNCM_02", 0.0005515298805685746},
	{Nyxus::Feature2D::IMOM_WNCM_03, "IMOM_WNCM_03", -6.573784076335594e-06},
	{Nyxus::Feature2D::IMOM_WNCM_11, "IMOM_WNCM_11", -1.0101221118829752e-05},
	{Nyxus::Feature2D::IMOM_WNCM_12, "IMOM_WNCM_12", 4.6485605664098904e-07},
	{Nyxus::Feature2D::IMOM_WNCM_20, "IMOM_WNCM_20", 0.0005851910276136816},
	{Nyxus::Feature2D::IMOM_WNCM_21, "IMOM_WNCM_21", -2.1218268270450687e-06},
	{Nyxus::Feature2D::IMOM_WNCM_30, "IMOM_WNCM_30", 2.4564104908744367e-07},
	{Nyxus::Feature2D::IMOM_WHU1, "IMOM_WHU1", 0.0011367209081822563},
	{Nyxus::Feature2D::IMOM_WHU2, "IMOM_WHU2", 1.5412114927582868e-09},
	{Nyxus::Feature2D::IMOM_WHU3, "IMOM_WHU3", 1.3634239167648129e-12},
	{Nyxus::Feature2D::IMOM_WHU4, "IMOM_WHU4", 7.611845512024114e-11},
	{Nyxus::Feature2D::IMOM_WHU5, "IMOM_WHU5", 3.1897825598033797e-22},
	{Nyxus::Feature2D::IMOM_WHU6, "IMOM_WHU6", -2.2786200883943954e-15},
	{Nyxus::Feature2D::IMOM_WHU7, "IMOM_WHU7", 7.067999465048476e-22},
};

// The tolerance has no absolute floor: the weighted Hu invariants go down to 1e-22, where a floor would
// accept any value.
void test_2d_moments_weighted_shape_skimage()
{
	std::vector<std::vector<double>> fvals;
	calculate_2d_holed_disk_geomoment_feature_values(fvals);
	if (::testing::Test::HasFatalFailure())
		return;
	assert_2d_geomoment_features(fvals, moments_2d_skimage_weighted_shape_ref_vals, "SKIMAGE_ORACLE__", 0.0);
}

void test_2d_moments_weighted_intensity_skimage()
{
	std::vector<std::vector<double>> fvals;
	calculate_2d_holed_disk_geomoment_feature_values(fvals);
	if (::testing::Test::HasFatalFailure())
		return;
	assert_2d_geomoment_features(fvals, moments_2d_skimage_weighted_intensity_ref_vals, "SKIMAGE_ORACLE__", 0.0);
}
