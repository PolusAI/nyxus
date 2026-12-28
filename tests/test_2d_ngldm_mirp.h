#pragma once

#include "test_2d_ngldm_common.h"   // gtest, <string>, assert_ngldm_feature_against_golden_values
#include "test_ref_vals.h"          // ref_vals_map

// mirp goldens for the 2D NGLDM family (SPEC 6.4 provenance).
// tool=mirp 2.6.0; env=nyxus_mirp (conda); recipe=ngldm.ibsi_phantom_2d, i.e. the four IBSI
// digital-phantom slices from test_data.h featurised one at a time and averaged, with
// by_slice=True, base_discretisation_method="none" (the phantom is already discrete 1..6),
// ngldm_distance=1 and ngldm_difference_level=0 (the alpha=0, d=1 coarseness the IBSI NGLDM
// definition uses); generator=tests/vetting/oracles/gen_ngldm_mirp.py.
//
// The fixture -- the settings recipe and the four-slice averaging -- is shared through
// test_2d_ngldm_common.h, so this file borrows no scaffolding from the IBSI oracle file and the
// two tables stay out of each other's scope (SPEC 6.3.1).
//
// mirp and Nyxus implement the same definition over the same neighbourhood and agree to 2.9e-16
// worst case, so these are asserted at the SPEC 7 "exact" tier. test_2d_ngldm_ibsi.h pins the same
// quantities as published IBSI consensus values, which are quoted to three significant figures --
// that file therefore asserts at rel=1e-2 and this one at rel=1e-9. The two are complementary: IBSI
// fixes the definition, mirp fixes the digits.
//
// NGLDM_GLM and NGLDM_DCM are absent by design: mirp exposes no grey-level-mean or
// dependence-count-mean column because they are not IBSI NGLDM features. They stay regression rows
// in test_2d_ngldm_regression.h.
static const ref_vals_map<double> ngldm_2d_mirp_ref_vals
{
	{"NGLDM_LDE", 0.15807024738501638},
	{"NGLDM_HDE", 19.173821809425526},
	{"NGLDM_LGLCE", 0.7017531915300232},
	{"NGLDM_HGLCE", 7.486949604403165},
	{"NGLDM_LDLGLE", 0.047290498640367454},
	{"NGLDM_LDHGLE", 3.064914180133555},
	{"NGLDM_HDLGLE", 17.59968920804189},
	{"NGLDM_HDHGLE", 49.477721878224976},
	{"NGLDM_GLNU", 10.24637942896457},
	{"NGLDM_GLNUN", 0.5618604963062601},
	{"NGLDM_DCNU", 3.9646456828345373},
	{"NGLDM_DCNUN", 0.21177218060411693},
	{"NGLDM_GLV", 2.7037332451477987},
	{"NGLDM_DCP", 1.0},
	{"NGLDM_DCV", 2.729504577399913},
	{"NGLDM_DCENT", 2.7142924232815497},
	{"NGLDM_DCENE", 0.17025209750162384}
};

// frac_tolerance = 1e9, i.e. rel=1e-9 (agrees_gt divides the golden by this factor). The measured
// residual is 2.9e-16, so the bound is seven orders of magnitude above the noise and still tight
// enough that any change in the NGLDM definition or the neighbourhood walk fails it.
void assert_ngldm_feature_mirp(const Feature2D& feature_, const std::string& feature_name)
{
	assert_ngldm_feature_against_golden_values(
		feature_,
		feature_name,
		ngldm_2d_mirp_ref_vals,
		"MIRP_ORACLE__",
		1e9);
}

void test_2d_ngldm_lde_mirp()      { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_LDE, "NGLDM_LDE"); }
void test_2d_ngldm_hde_mirp()      { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_HDE, "NGLDM_HDE"); }
void test_2d_ngldm_lglce_mirp()    { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_LGLCE, "NGLDM_LGLCE"); }
void test_2d_ngldm_hglce_mirp()    { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_HGLCE, "NGLDM_HGLCE"); }
void test_2d_ngldm_ldlgle_mirp()   { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_LDLGLE, "NGLDM_LDLGLE"); }
void test_2d_ngldm_ldhgle_mirp()   { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_LDHGLE, "NGLDM_LDHGLE"); }
void test_2d_ngldm_hdlgle_mirp()   { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_HDLGLE, "NGLDM_HDLGLE"); }
void test_2d_ngldm_hdhgle_mirp()   { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_HDHGLE, "NGLDM_HDHGLE"); }
void test_2d_ngldm_glnu_mirp()     { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_GLNU, "NGLDM_GLNU"); }
void test_2d_ngldm_glnun_mirp()    { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_GLNUN, "NGLDM_GLNUN"); }
void test_2d_ngldm_dcnu_mirp()     { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_DCNU, "NGLDM_DCNU"); }
void test_2d_ngldm_dcnun_mirp()    { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_DCNUN, "NGLDM_DCNUN"); }
void test_2d_ngldm_glv_mirp()      { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_GLV, "NGLDM_GLV"); }
void test_2d_ngldm_dcp_mirp()      { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_DCP, "NGLDM_DCP"); }
void test_2d_ngldm_dcv_mirp()      { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_DCV, "NGLDM_DCV"); }
void test_2d_ngldm_dcent_mirp()    { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_DCENT, "NGLDM_DCENT"); }
void test_2d_ngldm_dcene_mirp()    { assert_ngldm_feature_mirp(Nyxus::Feature2D::NGLDM_DCENE, "NGLDM_DCENE"); }

// ---------------------------------------------------------------------------------------------------
// The negative coarse grey depth, recipe ngldm.mirp_fbn20_negdepth: GREYDEPTH = -20 bins the ROI into
// 20 PyRadiomics-style bins over its own [min, max], which is IBSI's fixed bin number, and MIRP is run
// with base_discretisation_method="fixed_bin_number", n_bins=20 -- each tool discretising for itself,
// so the binning is part of what is compared. Fixture bench_square12_graded (test_main_nyxus.h): 14 of
// its 144 pixels sit exactly on a bin edge at 20 bins, and the 5 at 181 are the ones a division by the
// bin width sends one bin low. NGLDM_DCP is left out: both tools return 1 whenever every pixel has a
// same-level neighbour.
//
// Provenance (SPEC 6.4): tool=mirp 2.6.0, by_slice=True, distance 1, difference level 0;
// generator=tests/vetting/oracles/gen_ngldm_mirp.py (re-verifies every pin with --check).
// Measured residual 2.1e-16 worst case; asserted at rel=1e-9, and at rel=1e-6 for NGLDM_DCENT, the
// family's one logarithm, whose last bits move between platforms.
static const ref_vals_map<double> ngldm_2d_mirp_negdepth_ref_vals{
		{ "NGLDM_LDE",	0.8128858024691358 },		// ngl_lde_d1_a0.0_2d_fbn_n20
		{ "NGLDM_HDE",	1.9027777777777777 },		// ngl_hde_d1_a0.0_2d_fbn_n20
		{ "NGLDM_LGLCE",	0.08136848819766401 },		// ngl_lgce_d1_a0.0_2d_fbn_n20
		{ "NGLDM_HGLCE",	142.54861111111111 },		// ngl_hgce_d1_a0.0_2d_fbn_n20
		{ "NGLDM_LDLGLE",	0.059117449770570624 },		// ngl_ldlge_d1_a0.0_2d_fbn_n20
		{ "NGLDM_LDHGLE",	120.47762345679013 },		// ngl_ldhge_d1_a0.0_2d_fbn_n20
		{ "NGLDM_HDLGLE",	0.20685947399060212 },		// ngl_hdlge_d1_a0.0_2d_fbn_n20
		{ "NGLDM_HDHGLE",	246.60416666666666 },		// ngl_hdhge_d1_a0.0_2d_fbn_n20
		{ "NGLDM_GLNU",	7.819444444444445 },		// ngl_glnu_d1_a0.0_2d_fbn_n20
		{ "NGLDM_GLNUN",	0.054301697530864196 },		// ngl_glnu_norm_d1_a0.0_2d_fbn_n20
		{ "NGLDM_DCNU",	88.93055555555556 },		// ngl_dcnu_d1_a0.0_2d_fbn_n20
		{ "NGLDM_DCNUN",	0.6175733024691358 },		// ngl_dcnu_norm_d1_a0.0_2d_fbn_n20
		{ "NGLDM_GLV",	34.475260416666664 },		// ngl_gl_var_d1_a0.0_2d_fbn_n20
		{ "NGLDM_DCV",	0.27006172839506165 },		// ngl_dc_var_d1_a0.0_2d_fbn_n20
		{ "NGLDM_DCENT",	4.9476106370788075 },		// ngl_dc_entr_d1_a0.0_2d_fbn_n20
		{ "NGLDM_DCENE",	0.03607253086419753 }		// ngl_dc_energy_d1_a0.0_2d_fbn_n20
};

void test_2d_ngldm_negative_greydepth_mirp()
{
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square12_graded_phantom (intensity, mask);

	Fsettings s = make_ngldm2d_settings (false);
	s[(int)NyxSetting::GREYDEPTH].ival = -20;

	LR roidata;
	Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
	NGLDMfeature f;
	f.calculate (roidata, s);
	roidata.initialize_fvals();
	f.save_value (roidata.fvals);

	for (const auto& [name, golden] : ngldm_2d_mirp_negdepth_ref_vals)
	{
		SCOPED_TRACE ("MIRP_ORACLE__" + name);
		const double frac = name == "NGLDM_DCENT" ? 1e6 : 1e9;
		ASSERT_TRUE (agrees_gt (roidata.fvals[(int)Nyxus::UserFacingFeatureNames.at(name)][0], golden, frac)) << name;
	}
}

// ---------------------------------------------------------------------------------------------------
// roi_zeros_as_data, recipe ngldm.mirp_roi_zeros_fbn8: ROI membership is read from the mask, so a ROI pixel
// of intensity 0 is binned into a grey level like any other, as MIRP does. Fixture bench_square8_inroi_zeros_holed
// (test_main_nyxus.h): an 8x8 ROI with 8 pixels of intensity 0 inside the mask and 3 pixels of nonzero
// intensity left out of it. GREYDEPTH=-8 bins the ROI into 8 PyRadiomics-style bins over its own
// [min, max], which includes 0, and the tool bins it the same way for itself.
//
// Provenance (SPEC 6.4): tool=mirp 2.6.0, base_discretisation_method="fixed_bin_number", n_bins=8, by_slice=True, distance 1, difference level 0;
// generator=tests/vetting/oracles/gen_texture_roi_zeros_mirp.py (re-verifies every pin).
// Asserted at rel=1e-9, and at rel=1e-6 for NGLDM_DCENT, the band this family's
// logarithms carry against the reference elsewhere in the registry.
static const ref_vals_map<double> ngldm_2d_mirp_roi_zeros_ref_vals {
	{ "NGLDM_DCENE", 0.079817253426498258 },
	{ "NGLDM_DCENT", 3.7921377584030371 },
	{ "NGLDM_DCNU", 22.737704918032787 },
	{ "NGLDM_DCNUN", 0.37274926095135719 },
	{ "NGLDM_DCP", 1 },
	{ "NGLDM_DCV", 0.79064767535608704 },
	{ "NGLDM_GLNU", 8.5081967213114762 },
	{ "NGLDM_GLNUN", 0.13947863477559796 },
	{ "NGLDM_GLV", 4.9013705993012628 },
	{ "NGLDM_HDE", 3.9836065573770494 },
	{ "NGLDM_HDHGLE", 54.83606557377049 },
	{ "NGLDM_HDLGLE", 0.60887594792015165 },
	{ "NGLDM_HGLCE", 20.770491803278688 },
	{ "NGLDM_LDE", 0.59164389799635697 },
	{ "NGLDM_LDHGLE", 15.965960837887067 },
	{ "NGLDM_LDLGLE", 0.16042801227959305 },
	{ "NGLDM_LGLCE", 0.21475026486004237 }
};

void test_2d_ngldm_roi_zeros_mirp()
{
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, true);

	Fsettings s = make_ngldm2d_settings (false);
	s[(int)NyxSetting::GREYDEPTH].ival = -8;
	s[(int)NyxSetting::ROI_ZEROS_AS_DATA].bval = true;

	LR roidata;
	Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
	NGLDMfeature f;
	f.calculate (roidata, s);
	roidata.initialize_fvals();
	f.save_value (roidata.fvals);

	for (const auto& [name, golden] : ngldm_2d_mirp_roi_zeros_ref_vals)
	{
		SCOPED_TRACE ("MIRP_ORACLE__" + name);
		const double frac = (name == "NGLDM_DCENT") ? 1e6 : 1e9;
		ASSERT_TRUE (agrees_gt (roidata.fvals[(int)Nyxus::UserFacingFeatureNames.at(name)][0], golden, frac)) << name;
	}
}

// ---------------------------------------------------------------------------------------------------
// A ROI with pixels of grey level 0, recipes ngldm.mirp_level_zero_depth4 and
// ngldm.mirp_roi_zeros_level_zero_depth8. NGLDM's own positive scheme, floor(N x / ROI max), gives level
// 0 to every intensity below ROI max / N. LGLCE, LDLGLE and HDLGLE divide by the squared grey level, so
// they are means over the pixels of nonzero level: mirp, which refuses a level below 1, gives the same
// three values on the ROI without its level-0 pixels. Dividing the three sums by the count of all ROI
// pixels scales each down by the level-0 fraction of the ROI, 11 of 53 pixels in the first table and 8
// of 61 in the second.
//
// Fixture bench_square8_inroi_zeros_holed (test_main_nyxus.h). At GREYDEPTH=4 with the default
// membership the pixels of intensity 1 are at level 0 and those of intensity 0 are background; at
// GREYDEPTH=8 under roi_zeros_as_data the pixels of intensity 0 are at level 0.
//
// SCOPE (SPEC 4): mirp is handed the grey levels Nyxus bins to, so these cover the matrix and the three
// formulas, not the binning. The other features count the level-0 pixels and are not judged here.
//
// Provenance (SPEC 6.4): tool=mirp 2.6.0, base_discretisation_method="none", by_slice=True, distance 1,
// difference level 0; generator=tests/vetting/oracles/gen_ngldm_mirp.py (re-verifies every pin with
// --check). Asserted at rel=1e-9.
static const ref_vals_map<double> ngldm_2d_mirp_level_zero_ref_vals{
		{ "NGLDM_LGLCE",	0.5659722222222222 },		// ngl_lgce_d1_a0.0_2d
		{ "NGLDM_LDLGLE",	0.11437830687830687 },		// ngl_ldlge_d1_a0.0_2d
		{ "NGLDM_HDLGLE",	5.196924603174604 }		// ngl_hdlge_d1_a0.0_2d
};

static const ref_vals_map<double> ngldm_2d_mirp_roi_zeros_level_zero_ref_vals{
		{ "NGLDM_LGLCE",	0.2931171383647799 },		// ngl_lgce_d1_a0.0_2d
		{ "NGLDM_LDLGLE",	0.0953156300955043 },		// ngl_ldlge_d1_a0.0_2d
		{ "NGLDM_HDLGLE",	1.7114399895178194 }		// ngl_hdlge_d1_a0.0_2d
};

// The feature values of bench_square8_inroi_zeros_holed at a positive 'greydepth'
static std::vector<std::vector<double>> run_2d_ngldm_square8_holed (int greydepth, bool zeros_as_data)
{
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, true);

	Fsettings s = make_ngldm2d_settings (false);
	s[(int)NyxSetting::GREYDEPTH].ival = greydepth;
	s[(int)NyxSetting::ROI_ZEROS_AS_DATA].bval = zeros_as_data;

	LR roidata;
	Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
	NGLDMfeature f;
	f.calculate (roidata, s);
	roidata.initialize_fvals();
	f.save_value (roidata.fvals);
	return roidata.fvals;
}

void test_2d_ngldm_level_zero_mirp()
{
	const auto fvals = run_2d_ngldm_square8_holed (4, false);
	for (const auto& [name, golden] : ngldm_2d_mirp_level_zero_ref_vals)
	{
		SCOPED_TRACE ("MIRP_ORACLE__" + name);
		const double actual = fvals[(int)Nyxus::UserFacingFeatureNames.at(name)][0];
		EXPECT_TRUE (agrees_gt (actual, golden, 1e9)) << name << " actual=" << actual << " golden=" << golden;
	}
}

void test_2d_ngldm_roi_zeros_level_zero_mirp()
{
	const auto fvals = run_2d_ngldm_square8_holed (8, true);
	for (const auto& [name, golden] : ngldm_2d_mirp_roi_zeros_level_zero_ref_vals)
	{
		SCOPED_TRACE ("MIRP_ORACLE__" + name);
		const double actual = fvals[(int)Nyxus::UserFacingFeatureNames.at(name)][0];
		EXPECT_TRUE (agrees_gt (actual, golden, 1e9)) << name << " actual=" << actual << " golden=" << golden;
	}
}

// ---------------------------------------------------------------------------------------------------
// A ROI of one grey level, recipe ngldm.mirp_constant_roi: fixture bench_constant_roi_2d
// (test_main_nyxus.h), 6 x 5, every pixel of intensity 7. No binning on either
// side, so the grey level is the intensity, 7.
//
// Provenance (SPEC 6.4): tool=mirp 2.6.0, base_discretisation_method="none",
// by_slice=True, distance 1, difference level 0;
// generator=tests/vetting/oracles/gen_texture_constant_roi_mirp.py (re-verifies every pin).
// Asserted at abs=1e-9, relative to the pin where it exceeds 1.
static const ref_vals_map<double> ngldm_2d_mirp_constant_roi_ref_vals {
	{ "NGLDM_DCENE", 0.39555555555555555 },
	{ "NGLDM_DCENT", 1.4294732983598408 },
	{ "NGLDM_DCNU", 11.866666666666667 },
	{ "NGLDM_DCNUN", 0.39555555555555555 },
	{ "NGLDM_DCP", 1 },
	{ "NGLDM_DCV", 3.2622222222222219 },
	{ "NGLDM_GLNU", 30 },
	{ "NGLDM_GLNUN", 1 },
	{ "NGLDM_GLV", 0 },
	{ "NGLDM_HDE", 51.333333333333336 },
	{ "NGLDM_HDHGLE", 2515.3333333333335 },
	{ "NGLDM_HDLGLE", 1.0476190476190477 },
	{ "NGLDM_HGLCE", 49 },
	{ "NGLDM_LDE", 0.026234567901234566 },
	{ "NGLDM_LDHGLE", 1.2854938271604939 },
	{ "NGLDM_LDLGLE", 0.00053539934492315448 },
	{ "NGLDM_LGLCE", 0.020408163265306124 }
};

// Both paths that compute the family agree with MIRP on every pin.
void test_2d_ngldm_constant_roi_mirp()
{
	Fsettings s = make_ngldm2d_settings (false);
	s[(int)NyxSetting::GREYDEPTH].ival = 0;
	std::vector<std::vector<double>> in_ram, ooc;
	ASSERT_NO_FATAL_FAILURE (run_2d_feature_both_paths<NGLDMfeature> (make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, constant_roi_level),
		s, "ngldm2d_constant_roi", in_ram, ooc));

	for (const auto& [name, golden] : ngldm_2d_mirp_constant_roi_ref_vals)
		for (const auto* fv : { &in_ram, &ooc })
		{
			SCOPED_TRACE ("MIRP_ORACLE__" + name + (fv == &in_ram ? ", in RAM" : ", out of core"));
			const double band = 1e-9 * std::max (1.0, std::abs (golden));
			ASSERT_NEAR ((*fv)[(int)Nyxus::UserFacingFeatureNames.at(name)][0], golden, band);
		}
}
