#pragma once

#include "test_2d_gldzm_common.h"   // gtest, <string>, <vector>, the fixture and the mean helper
#include "test_ref_vals.h"          // ref_vals_map

// mirp goldens for the 2D GLDZM family (SPEC 6.4 provenance).
// tool=mirp 2.6.0; env=nyxus_mirp (conda); recipe=gldzm.ibsi_phantom_2d, i.e. the four IBSI
// digital-phantom slices from test_data.h featurised one at a time, with by_slice=True and
// base_discretisation_method="none" (the phantom is already discrete 1..6), which is what Nyxus
// computes in IBSI mode; generator=tests/vetting/oracles/gen_gldzm_mirp.py.
//
// mirp and Nyxus build the same 8-connected zones over the same distance-to-border metric, so there
// is no estimator disagreement between them to absorb -- only float summation order -- and these
// assert at SPEC 7's "exact" tier, which is an ABSOLUTE 1e-9 band, not a relative one.
// test_2d_gldzm_ibsi.h pins the same quantities as published IBSI consensus values, quoted to
// three significant figures, and therefore asserts at rel=1e-2: IBSI fixes the definition and mirp
// fixes the digits.
//
// TWO TABLES, because a mean cannot vet the four values behind it: errors in two slices that cancel
// leave the average unmoved, and a discrepancy confined to one slice reaches it quartered.
// gldzm_2d_mirp_slice_ref_vals holds mirp's value for each phantom slice on its own,
// gldzm_2d_mirp_ref_vals the four-slice mean, and every assertion below checks both. Planting a
// cancelling pair of per-slice errors fails the per-slice assertion and passes the mean one.
//
// GLDZM_GLM and GLDZM_ZDM are absent by design: mirp exposes no grey-level-mean or
// zone-distance-mean column because neither is an IBSI GLDZM feature. They are held to
// their closed form in test_2d_gldzm_analytic.h.
static const ref_vals_map<double> gldzm_2d_mirp_ref_vals
{
    {"GLDZM_SDE", 0.9464285714285714},
    {"GLDZM_LDE", 1.2142857142857144},
    {"GLDZM_LGLZE", 0.3711970899470899},
    {"GLDZM_HGLZE", 16.44047619047619},
    {"GLDZM_SDLGLE", 0.3674768518518518},
    {"GLDZM_SDHGLE", 15.235119047619047},
    {"GLDZM_LDLGLE", 0.38607804232804227},
    {"GLDZM_LDHGLE", 21.261904761904763},
    {"GLDZM_GLNU", 1.4142857142857144},
    {"GLDZM_GLNUN", 0.3229931972789115},
    {"GLDZM_ZDNU", 3.7857142857142856},
    {"GLDZM_ZDNUN", 0.8979591836734694},
    {"GLDZM_ZP", 0.24038957688338494},
    {"GLDZM_GLV", 3.9694784580498865},
    {"GLDZM_ZDV", 0.05102040816326531},
    {"GLDZM_ZDE", 1.7319448617396767}
};

// mirp's value for each phantom slice on its own, keyed <feature>_z<slice>, from the same run and
// at the same config as the means above.
static const ref_vals_map<double> gldzm_2d_mirp_slice_ref_vals
{
    {"GLDZM_SDE_z1", 1.0}, {"GLDZM_SDE_z2", 0.7857142857142857},
    {"GLDZM_SDE_z3", 1.0}, {"GLDZM_SDE_z4", 1.0},

    {"GLDZM_LDE_z1", 1.0}, {"GLDZM_LDE_z2", 1.8571428571428572},
    {"GLDZM_LDE_z3", 1.0}, {"GLDZM_LDE_z4", 1.0},

    {"GLDZM_LGLZE_z1", 0.4305555555555555}, {"GLDZM_LGLZE_z2", 0.3273809523809524},
    {"GLDZM_LGLZE_z3", 0.3634259259259259}, {"GLDZM_LGLZE_z4", 0.3634259259259259},

    {"GLDZM_HGLZE_z1", 14.0}, {"GLDZM_HGLZE_z2", 16.428571428571427},
    {"GLDZM_HGLZE_z3", 17.666666666666668}, {"GLDZM_HGLZE_z4", 17.666666666666668},

    {"GLDZM_SDLGLE_z1", 0.4305555555555555}, {"GLDZM_SDLGLE_z2", 0.3125},
    {"GLDZM_SDLGLE_z3", 0.3634259259259259}, {"GLDZM_SDLGLE_z4", 0.3634259259259259},

    {"GLDZM_SDHGLE_z1", 14.0}, {"GLDZM_SDHGLE_z2", 11.607142857142858},
    {"GLDZM_SDHGLE_z3", 17.666666666666668}, {"GLDZM_SDHGLE_z4", 17.666666666666668},

    {"GLDZM_LDLGLE_z1", 0.4305555555555555}, {"GLDZM_LDLGLE_z2", 0.3869047619047619},
    {"GLDZM_LDLGLE_z3", 0.3634259259259259}, {"GLDZM_LDLGLE_z4", 0.3634259259259259},

    {"GLDZM_LDHGLE_z1", 14.0}, {"GLDZM_LDHGLE_z2", 35.714285714285715},
    {"GLDZM_LDHGLE_z3", 17.666666666666668}, {"GLDZM_LDHGLE_z4", 17.666666666666668},

    {"GLDZM_GLNU_z1", 1.8}, {"GLDZM_GLNU_z2", 1.8571428571428572},
    {"GLDZM_GLNU_z3", 1.0}, {"GLDZM_GLNU_z4", 1.0},

    {"GLDZM_GLNUN_z1", 0.36}, {"GLDZM_GLNUN_z2", 0.2653061224489796},
    {"GLDZM_GLNUN_z3", 0.3333333333333333}, {"GLDZM_GLNUN_z4", 0.3333333333333333},

    {"GLDZM_ZDNU_z1", 5.0}, {"GLDZM_ZDNU_z2", 4.142857142857143},
    {"GLDZM_ZDNU_z3", 3.0}, {"GLDZM_ZDNU_z4", 3.0},

    {"GLDZM_ZDNUN_z1", 1.0}, {"GLDZM_ZDNUN_z2", 0.5918367346938775},
    {"GLDZM_ZDNUN_z3", 1.0}, {"GLDZM_ZDNUN_z4", 1.0},

    {"GLDZM_ZP_z1", 0.25}, {"GLDZM_ZP_z2", 0.3684210526315789},
    {"GLDZM_ZP_z3", 0.17647058823529413}, {"GLDZM_ZP_z4", 0.16666666666666666},

    {"GLDZM_GLV_z1", 3.7600000000000002}, {"GLDZM_GLV_z2", 3.673469387755102},
    {"GLDZM_GLV_z3", 4.222222222222222}, {"GLDZM_GLV_z4", 4.222222222222222},

    {"GLDZM_ZDV_z1", 0.0}, {"GLDZM_ZDV_z2", 0.20408163265306123},
    {"GLDZM_ZDV_z3", 0.0}, {"GLDZM_ZDV_z4", 0.0},

    {"GLDZM_ZDE_z1", 1.5219280948873621}, {"GLDZM_ZDE_z2", 2.2359263506290326},
    {"GLDZM_ZDE_z3", 1.5849625007211563}, {"GLDZM_ZDE_z4", 1.5849625007211563}
};

// SPEC 7's exact tier verbatim: an absolute band, so ASSERT_NEAR rather than the relative agrees_gt
// the looser-tiered files use. Measured worst residual over the 80 comparisons below (16 features x
// 4 slices, plus 16 means) is 1.3e-15, on GLDZM_ZDE_z2 -- six orders inside the band. The relative
// worst is 7.0e-16, on GLDZM_ZDE_z3/z4, so neither reading of "agreement" is anywhere near 1e-9.
static const double gldzm_2d_mirp_abs_tolerance = 1e-9;

static void assert_gldzm_feature_mirp (const Feature2D& feature_, const std::string& feature_name)
{
    // per slice first: this is what a mean cannot check
    const std::vector<double> per_slice = gldzm_2d_phantom_slice_values (feature_);
    ASSERT_EQ (per_slice.size(), 4u) << feature_name;

    for (size_t z = 0; z < per_slice.size(); z++)
    {
        const std::string key = feature_name + "_z" + std::to_string (z + 1);
        SCOPED_TRACE ("mirp " + key);
        ASSERT_TRUE (gldzm_2d_mirp_slice_ref_vals.count(key) > 0) << key;
        ASSERT_NEAR (per_slice[z], gldzm_2d_mirp_slice_ref_vals.at(key),
                     gldzm_2d_mirp_abs_tolerance) << key;
    }

    // then the four-slice mean, the quantity IBSI publishes -- averaged from the very values just
    // asserted, so the mean covers those and not a second run of the same four featurisations
    SCOPED_TRACE ("mirp " + feature_name);
    ASSERT_TRUE (gldzm_2d_mirp_ref_vals.count(feature_name) > 0) << feature_name;
    ASSERT_NEAR (gldzm_2d_phantom_slice_mean (per_slice), gldzm_2d_mirp_ref_vals.at(feature_name),
                 gldzm_2d_mirp_abs_tolerance) << feature_name;
}

void test_2d_gldzm_sde_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_SDE, "GLDZM_SDE");
}

void test_2d_gldzm_lde_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_LDE, "GLDZM_LDE");
}

void test_2d_gldzm_lglze_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_LGLZE, "GLDZM_LGLZE");
}

void test_2d_gldzm_hglze_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_HGLZE, "GLDZM_HGLZE");
}

void test_2d_gldzm_sdlgle_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_SDLGLE, "GLDZM_SDLGLE");
}

void test_2d_gldzm_sdhgle_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_SDHGLE, "GLDZM_SDHGLE");
}

void test_2d_gldzm_ldlgle_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_LDLGLE, "GLDZM_LDLGLE");
}

void test_2d_gldzm_ldhgle_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_LDHGLE, "GLDZM_LDHGLE");
}

void test_2d_gldzm_glnu_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_GLNU, "GLDZM_GLNU");
}

void test_2d_gldzm_glnun_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_GLNUN, "GLDZM_GLNUN");
}

void test_2d_gldzm_zdnu_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_ZDNU, "GLDZM_ZDNU");
}

void test_2d_gldzm_zdnun_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_ZDNUN, "GLDZM_ZDNUN");
}

void test_2d_gldzm_zp_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_ZP, "GLDZM_ZP");
}

void test_2d_gldzm_glv_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_GLV, "GLDZM_GLV");
}

void test_2d_gldzm_zdv_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_ZDV, "GLDZM_ZDV");
}

void test_2d_gldzm_zde_mirp()
{
    assert_gldzm_feature_mirp (Nyxus::Feature2D::GLDZM_ZDE, "GLDZM_ZDE");
}

// ---------------------------------------------------------------------------------------------------
// The negative coarse grey depth, recipe gldzm.mirp_fbn20_negdepth: GREYDEPTH = -20 bins the ROI into
// 20 PyRadiomics-style bins over its own [min, max], which is IBSI's fixed bin number, and MIRP is run
// with base_discretisation_method="fixed_bin_number", n_bins=20 -- each tool discretising for itself.
// Fixture bench_square12_graded (test_main_nyxus.h): 14 of its 144 pixels sit exactly on a bin edge at
// 20 bins, and the 5 at 181 are the ones a division by the bin width sends one bin low.
//
// The square fills its bounding box, so its border distance is the distance to the box's edge;
// gldzm_2d_mirp_disk15_holed_ref_vals below covers the distance on an ROI that does not.
//
// Provenance (SPEC 6.4): tool=mirp 2.6.0, by_slice=True;
// generator=tests/vetting/oracles/gen_gldzm_mirp.py (re-verifies every pin with --check).
// Measured residual 3.7e-15 worst case; asserted at SPEC 7's exact tier, rel=1e-9.
static const ref_vals_map<double> gldzm_2d_mirp_negdepth_ref_vals{
		{ "GLDZM_SDE",	0.42637544802867383 },		// dzm_sde_2d_fbn_n20
		{ "GLDZM_LDE",	8.508064516129032 },		// dzm_lde_2d_fbn_n20
		{ "GLDZM_LGLZE",	0.07338174538666452 },		// dzm_lgze_2d_fbn_n20
		{ "GLDZM_HGLZE",	146.7741935483871 },		// dzm_hgze_2d_fbn_n20
		{ "GLDZM_SDLGLE",	0.035123888768600404 },		// dzm_sdlge_2d_fbn_n20
		{ "GLDZM_SDHGLE",	60.14302643369176 },		// dzm_sdhge_2d_fbn_n20
		{ "GLDZM_LDLGLE",	0.49729997801514997 },		// dzm_ldlge_2d_fbn_n20
		{ "GLDZM_LDHGLE",	1299.2016129032259 },		// dzm_ldhge_2d_fbn_n20
		{ "GLDZM_GLNU",	6.645161290322581 },		// dzm_glnu_2d_fbn_n20
		{ "GLDZM_GLNUN",	0.05359001040582726 },		// dzm_glnu_norm_2d_fbn_n20
		{ "GLDZM_ZDNU",	27.725806451612904 },		// dzm_zdnu_2d_fbn_n20
		{ "GLDZM_ZDNUN",	0.2235952133194589 },		// dzm_zdnu_norm_2d_fbn_n20
		{ "GLDZM_ZP",	0.8611111111111112 },		// dzm_z_perc_2d_fbn_n20
		{ "GLDZM_GLV",	34.140478668054115 },		// dzm_gl_var_2d_fbn_n20
		{ "GLDZM_ZDV",	2.1365114464099895 },		// dzm_zd_var_2d_fbn_n20
		{ "GLDZM_ZDE",	5.967875644872374 }		// dzm_zd_entr_2d_fbn_n20
};

void test_2d_gldzm_negative_greydepth_mirp()
{
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square12_graded_phantom (intensity, mask);

	Fsettings s = make_gldzm2d_settings (false);
	s[(int)NyxSetting::GREYDEPTH].ival = -20;

	LR roidata;
	Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
	GLDZMFeature f;
	f.calculate (roidata, s);
	roidata.initialize_fvals();
	f.save_value (roidata.fvals);

	for (const auto& [name, golden] : gldzm_2d_mirp_negdepth_ref_vals)
	{
		SCOPED_TRACE ("MIRP_ORACLE__" + name);
		ASSERT_TRUE (agrees_gt (roidata.fvals[(int)Nyxus::UserFacingFeatureNames.at(name)][0], golden, 1e9)) << name;
	}
}

// ---------------------------------------------------------------------------------------------------
// The distance to the ROI border, recipe gldzm.mirp_disk15_holed: IBSI mode on bench_disk15_holed
// (test_2d_gldzm_common.h), a disk with a hole, already discrete at levels 1..5. MIRP and Nyxus both
// take a pixel's city-block distance to the nearest pixel outside the ROI, whether that is a step of the
// disk's edge or the hole.
//
// What this discriminates, measured on the ten features that read the distance: counting a pixel
// that touches the outside as distance 2 moves all ten, and looking only along the pixel's row and
// column moves nine (all but GLDZM_ZDE).
//
// Provenance (SPEC 6.4): tool=mirp 2.6.0, by_slice=True, base_discretisation_method="none";
// generator=tests/vetting/oracles/gen_gldzm_mirp.py (re-verifies every pin with --check).
// Measured residual 8.4e-16 worst case; asserted at SPEC 7's exact tier, rel=1e-9.
static const ref_vals_map<double> gldzm_2d_mirp_disk15_holed_ref_vals{
		{ "GLDZM_SDE",	0.805 },		// dzm_sde_2d
		{ "GLDZM_LDE",	2.68 },		// dzm_lde_2d
		{ "GLDZM_LGLZE",	0.2927222222222222 },		// dzm_lgze_2d
		{ "GLDZM_HGLZE",	11.0 },		// dzm_hgze_2d
		{ "GLDZM_SDLGLE",	0.23897013888888888 },		// dzm_sdlge_2d
		{ "GLDZM_SDHGLE",	8.7425 },		// dzm_sdhge_2d
		{ "GLDZM_LDLGLE",	0.9858555555555556 },		// dzm_ldlge_2d
		{ "GLDZM_LDHGLE",	27.68 },		// dzm_ldhge_2d
		{ "GLDZM_GLNU",	5.0 },		// dzm_glnu_2d
		{ "GLDZM_GLNUN",	0.2 },		// dzm_glnu_norm_2d
		{ "GLDZM_ZDNU",	15.24 },		// dzm_zdnu_2d
		{ "GLDZM_ZDNUN",	0.6096 },		// dzm_zdnu_norm_2d
		{ "GLDZM_ZP",	0.15625 },		// dzm_z_perc_2d
		{ "GLDZM_GLV",	2.0 },		// dzm_gl_var_2d
		{ "GLDZM_ZDV",	0.72 },		// dzm_zd_var_2d
		{ "GLDZM_ZDE",	3.1736606896881856 }		// dzm_zd_entr_2d
};

void test_2d_gldzm_disk15_holed_mirp()
{
	LR roidata;
	load_gldzm_2d_disk15_holed_roi (roidata);
	GLDZMFeature f;
	f.calculate (roidata, make_gldzm2d_settings (true));
	roidata.initialize_fvals();
	f.save_value (roidata.fvals);

	for (const auto& [name, golden] : gldzm_2d_mirp_disk15_holed_ref_vals)
	{
		SCOPED_TRACE ("MIRP_ORACLE__" + name);
		EXPECT_TRUE (agrees_gt (roidata.fvals[(int)Nyxus::UserFacingFeatureNames.at(name)][0], golden, 1e9)) << name;
	}
}

// ---------------------------------------------------------------------------------------------------
// roi_zeros_as_data, recipes gldzm.mirp_roi_zeros_fbn8 and gldzm.mirp_roi_zeros_holed_fbn8: ROI
// membership is read from the mask, so a ROI pixel of intensity 0 is binned into a grey level like any
// other, as MIRP does. Fixtures bench_square8_inroi_zeros (test_main_nyxus.h), an 8x8 ROI with 8 pixels
// of intensity 0 inside the mask, and its holed variant, which leaves 3 more pixels, of nonzero
// intensity, out of the mask. GREYDEPTH=-8 bins the ROI into 8 PyRadiomics-style bins over its own
// [min, max], which includes 0, and the tool bins it the same way for itself. A pixel of intensity 0 is
// inside the ROI and shortens no distance; a hole is outside it and does.
//
// Provenance (SPEC 6.4): tool=mirp 2.6.0, base_discretisation_method="fixed_bin_number", n_bins=8, by_slice=True;
// generator=tests/vetting/oracles/gen_texture_roi_zeros_mirp.py (re-verifies every pin).
// Asserted at rel=1e-9.
static const ref_vals_map<double> gldzm_2d_mirp_roi_zeros_ref_vals {
	{ "GLDZM_GLNU", 5.5853658536585362 },
	{ "GLDZM_GLNUN", 0.13622843545508626 },
	{ "GLDZM_GLV", 6.3438429506246292 },
	{ "GLDZM_HGLZE", 26.048780487804876 },
	{ "GLDZM_LDE", 3.3414634146341462 },
	{ "GLDZM_LDHGLE", 77.219512195121951 },
	{ "GLDZM_LDLGLE", 1.1325961644820528 },
	{ "GLDZM_LGLZE", 0.25276170427520606 },
	{ "GLDZM_SDE", 0.64583333333333337 },
	{ "GLDZM_SDHGLE", 17.850440379403793 },
	{ "GLDZM_SDLGLE", 0.13353893685974841 },
	{ "GLDZM_ZDE", 4.0858699195591166 },
	{ "GLDZM_ZDNU", 16.756097560975611 },
	{ "GLDZM_ZDNUN", 0.40868530636525879 },
	{ "GLDZM_ZDV", 0.67102914931588331 },
	{ "GLDZM_ZP", 0.640625 }
};

static const ref_vals_map<double> gldzm_2d_mirp_roi_zeros_holed_ref_vals {
	{ "GLDZM_GLNU", 5.5499999999999998 },
	{ "GLDZM_GLNUN", 0.13875000000000001 },
	{ "GLDZM_GLV", 6.3343749999999996 },
	{ "GLDZM_HGLZE", 25.475000000000001 },
	{ "GLDZM_LDE", 1.75 },
	{ "GLDZM_LDHGLE", 39.424999999999997 },
	{ "GLDZM_LDLGLE", 0.60385636337868476 },
	{ "GLDZM_LGLZE", 0.25857054280045355 },
	{ "GLDZM_SDE", 0.8125 },
	{ "GLDZM_SDHGLE", 21.987500000000001 },
	{ "GLDZM_SDLGLE", 0.17224908765589567 },
	{ "GLDZM_ZDE", 3.5964393446710163 },
	{ "GLDZM_ZDNU", 25 },
	{ "GLDZM_ZDNUN", 0.625 },
	{ "GLDZM_ZDV", 0.1875 },
	{ "GLDZM_ZP", 0.65573770491803274 }
};

static void assert_2d_gldzm_roi_zeros_mirp (bool holed, const ref_vals_map<double>& ref_vals)
{
	std::vector<NyxusPixel> intensity, mask;
	Nyxus::make_2d_square8_inroi_zeros_phantom (intensity, mask, holed);

	Fsettings s = make_gldzm2d_settings (false);
	s[(int)NyxSetting::GREYDEPTH].ival = -8;
	s[(int)NyxSetting::ROI_ZEROS_AS_DATA].bval = true;

	LR roidata;
	Nyxus::load_masked_test_roi_data (roidata, intensity.data(), mask.data(), intensity.size());
	// the family's own depth, which other tests set, held at 0 and given back however the test ends
	struct Restore { int n; ~Restore() { GLDZMFeature::n_levels = n; } } restore { GLDZMFeature::n_levels };
	GLDZMFeature::n_levels = 0;
	GLDZMFeature f;
	f.calculate (roidata, s);
	roidata.initialize_fvals();
	f.save_value (roidata.fvals);

	for (const auto& [name, golden] : ref_vals)
	{
		SCOPED_TRACE ("MIRP_ORACLE__" + name);
		EXPECT_TRUE (agrees_gt (roidata.fvals[(int)Nyxus::UserFacingFeatureNames.at(name)][0], golden, 1e9)) << name;
	}
}

void test_2d_gldzm_roi_zeros_mirp()
{
	assert_2d_gldzm_roi_zeros_mirp (false, gldzm_2d_mirp_roi_zeros_ref_vals);
}

void test_2d_gldzm_roi_zeros_holed_mirp()
{
	assert_2d_gldzm_roi_zeros_mirp (true, gldzm_2d_mirp_roi_zeros_holed_ref_vals);
}

// ---------------------------------------------------------------------------------------------------
// A ROI of one grey level, recipe gldzm.mirp_constant_roi: fixture bench_constant_roi_2d
// (test_main_nyxus.h), 6 x 5, every pixel of intensity 7. No binning on either
// side, so the grey level is the intensity, 7.
//
// Provenance (SPEC 6.4): tool=mirp 2.6.0, base_discretisation_method="none",
// by_slice=True;
// generator=tests/vetting/oracles/gen_texture_constant_roi_mirp.py (re-verifies every pin).
// Asserted at abs=1e-9, relative to the pin where it exceeds 1.
static const ref_vals_map<double> gldzm_2d_mirp_constant_roi_ref_vals {
	{ "GLDZM_GLNU", 1 },
	{ "GLDZM_GLNUN", 1 },
	{ "GLDZM_GLV", 0 },
	{ "GLDZM_HGLZE", 49 },
	{ "GLDZM_LDE", 1 },
	{ "GLDZM_LDHGLE", 49 },
	{ "GLDZM_LDLGLE", 0.020408163265306121 },
	{ "GLDZM_LGLZE", 0.020408163265306121 },
	{ "GLDZM_SDE", 1 },
	{ "GLDZM_SDHGLE", 49 },
	{ "GLDZM_SDLGLE", 0.020408163265306121 },
	{ "GLDZM_ZDE", 0 },
	{ "GLDZM_ZDNU", 1 },
	{ "GLDZM_ZDNUN", 1 },
	{ "GLDZM_ZDV", 0 },
	{ "GLDZM_ZP", 0.033333333333333333 }
};

// Both paths that compute the family agree with MIRP on every pin.
void test_2d_gldzm_constant_roi_mirp()
{
	// GLDZMFeature::n_levels, when nonzero, overrides GREYDEPTH; hold it at 0 for the call
	struct Restore { int n; ~Restore() { GLDZMFeature::n_levels = n; } } restore { GLDZMFeature::n_levels };
	GLDZMFeature::n_levels = 0;

	Fsettings s = make_gldzm2d_settings (false);
	s[(int)NyxSetting::GREYDEPTH].ival = 0;
	std::vector<std::vector<double>> in_ram, ooc;
	ASSERT_NO_FATAL_FAILURE (run_2d_feature_both_paths<GLDZMFeature> (make_2d_constant_roi (constant_roi_2d_w, constant_roi_2d_h, constant_roi_level),
		s, "gldzm2d_constant_roi", in_ram, ooc));

	for (const auto& [name, golden] : gldzm_2d_mirp_constant_roi_ref_vals)
		for (const auto* fv : { &in_ram, &ooc })
		{
			SCOPED_TRACE ("MIRP_ORACLE__" + name + (fv == &in_ram ? ", in RAM" : ", out of core"));
			const double band = 1e-9 * std::max (1.0, std::abs (golden));
			ASSERT_NEAR ((*fv)[(int)Nyxus::UserFacingFeatureNames.at(name)][0], golden, band);
		}
}
