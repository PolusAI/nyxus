#pragma once

// Radial intensity distribution (FRAC_AT_D, MEAN_FRAC, RADIAL_CV) against CellProfiler, whose
// RadialDistribution_{FracAtD,MeanFrac,RadialCV} these three features are.

#include <gtest/gtest.h>

#include "../src/nyx/featureset.h"      // Feature2D
#include "test_2d_radial_common.h"      // build_radial_2d_cp_roi, LR
#include "test_main_nyxus.h"            // agrees_gt
#include "test_ref_vals.h"              // ref_vals_map, <string>, <vector>

// SPEC 6.4 provenance
//   tool       CellProfiler 4.2.8 (module package) / cellprofiler-core 4.2.8.1, centrosome 1.2.3
//   module     MeasureObjectIntensityDistribution, center_choice="These objects", bin_count=8,
//              wants_scaled=True, Zernikes off; the image is the grey levels divided by 1024, which
//              float32 holds exactly
//   fixture    radial_2d_cp_{mask,intensity} (test_2d_radial_common.h)
//   generator  tests/vetting/oracles/gen_radial_cellprofiler.py (offline; CP is never a CI dep)
//   mapping    FRAC_AT_D[i] <- RadialDistribution_FracAtD_<image>_<i+1>of8, and so on
static const ref_vals_map<std::vector<double>> radial_2d_cellprofiler_ref_vals{
	{"FRAC_AT_D", {
		0.0060771224088966846, 0.038370348513126373, 0.040332470089197159, 0.090121269226074219,
		0.11967570334672928, 0.22422672808170319, 0.30066767334938049, 0.18052868545055389,
	}},
	{"MEAN_FRAC", {
		1.2883499506860365, 1.0168142355978429, 1.0688104573637185, 1.1941068172454798,
		1.1532385958866613, 1.0563570300738006, 0.99596166796982222, 0.79733502740661222,
	}},
	{"RADIAL_CV", {
		0.0, 0.52286531321240015, 0.24497081015402244, 0.36715988086338636,
		0.39401645817092384, 0.23466990186300363, 0.18462881297767791, 0.47707005523295365,
	}},
};

static void assert_radial_vector_feature_cellprofiler(
	const std::vector<std::vector<double>>& fvals,
	Nyxus::Feature2D feature,
	const std::string& feature_name)
{
	SCOPED_TRACE(std::string("CELLPROFILER__") + feature_name);
	const auto& actual = fvals[static_cast<int>(feature)];
	const auto& golden = radial_2d_cellprofiler_ref_vals.at(feature_name);
	ASSERT_EQ(actual.size(), golden.size());
	// rel=1e-6: the module sums the image in float32, so its values are up to 4.4e-8 off the same
	// definitions in double precision. The nearest a pixel comes to a ring boundary is 5e-4 of a
	// ring's width, so no rounding moves one across.
	for (size_t i = 0; i < golden.size(); i++)
		EXPECT_TRUE(Nyxus::agrees_gt(actual[i], golden[i], 1e6)) << feature_name << "[" << i << "]";
}

void test_2d_radial_distribution_cellprofiler()
{
	LR roidata(105);
	build_radial_2d_cp_roi(roidata);

	assert_radial_vector_feature_cellprofiler(roidata.fvals, Nyxus::Feature2D::FRAC_AT_D, "FRAC_AT_D");
	assert_radial_vector_feature_cellprofiler(roidata.fvals, Nyxus::Feature2D::MEAN_FRAC, "MEAN_FRAC");
	assert_radial_vector_feature_cellprofiler(roidata.fvals, Nyxus::Feature2D::RADIAL_CV, "RADIAL_CV");
}
