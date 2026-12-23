#pragma once

// Radial intensity distribution (FRAC_AT_D, MEAN_FRAC, RADIAL_CV) - family=radial in the registry.
//
// Snapshots, not vetting (SPEC 1): the 24 values of the shape2d ROI, 8 of whose 26 pixels are tied for
// the centre and whose rings 1, 2 and 7 are empty. CellProfiler cannot be the reference here, as the
// tied pixel it takes moves with the label image's padding; test_2d_radial_cellprofiler.h compares the
// family with it on a ROI without a tie.
//
// Provenance (SPEC 6.4): Nyxus' own output on recipe radial.shape2d_native, at full %.17g precision.
// `gen_radial_cellprofiler.py --skip-cellprofiler` recomputes all 24 from the published definitions
// and the tie rule, with numpy and scipy.

#include <gtest/gtest.h>

#include "../src/nyx/featureset.h"      // Feature2D
#include "test_2d_radial_common.h"      // build_radial_2d_roi, LR
#include "test_main_nyxus.h"            // agrees_gt
#include "test_ref_vals.h"              // ref_vals_map, <string>, <vector>

static const ref_vals_map<std::vector<double>> radial_2d_regression_ref_vals{
	{"FRAC_AT_D", {
		0.019083969465648856, 0.0, 0.0, 0.11545801526717557,
		0.049618320610687022, 0.29007633587786258, 0.5257633587786259, 0.0,
	}},
	{"MEAN_FRAC", {
		0.49618320610687022, 0.0, 0.0, 0.60038167938931297,
		0.64503816793893121, 0.94274809160305328, 1.3669847328244273, 0.0,
	}},
	{"RADIAL_CV", {
		0.0, 0.0, 0.0, 0.35296126452996074,
		0.46153846153846156, 0.20804456071308908, 0.099401592243476333, 0.0,
	}},
};

// frac_tolerance = 1e9, i.e. rel=1e-9: a drift guard on Nyxus' own output. An empty bin is an exact
// 0.0 in all three features, which agrees_gt enforces exactly: a zero ground truth gives a zero
// tolerance.
static void assert_radial_vector_feature_regression(
	const std::vector<std::vector<double>>& fvals,
	Nyxus::Feature2D feature,
	const std::string& feature_name)
{
	SCOPED_TRACE(std::string("REGRESSION__") + feature_name);
	ASSERT_TRUE(radial_2d_regression_ref_vals.count(feature_name) > 0);
	const auto& actual = fvals[static_cast<int>(feature)];
	const auto& golden_values = radial_2d_regression_ref_vals.at(feature_name);
	ASSERT_EQ(actual.size(), golden_values.size());
	for (size_t i = 0; i < golden_values.size(); ++i)
		ASSERT_TRUE(Nyxus::agrees_gt(actual[i], golden_values[i], 1e9))
			<< feature_name << "[" << i << "]";
}

void test_2d_radial_distribution_regression()
{
	LR roidata(101);
	build_radial_2d_roi(roidata);

	assert_radial_vector_feature_regression(roidata.fvals, Nyxus::Feature2D::FRAC_AT_D, "FRAC_AT_D");
	assert_radial_vector_feature_regression(roidata.fvals, Nyxus::Feature2D::MEAN_FRAC, "MEAN_FRAC");
	assert_radial_vector_feature_regression(roidata.fvals, Nyxus::Feature2D::RADIAL_CV, "RADIAL_CV");
}
