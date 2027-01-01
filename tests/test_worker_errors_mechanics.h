#pragma once

#include <atomic>
#include "../src/nyx/environment.h"
#include "../src/nyx/features/gabor.h"
#include "../src/nyx/features/radial_distribution.h"
#include "../src/nyx/features/zernike.h"
#include "../src/nyx/globals.h"
#include "../src/nyx/parallel.h"
#include "test_main_nyxus.h"             // nyxus_ut_fixture_path, and the <gtest/gtest.h> and fsystem.h it includes

//
// What a failure leaves behind:
//   - runParallel passes a worker's exception to its caller, after every worker has finished;
//   - a ROI whose multi-column feature stored no values is written as a 0 per column.
//

static std::atomic<int> nyxus_ut_we_done { 0 };

// A batch function that fails on the batch holding ROI index 0 and counts the ROIs of the others
static void nyxus_ut_we_batch (size_t start, size_t end, std::vector<int>*, std::unordered_map <int, LR>*, const Fsettings&, const Dataset&)
{
	if (start == 0)
		throw std::out_of_range ("worker failure");
	for (size_t i = start; i < end; i++)
		nyxus_ut_we_done++;
}

void test_worker_exception_reaches_the_caller_mechanics()
{
	std::vector<int> labels (10);
	std::unordered_map <int, LR> rois;
	const Fsettings s;
	const Dataset ds;

	// more than one thread: the failing batch is the first, so the others are still to be collected
	for (int nThreads : { 1, 4 })
	{
		nyxus_ut_we_done = 0;
		const size_t perThread = labels.size() / nThreads;
		EXPECT_THROW (Nyxus::runParallel (nyxus_ut_we_batch, nThreads, perThread, labels.size(), &labels, &rois, s, ds), std::out_of_range) << nThreads;
		EXPECT_EQ (nyxus_ut_we_done, (int) (nThreads == 1 ? 0 : labels.size() - perThread)) << nThreads;
	}
}

// A ROI as initialize_fvals() leaves it, one value per feature, which is what a feature that fails
// before save_value() leaves. Every writer reads a value per column of the multi-column features.
void test_worker_unsaved_multicolumn_feature_written_as_zeros_mechanics()
{
	const std::initializer_list<Feature2D> multicolumn = { Feature2D::GABOR, Feature2D::ZERNIKE2D, Feature2D::FRAC_AT_D,
		Feature2D::MEAN_FRAC, Feature2D::RADIAL_CV, Feature2D::HISTOGRAM };

	Environment e;
	e.theFeatureSet.enableAll (false);
	e.theFeatureSet.enableFeatures (multicolumn);
	e.theFeatureSet.enableFeatures (GLCMFeature::featureset);
	e.theFeatureSet.enableFeatures (GLRLMFeature::featureset);
	e.compile_feature_settings();
	e.dataset.dataset_props.emplace_back ("i.tif", "m.tif");

	const int label = 1;
	e.uniqueLabels.insert (label);
	LR& r = e.roiData[label];
	r.label = label;
	r.slide_idx = 0;
	r.initialize_fvals();

	auto expect_zeros = [] (const std::vector<double>& row, size_t n_columns, const char* writer)
	{
		ASSERT_EQ (row.size(), n_columns) << writer;
		for (size_t i = 0; i < row.size(); i++)
			EXPECT_EQ (row[i], 0.0) << writer << " column " << i;
	};

	// the columns a buffer holds ahead of the features: label, t, c and the three voxel spacings
	const size_t lead = 6, strings = 3;

	ResultsCache segmented;
	ASSERT_TRUE (Nyxus::save_features_2_buffer (segmented, e, 0, 0));
	const size_t n = segmented.get_headerBuf().size() - lead - strings;
	ASSERT_GT (n, multicolumn.size() + GLCMFeature::featureset.size() + GLRLMFeature::featureset.size());
	auto& a = segmented.get_calcResultBuf();
	expect_zeros ({ a.begin() + lead, a.end() }, n, "save_features_2_buffer");

	ResultsCache whole;
	ASSERT_TRUE (Nyxus::save_features_2_buffer_wholeslide (whole, e, r, "i.tif", "", 0, 0));
	auto& b = whole.get_calcResultBuf();
	expect_zeros ({ b.begin() + lead, b.end() }, n, "save_features_2_buffer_wholeslide");

	const auto table = Nyxus::get_feature_values (e, e.theFeatureSet, e.uniqueLabels, e.roiData, e.dataset, 0, 0);
	ASSERT_EQ (table.size(), 1u);
	expect_zeros (std::get<FTABLE_FBEGIN> (table[0]), n, "get_feature_values");

	const auto row = Nyxus::get_feature_values_roi (e, e.theFeatureSet, r, "i.tif", "", 0, 0);
	ASSERT_EQ (row.size(), 1u);
	expect_zeros (std::get<FTABLE_FBEGIN> (row[0]), n, "get_feature_values_roi");

	// the two CSV writers, read back
	const std::string stem = nyxus_ut_fixture_path ("we_csv", "");
	e.output_dir = fs::path (stem).parent_path().string();
	e.separateCsv = false;
	e.nyxus_result_fname = fs::path (stem).filename().string();
	const std::string csv = e.output_dir + "/" + e.nyxus_result_fname + ".csv";

	for (bool wholeslide : { false, true })
	{
		e.reset_csv_output_state();
		if (wholeslide)
			ASSERT_TRUE (Nyxus::save_features_2_csv_wholeslide (e, r, "i.tif", "", e.output_dir, 0, 0));
		else
			ASSERT_TRUE (Nyxus::save_features_2_csv (e, "i.tif", "m.tif", e.output_dir, 0, 0, false));

		std::ifstream in (csv);
		std::string header, line, cell;
		ASSERT_TRUE (std::getline (in, header) && std::getline (in, line));
		std::vector<std::string> cells;
		for (std::stringstream ss (line); std::getline (ss, cell, ','); )
			cells.push_back (cell);
		ASSERT_GE (cells.size(), n);
		for (size_t i = cells.size() - n; i < cells.size(); i++)
			EXPECT_EQ (cells[i], "0") << (wholeslide ? "whole-slide" : "segmented") << " CSV column " << i;
	}
	std::error_code ec;
	fs::remove (csv, ec);
}
