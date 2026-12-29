#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "../src/nyx/environment.h"
#include "../src/nyx/globals.h"
#include "../src/nyx/helpers/fsystem.h"
#include "../src/nyx/features/3d_glcm.h"
#include "../src/nyx/features/3d_glrlm.h"

static std::vector<std::string> split_3d_csv_line (const std::string& line)
{
    std::vector<std::string> cells;
    std::stringstream ss (line);
    for (std::string c; std::getline (ss, c, ','); )
    {
        c.erase (std::remove (c.begin(), c.end(), '"'), c.end());
        cells.push_back (c);
    }
    return cells;
}

// Every writer gives a plain 3D GLCM or GLRLM code one column per direction, suffixed _0 .. _12, and
// an _AVE code one column. Each cell holds a number of its own, so a shifted or repeated value shows
void test_3d_direction_columns_mechanics()
{
    Environment e;
    e.theFeatureSet.enableAll (false);
    e.theFeatureSet.enableFeatures (D3_GLCM_feature::featureset);
    e.theFeatureSet.enableFeatures (D3_GLRLM_feature::featureset);
    const auto outdir = fs::temp_directory_path() / "nyxus_3d_direction_columns";
    fs::remove_all (outdir);
    fs::create_directories (outdir);
    e.output_dir = outdir.string();
    e.dataset.dataset_props.reserve (1);
    e.dataset.dataset_props.emplace_back ("int.nii", "seg.nii");

    e.uniqueLabels.insert (1);
    LR& r = e.roiData[1];
    r.label = 1;
    r.slide_idx = 0;
    r.initialize_fvals();

    // the expected columns and values, in the order of the enabled features
    std::vector<std::string> names;
    std::vector<double> values;
    for (const auto& f : e.theFeatureSet.getEnabledFeatures())
    {
        const std::string name = std::get<0> (f);
        const int code = std::get<1> (f);
        const bool averaged = name.size() > 4 && name.compare (name.size() - 4, 4, "_AVE") == 0;
        const int n = averaged ? 1 : 13;
        r.fvals[code].clear();
        for (int k = 0; k < n; k++)
        {
            names.push_back (averaged ? name : name + "_" + std::to_string (k));
            values.push_back (code * 100 + k);
            r.fvals[code].push_back (code * 100 + k);
        }
    }
    // 30 GLCM and 16 GLRLM codes, each plain one in 13 columns and each _AVE one in one
    ASSERT_EQ (names.size(), (size_t)(30 * 13 + 30 + 16 * 13 + 16));

    // the feature columns are the last ones of every table
    auto expect_names = [&names](const std::vector<std::string>& head)
    {
        ASSERT_GT (head.size(), names.size());
        EXPECT_EQ (std::vector<std::string> (head.end() - names.size(), head.end()), names);
    };
    auto expect_values = [&values](const std::vector<double>& row)
    {
        ASSERT_GE (row.size(), values.size());
        EXPECT_EQ (std::vector<double> (row.end() - values.size(), row.end()), values);
    };

    {
        SCOPED_TRACE ("header");
        ASSERT_NO_FATAL_FAILURE (expect_names (Nyxus::get_header (e)));
    }
    {
        SCOPED_TRACE ("feature table (Arrow, Parquet, aggregation)");
        auto table = Nyxus::get_feature_values (e, e.theFeatureSet, e.uniqueLabels, e.roiData, e.dataset, 0, 0);
        ASSERT_EQ (table.size(), 1u);
        expect_values (std::get<FTABLE_FBEGIN> (table[0]));
        auto whole = Nyxus::get_feature_values_roi (e, e.theFeatureSet, r, "int.nii", "", 0, 0);
        ASSERT_EQ (whole.size(), 1u);
        expect_values (std::get<FTABLE_FBEGIN> (whole[0]));
    }
    for (bool wholeslide : { false, true })
    {
        SCOPED_TRACE (wholeslide ? "buffer, whole-slide" : "buffer");
        ResultsCache cache;
        if (wholeslide)
            ASSERT_TRUE (Nyxus::save_features_2_buffer_wholeslide (cache, e, r, "int.nii", "", 0, 0));
        else
            ASSERT_TRUE (Nyxus::save_features_2_buffer (cache, e, 0, 0));
        ASSERT_NO_FATAL_FAILURE (expect_names (cache.get_headerBuf()));
        expect_values (cache.get_calcResultBuf());
    }
    for (bool wholeslide : { false, true })
    {
        SCOPED_TRACE (wholeslide ? "CSV, whole-slide" : "CSV");
        e.nyxus_result_fname = wholeslide ? "whole" : "segmented";
        e.separateCsv = false;
        if (wholeslide)
            ASSERT_TRUE (Nyxus::save_features_2_csv_wholeslide (e, r, "int.nii", "", outdir.string(), 0, 0));
        else
            ASSERT_TRUE (Nyxus::save_features_2_csv (e, "int.nii", "seg.nii", outdir.string(), 0, 0, false));

        std::ifstream f (Nyxus::get_feature_output_fname (e, "int.nii", "seg.nii"));
        std::string head, row;
        ASSERT_TRUE (std::getline (f, head) && std::getline (f, row));
        ASSERT_NO_FATAL_FAILURE (expect_names (split_3d_csv_line (head)));
        const auto cells = split_3d_csv_line (row);
        ASSERT_GE (cells.size(), values.size());
        std::vector<double> got;
        for (size_t i = cells.size() - values.size(); i < cells.size(); i++)
            got.push_back (std::stod (cells[i]));
        expect_values (got);
    }

    // a ROI that was not featurized holds one blank value per code and still fills every column
    r.fvals.clear();
    r.initialize_fvals();
    auto blank = Nyxus::get_feature_values (e, e.theFeatureSet, e.uniqueLabels, e.roiData, e.dataset, 0, 0);
    ASSERT_EQ (blank.size(), 1u);
    EXPECT_EQ (std::get<FTABLE_FBEGIN> (blank[0]), std::vector<double> (values.size(), 0.));

    fs::remove_all (outdir);
}
