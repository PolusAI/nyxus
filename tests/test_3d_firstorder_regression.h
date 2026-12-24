#pragma once

#include "../src/nyx/featureset.h"
#include "test_3d_firstorder_common.h"
#include "test_ref_vals.h"

// Nyxus snapshots only: these values guard current behavior and establish no oracle vetting.
static const ref_vals_map<double> firstorder_3d_regression_ref_vals
{
    // ROI 57 spans [0, 2000] of the volume's [-1024, 2000]. ut_inten.nii holds whole values only,
    // so the offset map stores both ranges exactly and the ratio is 2000 / 3024.
    { "3COVERED_IMAGE_INTENSITY_RANGE", 0.66137566137566139 }
};

static void assert_3d_firstorder_feature_regression(
    const Nyxus::Feature3D& expected_fcode,
    const std::string& fname)
{
    SCOPED_TRACE(std::string("REGRESSION__") + fname);
    ASSERT_TRUE(firstorder_3d_regression_ref_vals.count(fname) > 0) << fname;

    FeatureSet features;
    int fcode = -1;
    ASSERT_TRUE(features.find_3D_FeatureByString(fname, fcode)) << fname;
    ASSERT_EQ(static_cast<int>(expected_fcode), fcode) << fname;

    std::vector<std::vector<double>> values;
    calculate_3d_firstorder_values(values);
    ASSERT_LT(static_cast<std::size_t>(fcode), values.size()) << fname;
    ASSERT_FALSE(values[fcode].empty()) << fname;

    const double expected = firstorder_3d_regression_ref_vals.at(fname);
    const double tolerance = std::max(1.0e-9, std::abs(expected) * 1.0e-6);
    ASSERT_NEAR(values[fcode][0], expected, tolerance) << fname;
}

void test_3d_firstorder_covered_image_intensity_range_regression()
{
    assert_3d_firstorder_feature_regression(Nyxus::Feature3D::COVERED_IMAGE_INTENSITY_RANGE, "3COVERED_IMAGE_INTENSITY_RANGE");
}
