#pragma once

// 3D first-order oracle: 3MEDIAN_ABSOLUTE_DEVIATION and 3ROBUST_MEAN against MIRP.
//
// Provenance (SPEC 6.4):
//   tool      = MIRP 2.6.0 (numpy 2.4.6), intensity-based statistics on the original intensities
//   fixture   = tests/data/nifti/phantoms/ut_{inten,mask57}.nii, label 57, 274432 voxels
//   config    = by_slice=False, no resampling, no discretisation; default Nyxus first-order settings
//   recipe    = firstorder3d.mirp_statistics
//   generator = tests/vetting/oracles/gen_firstorder_mirp.py
//   report    = tests/vetting/audit/firstorder_mirp_vetting_report.md
//
// 3MEDIAN_ABSOLUTE_DEVIATION is stat_medad (IBSI N72L), the MEAN of the absolute deviations from the
// median. 3ROBUST_MEAN is stat_mean over the samples in [stat_p10, stat_p90], ends included; stat_mad
// over the same samples equals the ROI's stat_rmad, so the window is the one MIRP's robust statistic takes.
//
// What the band discriminates: on 274432 voxels the other definitions come close: the median of the
// absolute deviations is 507.5 and the mean absolute deviation about the mean 507.289, and dropping a
// tenth of the voxels at each end by rank averages 952.592, 2.3e-5 away. rel=1e-9 rejects them all.

#include "../src/nyx/featureset.h"
#include "test_3d_firstorder_common.h"
#include "test_main_nyxus.h"
#include "test_ref_vals.h"

static const ref_vals_map<double> firstorder_3d_mirp_ref_vals
{
    { "3MEDIAN_ABSOLUTE_DEVIATION", 507.12380480410445 },
    { "3ROBUST_MEAN", 952.57039303536953 },
};

static void assert_3d_firstorder_feature_mirp(const Nyxus::Feature3D& feature, const std::string& fname)
{
    std::vector<std::vector<double>> values;
    calculate_3d_firstorder_values(values);
    ASSERT_GT(values.size(), (size_t)feature) << fname;
    ASSERT_TRUE(agrees_gt(values[(int)feature][0], firstorder_3d_mirp_ref_vals.at(fname), 1.e9)) << fname;
}

void test_3d_firstorder_median_absolute_deviation_mirp()
{
    assert_3d_firstorder_feature_mirp(Nyxus::Feature3D::MEDIAN_ABSOLUTE_DEVIATION, "3MEDIAN_ABSOLUTE_DEVIATION");
}

void test_3d_firstorder_robust_mean_mirp()
{
    assert_3d_firstorder_feature_mirp(Nyxus::Feature3D::ROBUST_MEAN, "3ROBUST_MEAN");
}
