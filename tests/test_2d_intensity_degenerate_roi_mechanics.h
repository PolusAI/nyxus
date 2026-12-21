#pragma once

#include <cmath>
#include <gtest/gtest.h>
#include <vector>

#include "../src/nyx/dataset.h"
#include "../src/nyx/roi_cache.h"
#include "../src/nyx/features/intensity.h"
#include "test_data.h"
#include "test_main_nyxus.h"

// ---------------------------------------------------------------------------
// Degenerate-ROI mechanics for the 2D intensity family (SPEC.md 2: plumbing, no
// correctness claim).
//
// QCOD, UNIFORMITY_PIU, COV and COV_BIASED are quotients whose denominators -- p75 + p25,
// aux_max + aux_min, and the mean twice -- a populated ROI sitting entirely at grey level 0
// leaves at 0. Such an ROI is ordinary once the load-time offset map is in play, since
// that map puts the slide's own minimum on grey level 0.
//
// This has to be asserted HERE, on the feature object, rather than through the Python
// API: every value leaving the pipeline goes through Nyxus::force_finite_number() in
// output_2_buffer.cpp, which replaces a NaN with ResultOptions::noval(). At the default
// noval of 0.0 that substitution is indistinguishable from the computed 0, so no
// end-to-end test can tell a guarded quotient from an unguarded one. It becomes visible
// only under a non-default --noval, which the Python API does not expose. Reading
// save_value()'s output directly is what makes the distinction observable.
// ---------------------------------------------------------------------------

// A populated ROI whose pixels are all grey level 0 -- what an all-air CT ROI becomes
// once the offset map has shifted the slide's minimum onto 0.
static const NyxusPixel intensityZeroValuedRoiTestData[] =
{
    {0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0},
    {0, 1, 0}, {1, 1, 0}, {2, 1, 0}, {3, 1, 0},
    {0, 2, 0}, {1, 2, 0}, {2, 2, 0}, {3, 2, 0}
};

// All four quotients come back as numbers rather than NaN, and specifically as 0.
void test_2d_intensity_zero_valued_roi_ratios_mechanics()
{
    Dataset ds;
    ds.dataset_props.push_back (SlideProps("", ""));

    LR roidata (100);
    roidata.slide_idx = -1;
    load_test_roi_data (roidata, intensityZeroValuedRoiTestData,
        sizeof(intensityZeroValuedRoiTestData) / sizeof(NyxusPixel));
    roidata.make_nonanisotropic_aabb();

    // the premise: a populated ROI that is nonetheless all zeros
    ASSERT_FALSE (roidata.raw_pixels.empty());
    ASSERT_EQ (roidata.aux_min, 0u);
    ASSERT_EQ (roidata.aux_max, 0u);

    Fsettings s;
    PixelIntensityFeatures f;
    ASSERT_NO_THROW (f.calculate (roidata, s, ds));

    roidata.initialize_fvals();
    f.save_value (roidata.fvals);

    double qcod = roidata.fvals[(int)Feature2D::QCOD][0],
        piu = roidata.fvals[(int)Feature2D::UNIFORMITY_PIU][0],
        cov = roidata.fvals[(int)Feature2D::COV][0],
        cov_biased = roidata.fvals[(int)Feature2D::COV_BIASED][0];

    ASSERT_FALSE (std::isnan(qcod)) << "QCOD is NaN before the output sanitizer";
    ASSERT_FALSE (std::isnan(piu)) << "UNIFORMITY_PIU is NaN before the output sanitizer";
    ASSERT_DOUBLE_EQ (qcod, 0.0);
    ASSERT_DOUBLE_EQ (piu, 0.0);

    // COV and COV_BIASED divide a standard deviation by a mean the same ROI leaves at 0, so they
    // are 0/0 on the same footing as the two above, and take the same convention.
    ASSERT_FALSE (std::isnan(cov)) << "COV is NaN before the output sanitizer";
    ASSERT_DOUBLE_EQ (cov, 0.0);
    ASSERT_FALSE (std::isnan(cov_biased)) << "COV_BIASED is NaN before the output sanitizer";
    ASSERT_DOUBLE_EQ (cov_biased, 0.0);

    // the rest of the distribution is still described, which is the point of letting a
    // populated zero-valued ROI through in the first place
    ASSERT_DOUBLE_EQ (roidata.fvals[(int)Feature2D::UNIFORMITY][0], 1.0);
    ASSERT_DOUBLE_EQ (roidata.fvals[(int)Feature2D::MIN][0], 0.0);
    ASSERT_DOUBLE_EQ (roidata.fvals[(int)Feature2D::MAX][0], 0.0);
}

// The other half of the blank-ROI guard, which the guard's own rewrite left untested: an
// ROI with no pixels at all. It must return without computing a distribution and without
// reading past an empty cloud, leaving the histogram-derived features at their defaults.
void test_2d_intensity_empty_roi_mechanics()
{
    Dataset ds;
    ds.dataset_props.push_back (SlideProps("", ""));

    LR roidata (100);
    roidata.slide_idx = -1;
    // deliberately no load_test_roi_data() call -- the cloud stays empty
    ASSERT_TRUE (roidata.raw_pixels.empty());

    Fsettings s;
    PixelIntensityFeatures f;
    ASSERT_NO_THROW (f.calculate (roidata, s, ds));

    roidata.initialize_fvals();
    ASSERT_NO_THROW (f.save_value (roidata.fvals));

    // nothing was measured, so nothing may be claimed: the distribution features keep the
    // defaults reset() gave them
    ASSERT_DOUBLE_EQ (roidata.fvals[(int)Feature2D::UNIFORMITY][0], 0.0);
    ASSERT_DOUBLE_EQ (roidata.fvals[(int)Feature2D::ENTROPY][0], 0.0);
    ASSERT_TRUE (roidata.fvals[(int)Feature2D::HISTOGRAM].empty());
}

// The empty-ROI guard out of core, on an instance that measured an ordinary ROI first. The
// out-of-core path keeps one instance for every ROI of a run and calls cleanup_instance() between
// them, so the empty ROI's HISTOGRAM must come out empty, not as the previous ROI's bins.
void test_2d_intensity_empty_roi_after_ordinary_roi_ooc_mechanics()
{
    Dataset ds;
    ds.dataset_props.push_back (SlideProps("", ""));
    // the out-of-core body bins the histogram at GREYDEPTH, so the settings are given in full
    Fsettings s ((int) NyxSetting::__COUNT__);
    s[(int) NyxSetting::GREYDEPTH].ival = 100;
    s[(int) NyxSetting::SOFTNAN].rval = 0.0;
    PixelIntensityFeatures f;
    ImageLoader unused;	// osized_calculate reads its pixels from the cloud, not the loader

    LR ordinary (100);
    ordinary.slide_idx = -1;
    load_test_roi_data (ordinary, pixelIntensityFeaturesTestData,
        sizeof(pixelIntensityFeaturesTestData) / sizeof(NyxusPixel));
    ordinary.make_nonanisotropic_aabb();
    ordinary.raw_pixels_NT.init (ordinary.label, "nyxus_ut_intensity_ooc_ordinary");
    for (const Pixel2& p : ordinary.raw_pixels)
        ordinary.raw_pixels_NT.add_pixel (p);
    ASSERT_NO_THROW (f.osized_calculate (ordinary, s, ds, unused));
    ordinary.initialize_fvals();
    f.save_value (ordinary.fvals);
    ordinary.raw_pixels_NT.clear();
    ASSERT_FALSE (ordinary.fvals[(int)Feature2D::HISTOGRAM].empty()) << "the ordinary ROI must have bins to carry over";
    f.cleanup_instance();

    LR empty (101);
    empty.slide_idx = -1;
    empty.raw_pixels_NT.init (empty.label, "nyxus_ut_intensity_ooc_empty");
    ASSERT_EQ (empty.raw_pixels_NT.size(), 0u);
    ASSERT_NO_THROW (f.osized_calculate (empty, s, ds, unused));
    empty.initialize_fvals();
    f.save_value (empty.fvals);
    empty.raw_pixels_NT.clear();
    EXPECT_TRUE (empty.fvals[(int)Feature2D::HISTOGRAM].empty())
        << "the empty ROI reports " << empty.fvals[(int)Feature2D::HISTOGRAM].size() << " bins";
}

// A non-degenerate ROI is unaffected: every quotient keeps its ordinary definition.
void test_2d_intensity_nonzero_roi_ratios_unaffected_mechanics()
{
    Dataset ds;
    ds.dataset_props.push_back (SlideProps("", ""));

    LR roidata (100);
    roidata.slide_idx = -1;
    load_test_roi_data (roidata, pixelIntensityFeaturesTestData,
        sizeof(pixelIntensityFeaturesTestData) / sizeof(NyxusPixel));
    roidata.make_nonanisotropic_aabb();

    Fsettings s;
    PixelIntensityFeatures f;
    ASSERT_NO_THROW (f.calculate (roidata, s, ds));

    roidata.initialize_fvals();
    f.save_value (roidata.fvals);

    double qcod = roidata.fvals[(int)Feature2D::QCOD][0],
        piu = roidata.fvals[(int)Feature2D::UNIFORMITY_PIU][0],
        cov = roidata.fvals[(int)Feature2D::COV][0],
        cov_biased = roidata.fvals[(int)Feature2D::COV_BIASED][0];

    ASSERT_FALSE (std::isnan(qcod));
    ASSERT_FALSE (std::isnan(piu));
    ASSERT_FALSE (std::isnan(cov));
    ASSERT_FALSE (std::isnan(cov_biased));
    // the guards must not have collapsed a live denominator to the degenerate answer
    ASSERT_NE (piu, 0.0);
    ASSERT_NE (cov, 0.0);
    ASSERT_NE (cov_biased, 0.0);
}
