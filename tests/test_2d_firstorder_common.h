#pragma once

// Shared fixture for the 2D first-order families; holds no assertions of its own.

#include <gtest/gtest.h>

#include "../src/nyx/dataset.h"
#include "../src/nyx/image_loader.h"
#include "../src/nyx/roi_cache.h"
#include "../src/nyx/features/intensity.h"
#include "test_data.h"
#include "test_main_nyxus.h"

using namespace Nyxus;

static void calculate_pixel_intensity_feature_values(
    std::vector<std::vector<double>>& fvals,
    Fsettings s = Fsettings(),
    int slide_idx = -1,
    double slide_min = -1.0,
    double slide_max = -1.0)
{
    Dataset ds;
    ds.dataset_props.push_back(SlideProps("", ""));
    if (slide_idx >= 0)
    {
        ds.dataset_props[slide_idx].min_preroi_inten = ds.dataset_props[slide_idx].min_allpix_inten = slide_min;
        ds.dataset_props[slide_idx].max_preroi_inten = ds.dataset_props[slide_idx].max_allpix_inten = slide_max;
    }

    LR roidata(100);   // dummy label 100
    roidata.slide_idx = slide_idx;
    load_test_roi_data(roidata, pixelIntensityFeaturesTestData, sizeof(pixelIntensityFeaturesTestData) / sizeof(NyxusPixel));

    roidata.make_nonanisotropic_aabb();

    PixelIntensityFeatures f;
    ASSERT_NO_THROW(f.calculate(roidata, s, ds));

    roidata.initialize_fvals();
    f.save_value(roidata.fvals);
    fvals = roidata.fvals;
}

// Two scanned slides, each holding one load-time map, for the first-order families'
// COVERED_IMAGE_INTENSITY_RANGE cases.
//  - The offset map under preserve_hu, on a slide of [-0.75, 99.75] wholly in the mask: the inverse
//    is u - 1, and rounding stores the ends at grey levels 0 and 101.
//  - The quantized map of a segmented slide: 10000 levels over the masked pixels' [24.5, 74.5],
//    each 0.005 wide, on a slide whose pixels span [-0.5, 99.5]. The mask's ends store levels 0
//    and 10000; the slide's ends lie at -5000 and 15000 on the same grid, past the map's clamps.
static SlideProps covered_range_offset_slide()
{
	SlideProps p;
	p.min_preroi_inten = p.min_allpix_inten = -0.75;
	p.max_preroi_inten = p.max_allpix_inten = 99.75;
	p.preserve_hu = true;
	p.inten_map = IntenMap::offset;
	p.inten_offset = -1.0;
	return p;
}

static SlideProps covered_range_quantized_slide()
{
	SlideProps p;
	p.min_preroi_inten = 24.5;
	p.max_preroi_inten = 74.5;
	p.min_allpix_inten = -0.5;
	p.max_allpix_inten = 99.5;
	p.fp_phys_pivoxels = true;
	p.inten_map = IntenMap::quantized;
	p.inten_offset = 24.5;
	p.inten_scale = 0.005;
	p.inten_top_grey = 10000;
	return p;
}

// A one-row ROI carrying 'values', featurized by both paths: calculate() on its pixel list and
// osized_calculate() on the disk-backed cloud an oversized ROI streams. 'slide_idx' names the slide of
// 'ds' it came from, or none when negative; 'greydepth' is the coarse grey depth, the histogram's bin count.
// -> { in RAM, out of core }
static std::pair<std::vector<std::vector<double>>, std::vector<std::vector<double>>> firstorder_2d_both_paths(
    const std::vector<unsigned int>& values, const Dataset& ds, int slide_idx, int greydepth = 20)
{
    std::vector<NyxusPixel> pixels;
    for (size_t k = 0; k < values.size(); k++)
        pixels.push_back({ k, 0, values[k] });

    LR r(100);
    load_test_roi_data(r, pixels.data(), pixels.size());
    r.make_nonanisotropic_aabb();
    r.slide_idx = slide_idx;

    // The out-of-core histogram reads the grey depth unconditionally, so the settings carry one.
    Fsettings s;
    s.resize((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::GREYDEPTH].ival = greydepth;

    std::vector<std::vector<double>> in_ram, ooc;
    {
        PixelIntensityFeatures f;
        EXPECT_NO_THROW(f.calculate(r, s, ds));
        r.initialize_fvals();
        f.save_value(r.fvals);
        in_ram = r.fvals;
    }
    {
        r.raw_pixels_NT.init(r.label, "nyxus_ut_firstorder2d_ooc");
        for (const Pixel2& p : r.raw_pixels)
            r.raw_pixels_NT.add_pixel(p);
        PixelIntensityFeatures f;
        ImageLoader dummy;	// osized_calculate reads its pixels from the cloud, not the loader
        EXPECT_NO_THROW(f.osized_calculate(r, s, ds, dummy));
        r.initialize_fvals();
        f.save_value(r.fvals);
        ooc = r.fvals;
        r.raw_pixels_NT.clear();	// closes the cloud and removes its backing file
    }
    return { in_ram, ooc };
}

