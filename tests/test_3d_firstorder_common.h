#pragma once

#include <gtest/gtest.h>

#include "../src/nyx/environment.h"
#include "../src/nyx/feature_settings.h"
#include "../src/nyx/features/3d_intensity.h"
#include "../src/nyx/globals.h"
#include "../src/nyx/helpers/fsystem.h"
#include "../src/nyx/image_loader.h"
#include "../src/nyx/roi_cache.h"
#include "../src/nyx/slideprops.h"

static std::tuple<std::string, std::string, int> get_3d_firstorder_phantom()
{
    const fs::path tests_dir = fs::path(__FILE__).parent_path();
    return {
        (tests_dir / "data/nifti/phantoms/ut_inten.nii").string(),
        (tests_dir / "data/nifti/phantoms/ut_mask57.nii").string(),
        57
    };
}

// Fixture only: oracle values and regression snapshots stay in the files that assert them.
static void calculate_3d_firstorder_values(std::vector<std::vector<double>>& values)
{
    auto [ipath, mpath, label] = get_3d_firstorder_phantom();
    ASSERT_TRUE(fs::exists(ipath));
    ASSERT_TRUE(fs::exists(mpath));

    Environment e;
    e.dataset.dataset_props.reserve(1);
    SlideProps& sp = e.dataset.dataset_props.emplace_back(ipath, mpath);
    ASSERT_TRUE(scan_slide_props(sp, 3, e.anisoOptions, e.use_physical_spacing(), e.fpimageOptions, e.resultOptions.need_annotation()));
    e.dataset.update_dataset_props_extrema();

    clear_slide_rois(e.uniqueLabels, e.roiData);
    ASSERT_TRUE(gatherRoisMetrics_3D(e, 0, ipath, mpath, 0, 0/*channel*/));
    std::vector<int> batch = { label };
    ASSERT_TRUE(scanTrivialRois_3D(e, batch, ipath, mpath, 0, 0/*channel*/));
    ASSERT_NO_THROW(allocateTrivialRoisBuffers_3D(batch, e.roiData, e.hostCache));

    LR& r = e.roiData.at(label);
    ASSERT_NO_THROW(r.initialize_fvals());
    D3_VoxelIntensityFeatures f;
    Fsettings s;
    ASSERT_NO_THROW(f.calculate(r, s, e.dataset));
    f.save_value(r.fvals);
    values = r.fvals;
}

// A one-row ROI carrying 'values', featurized by both paths: calculate() on its voxel list and
// osized_calculate() on the disk-backed cloud an oversized ROI streams. 'slide_idx' names the slide of
// 'ds' it came from, or none when negative; 'greydepth' is the coarse grey depth, the histogram's bin count.
// -> { in RAM, out of core }
static std::pair<std::vector<std::vector<double>>, std::vector<std::vector<double>>> firstorder_3d_both_paths(
    const std::vector<PixIntens>& values, const Dataset& ds, int slide_idx, int greydepth = 20)
{
    LR r(100);
    r.slide_idx = slide_idx;
    r.aux_min = r.aux_max = values[0];
    r.raw_voxels_NT.init(r.label, "nyxus_ut_firstorder3d_ooc");
    r.raw_voxels_NT.begin_slab(0);
    for (size_t k = 0; k < values.size(); k++)
    {
        Pixel3 p((int)k, 0, 0, values[k]);
        r.raw_pixels_3D.push_back(p);
        r.raw_voxels_NT.add_voxel(p);
        r.aux_min = (std::min)(r.aux_min, values[k]);
        r.aux_max = (std::max)(r.aux_max, values[k]);
    }
    r.aux_area = (decltype(r.aux_area)) r.raw_pixels_3D.size();

    // The out-of-core histogram reads the grey depth unconditionally, so the settings carry one.
    Fsettings s;
    s.resize((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::GREYDEPTH].ival = greydepth;

    std::vector<std::vector<double>> in_ram, ooc;
    {
        D3_VoxelIntensityFeatures f;
        EXPECT_NO_THROW(f.calculate(r, s, ds));
        r.initialize_fvals();
        f.save_value(r.fvals);
        in_ram = r.fvals;
    }
    {
        D3_VoxelIntensityFeatures f;
        ImageLoader dummy;	// osized_calculate reads the cloud, not the loader
        EXPECT_NO_THROW(f.osized_calculate(r, s, ds, dummy));
        r.initialize_fvals();
        f.save_value(r.fvals);
        ooc = r.fvals;
    }
    r.raw_voxels_NT.clear();
    return { in_ram, ooc };
}
