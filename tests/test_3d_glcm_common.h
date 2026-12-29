#pragma once

// The fixtures 3D GLCM tests of more than one kind share: a ROI given as a literal volume, run through
// both paths that compute the family, and the 5 x 5 x 3 box whose co-occurrence matrices are
// asymmetric. SPEC 6.3.1 keeps every golden table with the assertions that read it, so there is none
// here.

#include <algorithm>
#include <string>
#include <vector>

#include "../src/nyx/feature_settings.h"     // Fsettings, NyxSetting
#include "../src/nyx/features/3d_glcm.h"     // D3_GLCM_feature
#include "../src/nyx/roi_cache.h"            // LR
#include "test_main_nyxus.h"                 // run_3d_feature_both_paths, with the roi_cache graph

// Settings of the 3D GLCM tests: the grey depth selects the binning (0 with 'ibsi' for none, positive
// for MATLAB-style, negative for PyRadiomics-style), distance 1, and the given soft-NaN substitute.
static Fsettings make_3d_glcm_settings (int glcm_greydepth, bool ibsi, double softnan)
{
    Fsettings s;
    s.resize ((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::SOFTNAN].rval = softnan;
    s[(int)NyxSetting::TINY].rval = 0.0;
    s[(int)NyxSetting::SINGLEROI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = glcm_greydepth;
    s[(int)NyxSetting::USEGPU].bval = false;
    s[(int)NyxSetting::VERBOSLVL].ival = 0;
    s[(int)NyxSetting::IBSI].bval = ibsi;
    s[(int)NyxSetting::GLCM_GREYDEPTH].ival = glcm_greydepth;
    s[(int)NyxSetting::GLCM_OFFSET].ival = 1;
    return s;
}

// The 3D GLCM values of the w x h x d volume 'voxels' (z-major, then y, then x; 0 = background), in RAM
// and out of core. A failure in it is fatal and leaves the outputs empty, so callers wrap it in
// ASSERT_NO_FATAL_FAILURE.
static void run_3d_glcm_both_paths (
    const std::vector<PixIntens>& voxels, int w, int h, int d, const Fsettings& s, const std::string& cloud_name,
    std::vector<std::vector<double>>& in_ram, std::vector<std::vector<double>>& ooc)
{
    ASSERT_NO_FATAL_FAILURE (run_3d_feature_both_paths<D3_GLCM_feature> (voxels, w, h, d, s, cloud_name, in_ram, ooc));
}

// The 5 x 5 x 3 box, every voxel the ROI's: slice 0 is the 5 x 5 GLCM example image of the PyRadiomics
// documentation, slice 1 its left-right mirror and slice 2 its transpose.
static const int glcm_3d_asym_side = 5, glcm_3d_asym_depth = 3;
static const unsigned int glcm_3d_asym_slice[glcm_3d_asym_side][glcm_3d_asym_side] =
{
    {1, 2, 5, 2, 3},
    {3, 2, 1, 3, 1},
    {1, 3, 5, 5, 2},
    {1, 1, 1, 1, 2},
    {1, 2, 4, 3, 5}
};
static const int glcm_3d_asym_levels = 64;   // the default coarse grey depth

static unsigned int glcm_3d_asym_intensity (int x, int y, int z, bool mirror)
{
    if (mirror)
        x = glcm_3d_asym_side - 1 - x;
    switch (z)
    {
    case 0: return glcm_3d_asym_slice[y][x];
    case 1: return glcm_3d_asym_slice[y][glcm_3d_asym_side - 1 - x];
    default: return glcm_3d_asym_slice[x][y];
    }
}

static std::vector<std::vector<double>> run_3d_glcm_asym (bool mirror, double softnan)
{
    LR r (1);
    r.slide_idx = -1;
    r.aabb.init_x (0); r.aabb.update_x (glcm_3d_asym_side - 1);
    r.aabb.init_y (0); r.aabb.update_y (glcm_3d_asym_side - 1);
    r.aabb.init_z (0); r.aabb.update_z (glcm_3d_asym_depth - 1);
    r.aux_min = ~(PixIntens) 0;
    r.aux_max = 0;
    for (int z = 0; z < glcm_3d_asym_depth; z++)
        for (int y = 0; y < glcm_3d_asym_side; y++)
            for (int x = 0; x < glcm_3d_asym_side; x++)
            {
                const PixIntens v = glcm_3d_asym_intensity (x, y, z, mirror);
                r.raw_pixels_3D.push_back (Pixel3 (x, y, z, v));
                r.aux_min = (std::min) (r.aux_min, v);
                r.aux_max = (std::max) (r.aux_max, v);
            }
    r.aux_area = (decltype(r.aux_area)) r.raw_pixels_3D.size();

    Fsettings s;
    s.resize ((int)NyxSetting::__COUNT__);
    s[(int)NyxSetting::SOFTNAN].rval = softnan;
    s[(int)NyxSetting::IBSI].bval = false;
    s[(int)NyxSetting::GREYDEPTH].ival = glcm_3d_asym_levels;
    s[(int)NyxSetting::GLCM_GREYDEPTH].ival = glcm_3d_asym_levels;
    s[(int)NyxSetting::GLCM_OFFSET].ival = 1;

    D3_GLCM_feature::symmetric_glcm = false;
    D3_GLCM_feature f;
    f.calculate (r, s);
    r.initialize_fvals();
    f.save_value (r.fvals);
    return r.fvals;
}
