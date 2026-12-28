#pragma once

// The fixture the 3D GLCM mechanics and invariant tests share: one ROI given as a literal volume, run
// through both paths that compute the family. SPEC 6.3.1 keeps every golden table with the assertions
// that read it, so there is none here.

#include <algorithm>
#include <string>
#include <vector>

#include "../src/nyx/feature_settings.h"     // Fsettings, NyxSetting
#include "../src/nyx/features/3d_glcm.h"     // D3_GLCM_feature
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
