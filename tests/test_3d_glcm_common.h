#pragma once

// The fixture the 3D GLCM mechanics and invariant tests share: one ROI given as a literal volume, run
// through both paths that compute the family. gtest is deliberately absent: this file builds the ROI
// and runs the feature method, and asserts nothing - the files that include it bring gtest in
// themselves, and SPEC 6.3.1 keeps every golden table with the assertions that read it.

#include <algorithm>
#include <string>
#include <vector>

#include "../src/nyx/feature_settings.h"     // Fsettings, NyxSetting
#include "../src/nyx/features/3d_glcm.h"     // D3_GLCM_feature
#include "../src/nyx/features/pixel.h"       // Pixel3
#include "../src/nyx/image_loader.h"         // ImageLoader
#include "../src/nyx/roi_cache.h"            // LR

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

// The 3D GLCM values of the w x h x d volume 'voxels' (z-major, then y, then x; 0 = background), one
// vector per feature code: 'in_ram' from calculate(), which reads the voxel cube, and 'ooc' from
// osized_calculate(), which streams the disk-backed voxel cloud one plane at a time. The volume is
// the ROI's bounding box, its corner at the origin, as the prescan records it.
static void run_3d_glcm_both_paths (
    const std::vector<PixIntens>& voxels, int w, int h, int d, const Fsettings& s, const std::string& cloud_name,
    std::vector<std::vector<double>>& in_ram, std::vector<std::vector<double>>& ooc)
{
    LR r (1);
    r.aabb.init_x (0); r.aabb.update_x (w - 1);
    r.aabb.init_y (0); r.aabb.update_y (h - 1);
    r.aabb.init_z (0); r.aabb.update_z (d - 1);

    r.raw_voxels_NT.init (r.label, cloud_name);
    for (int z = 0; z < d; z++)
    {
        r.raw_voxels_NT.begin_slab (z);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                PixIntens v = voxels [(size_t(z) * h + y) * w + x];
                if (v == 0)
                    continue;	// background, outside the ROI
                Pixel3 p (x, y, z, v);
                r.raw_pixels_3D.push_back (p);
                r.raw_voxels_NT.add_voxel (p);
                r.aux_min = (std::min) (r.aux_min, v);
                r.aux_max = (std::max) (r.aux_max, v);
            }
    }
    r.aux_area = (unsigned int) r.raw_pixels_3D.size();
    r.aux_image_cube.calculate_from_pixelcloud (r.raw_pixels_3D, r.aabb);

    {
        D3_GLCM_feature f;
        r.initialize_fvals();
        f.calculate (r, s);
        f.save_value (r.fvals);
        in_ram = r.fvals;
    }
    {
        D3_GLCM_feature f;
        ImageLoader dummy;	// osized_calculate reads the cloud, not the loader
        r.fvals.clear();	// initialize_fvals() appends a 0 to each feature's vector
        r.initialize_fvals();
        f.osized_calculate (r, s, dummy);
        f.save_value (r.fvals);
        ooc = r.fvals;
    }
    r.raw_voxels_NT.clear();
}
