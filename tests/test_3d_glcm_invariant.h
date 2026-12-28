#pragma once

// 3D GLCM invariant: the out-of-core path, which builds the 13 co-occurrence matrices over a streamed
// window of planes and its own grey-level list, gives every value the in-memory path gives, direction
// by direction, on the fixtures whose levels or directions leave something empty.

#include <gtest/gtest.h>

#include "test_3d_glcm_common.h"        // make_3d_glcm_settings, run_3d_glcm_both_paths
#include "test_3d_glcm_mirp.h"          // bench_plane9x8_thin
#include "test_3d_glcm_pyradiomics.h"   // the gap-levels crop

// The 9 x 9 x 5 CT crop at PyRadiomics binCount 20 leaves interior bins empty, so a matrix row index
// and the level it stands for differ; out of core the level list is built from the streamed volume
// rather than from the cube, and has to come out the same.
void test_3d_glcm_ooc_gap_levels_invariant()
{
    std::vector<std::vector<double>> in_ram, ooc;
    ASSERT_NO_FATAL_FAILURE (run_3d_glcm_both_paths (glcm_3d_gap_levels_voxels, glcm_3d_gap_levels_w, glcm_3d_gap_levels_h, glcm_3d_gap_levels_d,
        make_3d_glcm_settings (-20, false, 0.), "glcm3d_ooc_gap_levels", in_ram, ooc));

    for (auto fc : D3_GLCM_feature::featureset)
    {
        SCOPED_TRACE ("3D feature code " + std::to_string ((int)fc));
        ASSERT_FALSE (in_ram[(int)fc].empty());
        ASSERT_EQ (in_ram[(int)fc], ooc[(int)fc]);
    }
}

// One plane: nine of the 13 directions have no pairs on either path, and the _AVE codes leave them out
// on both.
void test_3d_glcm_ooc_one_plane_invariant()
{
    std::vector<std::vector<double>> in_ram, ooc;
    ASSERT_NO_FATAL_FAILURE (run_3d_glcm_both_paths (glcm_3d_one_plane_voxels, glcm_3d_one_plane_w, glcm_3d_one_plane_h, 1,
        make_3d_glcm_settings (0, true, 0.), "glcm3d_ooc_one_plane", in_ram, ooc));

    for (auto fc : D3_GLCM_feature::featureset)
    {
        SCOPED_TRACE ("3D feature code " + std::to_string ((int)fc));
        ASSERT_FALSE (in_ram[(int)fc].empty());
        ASSERT_EQ (in_ram[(int)fc], ooc[(int)fc]);
    }
}
