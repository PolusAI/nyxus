#pragma once

#include <gtest/gtest.h>

#include "test_3d_glrlm_common.h"     // D3_GLRLM_feature, make_glrlm3d_settings
#include "test_main_nyxus.h"          // make_3d_lines_volume, run_3d_feature_both_paths

// Slot k of a per-direction value is the line of DIRECTIONS_3D[k], on both paths: on the volume of
// lines along that direction the long run emphasis is above 1 in slot k only. 3D GLCM's mechanics
// hold the same of its own slot k, so a slot number is one line in both families
void test_3d_glrlm_direction_slots_mechanics()
{
    const int side = 4;
    const Fsettings s = make_glrlm3d_settings (0, 0);
    for (int k = 0; k < N_DIRECTIONS_3D; k++)
    {
        SCOPED_TRACE ("direction slot " + std::to_string (k));
        std::vector<std::vector<double>> in_ram, ooc;
        ASSERT_NO_FATAL_FAILURE (run_3d_feature_both_paths<D3_GLRLM_feature> (make_3d_lines_volume (side, DIRECTIONS_3D[k]), side, side, side, s, "glrlm3d_direction", in_ram, ooc));
        for (const auto* fv : { &in_ram, &ooc })
        {
            const auto& lre = (*fv)[(int)Nyxus::Feature3D::GLRLM_LRE];
            ASSERT_EQ (lre.size(), (size_t)N_DIRECTIONS_3D);
            for (int j = 0; j < N_DIRECTIONS_3D; j++)
                if (j == k)
                    EXPECT_GT (lre[j], 1.) << "slot " << j;
                else
                    EXPECT_EQ (lre[j], 1.) << "slot " << j;
        }
    }
}
