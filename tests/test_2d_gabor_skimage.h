#pragma once

// Oracle tests for the 2D GABOR feature: goldens vetted against scikit-image
// (tests/vetting/oracles/gen_gabor_skimage.py). SPEC 2 -- this file claims correctness.
//
// GABOR is asserted at two config points, the default frequency and angle pairs at an even and at an
// odd kernel size. See tests/vetting/config_recipes.md (gabor.defaults, gabor.odd_kernel),
// tests/vetting/matrix/gabor.md and
// tests/vetting/audit/gabor_2d_skimage_vetting_report.md.
//
// Both assertions run the in-RAM CPU path. The GPU path carries no oracle claim and is guarded in
// tests/test_2d_gabor_mechanics.h.

void test_2d_gabor_defaults_skimage ();
void test_2d_gabor_odd_kernel_skimage ();
