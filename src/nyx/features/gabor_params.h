#pragma once

#include <utility>
#include <vector>

// The Gabor settings of one Environment, that is, of one Nyxus instance. GaborFeature reads them
// through its feature settings (NyxSetting::GABOR_PARAMS).
struct GaborParams
{
    GaborParams();  // defined in gabor.cpp, with the default frequency-angle pairs

    // Aspect ratio of the Gaussian
    double gamma = 0.1;
    // spatial frequency bandwidth (sigma to lambda)
    double sig2lam = 0.8;
    // Size of the filter kernel
    int n = 16;
    // Frequency of the low-pass Gabor filter used to produce the reference baseline image
    double f0LP = 0.1;
    // Threshold of the filtered at frequency f0[i] to baseline image ratio
    double GRAYthr = 0.025;
    // One (frequency, angle in radians) pair per highpass filter, in output column order
    std::vector<std::pair<double, double>> f0_theta_pairs;
};
