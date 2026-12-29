#include <gtest/gtest.h>
#include "../src/nyx/feature_settings.h"
#include "../src/nyx/features/gabor.h"
#include "test_2d_gabor_skimage.h"
#include "test_main_nyxus.h"   // load_test_roi_data, and the dsb_data / roi_cache.h / featureset.h it includes
#include "test_ref_vals.h"     // ref_vals_map, and the <string> / <vector> it already includes

using namespace Nyxus;

// SPEC 7 same-definition-oracle tier: rel 1e-3, expressed as agrees_gt's fractional
// divisor. The measured Nyxus-vs-oracle agreement is exact (max |diff| 0.000e+00 over all
// 16 values at either config point); the tolerance is not loose enough to hide a real disagreement
// because the feature is a ratio of pixel counts -- the smallest possible wrong answer differs
// by one counted pixel, i.e. by 1/baseline_count, which is 4.5e-3 .. 1.1e-2 on these four ROIs
// (gen_gabor_skimage.py part C), several times the tolerance.
static constexpr double GABOR_ORACLE_FRAC_TOL = 1000.;   // ground_truth/1000 == rel 1e-3

// GABOR goldens for the 4 DSB2018 ROIs (test_dsb2018_data.h, benchmark bench_dsb2018_2d), in ROI
// order, one inner vector of 4 filter scores per ROI.
//
// Provenance (SPEC 6.4): tool = scikit-image 0.26.0 (skimage.filters.gabor_kernel) + scipy 1.17.1
// (convolve2d) + numpy 2.4.6; generator = tests/vetting/oracles/gen_gabor_skimage.py; kernel
// mapping frequency=f0/2pi, sigma_x=sig2lam*2pi/f0, sigma_y=sigma_x/gamma, offset=0, cropped to
// the Nyxus n x n grid and L1-normalized. Settings of both tables: the default frequency and angle
// pairs compiled into GaborFeature::f0_theta_pairs, f0 = {4, 16, 32, 64} at theta = {0, pi/4, pi/2,
// 3pi/4} radians, gamma=0.1, sig2lam=0.8, baseline f0LP=0.1 at theta=pi/2, GRAYthr=0.025.
//
// Scope of the oracle claim: skimage supplies the kernel; the count-ratio score is Nyxus' own
// definition reproduced in the generator. The n x n crop and the zero-padded 'full' convolution are
// part of what these values mean: at gamma=0.1 the analytic kernel is far wider than the window at
// the low frequencies, so goldens regenerated through a tool's own filtering instead would differ
// widely -- audit/gabor_2d_skimage_vetting_report.md 4.1.

// Recipe gabor.defaults -- kernel size n=16.
const static ref_vals_list<std::vector<double>> gabor_2d_skimage_defaults_ref_vals = {
    {   0.97752808988764045,
        1.0,
        1.0112359550561798,
        0.91011235955056182 },

    {   0.58744394618834082,
        0.99551569506726456,
        0.92825112107623315,
        0.83408071748878925 },

    {   0.84946236559139787,
        0.97311827956989245,
        0.95161290322580649,
        0.83870967741935487 },

    {   0.66494845360824739,
        0.94329896907216493,
        0.96391752577319589,
        0.88144329896907214 },
};

// Recipe gabor.odd_kernel -- kernel size n=15. The kernel's centre tap is row and column n/2 = 7, so
// the response image starts at offset 7 of the full convolution; reading it from offset 8 gives
// 0.943820, 0.898876 and 0.853933 for the last three filters of the first ROI.
const static ref_vals_list<std::vector<double>> gabor_2d_skimage_odd_kernel_ref_vals = {
    {   0.9550561797752809,
        1.0,
        1.0112359550561798,
        0.9101123595505618 },

    {   0.5515695067264574,
        0.9955156950672646,
        0.9282511210762332,
        0.8340807174887892 },

    {   0.8279569892473119,
        0.9731182795698925,
        0.9516129032258065,
        0.8387096774193549 },

    {   0.634020618556701,
        0.9432989690721649,
        0.9639175257731959,
        0.8814432989690721 },
};

// The kernel size is process-wide state, so a test that installs another one puts the previous one
// back on every exit path, including an assertion that unwinds.
namespace {
struct ScopedKernelSize
{
    explicit ScopedKernelSize (int n) : saved_ (GaborFeature::n) { GaborFeature::n = n; }
    ~ScopedKernelSize() { GaborFeature::n = saved_; }
private:
    int saved_;
};
}

static void assert_2d_gabor_scores_skimage (const ref_vals_list<std::vector<double>>& ref_vals)
{
    for (size_t i = 0; i < dsb_data.size(); ++i)
    {
        LR roidata;
        roidata.initialize_fvals();

        // Feed data to the ROI
        load_test_roi_data(roidata, (int)i);

        // Anisotropy (none)
        roidata.make_nonanisotropic_aabb();

        // Calculate features. The goldens are compared against the in-RAM CPU path; the GPU path
        // computes its own convolution and carries no oracle claim (test_2d_gabor_mechanics.h).
        GaborFeature f;
        Fsettings s;
        ASSERT_NO_THROW(f.calculate(roidata, s));

        f.save_value (roidata.fvals);

        ASSERT_TRUE(ref_vals[i].size() == roidata.fvals[(int)Nyxus::Feature2D::GABOR].size())
            << "ROI " << i << ": " << roidata.fvals[(int)Nyxus::Feature2D::GABOR].size()
            << " filter scores against " << ref_vals[i].size() << " goldens";

        for (size_t j = 0; j < ref_vals[i].size(); ++j)
        {
            // the Nyxus value first: agrees_gt takes its band from the second argument, so the
            // golden is what the tolerance is a fraction of
            const double actual = roidata.fvals[(int)Nyxus::Feature2D::GABOR][j];
            ASSERT_TRUE(agrees_gt(actual, ref_vals[i][j], GABOR_ORACLE_FRAC_TOL))
                << "ROI " << i << " filter " << j << ": actual=" << actual
                << " skimage=" << ref_vals[i][j];
        }
    }
}

void test_2d_gabor_defaults_skimage ()
{
    SCOPED_TRACE("GABOR_SKIMAGE_DEFAULTS");

    assert_2d_gabor_scores_skimage (gabor_2d_skimage_defaults_ref_vals);
}

void test_2d_gabor_odd_kernel_skimage ()
{
    SCOPED_TRACE("GABOR_SKIMAGE_ODD_KERNEL");

    ScopedKernelSize installed (15);

    assert_2d_gabor_scores_skimage (gabor_2d_skimage_odd_kernel_ref_vals);
}
