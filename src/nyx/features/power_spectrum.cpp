#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include "power_spectrum.h"
#include "../helpers/lstsq.h"

using namespace Nyxus;

namespace
{
    using cplx = std::complex<double>;

    const double pi = 3.141592653589793238462643383279502884;

    size_t next_power_of_2 (size_t n)
    {
        size_t m = 1;
        while (m < n)
            m <<= 1;
        return m;
    }

    // The twiddles of a power-of-2 length n: e^{-2 pi i k/n} for k < n/2, each evaluated from its
    // own angle in double
    std::vector<cplx> twiddles (size_t n)
    {
        std::vector<cplx> tw (n / 2);
        for (size_t k = 0; k < tw.size(); k++)
            tw[k] = std::polar (1.0, -2.0 * pi * double(k) / double(n));
        return tw;
    }

    // In-place radix-2 FFT of a power-of-2 length, e^{-2 pi i jk/n} forward (backward = false),
    // e^{+...} backward, unnormalized. tw is twiddles (a.size()).
    void fft_pow2 (std::vector<cplx>& a, bool backward, const std::vector<cplx>& tw)
    {
        size_t n = a.size();
        for (size_t i = 1, j = 0; i < n; i++)
        {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1)
                j ^= bit;
            j ^= bit;
            if (i < j)
                std::swap (a[i], a[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1)
        {
            size_t half = len / 2, step = n / len;
            for (size_t k = 0; k < half; k++)
            {
                cplx w = backward ? std::conj (tw[k * step]) : tw[k * step];
                for (size_t i = k; i < n; i += len)
                {
                    cplx u = a[i], v = a[i + half] * w;
                    a[i] = u + v;
                    a[i + half] = u - v;
                }
            }
        }
    }

    // Forward discrete Fourier transform of one length n, unnormalized, as numpy.fft.fft computes
    // it. A power-of-2 n is transformed directly; any other n by Bluestein's algorithm, a
    // convolution with the chirp e^{-i pi k^2/n} done with power-of-2 transforms.
    class Dft1D
    {
    public:
        explicit Dft1D (size_t n) : n_(n), pow2_ (next_power_of_2 (n) == n)
        {
            if (pow2_)
            {
                tw_ = twiddles (n);
                return;
            }
            m_ = next_power_of_2 (2 * n - 1);
            tw_ = twiddles (m_);
            chirp_.resize (n);
            for (size_t k = 0; k < n; k++)
            {
                // k^2 mod 2n keeps the angle small, so it stays exact for large k
                uint64_t k2 = (uint64_t(k) * uint64_t(k)) % (2 * uint64_t(n));
                chirp_[k] = std::polar (1.0, -pi * double(k2) / double(n));
            }
            filter_.assign (m_, cplx (0, 0));
            filter_[0] = std::conj (chirp_[0]);
            for (size_t k = 1; k < n; k++)
                filter_[k] = filter_[m_ - k] = std::conj (chirp_[k]);
            fft_pow2 (filter_, false, tw_);
            work_.resize (m_);
        }

        // Transforms the n values data[0], data[stride], ... in place
        void operator() (cplx* data, size_t stride)
        {
            if (pow2_)
            {
                work_.resize (n_);
                for (size_t k = 0; k < n_; k++)
                    work_[k] = data[k * stride];
                fft_pow2 (work_, false, tw_);
                for (size_t k = 0; k < n_; k++)
                    data[k * stride] = work_[k];
                return;
            }
            std::fill (work_.begin(), work_.end(), cplx (0, 0));
            for (size_t k = 0; k < n_; k++)
                work_[k] = data[k * stride] * chirp_[k];
            fft_pow2 (work_, false, tw_);
            for (size_t k = 0; k < m_; k++)
                work_[k] *= filter_[k];
            fft_pow2 (work_, true, tw_);
            for (size_t k = 0; k < n_; k++)
                data[k * stride] = work_[k] * chirp_[k] / double(m_);
        }

    private:
        size_t n_, m_ = 0;
        bool pow2_;
        std::vector<cplx> tw_, chirp_, filter_, work_;
    };

    // The 2D forward transform of a row-major rows x cols array, unnormalized, at the array's own
    // size (no padding), as numpy.fft.fft2 / scipy.fftpack.fft2 compute it
    void dft2d (std::vector<cplx>& a, size_t rows, size_t cols)
    {
        Dft1D along_row (cols);
        for (size_t r = 0; r < rows; r++)
            along_row (a.data() + r * cols, 1);
        Dft1D along_col (rows);
        for (size_t c = 0; c < cols; c++)
            along_col (a.data() + c, cols);
    }

    // The median as numpy.median takes it: the mean of the two middle values for an even count.
    // Reorders v.
    double median (std::vector<double>& v)
    {
        size_t n = v.size(), h = n / 2;
        std::nth_element (v.begin(), v.begin() + h, v.end());
        double upper = v[h];
        if (n % 2)
            return upper;
        double lower = *std::max_element (v.begin(), v.begin() + h);
        return (lower + upper) / 2;
    }
}

PowerSpectrumFeature::PowerSpectrumFeature() : FeatureMethod("PowerSpectrumFeature") {
    provide_features({ FeatureIMQ::POWER_SPECTRUM_SLOPE });
}

void PowerSpectrumFeature::calculate (LR& r, const Fsettings& s)
{
    slope_ = slope_of_roi (r.aux_image_matrix, r.raw_pixels);
}

void PowerSpectrumFeature::osized_calculate (LR& r, const Fsettings& s, ImageLoader&)
{
    // The transform needs the whole image at once, so the ROI's image matrix is rebuilt in memory
    // from the pixel cloud on disk and measured as calculate() measures it
    r.rebuild_aux_image_matrix_from_cloud();
    slope_ = slope_of_roi (r.aux_image_matrix, r.raw_pixels_NT);
}

template <class Cloud>
double PowerSpectrumFeature::slope_of_roi (const ImageMatrix& Im, const Cloud& roi)
{
    // Which pixels of the image matrix belong to the ROI: an in-ROI pixel of intensity 0 and a box
    // pixel outside the mask both read 0 in the matrix
    std::vector<bool> in_roi ((size_t) Im.width * Im.height, false);
    int64_t xmin = Im.original_aabb.get_xmin(), ymin = Im.original_aabb.get_ymin();
    for (const Pixel2& p : roi)
    {
        int64_t x = (int64_t) p.x - xmin, y = (int64_t) p.y - ymin;
        if (x >= 0 && x < Im.width && y >= 0 && y < Im.height)
            in_roi[(size_t) y * Im.width + x] = true;
    }

    return power_spectrum_slope (Im, in_roi);
}

bool PowerSpectrumFeature::required(const FeatureSet& fs)
{
    return fs.isEnabled(FeatureIMQ::POWER_SPECTRUM_SLOPE);
}

void PowerSpectrumFeature::extract (LR& r, const Fsettings& s)
{
    PowerSpectrumFeature f;
    f.calculate (r, s);
    f.save_value (r.fvals);
}

void PowerSpectrumFeature::parallel_process_1_batch (size_t firstitem, size_t lastitem, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
{
    // Calculate the feature for each batch ROI item
    for (auto i = firstitem; i < lastitem; i++)
    {

        // Get ahold of ROI's label and cache
        int roiLabel = (*ptrLabels)[i];
        LR& r = (*ptrLabelData)[roiLabel];

        // Skip the ROI if its data is invalid to prevent nans and infs in the output
        if (r.has_bad_data())
            continue;

        // Calculate the feature and save it in ROI's csv-friendly b uffer 'fvals'
        extract (r, s);
    }
}

void PowerSpectrumFeature::save_value(std::vector<std::vector<double>>& feature_vals) {

    feature_vals[(int)FeatureIMQ::POWER_SPECTRUM_SLOPE][0] = slope_;

}

double PowerSpectrumFeature::power_spectrum_slope (const ImageMatrix& Im, const std::vector<bool>& in_roi)
{
    std::vector<int> radii;
    std::vector<double> magnitude, power;
    if (!radial_power_spectrum (Im.ReadablePixels(), in_roi, Im.height, Im.width, radii, magnitude, power))
        return 0;

    // CellProfiler MeasureImageQuality: fit log power against log radius over the radii that hold
    // any magnitude
    std::vector<double> log_radius, log_power;
    for (size_t i = 0; i < radii.size(); i++)
        if (magnitude[i] > 0 && std::isfinite (std::log (power[i])))
        {
            log_radius.push_back (std::log (double(radii[i])));
            log_power.push_back (std::log (power[i]));
        }

    // CellProfiler counts the radii with magnitude > 0 before it drops a non-finite log power. The
    // two counts are the same: a ring with magnitude > 0 holds a coefficient far above the double
    // underflow, since the image is scaled to a median absolute deviation of 1 before the transform.
    if (log_radius.size() < 2)
        return 0;

    std::vector<std::vector<double>> A (log_radius.size(), std::vector<double>(2, 1.0));
    for (size_t i = 0; i < log_radius.size(); i++)
        A[i][0] = log_radius[i];

    return lstsq (A, log_power)[0];
}

bool PowerSpectrumFeature::radial_power_spectrum (const std::vector<PixIntens>& img, const std::vector<bool>& in_roi,
    int rows, int cols, std::vector<int>& radii, std::vector<double>& mag_sum, std::vector<double>& power_sum)
{
    // Radii 2 .. floor(min(rows, cols)/8) - 1. Radius 1 holds the DC term and the three corner
    // coefficients the fold below maps beside it, and the outer radii are left out to avoid edge
    // effects. Fewer than two radii leave nothing to fit.
    int max_radius = (int) std::floor (std::min (rows, cols) / 8.0);
    size_t n = (size_t) rows * cols;
    if (max_radius - 2 < 2 || img.size() != n || in_roi.size() != n)
        return false;

    // CellProfiler MeasureImageQuality sets the pixels outside the mask to the mean of the pixels
    // inside it, or to 0 when there are none
    double roi_sum = 0;
    size_t roi_count = 0;
    for (size_t i = 0; i < n; i++)
        if (in_roi[i])
        {
            roi_sum += img[i];
            roi_count++;
        }
    double fill = roi_count ? roi_sum / roi_count : 0;
    auto pixel = [&](size_t i) { return in_roi[i] ? double(img[i]) : fill; };

    // A constant image has no spectrum to fit
    double lo = pixel (0), hi = lo;
    for (size_t i = 1; i < n; i++)
    {
        lo = std::min (lo, pixel (i));
        hi = std::max (hi, pixel (i));
    }
    if (hi == lo)
        return false;

    // Intensity invariance: divide by the median absolute deviation from the mean. The deviations
    // live only while their median is taken, so the transform's array is the one large allocation
    // after them.
    double mean = 0;
    for (size_t i = 0; i < n; i++)
        mean += pixel (i);
    mean /= n;
    double mad;
    {
        std::vector<double> dev (n);
        for (size_t i = 0; i < n; i++)
            dev[i] = std::abs (pixel (i) - mean);
        mad = median (dev);
    }
    // The median is 0 when more than half the pixels sit at the mean. CellProfiler divides by it:
    // reading a 16-bit image, scaled in float32, it usually keeps a rounding residue and fits, and
    // where the residue happens to be 0, or the image comes as exact floats, the division gives an
    // all-NaN spectrum and a slope of 0. The slope does not depend on the scale, so here a median
    // of 0 leaves the image unscaled and the slope is fitted.
    if (mad == 0)
        mad = 1;

    std::vector<cplx> spectrum (n);
    for (size_t i = 0; i < n; i++)
        spectrum[i] = cplx (pixel (i) / mad, 0);
    double scaled_mean = 0;
    for (const auto& v : spectrum)
        scaled_mean += v.real();
    scaled_mean /= spectrum.size();
    double norm2 = 0;
    for (auto& v : spectrum)
    {
        v -= scaled_mean;
        norm2 += std::norm (v);
    }
    dft2d (spectrum, rows, cols);

    // Each coefficient goes to the ring of its frequency radius. The frequency of row y is taken as
    // min(y, rows-1-y) and of column x as min(x, cols-1-x), as centrosome.radial_power_spectrum.rps
    // folds them, and the ring is floor(sqrt(fy^2 + fx^2)) + 1.
    radii.resize (max_radius - 2);
    std::iota (radii.begin(), radii.end(), 2);
    mag_sum.assign (radii.size(), 0.0);
    power_sum.assign (radii.size(), 0.0);
    std::vector<size_t> ring_count (radii.size(), 0);
    for (int y = 0; y < rows; y++)
    {
        int64_t fy = std::min (y, rows - 1 - y);
        for (int x = 0; x < cols; x++)
        {
            double m = std::abs (spectrum[(size_t)y * cols + x]);
            int64_t fx = std::min (x, cols - 1 - x);
            int64_t ring = (int64_t) std::floor (std::sqrt (double(fy * fy + fx * fx))) + 1;
            if (ring < 2 || ring >= max_radius)
                continue;
            mag_sum[ring - 2] += m;
            power_sum[ring - 2] += m * m;
            ring_count[ring - 2]++;
        }
    }

    // A ring whose coefficients average at most 1e-14 of the root mean square coefficient holds only
    // the transform's rounding, and counts as empty. That root mean square equals the 2-norm of the
    // mean-subtracted image the transform reads (Parseval). The rounding was measured at up to 1.1e-16 of it, and one grey
    // level is at least 2 / (grey-level range x sqrt(pixel count)) of it, above 1e-14 on any 16-bit
    // image and on 32-bit images up to 2e9 pixels. On an image whose
    // spectrum is 0 on every fitted ring, such as a checkerboard, the slope is then 0; CellProfiler's
    // transform gives exact zeros there on small images and fits its own rounding on large ones.
    double rms_coefficient = std::sqrt (norm2);
    for (size_t i = 0; i < radii.size(); i++)
        if (mag_sum[i] <= 1e-14 * rms_coefficient * ring_count[i])
            mag_sum[i] = power_sum[i] = 0;

    // CellProfiler fits only when the magnitudes sum to more than 0
    return std::accumulate (mag_sum.begin(), mag_sum.end(), 0.0) > 0;
}
