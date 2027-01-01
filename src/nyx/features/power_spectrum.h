#pragma once

#include <vector>
#include "../helpers/helpers.h"
#include "../roi_cache.h"
#include "image_matrix.h"
#include "../feature_method.h"
#include "../feature_settings.h"
#include "../environment.h"

/// @brief The image quality feature POWER_SPECTRUM_SLOPE
class PowerSpectrumFeature: public FeatureMethod
{
public:

    const constexpr static std::initializer_list<Nyxus::FeatureIMQ> featureset = { Nyxus::FeatureIMQ::POWER_SPECTRUM_SLOPE };

    PowerSpectrumFeature();

    static bool required(const FeatureSet& fs);
   
    //=== Trivial ROIs ===
    void calculate (LR& r, const Fsettings& s);

    //=== Non-trivial ROIs ===
    void osized_add_online_pixel(size_t x, size_t y, uint32_t intensity) {}
    void osized_calculate (LR& r, const Fsettings& s, ImageLoader& ldr);

    static void extract (LR& roi, const Fsettings& s);
    static void parallel_process_1_batch (size_t firstitem, size_t lastitem, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & ds);

    // Result saver
    void save_value(std::vector<std::vector<double>>& feature_vals);

private:
    double slope_ = 0;

    // The slope of the image matrix Im, whose ROI pixels are those of 'roi', a ROI's pixel cloud in
    // memory or on disk
    template <class Cloud>
    static double slope_of_roi (const ImageMatrix& Im, const Cloud& roi);

    // CellProfiler MeasureImageQuality's PowerLogLogSlope of the image matrix, masked by in_roi (one
    // flag per pixel, row-major): the least-squares slope of log power against log frequency radius
    static double power_spectrum_slope (const ImageMatrix& Im, const std::vector<bool>& in_roi);

    // centrosome.radial_power_spectrum.rps on a row-major rows x cols image whose pixels outside
    // in_roi take the mean of those inside, as MeasureImageQuality sets them: the radii it fits over
    // and the magnitude and power summed over each ring of the 2D Fourier transform. False when there
    // is nothing to fit.
    static bool radial_power_spectrum (const std::vector<PixIntens>& img, const std::vector<bool>& in_roi,
        int rows, int cols, std::vector<int>& radii, std::vector<double>& mag_sum, std::vector<double>& power_sum);
};

