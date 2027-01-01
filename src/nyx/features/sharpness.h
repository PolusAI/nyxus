#pragma once

#include <vector>
#include "../roi_cache.h"
#include "image_matrix.h"
#include "../feature_method.h"
#include "../feature_settings.h"
#include "../environment.h"

/// @brief The image quality feature SHARPNESS: the DOM sharpness of Kumar, Chen and Doermann,
/// "Sharpness estimation for document and scene images" (ICPR 2012)
class SharpnessFeature: public FeatureMethod
{
public:

    const constexpr static std::initializer_list<Nyxus::FeatureIMQ> featureset = { Nyxus::FeatureIMQ::SHARPNESS };

    SharpnessFeature();

    static bool required(const FeatureSet& fs);
   
    //=== Trivial ROIs ===
    void calculate (LR& r, const Fsettings& s);

    static void extract (LR& roi, const Fsettings& s);
    static void parallel_process_1_batch (size_t firstitem, size_t lastitem, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & ds);

    //=== Non-trivial ROIs ===
    void osized_add_online_pixel(size_t x, size_t y, uint32_t intensity) {}
    void osized_calculate (LR& r, const Fsettings& s, ImageLoader& ldr);

    // Result saver
    void save_value(std::vector<std::vector<double>>& feature_vals);

private:

    // Result cache
    double sharpness_ = 0;

    // sqrt(Rx^2 + Ry^2), Rx being the fraction of sharp edge pixels down the columns of the image
    // matrix and Ry along its rows
    static double sharpness (const ImageMatrix& Im);
};
