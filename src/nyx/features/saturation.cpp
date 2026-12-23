#include "saturation.h"

#include <tuple>

using namespace Nyxus;

namespace
{
    // The fractions of a ROI's pixels at its smallest and at its largest grey level, {min, max}, as
    // CellProfiler MeasureImageQuality counts them: over the ROI's own pixels, each extreme on its
    // own, so every pixel of a constant ROI is at both. Cloud is a ROI's pixels in memory or on disk.
    template <class Cloud>
    std::tuple<double, double> extreme_fractions (const Cloud& pixels)
    {
        size_t n = 0, n_min = 0, n_max = 0;
        PixIntens lo = 0, hi = 0;
        for (const Pixel2& p : pixels)
        {
            if (n == 0 || p.inten < lo)
            {
                lo = p.inten;
                n_min = 0;
            }
            if (n == 0 || p.inten > hi)
            {
                hi = p.inten;
                n_max = 0;
            }
            n_min += p.inten == lo;
            n_max += p.inten == hi;
            n++;
        }
        if (n == 0)
            return { 0.0, 0.0 };
        return { double(n_min) / double(n), double(n_max) / double(n) };
    }
}

SaturationFeature::SaturationFeature() : FeatureMethod("SaturationFeature") {
    provide_features(SaturationFeature::featureset);
}

void SaturationFeature::calculate (LR& r, const Fsettings& s)
{
    std::tie (min_saturation_, max_saturation_) = extreme_fractions (r.raw_pixels);
}

void SaturationFeature::extract (LR& r, const Fsettings& s)
{
	SaturationFeature f;
	f.calculate (r, s);
	f.save_value (r.fvals);
}

void SaturationFeature::parallel_process_1_batch (size_t firstitem, size_t lastitem, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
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

		// Calculate the feature and save it in ROI's csv-friendly buffer 'fvals'
		SaturationFeature f;
		f.calculate (r, s);
		f.save_value (r.fvals);
	}
}

bool SaturationFeature::required(const FeatureSet& fs) 
{ 
    return fs.anyEnabled (SaturationFeature::featureset); 
}

void SaturationFeature::osized_calculate (LR& r, const Fsettings& s, ImageLoader& )
{
    std::tie (min_saturation_, max_saturation_) = extreme_fractions (r.raw_pixels_NT);

    save_value(r.fvals);
}

void SaturationFeature::save_value(std::vector<std::vector<double>>& feature_vals) {
    
    feature_vals[(int)FeatureIMQ::MAX_SATURATION][0] = max_saturation_;
    feature_vals[(int)FeatureIMQ::MIN_SATURATION][0] = min_saturation_;
}
