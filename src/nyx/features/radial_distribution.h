#pragma once

#include <vector>
#include <unordered_map>
#include "../dataset.h"
#include "../feature_method.h"
#include "../feature_settings.h"
#include "../roi_cache.h"

/// @brief Features describing how the intensity of a ROI is spread between its centre and its edge:
/// the definitions of CellProfiler's MeasureObjectIntensityDistribution (FracAtD, MeanFrac, RadialCV)
/// at 8 scaled bins.
///
/// The centre is the ROI pixel farthest from the background, the smallest (y, x) of them on a tie.
/// A pixel's radius is dc / (dc + de + 0.001), where dc is the length of the shortest 8-connected
/// path from the centre that stays inside the ROI, and de the straight distance to the nearest
/// background pixel; 8 equal rings divide it. The ROI's bounding box is read as surrounded by
/// background. Pixels no path reaches, those of a ROI's other fragments, belong to no ring.
///
/// Distances are in units of the smaller side of a pixel, so the values do not depend on a spacing
/// common to both axes.
class RadialDistributionFeature: public FeatureMethod
{
public:
	const constexpr static std::initializer_list<Nyxus::Feature2D> featureset =
	{
		Nyxus::Feature2D::FRAC_AT_D, 
		Nyxus::Feature2D::MEAN_FRAC, 
		Nyxus::Feature2D::RADIAL_CV
	};

	static bool required(const FeatureSet& fs) 
	{
		return fs.anyEnabled (featureset);
	}

	RadialDistributionFeature(); 
	void calculate (LR& r, const Fsettings& s);
	void osized_add_online_pixel(size_t x, size_t y, uint32_t intensity);
	void osized_calculate (LR& r, const Fsettings& s, ImageLoader& ldr);
	void save_value(std::vector<std::vector<double>>& feature_vals);
	static void extract (LR& roi, const Fsettings& s);
	// Measures the features over the ROI's cached pixels as pixels of size (sx, sy)
	static void extract (LR& roi, const Fsettings& s, double sx, double sy);
	// The same over the ROI's out-of-core pixels, which stay out of memory
	static void extract_ooc (LR& roi, const Fsettings& s, double sx, double sy);
	static void parallel_process_1_batch (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & ds);

	// Constants used in the output
	const static int num_bins = 8,
		num_features_FracAtD = 8,
		num_features_MeanFrac = 8,
		num_features_RadialCV = 8;

	// The most tiles of each of its three rasters an out-of-core ROI has in memory. 0 makes it 64, which
	// is 16 MB for the three, or a row of tiles across the box where that is more: a striped file hands
	// over whole rows, and with fewer every row would send the tiles to disk and back
	size_t ooc_tiles = 0;
	// The most tiles of one raster the last ROI measured had in memory
	size_t tiles_held = 0;

private:
	size_t tiles_ooc (const AABB& box) const;

	// Both the in-memory and the out-of-core ROI are measured here. 'cloud' is LR::raw_pixels or
	// LR::raw_pixels_NT, read once and in any order, and 'box' its bounding box. Works on three rasters
	// of tiles of 128 x 128 pixels, 16 bytes a pixel in all, and holds at most 'max_tiles' tiles of
	// each in memory, the others in temporary files. Besides them it holds rows of 128 pixels across
	// the box, 12 bytes a pixel, and the parts of the ROI's 1-pixel front the paths have reached.
	template <class Cloud>
	void measure (const Cloud& cloud, const AABB& box, const Fsettings& s, int label, size_t max_tiles);

	// measure() that leaves a 0 per ring in the ROI's feature values when it throws
	template <class Cloud>
	void measure_or_zero (LR& r, const Cloud& cloud, const Fsettings& s, size_t max_tiles);

	// Return-ready feature values, one per ring from the centre outwards
	std::vector<double>
		// the ring's share of the intensity of the ROI's ringed pixels
		values_FracAtD,
		// that share over the ring's share of the ringed pixels, i.e. the ring's mean intensity over theirs
		values_MeanFrac,
		// population standard deviation over mean of the mean intensities of the ring's octants,
		// octants the ring has no pixel in left out
		values_RadialCV;

	// pixel size along X and Y that calculate() takes distances and angles in
	double pixel_w = 1.0,
		pixel_h = 1.0;
};
