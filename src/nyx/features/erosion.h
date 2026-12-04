#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>
#include "../cache.h"
#include "../dataset.h"
#include "../roi_cache.h"
#include "image_matrix.h"
#include "../feature_method.h"
#include "../feature_settings.h"

namespace Nyxus
{
	/// @brief Number of erosions with the 3x3 cross (the pixel and its 4 neighbours) after which no
	/// pixel of a binary image is left, counting the erosion that removes the last one. Pixels outside
	/// the image are background, so the image erodes from its edges as well. An empty image gives 0
	/// and a single pixel 1.
	/// @param mask w*h cells in row-major order, nonzero meaning set
	/// @param cap value returned when the image needs more erosions than this
	int erosions_to_vanish (const std::vector<uint8_t>& mask, size_t w, size_t h, int cap);
}

/// @brief Erosions to vanish (DIN ISO 9276-6) of the ROI's mask, and of the pixels of its convex hull
/// that are not ROI pixels.
class ErosionPixelsFeature: public FeatureMethod
{
public:
	const constexpr static std::initializer_list<Nyxus::Feature2D> featureset =
	{
		Nyxus::Feature2D::EROSIONS_2_VANISH, 
		Nyxus::Feature2D::EROSIONS_2_VANISH_COMPLEMENT
	};

	ErosionPixelsFeature();

	void calculate (LR& r, const Fsettings& s);
	void osized_add_online_pixel(size_t x, size_t y, uint32_t intensity);
	void osized_calculate(LR& r, const Fsettings& s, ImageLoader& imloader);
	void save_value(std::vector<std::vector<double>>& feature_vals);
	static void extract (LR& roi, const Fsettings& s);
	static void parallel_process_1_batch (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & ds);

#ifdef USE_GPU
	/// @brief Calculates the features for all the ROIs in a single thread (for calculating via GPU) 
	/// @param ptrLabels ROI label vector
	/// @param ptrLabelData ROI data
	static void gpu_process_all_rois (const std::vector<int>& L, std::unordered_map <int, LR>& RoiData, size_t batch_offset, size_t batch_len, GpusideCache & cache);
	static void calculate_via_gpu (LR& r, size_t roi_index, int max_n_erosions, int& fval, GpusideCache& devside);
#endif // USE_GPU

	static bool required(FeatureSet& fs) { return fs.anyEnabled({ Nyxus::Feature2D::EROSIONS_2_VANISH, Nyxus::Feature2D::EROSIONS_2_VANISH_COMPLEMENT }); }

private:

	// The most erosions either feature reports
	const int SANITY_MAX_NUM_EROSIONS = 1000;

	// EROSIONS_2_VANISH_COMPLEMENT of ROI 'r', whose mask over its bounding box is 'roimask'
	int complement_erosions (LR& r, const std::vector<uint8_t>& roimask) const;

	int numErosions = 0;			// EROSIONS_2_VANISH
	int numErosionsComplement = 0;	// EROSIONS_2_VANISH_COMPLEMENT
};