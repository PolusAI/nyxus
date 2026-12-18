#pragma once
#include "../dataset.h"
#include "../feature_method.h"
#include "../feature_settings.h"

class D3_VoxelIntensityFeatures: public FeatureMethod
{
public:
	D3_VoxelIntensityFeatures();
	void calculate(LR& r, const Fsettings& s, const Dataset& ds);
	void calculate(LR& r, const Fsettings& s) { 
		std::string erm = std::string("error: illegal call of D3_VoxelIntensityFeatures::calculate(LR&, const Fsettings&) @ ") + std::string(__FILE__) + std::string(":") + std::to_string(__LINE__);
		std::cerr << "\n\n" << erm << "\n\n"; 
		throw std::runtime_error(erm); 
	}
	void osized_add_online_pixel(size_t x, size_t y, uint32_t intensity);
	void osized_calculate(LR& r, const Fsettings& s, ImageLoader& ldr) { throw std::runtime_error("illegal call of D3_VoxelIntensityFeatures::osized_calculate(LR&, const Fsettings&, ImageLoader&)"); }
	void osized_calculate(LR& r, const Fsettings& s, const Dataset& ds, ImageLoader& ldr);
	// The Dataset-less osized_calculate is a throwing guard, so the out-of-core dispatch must
	// reach the Dataset-aware overload here (COVERED_IMAGE_INTENSITY_RANGE needs slide props).
	void osized_scan_whole_image (LR& roi, const Fsettings& s, const Dataset& ds, ImageLoader& ldr) override { osized_calculate (roi, s, ds, ldr); save_value (roi.fvals); }
	void save_value(std::vector<std::vector<double>>& feature_vals);
	static void reduce (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & ds);
	// extract() must carry the Dataset, because calculate() needs it for
	// COVERED_IMAGE_INTENSITY_RANGE (the slide's range via Dataset::covered_intensity_range).
	// The old 2-arg extract called the 2-arg calculate, which is a stub that throws
	// "illegal call" -- that broke ALL 3D whole-volume featurization (the segmented path
	// goes through reduce(), which passes the Dataset, so it never hit this).
	static void extract (LR& r, const Fsettings& s, const Dataset& ds);
	void cleanup_instance();

	// list dependencies of this class
	static bool required (const FeatureSet& fs);

	const constexpr static std::initializer_list<Nyxus::Feature3D> featureset =
	{
			Nyxus::Feature3D::COV,
			Nyxus::Feature3D::COV_BIASED,
			Nyxus::Feature3D::COVERED_IMAGE_INTENSITY_RANGE,
			Nyxus::Feature3D::ENERGY,
			Nyxus::Feature3D::ENTROPY,
			Nyxus::Feature3D::EXCESS_KURTOSIS,
			Nyxus::Feature3D::HYPERFLATNESS,
			Nyxus::Feature3D::HYPERSKEWNESS,
			Nyxus::Feature3D::INTEGRATED_INTENSITY,
			Nyxus::Feature3D::INTERQUARTILE_RANGE,
			Nyxus::Feature3D::KURTOSIS,
			Nyxus::Feature3D::MAX,
			Nyxus::Feature3D::MEAN,
			Nyxus::Feature3D::MEAN_ABSOLUTE_DEVIATION,
			Nyxus::Feature3D::MEDIAN,
			Nyxus::Feature3D::MEDIAN_ABSOLUTE_DEVIATION,
			Nyxus::Feature3D::MIN,
			Nyxus::Feature3D::MODE,
			Nyxus::Feature3D::P01,
			Nyxus::Feature3D::P10,
			Nyxus::Feature3D::P25,
			Nyxus::Feature3D::P75,
			Nyxus::Feature3D::P90,
			Nyxus::Feature3D::P99,
			Nyxus::Feature3D::QCOD,
			Nyxus::Feature3D::RANGE,
			Nyxus::Feature3D::ROBUST_MEAN,
			Nyxus::Feature3D::ROBUST_MEAN_ABSOLUTE_DEVIATION,
			Nyxus::Feature3D::ROOT_MEAN_SQUARED,
			Nyxus::Feature3D::SKEWNESS,
			Nyxus::Feature3D::STANDARD_DEVIATION,
			Nyxus::Feature3D::STANDARD_DEVIATION_BIASED,
			Nyxus::Feature3D::STANDARD_ERROR,
			Nyxus::Feature3D::VARIANCE,
			Nyxus::Feature3D::VARIANCE_BIASED,
			Nyxus::Feature3D::UNIFORMITY,
			Nyxus::Feature3D::UNIFORMITY_PIU
	};

private:
	// calculate() and osized_calculate(), computed in the grey levels the loader stored.
	void calculate_grey_levels (LR& r, const Fsettings& s, const Dataset& ds);
	void osized_calculate_grey_levels (LR& r, const Fsettings& s, const Dataset& ds, ImageLoader& ldr);

	// Maps what they produced back into the volume's own intensity domain.
	void report_in_source_domain (const LR& r, const Dataset& ds);

	double
		val_INTEGRATED_INTENSITY = 0,
		val_MEAN = 0,
		val_MEDIAN = 0,
		val_MIN = 0,
		val_MAX = 0,
		val_RANGE = 0,
		val_COVERED_IMAGE_INTENSITY_RANGE = 0,
		val_STANDARD_DEVIATION = 0,
		val_STANDARD_ERROR = 0,
		val_SKEWNESS = 0,
		val_KURTOSIS = 0,
		val_EXCESS_KURTOSIS = 0,
		val_HYPERSKEWNESS = 0,
		val_HYPERFLATNESS = 0,
		val_MEAN_ABSOLUTE_DEVIATION = 0,
		val_MEDIAN_ABSOLUTE_DEVIATION = 0,
		val_ENERGY = 0,
		val_ROOT_MEAN_SQUARED = 0,
		val_ENTROPY = 0,
		val_MODE = 0,
		val_UNIFORMITY = 0,
		val_UNIFORMITY_PIU = 0,
		val_P01 = 0, val_P10 = 0, val_P25 = 0, val_P75 = 0, val_P90 = 0, val_P99 = 0,
		val_QCOD = 0,
		val_INTERQUARTILE_RANGE = 0,
		val_ROBUST_MEAN = 0,
		val_ROBUST_MEAN_ABSOLUTE_DEVIATION = 0,
		val_COV = 0,
		val_COV_BIASED = 0,
		val_STANDARD_DEVIATION_BIASED = 0,
		val_VARIANCE = 0,
		val_VARIANCE_BIASED = 0;
};
