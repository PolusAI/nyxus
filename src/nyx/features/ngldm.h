#pragma once

#include "../dataset.h"
#include "../feature_method.h"
#include "../feature_settings.h"

/// @brief Neighbouring grey level dependence matrix (NGLDM) based features
/// 
/// NGLDM features quantify the coarseness of the overall texture in a rotationally invariant way

class NGLDMfeature : public FeatureMethod
{
public:

	// Codes of features implemented by this class. Used in feature manager's mechanisms, 
	// in the feature group nickname expansion, and in the feature value output 
	const constexpr static std::initializer_list<Nyxus::Feature2D> featureset =
	{
		Nyxus::Feature2D::NGLDM_LDE,		// Low Dependence Emphasis
		Nyxus::Feature2D::NGLDM_HDE,		// High Dependence Emphasis
		Nyxus::Feature2D::NGLDM_LGLCE,	// Low Grey Level Count Emphasis
		Nyxus::Feature2D::NGLDM_HGLCE,	// High Grey Level Count Emphasis
		Nyxus::Feature2D::NGLDM_LDLGLE,	// Low Dependence Low Grey Level Emphasis
		Nyxus::Feature2D::NGLDM_LDHGLE,	// Low Dependence High Grey Level Emphasis
		Nyxus::Feature2D::NGLDM_HDLGLE,	// High Dependence Low Grey Level Emphasis
		Nyxus::Feature2D::NGLDM_HDHGLE,	// High Dependence High Grey Level Emphasis
		Nyxus::Feature2D::NGLDM_GLNU,		// Grey Level Non-Uniformity
		Nyxus::Feature2D::NGLDM_GLNUN,	// Grey Level Non-Uniformity Normalised
		Nyxus::Feature2D::NGLDM_DCNU,		// Dependence Count Non-Uniformity
		Nyxus::Feature2D::NGLDM_DCNUN,	// Dependence Count Non-Uniformity Normalised
		Nyxus::Feature2D::NGLDM_GLM,		// Grey Level Mean
		Nyxus::Feature2D::NGLDM_DCP,		// Dependence Count Percentage
		Nyxus::Feature2D::NGLDM_GLV,		// Grey Level Variance
		Nyxus::Feature2D::NGLDM_DCM,		// Dependence Count Mean
		Nyxus::Feature2D::NGLDM_DCV,		// Dependence Count Variance
		Nyxus::Feature2D::NGLDM_DCENT,	// Dependence Count Entropy
		Nyxus::Feature2D::NGLDM_DCENE		// Dependence Count Energy
	};

	NGLDMfeature();

	// Overrides
	void calculate (LR& r, const Fsettings& s);
	void osized_add_online_pixel (size_t x, size_t y, uint32_t intensity);
	void osized_calculate (LR& r, const Fsettings& s, ImageLoader& ldr);
	void save_value (std::vector<std::vector<double>>& feature_vals);
	static void extract (LR& roi, const Fsettings& s);
	static void parallel_process_1_batch (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & ds);

	// Support of manual reduce
	static bool required (const FeatureSet& fs)
	{
		return fs.anyEnabled (NGLDMfeature::featureset);
	}

	// Support of unit testing
	void prepare_NGLDM_matrix_kit (SimpleMatrix<unsigned int>& NGLDM, std::vector<PixIntens>& grey_levels_LUT, int& Ng, int& Nr, LR& r, int n_greys, bool ibsi, bool zeros_as_data = false);

private:

	void clear_buffers();
	void invalidate (double val);	// sets every feature to 'val'
	// Sets LGLCE, LDLGLE and HDLGLE to 'noval' when the ROI, whose ascending grey levels are 'U', has level 0 alone
	void invalidate_low_grey_emphases (const std::vector<PixIntens>& U, double noval);
	// ZerosAsData is the roi_zeros_as_data setting, a template argument so that the per-pixel loops test no setting
	template <bool ZerosAsData, class Pixelcloud> void gather_unique_intensities (std::vector<PixIntens> & V, Pixelcloud& C, PixIntens min_i, PixIntens max_i, int n_greys, bool ibsi);

	template <bool ZerosAsData, class Imgmatrix, class Maskmatrix> void calc_ngld_matrix (
		//out
		SimpleMatrix<unsigned int> & NGLDM,
		int & max_dep,
		// in
		Imgmatrix & I,
		Maskmatrix& roi_mask,
		const std::vector<PixIntens> & V,
		PixIntens min_inten,
		PixIntens max_inten,
		int n_greys,
		bool ibsi);

	void calc_rowwise_and_columnwise_totals (std::vector<double>& Mg, std::vector<double>& Mr, const SimpleMatrix<unsigned int>& NGLDM, const int Ng, const int Nr);
	void calc_features (const std::vector<double>& Mx, const std::vector<double>& Md, SimpleMatrix<unsigned int>& NGLDM, int Nr, const std::vector<PixIntens>& U, unsigned int roi_area);

	const double EPS = 2.2e-16;

	// Variables caching feature values between calculate() and save_value(). 
	double f_LDE;		// Low Dependence Emphasis
	double f_HDE;		// High Dependence Emphasis
	double f_LGLCE;		// Low Grey Level Count Emphasis
	double f_HGLCE;		// High Grey Level Count Emphasis
	double f_LDLGLE;	// Low Dependence Low Grey Level Emphasis
	double f_LDHGLE;	// Low Dependence High Grey Level Emphasis
	double f_HDLGLE;	// High Dependence Low Grey Level Emphasis
	double f_HDHGLE;	// High Dependence High Grey Level Emphasis
	double f_GLNU;		// Grey Level Non-Uniformity
	double f_GLNUN;		// Grey Level Non-Uniformity Normalised
	double f_DCNU;		// Dependence Count Non-Uniformity
	double f_DCNUN;		// Dependence Count Non-Uniformity Normalised
	double f_GLCM;		// Grey Level Count Mean
	double f_GLV;		// Grey Level Variance
	double f_DCM;		// Dependence Count Mean
	double f_DCP;		// Dependence Count Percentage
	double f_DCV;		// Dependence Count Variance
	double f_DCENT;		// Dependence Count Entropy
	double f_DCENE;		// Dependence Count Energy
};
