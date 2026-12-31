#include <algorithm>
#include <iostream>
#include <iterator>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include "glcm.h"
#include "../helpers/helpers.h"
#include "../environment.h"

using namespace Nyxus;

bool GLCMFeature::symmetric_glcm = false;
std::vector<int> GLCMFeature::angles = { 0, 45, 90, 135 };

namespace
{
	std::string supported_angles_text()
	{
		std::string s = "{";
		for (int a : GLCMFeature::supported_angles)
			s += (s.size() > 1 ? ", " : "") + std::to_string(a);
		return s + "}";
	}

	// Raised by Extract_Texture_Features2() for any other angle, and caught by calculate() alone
	struct UnsupportedAngle : std::invalid_argument
	{
		using std::invalid_argument::invalid_argument;
	};
}

std::optional<std::string> GLCMFeature::check_angles (const std::vector<int>& candidate)
{
	for (size_t i = 0; i < candidate.size(); i++)
	{
		int a = candidate[i];
		if (std::find (std::begin(supported_angles), std::end(supported_angles), a) == std::end(supported_angles))
			return "unsupported GLCM angle " + std::to_string(a) + ": expecting angles from " + supported_angles_text();
		if (std::find (candidate.begin(), candidate.begin() + i, a) != candidate.begin() + i)
			return "GLCM angle " + std::to_string(a) + " is listed more than once: each angle can be listed once, from " + supported_angles_text();
	}
	return std::nullopt;
}

GLCMFeature::GLCMFeature() : FeatureMethod("GLCMFeature")
{
	provide_features(GLCMFeature::featureset);
}

void GLCMFeature::calculate (LR& r, const Fsettings& s)
{
	// Clear the feature values buffers
	clear_result_buffers();

	// Skip feature calculation in case of bad data
	// (We need to smart-select the greyInfo rather than just theEnvironment.get_coarse_gray_depth())
	int nGreys = STNGS_GLCM_GREYDEPTH(s),
		offset = STNGS_GLCM_OFFSET(s);
	// A distance of the ROI's extent or more pairs no pixels in any direction, so capping it there
	// changes no value and keeps col + offset within int
	offset = (std::min) (offset, (std::max) ((int) r.aux_image_matrix.width, (int) r.aux_image_matrix.height));
	double softNAN = s[(int)NyxSetting::SOFTNAN].rval;

	// The _AVE codes take the substitute when no angle has pairs, also when no angle is
	// computed at all (an empty angle list) and push_noval() never runs
	noval = softNAN;

	// The ROI's grey levels that roi_zeros_as_data bins below are freed however calculate() ends, an
	// exception included, because this object outlives the ROI
	struct FreeLevels { ImageMatrix& m; ~FreeLevels() { m = ImageMatrix(); } } free_levels { roi_levels };

	// The ROI has one grey level when its lowest and highest intensities share a level at the GLCM grey
	// depth, or when it is a constant ROI. MATLAB-style binning counts from 0 whatever the ROI holds, and
	// by default a ROI pixel of intensity 0 is background, so there the lowest intensity is the lowest
	// nonzero one. PyRadiomics-style binning spans the ROI's own range, which a pixel of intensity 0
	// still starts at 0 by default, so there the minimum is binned and only a constant ROI has one
	// level. With roi_zeros_as_data the mask decides membership, and the ROI's range is binned the way
	// its pixels are, intensity 0 included.
	zeros_as_data = STNGS_ROI_ZEROS_AS_DATA(s);
	int greyInfo = STNGS_IBSI(s) ? 0 : nGreys;
	PixIntens lowest = zeros_as_data || ! matlab_grey_binning (nGreys) ? r.aux_min : lowest_roi_intensity (r, false);
	PixIntens binnedMin, binnedMax;
	if (zeros_as_data)
	{
		binnedMin = bin_roi_voxel (lowest, r.aux_min, r.aux_max, greyInfo);
		binnedMax = bin_roi_voxel (r.aux_max, r.aux_min, r.aux_max, greyInfo);
	}
	else
	{
		binnedMin = bin_pixel (lowest, r.aux_min, r.aux_max, nGreys);
		binnedMax = bin_pixel (r.aux_max, r.aux_min, r.aux_max, nGreys);
	}

	if (binnedMin == binnedMax || constant_roi (r, zeros_as_data))
	{
		// One grey level: every angle reports the substitute, which save_value() writes to the
		// angled columns and averages into the _AVE ones
		for (size_t a = 0; a < angles.size(); a++)
			push_noval (softNAN);
		return;
	}

	// Calculate features for all the directions. A ROI whose matrix cannot be held is reported on
	// its own, so the caller goes on to the next ROI
	try
	{
		// With roi_zeros_as_data the ROI's grey levels are binned once from its pixels, the mask deciding
		// membership, and every angle reads them; otherwise each angle bins r.aux_image_matrix itself
		if (zeros_as_data)
		{
			roi_levels.allocate (r.aux_image_matrix.width, r.aux_image_matrix.height);
			bin_roi_matrix (roi_levels.WriteablePixels(), r, greyInfo, true);
		}

		for (auto a : angles)
			Extract_Texture_Features2 (s, a, r.aux_image_matrix, offset, r.aux_min, r.aux_max);
	}
	catch (const std::length_error& e)
	{
		refuse_roi (r.label, softNAN, e.what());
	}
	catch (const UnsupportedAngle& e)
	{
		// every angle reports the substitute, so each column still belongs to its own angle
		refuse_roi (r.label, softNAN, e.what());
	}
	catch (const std::bad_alloc& e)
	{
		refuse_roi (r.label, softNAN, e.what());
	}
}

void GLCMFeature::refuse_roi (int label, double w, const char* reason)
{
	SimpleMatrix<double>().swap (P_matrix);	// frees the matrix before anything else is allocated

	clear_result_buffers();
	for (size_t i = 0; i < angles.size(); i++)
		push_noval (w);

	std::cerr << "Error: ROI " + std::to_string(label) + ": GLCM features not calculated, set to the no-value substitute: " + reason + "\n";
}

void GLCMFeature::clear_result_buffers()
{
	fvals_ASM.clear();
	fvals_acor.clear();
	fvals_cluprom.clear();
	fvals_clushade.clear();
	fvals_clutend.clear();
	fvals_contrast.clear();
	fvals_correlation.clear();
	fvals_diff_avg.clear();
	fvals_diff_var.clear();
	fvals_diff_entropy.clear();
	fvals_dis.clear();
	fvals_energy.clear();
	fvals_entropy.clear();
	fvals_homo.clear();
	fvals_hom2.clear();
	fvals_id.clear();
	fvals_idn.clear();
	fvals_IDM.clear();
	fvals_idmn.clear();
	fvals_meas_corr1.clear();
	fvals_meas_corr2.clear();
	fvals_iv.clear();
	fvals_jave.clear();
	fvals_je.clear();
	fvals_jmax.clear();
	fvals_jvar.clear();
	fvals_sum_avg.clear();
	fvals_sum_var.clear();
	fvals_sum_entropy.clear();
	fvals_variance.clear();
	angle_has_pairs.clear();
}

void GLCMFeature::osized_add_online_pixel(size_t x, size_t y, uint32_t intensity) {}		// Not supporting the online mode for this feature method

void GLCMFeature::copyfvals(AngledFeatures& dst, const AngledFeatures& src)
{
	dst.assign(src.begin(), src.end());
}

void GLCMFeature::save_value(std::vector<std::vector<double>>& fvals)
{
	copyfvals(fvals[(int)Feature2D::GLCM_ASM], fvals_ASM);
	copyfvals(fvals[(int)Feature2D::GLCM_ACOR], fvals_acor);
	copyfvals(fvals[(int)Feature2D::GLCM_CLUPROM], fvals_cluprom);
	copyfvals(fvals[(int)Feature2D::GLCM_CLUSHADE], fvals_clushade);
	copyfvals(fvals[(int)Feature2D::GLCM_CLUTEND], fvals_clutend);
	copyfvals(fvals[(int)Feature2D::GLCM_CONTRAST], fvals_contrast);
	copyfvals(fvals[(int)Feature2D::GLCM_CORRELATION], fvals_correlation);
	copyfvals(fvals[(int)Feature2D::GLCM_DIFAVE], fvals_diff_avg);
	copyfvals(fvals[(int)Feature2D::GLCM_DIFVAR], fvals_diff_var);
	copyfvals(fvals[(int)Feature2D::GLCM_DIFENTRO], fvals_diff_entropy);
	copyfvals(fvals[(int)Feature2D::GLCM_DIS], fvals_dis);
	copyfvals(fvals[(int)Feature2D::GLCM_ENERGY], fvals_energy);
	copyfvals(fvals[(int)Feature2D::GLCM_ENTROPY], fvals_entropy);
	copyfvals(fvals[(int)Feature2D::GLCM_HOM1], fvals_homo);
	copyfvals(fvals[(int)Feature2D::GLCM_HOM2], fvals_hom2);
	copyfvals(fvals[(int)Feature2D::GLCM_ID], fvals_id);
	copyfvals(fvals[(int)Feature2D::GLCM_IDN], fvals_idn);
	copyfvals(fvals[(int)Feature2D::GLCM_IDM], fvals_IDM);
	copyfvals(fvals[(int)Feature2D::GLCM_IDMN], fvals_idmn);
	copyfvals(fvals[(int)Feature2D::GLCM_INFOMEAS1], fvals_meas_corr1);
	copyfvals(fvals[(int)Feature2D::GLCM_INFOMEAS2], fvals_meas_corr2);
	copyfvals(fvals[(int)Feature2D::GLCM_IV], fvals_iv);
	copyfvals(fvals[(int)Feature2D::GLCM_JAVE], fvals_jave);
	copyfvals(fvals[(int)Feature2D::GLCM_JE], fvals_je);
	copyfvals(fvals[(int)Feature2D::GLCM_JMAX], fvals_jmax);
	copyfvals(fvals[(int)Feature2D::GLCM_JVAR], fvals_jvar);
	copyfvals(fvals[(int)Feature2D::GLCM_SUMAVERAGE], fvals_sum_avg);
	copyfvals(fvals[(int)Feature2D::GLCM_SUMVARIANCE], fvals_sum_var);
	copyfvals(fvals[(int)Feature2D::GLCM_SUMENTROPY], fvals_sum_entropy);
	copyfvals(fvals[(int)Feature2D::GLCM_VARIANCE], fvals_variance);
	fvals[(int)Feature2D::GLCM_ASM_AVE][0] = calc_ave_populated(fvals_ASM, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_ACOR_AVE][0] = calc_ave_populated(fvals_acor, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_CLUPROM_AVE][0] = calc_ave_populated(fvals_cluprom, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_CLUSHADE_AVE][0] = calc_ave_populated(fvals_clushade, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_CLUTEND_AVE][0] = calc_ave_populated(fvals_clutend, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_CONTRAST_AVE][0] = calc_ave_populated(fvals_contrast, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_CORRELATION_AVE][0] = calc_ave_populated(fvals_correlation, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_DIFAVE_AVE][0] = calc_ave_populated(fvals_diff_avg, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_DIFVAR_AVE][0] = calc_ave_populated(fvals_diff_var, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_DIFENTRO_AVE][0] = calc_ave_populated(fvals_diff_entropy, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_DIS_AVE][0] = calc_ave_populated(fvals_dis, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_ENERGY_AVE][0] = calc_ave_populated(fvals_energy, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_ENTROPY_AVE][0] = calc_ave_populated(fvals_entropy, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_HOM1_AVE][0] = calc_ave_populated(fvals_homo, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_HOM2_AVE][0] = calc_ave_populated(fvals_hom2, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_ID_AVE][0] = calc_ave_populated(fvals_id, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_IDN_AVE][0] = calc_ave_populated(fvals_idn, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_IDM_AVE][0] = calc_ave_populated(fvals_IDM, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_IDMN_AVE][0] = calc_ave_populated(fvals_idmn, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_IV_AVE][0] = calc_ave_populated(fvals_iv, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_JAVE_AVE][0] = calc_ave_populated(fvals_jave, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_JE_AVE][0] = calc_ave_populated(fvals_je, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_INFOMEAS1_AVE][0] = calc_ave_populated(fvals_meas_corr1, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_INFOMEAS2_AVE][0] = calc_ave_populated(fvals_meas_corr2, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_VARIANCE_AVE][0] = calc_ave_populated(fvals_variance, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_JMAX_AVE][0] = calc_ave_populated(fvals_jmax, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_JVAR_AVE][0] = calc_ave_populated(fvals_jvar, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_SUMAVERAGE_AVE][0] = calc_ave_populated(fvals_sum_avg, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_SUMVARIANCE_AVE][0] = calc_ave_populated(fvals_sum_var, angle_has_pairs, noval);
	fvals[(int)Feature2D::GLCM_SUMENTROPY_AVE][0] = calc_ave_populated(fvals_sum_entropy, angle_has_pairs, noval);
}

void GLCMFeature::extract (LR& r, const Fsettings& s)
{
	GLCMFeature f;
	f.calculate (r, s);
	f.save_value (r.fvals);
}

void GLCMFeature::parallel_process_1_batch (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
{
	for (auto i = start; i < end; i++)
	{
		int lab = (*ptrLabels)[i];
		LR& r = (*ptrLabelData)[lab];
		extract (r, s);
	}
}

void GLCMFeature::Extract_Texture_Features2 (const Fsettings& s, int angle, const ImageMatrix& grays, int offset, PixIntens min_val, PixIntens max_val)
{
	int nrows = grays.height;
	int ncols = grays.width;

	// Compute the gray-tone spatial dependence matrix 
	int dx, dy;
	switch (angle)
	{
	case 0:
		dx = offset;
		dy = 0;
		break;
	case 45:
		dx = offset;
		dy = offset;
		break;
	case 90:
		dx = 0;
		dy = offset;
		break;
	case 135:
		dx = -offset;
		dy = offset;
		break;
	default:
		// check_angles() refuses any other angle where the list is set, so this is an internal error;
		// calculate() reports it and refuses the ROI
		throw UnsupportedAngle ("GLCM co-occurrence matrix requested for unsupported angle " + std::to_string(angle));
	}

	calculateCoocMatAtAngle (P_matrix, s, dx, dy, grays, min_val, max_val);

	// An angle with no pixel pairs has no matrix: its values are the substitute, and save_value()
	// leaves it out of the _AVE codes
	if (sum_p == 0)
	{
		push_noval (s[(int)NyxSetting::SOFTNAN].rval);
		return;
	}
	angle_has_pairs.push_back (true);

	// Output - 'Pxpy' (meaning: 'x plus y') and 'Pxmy' (meaning: 'x minus y')
	calculatePxpmy();

	// Output - 'mean_x' and 'mean_y'
	calculate_marginal_means();

	// Compute Haralick statistics 
	fvals_ASM.push_back (f_asm(P_matrix));
	fvals_contrast.push_back (f_contrast(P_matrix));
	fvals_correlation.push_back (f_corr(s[(int)NyxSetting::SOFTNAN].rval));
	fvals_energy.push_back (f_energy(P_matrix));
	fvals_homo.push_back (f_homogeneity());
	// GLCM_VARIANCE and GLCM_JVAR are both IBSI joint variance, sum_ij (i - mu_x)^2 p(i,j), so it is
	// calculated once
	double jvar = f_var(P_matrix);
	fvals_variance.push_back (jvar);
	fvals_IDM.push_back (f_idm());
	fvals_sum_avg.push_back (f_savg());
	fvals_sum_entropy.push_back (f_sentropy());
	fvals_entropy.push_back (f_entropy(P_matrix));
	fvals_diff_var.push_back (f_dvar());
	fvals_diff_entropy.push_back (f_dentropy());
	fvals_diff_avg.push_back (f_difference_avg());
	fvals_meas_corr1.push_back (f_info_meas_corr1(P_matrix, s[(int)NyxSetting::SOFTNAN].rval));
	fvals_meas_corr2.push_back (f_info_meas_corr2(P_matrix));
	fvals_acor.push_back (f_GLCM_ACOR(P_matrix));
	fvals_cluprom.push_back (f_GLCM_CLUPROM());
	fvals_clushade.push_back (f_GLCM_CLUSHADE());

	// Cluster tendency, sum_ij (i + j - mu_x - mu_y)^2 p(i,j), and IBSI sum variance,
	// sum_k (k - SA)^2 p_{x+y}(k), are the same sum on every matrix because the IBSI sum average
	// SA = sum_k k p_{x+y}(k) is mu_x + mu_y, so it is calculated once
	double clutend = f_GLCM_CLUTEND();
	fvals_clutend.push_back (clutend);
	fvals_sum_var.push_back (clutend);

	fvals_dis.push_back (f_GLCM_DIS(P_matrix));
	fvals_hom2.push_back (f_GLCM_HOM2(P_matrix));
	fvals_idmn.push_back (f_GLCM_IDMN());
	fvals_id.push_back (f_GLCM_ID());
	fvals_idn.push_back (f_GLCM_IDN());
	fvals_iv.push_back (f_GLCM_IV());

	double jave = f_GLCM_JAVE();
	fvals_jave.push_back (jave);

	fvals_je.push_back (f_GLCM_JE(P_matrix));
	fvals_jmax.push_back (f_GLCM_JMAX(P_matrix));
	fvals_jvar.push_back (jvar);
}

void GLCMFeature::check_cooc_levels (size_t n_levels)
{
	// The documented limit on the levels of a 2D or 3D matrix, under every binning: the largest square
	// matrix within INT_MAX cells, 17 GB of doubles
	const size_t max_levels = 46340;
	if (n_levels > max_levels)
		throw std::length_error ("a co-occurrence matrix of " + std::to_string(n_levels) + " grey levels exceeds the limit of " + std::to_string(max_levels));
}

void GLCMFeature::allocate_cooc (SimpleMatrix<double>& GLCM, size_t n_levels)
{
	check_cooc_levels (n_levels);
	GLCM.allocate ((int)n_levels, (int)n_levels);
}

void GLCMFeature::calculateCoocMatAtAngle(
	// out
	SimpleMatrix<double>& GLCM,
	// in
	const Fsettings& s,
	int dx,
	int dy,
	const ImageMatrix& grays,
	PixIntens grays_min_val,
	PixIntens grays_max_val)
{
	// the family's own grey depth, the same one calculate() decides a blank ROI by
	int nGreys = STNGS_GLCM_GREYDEPTH(s);
	bool ibsi = s[(int)NyxSetting::IBSI].bval;

	//--- grey bining ---
	int rows = grays.height,
		cols = grays.width;

	auto& imR = grays.ReadablePixels();

	// Disgnostic phantom:
	//		PixIntens fantom[] = {
	//			1 , 2 , 5 , 2 , 3,
	//			3 , 2 , 1 , 3 , 1,
	//			1 , 3 , 5 , 5 , 2,
	//			1 , 1 , 1 , 1 , 2,
	//			1 , 2 , 4 , 3 , 5 };
	//		ImageMatrix M;
	//		M.calculate_from_array(fantom, sizeof(fantom) / sizeof(fantom[0]), 5, 5);
	//		pixData& D = M.WriteablePixels();
	//

	// bin intensities
	auto greyInfo = nGreys;
	if (ibsi)
		greyInfo = 0;
	// With roi_zeros_as_data the levels calculate() binned from the ROI's pixels are read in place;
	// otherwise this angle bins the ROI's image into a matrix of its own
	ImageMatrix M;
	if (! zeros_as_data)
	{
		M.allocate (grays.width, grays.height);
		bin_intensities (M.WriteablePixels(), imR, grays_min_val, grays_max_val, greyInfo);
	}
	const pixData& D = zeros_as_data ? roi_levels.ReadablePixels() : M.ReadablePixels();

	// The ROI's cells: by default those of nonzero original intensity, with roi_zeros_as_data those of
	// a nonzero level, which is every pixel of the mask
	const pixData& member = zeros_as_data ? D : imR;

	// allocate the cooc and intensities matrices
	if (radiomics_grey_binning(greyInfo))
	{
		// unique intensities
		std::unordered_set<PixIntens> U(D.begin(), D.end());
		U.erase(0);	// discard intensity '0'
		
		I.assign(U.begin(), U.end());
		std::sort(I.begin(), I.end());

		allocate_cooc (GLCM, I.size());
	}
	else
		if (matlab_grey_binning(greyInfo))
		{
			auto n_matlab_levels = greyInfo;
			allocate_cooc (GLCM, n_matlab_levels);

			I.resize (n_matlab_levels);
			for (int i=0; i< n_matlab_levels; i++)
				I[i] = i+1;
		}
		else
		{
			// IBSI
			auto ibsi_levels_it = std::max_element (D.begin(), D.end());
			auto n_ibsi_levels = *ibsi_levels_it;
			allocate_cooc (GLCM, n_ibsi_levels);

			I.resize (n_ibsi_levels);
			for (int i = 0; i < n_ibsi_levels; i++)
				I[i] = i + 1;
		}

	std::fill (GLCM.begin(), GLCM.end(), 0.0);

	int w = grays.width,
		h = grays.height;
	for (int row = 0; row < h; row++)
		for (int col = 0; col < w; col++)
		{
			if (row + dy >= 0 && row + dy < h && col + dx >= 0 && col + dx < w) 
			{
				// Raw intensities
				PixIntens lvl_b = D.yx(row, col),
					lvl_a = D.yx(row + dy, col + dx);

				// Skip out-of-ROI background pixels in ALL grey-binning paths. By default they are the
				// pixels of original intensity 0: the MATLAB path maps 0 -> level 1 (see
				// bin_pixel_matlab), which would otherwise count background as a real grey tone and
				// flood the co-occurrence matrix with spurious diagonal mass, so the test reads the
				// original intensity and every path agrees. With roi_zeros_as_data they are the cells
				// of level 0, which only the off-mask cells have.
				if (member.yx(row, col) == 0 || member.yx(row + dy, col + dx) == 0)
					continue;

				// 0-based grey tone indices, hence '-1'
				int a = lvl_a,
					b = lvl_b;

				// raw intensities need to be modified for different grey binning paradigms (Matlab, PyRadiomics, IBSI)
				if (radiomics_grey_binning(greyInfo))
				{
					// skip zeroes
					if (a == 0 || b == 0)
						continue;
					
					// index of 'a'
					auto lower = std::lower_bound(I.begin(), I.end(), a);	// enjoy sorted vector 'I'
					a = int(lower - I.begin());	// intensity index in array of unique intensities 'I'
					// index of 'b'
					lower = std::lower_bound(I.begin(), I.end(), b);	// enjoy sorted vector 'I'
					b = int(lower - I.begin());	// intensity index in array of unique intensities 'I'
				}
				else // matlab and IBSI
				{
					a = a - 1;
					b = b - 1;
				}

				(GLCM.xy(a,b)) ++;

				// Radiomics GLCM is symmetric, Matlab one is not
				if (GLCMFeature::symmetric_glcm || radiomics_grey_binning(greyInfo) || ibsi_grey_binning(greyInfo))
					(GLCM.xy(b, a))++;
			}
		}

	// Calculate sum of GLCM for feature calculations
	sum_p = 0;
	for (int i = 0; i < GLCM.width(); ++i)
		for (int j = 0; j < GLCM.height(); ++j)
			sum_p += GLCM.xy(i, j);
}

void GLCMFeature::calculatePxpmy()
{
	// p_{x+y}(k) and p_{x-y}(k) are distributions over grey-level values: bucket k collects the pairs
	// whose levels I[x], I[y] sum, respectively differ, to k. Matrix row x stands for level I[x], and
	// under radiomics binning 'I' lists only the levels present in the ROI, so a row index is not a
	// level whenever a bin is empty. Both distributions span every k up to Ng, the highest level of
	// 'I', so Pxmy.size() == Ng, as in PyRadiomics. Ng is the highest level present under radiomics
	// binning and the bin count under MATLAB and IBSI binning, where 'I' is 1 .. bin count.
	int Ng = I.empty() ? 0 : (int)I.back();	// 'I' is sorted ascending

	Pxpy.assign (2 * Ng + 1, 0);	// k = 0 .. 2*Ng
	Pxmy.assign (Ng, 0);			// k = 0 .. Ng-1

	int n = (int)I.size();
	for (int x = 0; x < n; x++)
		for (int y = 0; y < n; y++)
		{
			// normalize with '/sum_p' per IBSI
			double p = P_matrix.yx (x,y) / sum_p;
			int xval = I[x],
				yval = I[y];
			Pxpy [xval + yval] += p;
			Pxmy [std::abs(xval - yval)] += p;
		}
}

void GLCMFeature::calculate_marginal_means()
{
	int n_levels = I.size();

	// P_matrix.yx(r, c) counts the pairs whose reference pixel has level I[r] and whose neighbour
	// has level I[c], so the reference marginal sums a row and the neighbour marginal a column.
	// The two means differ unless the matrix is symmetric.
	mean_x = mean_y = 0;
	for (int r = 0; r < n_levels; r++)
		for (int c = 0; c < n_levels; c++)
		{
			double p = P_matrix.yx(r, c) / sum_p;
			mean_x += p * I[r];
			mean_y += p * I[c];
		}
}

void GLCMFeature::push_noval (double softnan)
{
	fvals_ASM.push_back (softnan);
	fvals_acor.push_back (softnan);
	fvals_cluprom.push_back (softnan);
	fvals_clushade.push_back (softnan);
	fvals_clutend.push_back (softnan);
	fvals_contrast.push_back (softnan);
	fvals_correlation.push_back (softnan);
	fvals_diff_avg.push_back (softnan);
	fvals_diff_var.push_back (softnan);
	fvals_diff_entropy.push_back (softnan);
	fvals_dis.push_back (softnan);
	fvals_energy.push_back (softnan);
	fvals_entropy.push_back (softnan);
	fvals_homo.push_back (softnan);
	fvals_hom2.push_back (softnan);
	fvals_id.push_back (softnan);
	fvals_idn.push_back (softnan);
	fvals_IDM.push_back (softnan);
	fvals_idmn.push_back (softnan);
	fvals_meas_corr1.push_back (softnan);
	fvals_meas_corr2.push_back (softnan);
	fvals_iv.push_back (softnan);
	fvals_jave.push_back (softnan);
	fvals_je.push_back (softnan);
	fvals_jmax.push_back (softnan);
	fvals_jvar.push_back (softnan);
	fvals_sum_avg.push_back (softnan);
	fvals_sum_var.push_back (softnan);
	fvals_sum_entropy.push_back (softnan);
	fvals_variance.push_back (softnan);
	angle_has_pairs.push_back (false);
	noval = softnan;
}

/* Angular Second Moment
*
* The angular second-moment feature (ASM) f1 is a measure of homogeneity
* of the image. In a homogeneous image, there are very few dominant
* gray-tone transitions. Hence the P matrix for such an image will have
* fewer entries of large magnitude.
*/
double GLCMFeature::f_asm(const SimpleMatrix<double>& P)
{
	auto Ng = P.width();

	int i, j;
	double sum = 0;

	for (j = 0; j < Ng; ++j)
		for (i = 0; i < Ng; ++i)
			sum += (P.xy(i, j) / sum_p) * (P.xy(i, j) / sum_p);

	return sum;
}

/* Contrast
*
* The contrast feature is a difference moment of the P matrix and is a
* measure of the contrast or the amount of local variations present in an
* image.
*/
double GLCMFeature::f_contrast(const SimpleMatrix<double>& P)
{
	auto Ng = P.width();

	double sum = 0;

	for (int i = 0; i < Ng; i++)
	{
		double ival = I[i];
		for (int j = 0; j < Ng; j++)
		{
			double jval = I[j];
			double d = ival - jval;
			sum += P.yx(i,j) * d * d;
		}
	}

	return sum / sum_p;
}

/* Correlation
*
* This correlation feature is a measure of gray-tone linear-dependencies
* in the image.
*
* Returns marginal totals 'px' and their mean 'meanx'
*/
double GLCMFeature::f_corr(double softnan)
{
	auto Ng = P_matrix.width();

	// radiomics
	double mr = 0;
	for (int c = 0; c < Ng; c++)
		for (int r = 0; r < Ng; r++)
			mr += P_matrix.yx(r, c) * double(I[r]);
	
	mr /= sum_p;

	double mc = 0;
	for (int c = 0; c < Ng; c++)
		for (int r = 0; r < Ng; r++)
			mc += P_matrix.yx(r, c) * double(I[c]);
	
	mc /= sum_p;

	double s2r = 0;
	for (int c = 0; c < Ng; c++)
		for (int r = 0; r < Ng; r++)
		{
			double dr = double(I[r]) - mr;
			s2r += P_matrix.yx(r, c) / sum_p * dr * dr;
		}
	double sr = sqrt(s2r);

	double s2c = 0;
	for (int c = 0; c < Ng; c++)
		for (int r = 0; r < Ng; r++)
		{
			double dc = double(I[c]) - mc;
			s2c += P_matrix.yx(r, c) / sum_p * dc * dc;
		}
	double sc = sqrt(s2c);

	double tmp1 = 0;
	for (int c = 0; c < Ng; c++)
		for (int r = 0; r < Ng; r++)
			tmp1 += (double(I[r]) - mr) * (double(I[c]) - mc) * P_matrix.yx(r, c) / sum_p;
	// Correlation is undefined when a grey-tone marginal has zero variance (a single grey
	// level), i.e. sr*sc == 0 -> 0/0 -> NaN. Return the soft-NAN sentinel instead. (This can
	// happen on tiny/uniform ROIs once out-of-ROI background pixels are correctly excluded.)
	double denom = sr * sc;
	if (!(denom > 0.0))
		return softnan;

	double cor = tmp1 / denom;

	return cor;
}

// Variance aka 'Sum of Squares' aka IBSI 'Joint Variance'
double GLCMFeature::f_var(const SimpleMatrix<double>& P)
{
	auto Ng = P.width();

	double mean = 0, var = 0;

	/*- Corrected by James Darrell McCauley, 16 Aug 1991
	*  calculates the mean intensity level instead of the mean of
	*  cooccurrence matrix elements
	*/
	for (int r = 0; r < Ng; r++)
	{
		double sum_x = 0;
		for (int c = 0; c < Ng; c++)
			sum_x += P.yx (r,c);
		mean += sum_x * I[r];
	}

	mean /= sum_p;

	for (int r = 0; r < Ng; r++)
	{
		double rval = I[r];
		double d = rval - mean;
		for (int c = 0; c < Ng; c++)
			var += d * d * P.yx (r,c);
	}

	return var / sum_p;
}

/* Inverse Difference Moment */
double GLCMFeature::f_idm()
{
	double idm = 0;

	// k is the grey-level difference (see calculatePxpmy)
	for (size_t k = 0; k < Pxmy.size(); ++k) {
		idm += Pxmy[k] / (1.0 + double(k) * double(k));
	}

	return idm;
}

/* Sum Average */
double GLCMFeature::f_savg()
{
	// \textit{sum average} = \sum^{2N_g}_{k=2}{p_{x+y}(k)k}

	double f = 0;
	auto n = Pxpy.size();

	for (int k = 0; k < n; k++)
		f += double(k) * Pxpy [k];

	return f;
}

/* Sum Entropy */
double GLCMFeature::f_sentropy()
{
	double f = 0;
	auto n = Pxpy.size();

	for (int k = 0; k < n; k++) 
	{
		double p = Pxpy[k];
		f += p * fast_log10(p + EPSILON) / LOG10_2;
	}

	return -f;
}

/* Entropy */
double GLCMFeature::f_entropy(const SimpleMatrix<double>& P)
{
	auto Ng = P.width();

	int i, j;
	double entropy = 0;

	for (j = 0; j < Ng; j++)
		for (i = 0; i < Ng; i++)
		{
			// FIX: normalize by sum_p (joint probability), matching f_GLCM_JE. Was summing the
			// UNNORMALIZED co-occurrence counts -> negative "entropy" (e.g. -60.7 on the IBSI phantom).
			double p = P.xy(i, j) / sum_p;
			entropy += p * fast_log10(p + EPSILON) / LOG10_2;
		}

	return -entropy;
}

/* Difference Variance */
double GLCMFeature::f_dvar()
{
	// difference variance = \sum^{N_g-1}_{k=0} (k - DA)^2 p_{x-y}(k), k the grey-level difference
	double diffAvg = f_difference_avg ();
	double var = 0;

	for (size_t k = 0; k < Pxmy.size(); k++)
	{
		double d = double(k) - diffAvg;
		var += d * d * Pxmy[k];
	}

	return var;
}

/* Difference Entropy */
double GLCMFeature::f_dentropy()
{
	double sum = 0;

	// every grey-level difference k = 0 .. Ng-1 (see calculatePxpmy)
	for (size_t k = 0; k < Pxmy.size(); ++k) {
		if (Pxmy[k] == 0) continue; // avoid NaN from log2 (note that Pxmy will never be negative)
		sum += Pxmy[k] * fast_log10(Pxmy[k] + EPSILON) / LOG10_2;
	}

	return -sum;
}

double GLCMFeature::f_difference_avg()
{
	double f = 0;
	auto n = Pxmy.size();

	for (int k = 0; k < n; k++)
		f += double(k) * Pxmy[k];

	return f;
}

void GLCMFeature::calcH(const SimpleMatrix<double>& P, std::vector<double>& px, std::vector<double>& py)
{
	auto Ng = P.width();

	hx = hy = hxy = hxy1 = hxy2 = 0;

	for (int j = 0; j < Ng; j++)
		for (int i = 0; i < Ng; i++)
		{
			auto p = P.xy(i, j) / sum_p;
			px[i] += p;
			py[j] += p;
		}

	for (int j = 0; j < Ng; j++)
	{
		auto pyj = py[j];

		for (int i = 0; i < Ng; i++)
		{
			auto p = P.xy(i, j) / sum_p,
				pxi = px[i];
			double log_pp;
			if (pxi == 0 || pyj == 0) {
				log_pp = 0;
			}
			else {
				log_pp = fast_log10(pxi * pyj + EPSILON) / LOG10_2 /*avoid /LOG10_2 */;
			}

			hxy1 += p * log_pp;
			hxy2 += pxi * pyj * log_pp;
			if (p > 0)
				hxy += p * fast_log10(p + EPSILON) / LOG10_2 /*avoid /LOG10_2 */;
		}
	}

	/* Calculate entropies of px and py */
	for (int i = 0; i < Ng; ++i)
	{
		if (px[i] > 0)
			hx += px[i] * fast_log10(px[i] + EPSILON) / LOG10_2 /*avoid /LOG10_2 */;


		if (py[i] > 0)
			hy += py[i] * fast_log10(py[i] + EPSILON) / LOG10_2 /*avoid /LOG10_2 */;
	}
}

double GLCMFeature::f_info_meas_corr1 (const SimpleMatrix<double>& P, double softnan)
{
	// IMC1 = (HXY - HXY1) / max(HX, HY), HX and HY the entropies of the two marginals

	auto Ng = P.width();

	double HX = 0, HY = 0, HXY = 0, HXY1 = 0;

	std::vector<double> px, py;
	px.resize (Ng);
	py.resize (Ng);
	std::fill(px.begin(), px.end(), 0);
	std::fill(py.begin(), py.end(), 0);

	for (int i = 0; i < Ng; ++i) {
		for (int j = 0; j < Ng; ++j) {
			px[i] += P.xy(i, j) / sum_p;
			py[j] += P.xy(i, j) / sum_p;
		}
	}

	for (int i = 0; i < Ng; ++i) {
		for (int j = 0; j < Ng; ++j) {
			HXY += P.xy(i, j) / sum_p * fast_log10(P.xy(i, j) / sum_p + EPSILON) / LOG10_2;
			HXY1 += P.xy(i, j) / sum_p * fast_log10(px[i] * py[j] + EPSILON) / LOG10_2;
		}
	}

	for (int i = 0; i < Ng; ++i) {
		HX += px[i] * fast_log10(px[i] + EPSILON) / LOG10_2;
		HY += py[i] * fast_log10(py[i] + EPSILON) / LOG10_2;
	}

	// The sums above are the negated entropies, so the larger entropy is the smaller sum.
	// Undefined when both marginals are a single level (0/0 -> NaN), as on a tiny or uniform ROI.
	double r = (HXY - HXY1) / std::min (HX, HY);
	if (!std::isfinite(r))
		return softnan;
	return r;
}

double GLCMFeature::f_info_meas_corr2(const SimpleMatrix<double>& P)
{
	auto Ng = P.width();

	double HX = 0, HXY = 0, HXY2 = 0;

	std::vector<double> px, py;
	px.resize (Ng);
	py.resize (Ng);
	std::fill(px.begin(), px.end(), 0);
	std::fill(py.begin(), py.end(), 0);

	for (int i = 0; i < Ng; ++i) {
		for (int j = 0; j < Ng; ++j) {
			px[i] += P.xy(i, j) / sum_p;
			py[j] += P.xy(i, j) / sum_p;
		}
	}

	for (int i = 0; i < Ng; ++i) {
		for (int j = 0; j < Ng; ++j) {
			HXY += P.xy(i, j) / sum_p * fast_log10(P.xy(i, j) / sum_p + EPSILON) / LOG10_2;

			HXY2 += px[i] * py[j] * fast_log10(px[i] * py[j] + EPSILON) / LOG10_2;
		}
	}

	return sqrt(fabs(1 - exp(-2 * (-HXY2 + HXY))));
}

double GLCMFeature::f_energy(const SimpleMatrix<double>& P)
{
	auto Ng = P.width();

	int n_levels = I.size();

	double energy = 0.0;

	for (int x = 0; x < Ng; x++)
		for (int y = 0; y < Ng; y++)
		{
			auto p = P.xy(x, y) / sum_p;
			energy += p * p;
		}

	return energy;
}

double GLCMFeature::f_homogeneity()
{
	int Ng = I.size();

	double homogeneity = 0.0;

	// |i-j| is the distance between the grey levels I[r], I[c], not between the matrix rows
	for (int r = 0; r < Ng; r++)
		for (int c = 0; c < Ng; c++)
			homogeneity += P_matrix.yx(r,c) / sum_p / (1.0 + std::fabs(double(I[r]) - double(I[c])));

	return homogeneity;
}

double GLCMFeature::f_GLCM_ACOR(const SimpleMatrix<double>& P)
{
	auto Ng = P.width();

	// autocorrelation = \sum^{N_g}_{i=1} sum^{N_g}_{j=1} p(i,j) i j

	double f = 0;

	for (int x = 0; x < Ng; x++)
	{
		double xval = (double) I[x];
		for (int y = 0; y < Ng; y++)
		{
			double yval = (double) I[y];
			f += P.xy(x, y) * xval * yval;
		}
	}
	f = f / sum_p;
	return f;
}

// The cluster features centre i + j on mu_x + mu_y (calculate_marginal_means())
double GLCMFeature::f_GLCM_CLUPROM()
{
	int n_levels = I.size();

	// cluster prominence = \sum^{N_g}_{i=1} \sum^{N_g}_{j=1} (i + j - \mu_x - \mu_y) ^4 P(i,j)

	double f = 0;

	for (int r = 0; r < n_levels; r++)
	{
		double rval = I[r];
		for (int c = 0; c < n_levels; c++)
		{
			double cval = I[c];
			double m = rval + cval - mean_x - mean_y;
			f += m * m * m * m * P_matrix.yx(r,c) / sum_p;
		}
	}

	return f;
}

double GLCMFeature::f_GLCM_CLUSHADE()
{
	int n_levels = I.size();

	// cluster shade = \sum^{N_g}_{i=1} \sum^{N_g}_{j=1} (i + j - \mu_x - \mu_y) ^3 p(i,j)

	double f = 0;

	for (int r = 0; r < n_levels; r++)
	{
		double rval = I[r];
		for (int c = 0; c < n_levels; c++)
		{
			double cval = I[c];
			double m = rval + cval - mean_x - mean_y;
			f += m * m * m * P_matrix.yx(r, c) / sum_p;
		}
	}

	return f;
}

double GLCMFeature::f_GLCM_CLUTEND()
{
	int n_levels = I.size();

	double f = 0;

	//
	//	if (theEnvironment.ibsi_compliance)
	//		// According to IBSI, feature "cluster tendency" is equivalent to "sum variance"
	//		f = f_svar(P_matrix, NovalOptions.noval(), this->Pxpy);
	//	else
	
		// Calculate it the radiomics way: cluster tendency = \sum^{N_g}_{i=1} \sum^{N_g}_{j=1} (i + j - \mu_x - \mu_y) ^2 p(i,j)
		for (int x = 0; x < n_levels; x++)
		{
			double xval = I[x];
			for (int y = 0; y < n_levels; y++)
			{
				double yval = I[y];
				double m = xval + yval - mean_x - mean_y;
				f += m * m * P_matrix.xy(x, y) / sum_p ;
			}
		}

	return f;
}

double GLCMFeature::f_GLCM_DIS(const SimpleMatrix<double>& P_matrix)
{
	int n_levels = I.size();

	// dissimilarity = \sum^{N_g}_{i=1} \sum^{N_g}_{j=1} |i-j| p(i,j)

	double f = 0;

	// i, j are the grey levels I[x], I[y]
	for (int x = 0; x < n_levels; x++)
		for (int y = 0; y < n_levels; y++)
			f += std::fabs(double(I[x]) - double(I[y])) * P_matrix.xy(x, y) / sum_p;

	return f;
}

double GLCMFeature::f_GLCM_HOM2(const SimpleMatrix<double>& P_matrix)
{
	int n_levels = I.size();

	// homogeneity2 = \sum^{N_g}_{i=1} \sum^{N_g}_{j=1} \frac {p(i,j)} {1+|i-j|^2}

	double hom2 = 0.0;

	// p(i,j) is the joint probability (count / sum_p); i, j are the grey levels I[x], I[y]
	for (int x = 0; x < n_levels; x++)
		for (int y = 0; y < n_levels; y++)
		{
			double d = double(I[x]) - double(I[y]);
			hom2 += (P_matrix.xy(x, y) / sum_p) / (1.0 + d * d);
		}

	return hom2;
}

double GLCMFeature::f_GLCM_IDMN()
{
	// IDMN = \sum^{N_g-1}_{k=0} \frac {p_{x-y}(k)} {1+\frac{k^2}{N_g^2}}
	//		where N_g = Pxmy.size(), the highest level of 'I' (see calculatePxpmy)

	double f = 0;

	double Ng = double(Pxmy.size()),
		Ng2 = Ng * Ng;
	for (size_t k = 0; k < Pxmy.size(); k++)
		f += Pxmy[k] / (1.0 + (double(k) * double(k)) / Ng2);

	return f;
}

double GLCMFeature::f_GLCM_ID()
{
	// inverse difference = \sum^{N_g-1}_{k=0} \frac {p_{x-y}(k)} {1+k}

	double f = 0;

	for (size_t k = 0; k < Pxmy.size(); k++)
		f += Pxmy[k] / (1.0 + double(k));

	return f;
}

double GLCMFeature::f_GLCM_IDN()
{
	// inverse difference normalized = \sum^{N_g-1}_{k=0} \frac {p_{x-y}(k)} {1+\frac{k}{N_g}}
	//		where N_g = Pxmy.size(), the highest level of 'I' (see calculatePxpmy)

	double Ng = double(Pxmy.size());

	double f = 0;

	for (size_t k = 0; k < Pxmy.size(); k++)
		f += Pxmy[k] / (1.0 + double(k) / Ng);

	return f;
}

double GLCMFeature::f_GLCM_IV ()
{
	// inverse variance = \sum^{N_g-1}_{k=1} \frac {p_{x-y}(k)} {k^2}

	double f = 0;
	auto n = Pxmy.size();

	for (int k = 1; k < n; k++)
	{
		double kval = double(k);
		f += Pxmy[k] / (kval * kval);
	}

	return f;
}

double GLCMFeature::f_GLCM_JAVE()
{
	// joint average = \mu_x = \sum^{N_g}_{i=1} \sum^{N_g}_{j=1} p(i,j) i

	auto Ng = I.size();
	double f = 0;

	for (int i = 0; i < Ng; i++)
	{
		double ival = I[i];
		for (int j = 0; j < Ng; j++)
			f += P_matrix.yx(i, j) * ival;
	}
	return f / sum_p;
}

double GLCMFeature::f_GLCM_JE(const SimpleMatrix<double>& P)
{
	int Ng = I.size();

	// jointentropy = - \sum^{N_g}_{i=1} sum^{N_g}_{j=1} p(i,j) \log_2 ( p(i,j) + \epsilon )

	double f = 0.0;

	for (int x = 0; x < Ng; x++)
		for (int y = 0; y < Ng; y++)
		{
			double p = P_matrix.xy(x, y) / sum_p;
			f += p * fast_log10(p + EPSILON) / LOG10_2;
		}

	return -f;
}

double GLCMFeature::f_GLCM_JMAX(const SimpleMatrix<double>& P_matrix)
{
	int n_levels = I.size();

	// maximum probability = \max p(i,j)

	double max_p = -1;	// never-probability

	for (int x = 0; x < n_levels; x++)
		for (int y = 0; y < n_levels; y++)
		{
			double p = P_matrix.xy(x, y) / sum_p;
			max_p = std::max(max_p, p);
		}

	return max_p;
}