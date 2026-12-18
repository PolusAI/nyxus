#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "image_matrix.h"
#include "image_cube.h"

struct AngleShift
{
	int dz, dy, dx;
};

class TextureFeature
{
public:

	TextureFeature() {}

	static inline int cast_to_range(PixIntens orig_I, PixIntens min_orig_I, PixIntens max_orig_I, int min_target_I, int max_target_I)
	{
		int target_I = (int)(double(orig_I - min_orig_I) / double(max_orig_I - min_orig_I) * double(max_target_I - min_target_I) + min_target_I);
		return target_I;
	}

	void bin_intensities (pixData& S, const pixData& I, PixIntens min_I_inten, PixIntens max_I_inten, int greybin_info)
	{
		if (radiomics_grey_binning(greybin_info))
		{
			// radiomics binning
			auto n = I.size();
			for (size_t i = 0; i < n; i++)
				S[i] = to_grayscale_radiomix (I[i], min_I_inten, max_I_inten, std::abs(greybin_info));
			return;
		}
		if (matlab_grey_binning(greybin_info))
		{
			// matlab binning
			auto n = I.size();
			int n_matlab_levels = greybin_info;

			prep_bin_array_matlab (max_I_inten, n_matlab_levels);
			for (size_t i = 0; i < n; i++)
				S[i] = bin_array_matlab (I[i]);
		}
		else
		{
			// no binning (IBSI)
			auto n = I.size();
			for (size_t i = 0; i < n; i++)
				S[i] = I[i];
		}
	}

	void bin_intensities_3d (SimpleCube<PixIntens> & S, const SimpleCube<PixIntens> & I, PixIntens min_I_inten, PixIntens max_I_inten, int greybin_info)
	{
		if (radiomics_grey_binning(greybin_info))
		{
			// radiomics binning
			auto n = I.size();
			for (size_t i = 0; i < n; i++)
				S[i] = to_grayscale_radiomix(I[i], min_I_inten, max_I_inten, std::abs(greybin_info));
		}
		else 
			if (matlab_grey_binning(greybin_info))
			{
				// matlab binning
				auto n = I.size();
				int n_matlab_levels = greybin_info;
				prep_bin_array_matlab(max_I_inten, n_matlab_levels);
				for (size_t i = 0; i < n; i++)
					S[i] = bin_array_matlab(I[i]);
			}
			else
			{
				// no binning (IBSI)
				S.assign (I.begin(), I.end());
			}
	}

	// The grey levels of the 2D ROI 'r' in 'D', a matrix of the shape of r.aux_image_matrix, binned by
	// 'greybin_info'. Without 'zeros_as_data' ROI membership is the intensity: D is bin_intensities() of
	// r.aux_image_matrix, where a ROI pixel of intensity 0 reads 0 like the off-mask cells of the
	// bounding box and is background with them. With 'zeros_as_data' membership is the mask, as in
	// PyRadiomics and MIRP: every ROI pixel, intensity 0 included, takes its bin_roi_voxel() level
	// 1..n, and only the off-mask cells keep level 0. The pixels come from the ROI's in-RAM cloud, or
	// from its disk-backed one when the ROI is processed out of core.
	template <class Roi>
	void bin_roi_matrix (pixData& D, Roi& r, int greybin_info, bool zeros_as_data)
	{
		if (! zeros_as_data)
		{
			bin_intensities (D, r.aux_image_matrix.ReadablePixels(), r.aux_min, r.aux_max, greybin_info);
			return;
		}

		require_level_for_background (greybin_info);

		std::fill (D.begin(), D.end(), 0);
		auto xmin = r.aabb.get_xmin(),
			ymin = r.aabb.get_ymin();
		if (! r.raw_pixels.empty())
			for (const auto& p : r.raw_pixels)
				D.yx (p.y - ymin, p.x - xmin) = bin_roi_voxel (p.inten, r.aux_min, r.aux_max, greybin_info);
		else
			for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)
			{
				auto p = r.raw_pixels_NT.get_at (i);
				D.yx (p.y - ymin, p.x - xmin) = bin_roi_voxel (p.inten, r.aux_min, r.aux_max, greybin_info);
			}
	}

	// Reading membership from the mask (the roi_zeros_as_data setting) leaves level 0 to the off-mask
	// cells, so it needs a binning whose ROI levels start at 1: PyRadiomics-style or MATLAB-style.
	// Raw levels keep a ROI pixel of intensity 0 at level 0, where it would be read as background.
	static void require_level_for_background (int greybin_info)
	{
		if (ibsi_grey_binning (greybin_info))
			throw std::invalid_argument ("roi_zeros_as_data needs PyRadiomics-style (negative) or MATLAB-style (positive) grey binning: with raw grey levels (a grey depth of 0, or IBSI mode) a ROI pixel of intensity 0 keeps level 0, the level of the background");
	}

	static PixIntens bin_pixel (PixIntens x, PixIntens min_I_inten, PixIntens max_I_inten, int greybin_info)
	{
		if (radiomics_grey_binning(greybin_info))
		{
			// radiomics binning
			auto y = to_grayscale_radiomix (x, min_I_inten, max_I_inten, std::abs(greybin_info));
			return y;
		}
		else
		if (matlab_grey_binning(greybin_info))
		{
			// matlab binning
			int n_matlab_levels = greybin_info;
			auto y = bin_pixel_matlab(x, max_I_inten, n_matlab_levels); //to_grayscale_matlab (x, n_matlab_levels);
			return y;
		}
		else
		{
			// no binning (IBSI)
			return x;
		}
	}

	// The grey level of a ROI voxel of intensity 'x', the ROI spanning [min_I_inten, max_I_inten], under
	// 'greybin_info'. Unlike bin_pixel(), it is never handed a background cell, so it has no use for
	// intensity 0 as a background marker: PyRadiomics-style binning puts every ROI voxel, one at
	// intensity 0 included, in bin 1..n, and MATLAB-style binning in level 1..n. Level 0 is therefore
	// free to mark the cells of a bounding box that are not the ROI's. With no binning the level is
	// the raw intensity, so a ROI voxel of intensity 0 keeps level 0 there.
	static PixIntens bin_roi_voxel (PixIntens x, PixIntens min_I_inten, PixIntens max_I_inten, int greybin_info)
	{
		if (radiomics_grey_binning(greybin_info))
			return fixed_bin_number (x, min_I_inten, max_I_inten, std::abs(greybin_info));
		if (matlab_grey_binning(greybin_info))
			return bin_pixel_matlab (x, max_I_inten, greybin_info);
		return x;
	}

	// NGLDM's grey level of intensity 'x' of a ROI spanning [min_I_inten, max_I_inten]. The sign of
	// 'greybin_info' selects the kind of scheme as it does for bin_pixel(), 0 keeping the raw level and
	// a negative value taking abs() PyRadiomics bins over [min, max]; IBSI keeps the raw level. A
	// positive value n is NGLDM's own scheme, not bin_pixel()'s MATLAB one: Nyxus::to_grayscale()
	// truncates n x / max, so [0, max] maps onto the n + 1 levels 0..n, where bin_pixel() gives 1..n.
	static PixIntens ngldm_grey_level (PixIntens x, PixIntens min_I_inten, PixIntens max_I_inten, int greybin_info, bool ibsi)
	{
		if (ibsi || ibsi_grey_binning(greybin_info))
			return x;
		if (radiomics_grey_binning(greybin_info))
			return to_grayscale_radiomix (x, min_I_inten, max_I_inten, std::abs(greybin_info));
		return Nyxus::to_grayscale (x, 0, max_I_inten, greybin_info);
	}

	// ngldm_grey_level() of a voxel known to be the ROI's, which 3D NGLDM reads off the voxel cloud:
	// PyRadiomics-style binning puts it in bin 1..n as bin_roi_voxel() does, intensity 0 included.
	// NGLDM's own positive scheme and the raw levels are ngldm_grey_level()'s.
	static PixIntens ngldm_roi_grey_level (PixIntens x, PixIntens min_I_inten, PixIntens max_I_inten, int greybin_info, bool ibsi)
	{
		if (! ibsi && radiomics_grey_binning(greybin_info))
			return fixed_bin_number (x, min_I_inten, max_I_inten, std::abs(greybin_info));
		return ngldm_grey_level (x, min_I_inten, max_I_inten, greybin_info, ibsi);
	}

	static inline bool matlab_grey_binning (int greybinning_info) { return greybinning_info > 0; }
	static inline bool radiomics_grey_binning (int greybinning_info) { return greybinning_info < 0; }
	static inline bool ibsi_grey_binning (int greybinning_info) { return greybinning_info == 0; }

	// IBSI's fixed bin number of a level 'x' in [min__, max__]: floor(n (x - min) / (max - min)) + 1,
	// 1-based. The product is taken before the division so that a level on a bin edge -- n (x - min) a
	// multiple of (max - min), exact in double for integer levels -- lands in the bin above it, as it
	// does in PyRadiomics and MIRP. A ROI of one intensity has a range of zero width, which is one bin.
	static inline PixIntens fixed_bin_number (PixIntens x, PixIntens min__, PixIntens max__, int binCount)
	{
		if (max__ <= min__)
			return 1;
		PixIntens y = (PixIntens) (std::floor (double(binCount) * double(x - min__) / double(max__ - min__)) + 1);
		if (y > binCount)
			y = binCount;	// the last bin is +1 unit wider
		return y;
	}

	// fixed_bin_number() of a cell of a matrix whose background is intensity 0, which stays 0. A ROI
	// pixel of intensity 0 is indistinguishable from that background here and stays 0 too; the 3D
	// families bin their ROI voxels through bin_roi_voxel() instead.
	static inline PixIntens to_grayscale_radiomix (PixIntens x, PixIntens min__, PixIntens max__, int binCount)
	{
		return x ? fixed_bin_number (x, min__, max__, binCount) : 0;
	}

	// 'afv' is angled feature values
	double calc_ave (const std::vector<double>& afv)
	{
		if (afv.empty())
			return 0;

		double n = static_cast<double> (afv.size()),
			ave = std::reduce(afv.begin(), afv.end()) / n;

		return ave;
	}

	// The mean of the angled values 'afv' over the directions that have pairs, 'populated[i]' telling
	// whether direction i has any. A direction with no pairs has no matrix to take a feature of, so
	// IBSI, MIRP and PyRadiomics leave it out of the average. 'noval' when no direction has pairs.
	// A direction past the end of 'populated' has no flag saying it has pairs, so it counts as having
	// none: values recorded without their flags never reach the average.
	double calc_ave_populated (const std::vector<double>& afv, const std::vector<bool>& populated, double noval)
	{
		if (afv.empty())
			return noval;	// no direction at all, so none has pairs
		if (populated.size() == afv.size() && std::find (populated.begin(), populated.end(), false) == populated.end())
			return calc_ave (afv);

		std::vector<double> kept;
		for (size_t i = 0; i < afv.size() && i < populated.size(); i++)
			if (populated[i])
				kept.push_back (afv[i]);

		return kept.empty() ? noval : calc_ave (kept);
	}

private:

	// Matlab binning 
	unsigned int cached_n_levels;	// initialized in prep_grayscale_binning(), referenced in to_grayscale_2024_v2()
	double slope = 0.;
	double intercept = 0.;
	inline void prep_bin_array_matlab (unsigned int max_i, unsigned int target_n_levels)
	{
		cached_n_levels = target_n_levels;

		double min_i = 0.;
		slope = double(target_n_levels) / (double(max_i) - min_i);
		intercept = 1. - slope * min_i;
	}

	//
	//!!! Need to route it via scale_pixel_matlab_imp (unsigned int x, double slope_, double intercept_, int n_levels)
	//
	inline PixIntens bin_array_matlab (PixIntens i)
	{
		// 0 is trivially 1
		if (i == 0)
			return 1;

		// scale
		double scaled_real_i = std::floor(slope * double(i) + intercept);
		PixIntens scaled_i = (PixIntens) scaled_real_i;

		// clip values outside the range
		if (scaled_i > cached_n_levels)
			scaled_i = cached_n_levels;
		if (scaled_i < 1)
			scaled_i = 1;

		return scaled_i;
	}

	static inline unsigned int scale_pixel_matlab_imp (unsigned int x, double slope_, double intercept_, int n_levels)
	{
		// 0 is trivially 1
		if (x == 0)
			return 1;

		// scale
		double scaled_real_i = std::floor(slope_ * double(x) + intercept_);
		unsigned int scaled_i = (unsigned int)scaled_real_i;

		// clip values outside the range
		if (scaled_i > (PixIntens) n_levels)
			scaled_i = n_levels;
		if (scaled_i < 1)
			scaled_i = 1;

		return scaled_i;
	}

	static inline PixIntens bin_pixel_matlab(PixIntens x, PixIntens max_i, int greybin_info)
	{
		auto target_n_levels = greybin_info;
		double min_i = 0.;
		double slope = double(target_n_levels) / (double(max_i) - min_i);
		double intercept = 1. - slope * min_i;
		auto y = scale_pixel_matlab_imp(x, slope, intercept, target_n_levels);
		return y;
	}
};