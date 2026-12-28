#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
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
	// 'greybin_info'. Without 'zeros_as_data' ROI membership is the intensity, as in CellProfiler: D is
	// bin_intensities() of r.aux_image_matrix with every cell of intensity 0 at level 0, so a ROI pixel
	// of intensity 0 is background like the off-mask cells of the bounding box and the mask holes.
	// MATLAB-style binning would put intensity 0 at level 1, so those cells are set back to 0 here.
	// With 'zeros_as_data' membership is the mask, as in PyRadiomics and MIRP: every ROI pixel,
	// intensity 0 included, takes its bin_roi_voxel() level 1..n, and only the off-mask cells keep
	// level 0. The pixels come from the ROI's in-RAM cloud, or from its disk-backed one when the ROI is
	// processed out of core.
	template <class Roi>
	void bin_roi_matrix (pixData& D, Roi& r, int greybin_info, bool zeros_as_data)
	{
		bin_roi_matrix (D, r, greybin_info, zeros_as_data, binning_minimum (r, greybin_info, zeros_as_data));
	}

	// The same for a caller that bins one ROI more than once: 'min_inten' is its binning_minimum(), whose
	// scan reads the pixel cloud, from disk when the ROI is processed out of core
	template <class Roi>
	void bin_roi_matrix (pixData& D, Roi& r, int greybin_info, bool zeros_as_data, PixIntens min_inten)
	{
		if (! zeros_as_data)
		{
			const pixData& I = r.aux_image_matrix.ReadablePixels();
			bin_intensities (D, I, min_inten, r.aux_max, greybin_info);
			if (matlab_grey_binning (greybin_info))
				for (size_t i = 0, n = I.size(); i < n; i++)
					if (I[i] == 0)
						D[i] = 0;
			return;
		}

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

	// The lowest intensity of the 2D ROI 'r' that is not background. Without 'zeros_as_data' a ROI pixel
	// of intensity 0 is background, as bin_roi_matrix() bins it, so this is the lowest nonzero
	// intensity, read from the ROI's in-RAM cloud or, when the ROI is processed out of core, from its
	// disk-backed one; a ROI of intensity 0 alone gives 0. With 'zeros_as_data' it is the ROI's minimum.
	template <class Roi>
	static PixIntens lowest_roi_intensity (const Roi& r, bool zeros_as_data)
	{
		if (zeros_as_data || r.aux_min != 0)
			return r.aux_min;
		PixIntens lowest = r.aux_max;
		auto take = [&lowest] (PixIntens x) { if (x != 0 && x < lowest) lowest = x; };
		if (! r.raw_pixels.empty())
		{
			for (const auto& p : r.raw_pixels)
				take (p.inten);
		}
		else
			for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)
				take (r.raw_pixels_NT.get_at (i).inten);
		return lowest;
	}

	// Whether the 2D ROI 'r' has one intensity, the case 2D GLCM reports as the substitute:
	// its lowest_roi_intensity() is its maximum, so by default a ROI of one intensity with pixels of
	// intensity 0 is the ROI without them. The scan stops at the first pixel of another intensity.
	template <class Roi>
	static bool constant_roi (const Roi& r, bool zeros_as_data)
	{
		if (r.aux_min == r.aux_max)
			return true;
		if (zeros_as_data || r.aux_min != 0)
			return false;
		auto other_level = [&r] (PixIntens x) { return x != 0 && x != r.aux_max; };
		if (! r.raw_pixels.empty())
		{
			for (const auto& p : r.raw_pixels)
				if (other_level (p.inten))
					return false;
		}
		else
			for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)
				if (other_level (r.raw_pixels_NT.get_at (i).inten))
					return false;
		return true;
	}

	// The minimum of the range over which PyRadiomics-style binning spreads the 2D ROI 'r': its lowest
	// intensity, except that a constant_roi() whose pixels of intensity 0 are background has the
	// zero-width range of the ROI without them, which is level 1. The other binnings read no minimum, so
	// they skip the scan.
	template <class Roi>
	static PixIntens binning_minimum (const Roi& r, int greybin_info, bool zeros_as_data)
	{
		return radiomics_grey_binning (greybin_info) && constant_roi (r, zeros_as_data) ? r.aux_max : r.aux_min;
	}

	// The grey levels heading the rows of a texture matrix with no binning, ascending, for a ROI whose
	// lowest and highest nonzero levels are 'lowest' and 'highest': every level 1..highest, a level no
	// pixel has keeping its empty row, as in IBSI. A constant ROI has the one row of its level instead.
	// The rows below it would be empty, adding nothing to any feature, and there would be as many of them
	// as its intensity, each as wide as the matrix: for GLSZM, whose one zone is the whole ROI, that is
	// intensity times ROI size. Empty when highest is 0, a ROI with no grey level.
	static std::vector<PixIntens> unbinned_grey_levels (PixIntens lowest, PixIntens highest)
	{
		std::vector<PixIntens> levels;
		if (highest == 0)
			return levels;
		if (lowest == highest)
		{
			levels.push_back (highest);
			return levels;
		}
		levels.resize (highest);
		std::iota (levels.begin(), levels.end(), PixIntens(1));
		return levels;
	}

	// unbinned_grey_levels() of the ROI held in 'D', its matrix or cube of levels with the background at 0
	template <class Levels>
	static std::vector<PixIntens> unbinned_grey_levels (const Levels& D)
	{
		PixIntens lowest = 0, highest = 0;
		for (PixIntens x : D)
		{
			if (x == 0)
				continue;
			if (lowest == 0 || x < lowest)
				lowest = x;
			if (x > highest)
				highest = x;
		}
		return unbinned_grey_levels (lowest, highest);
	}

	// The row of grey level 'level' in a texture matrix whose rows are headed by 'levels', ascending
	static int grey_level_row (const std::vector<PixIntens>& levels, PixIntens level)
	{
		return (int) (std::lower_bound (levels.begin(), levels.end(), level) - levels.begin());
	}

	// The value a scan writes over the cells it has visited in a matrix or cube of the grey levels
	// 'levels', ascending: the largest PixIntens, or the one below it when that is itself a level. It is
	// one only in an unbinned ROI of that intensity alone, whose single row leaves the value below it free:
	// any other ROI reaching it would need a matrix row for each of the 2^32 - 1 levels.
	static PixIntens visited_mark (const std::vector<PixIntens>& levels)
	{
		constexpr PixIntens top = (std::numeric_limits<PixIntens>::max)();
		return ! levels.empty() && levels.back() == top ? top - 1 : top;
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