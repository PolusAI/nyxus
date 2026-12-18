#include <algorithm>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <unordered_set>
#include "ngtdm.h"
#include "ngtdm_formulas.h"
#include "image_matrix_nontriv.h"
#include "../environment.h"

using namespace Nyxus;

int NGTDMFeature::n_levels = 0;

NGTDMFeature::NGTDMFeature(): FeatureMethod("NGTDMFeature")
{
	provide_features (NGTDMFeature::featureset);
}

void NGTDMFeature::clear_buffers()
{
	bad_roi_data = false;
	Ng = 0;
	Ngp = 0;
	Nvp = 0;
	Nd = 0; 
	Nz = 0; 
	Nvc = 0; 
	P.clear();
	S.clear();
	N.clear();
	I.clear();
}

void NGTDMFeature::calculate (LR& r, const Fsettings& s)
{
	// Clear variables
	clear_buffers();

	ImageMatrix M;
	M.allocate(r.aux_image_matrix.width, r.aux_image_matrix.height);
	pixData& D = M.WriteablePixels();
	auto& imR = r.aux_image_matrix.ReadablePixels();

	// bin intensities		
	auto greyInfo = STNGS_NGREYS(s); // former theEnvironment.get_coarse_gray_depth()
	auto greyInfo_localFeature = NGTDMFeature::n_levels;
	if (greyInfo_localFeature != 0 && greyInfo != greyInfo_localFeature)
		greyInfo = greyInfo_localFeature;
	if (STNGS_IBSI(s))		// fomer Nyxus::theEnvironment.ibsi_compliance
		greyInfo = 0;
	bin_intensities (D, imR, r.aux_min, r.aux_max, greyInfo);

	// unique intensities
	std::unordered_set<PixIntens> U (D.begin(), D.end());
	U.erase(0);	// discard intensity '0'

	// no ROI pixel with a non-zero grey level: nothing to build a matrix from
	if (U.empty())
	{
		_coarseness =
		_contrast =
		_busyness =
		_complexity =
		_strength = STNGS_NAN(s);
		return;
	}

	// With no binning the grey levels are the intensities. IBSI and PyRadiomics number grey levels
	// from 1 at the ROI's lowest, and busyness reads the level values themselves, so the ROI's levels
	// are renumbered to start at 1. Pixel 0 stays the background, so an intensity offset changes no
	// feature of a ROI that holds no pixel of intensity 0.
	if (ibsi_grey_binning(greyInfo))
	{
		const PixIntens shift = *std::min_element (U.begin(), U.end()) - 1;
		if (shift)
		{
			for (auto& x : D)
				if (x)
					x -= shift;
			std::unordered_set<PixIntens> renumbered;
			for (auto x : U)
				renumbered.insert (x - shift);
			U.swap (renumbered);
		}
	}

	if (ibsi_grey_binning(greyInfo))
	{
		// levels 0..max, so that the matrix row of level k is k itself ('row = inten' below). The ROI's
		// levels start at 1, so row 0 stays empty and adds nothing to any feature; the 3D family builds
		// 1..max and looks rows up instead. Starting this list at 1 needs that lookup (or row = inten - 1)
		// too, or the largest level lands past the end of N, S and P.
		// The out-of-core path keeps one instance for every ROI of a run, so the list is assigned
		// this ROI's levels alone.
		auto max_I = *std::max_element(U.begin(), U.end());
		I.assign ((size_t) max_I + 1, 0);
		std::iota (I.begin(), I.end(), (PixIntens) 0);
	}
	else
		// only unique intensities
		I.assign (U.begin(), U.end());

	std::sort(I.begin(), I.end());

	// Gather zones
	using AveNeighborhoodInte = std::pair<PixIntens, double>;	// Pairs of (intensity, average intensity of all 8 neighbors)
	std::vector<AveNeighborhoodInte> Z;	// list of intensity clusters (zones)
	for (int row = 0; row < D.get_height(); row++)
		for (int col = 0; col < D.get_width(); col++)
		{
			PixIntens pi = D.yx(row, col);

			if (pi == 0)
				continue;

			// Evaluate the neighborhood
			double neigsI = 0;

			int nd = 0;	// Number of dependencies

			if (D.safe(row - 1, col) && D.yx(row - 1, col) != 0)	// North
			{
				neigsI += D.yx(row - 1, col);
				nd++;
			}

			if (D.safe(row - 1, col + 1) && D.yx(row - 1, col + 1) != 0)	// North-East
			{
				neigsI += D.yx(row - 1, col + 1);
				nd++;
			}

			if (D.safe(row, col + 1) && D.yx(row, col + 1) != 0)	// East
			{
				neigsI += D.yx(row, col + 1);
				nd++;
			}
			if (D.safe(row + 1, col + 1) && D.yx(row + 1, col + 1) != 0)	// South-East
			{
				neigsI += D.yx(row + 1, col + 1);
				nd++;
			}
			if (D.safe(row + 1, col) && D.yx(row + 1, col) != 0)	// South
			{
				neigsI += D.yx(row + 1, col);
				nd++;
			}
			if (D.safe(row + 1, col - 1) && D.yx(row + 1, col - 1) != 0)	// South-West
			{
				neigsI += D.yx(row + 1, col - 1);
				nd++;
			}
			if (D.safe(row, col - 1) && D.yx(row, col - 1) != 0)	// West
			{
				neigsI += D.yx(row, col - 1);
				nd++;
			}
			if (D.safe(row - 1, col - 1) && D.yx(row - 1, col - 1) != 0)	// North-West
			{
				neigsI += D.yx(row - 1, col - 1);
				nd++;
			}

			// Save the intensity's average neighborhood intensity
			if (nd > 0) 
			{
				neigsI /= nd;
				AveNeighborhoodInte z = { pi, neigsI };
				Z.push_back(z);
			}
		}

	// Fill the matrix
	// --dimensions
	Ng = (int) I.size();	//---pre 2024---> Ng = STNGS_IBSI(s) ? *std::max_element(std::begin(im.ReadablePixels()), std::end(im.ReadablePixels())) : (int) U.size();

	// no ROI pixel has a ROI neighbour: the matrix is empty and every feature undefined
	if (Z.empty())
	{
		_coarseness =
		_contrast =
		_busyness =
		_complexity =
		_strength = STNGS_NAN(s);
		return;
	}

	// --allocate the matrix
	P.resize(Ng + 1, 0);
	S.resize(Ng + 1, 0);
	N.resize(Ng + 1, 0);

	// --Calculate N and S
	for (auto& z : Z)
	{
		// row (grey level)
		auto inten = z.first;
		int row = -1;
		if (STNGS_IBSI(s))
			row = inten;
		else
		{
			auto lower = std::lower_bound (I.begin(), I.end(), inten);	// enjoy sorted vector 'I'
			row = int(lower - I.begin());	// intensity index in array of unique intensities 'I'
		}

		// col
		int col = (int) z.second;	// 1-based
		// increment
		N[row]++;
		// --S
		PixIntens pi = I[row];
		double aveNeigI = z.second;
		S[row] += std::abs(pi - aveNeigI);
		// --Nvp
		if (aveNeigI > 0.0)
			Nvp++;
	}

	// --Calculate Nvc (sum of N)
	Nvc = 0;
	for (int i = 0; i < N.size(); i++) 
		Nvc += N[i];

	// --Calculate P
	for (int i = 0; i < N.size(); i++)
		P[i] = (double)N[i] / Nvc;

	// Ngp: the grey levels with p_i > 0. A level carried only by pixels with no neighbour has an
	// empty row and is not counted.
	Ngp = NgtdmFormulas::count_nonempty_rows (N);

	// Calculate features
	_coarseness = calc_Coarseness();
	_contrast = calc_Contrast();
	_busyness = calc_Busyness();
	_complexity = calc_Complexity();
	_strength = calc_Strength();
}

void NGTDMFeature::save_value(std::vector<std::vector<double>>& fvals)
{
	fvals[(int)Feature2D::NGTDM_COARSENESS][0] = _coarseness;
	fvals[(int)Feature2D::NGTDM_CONTRAST][0] = _contrast;
	fvals[(int)Feature2D::NGTDM_BUSYNESS][0] = _busyness;
	fvals[(int)Feature2D::NGTDM_COMPLEXITY][0] = _complexity;
	fvals[(int)Feature2D::NGTDM_STRENGTH][0] = _strength;
}

void NGTDMFeature::osized_add_online_pixel(size_t x, size_t y, uint32_t intensity) {} // Not supporting

void NGTDMFeature::osized_calculate (LR& r, const Fsettings& s, ImageLoader&)
{
	// The oversized ROI is fully materialized here regardless, so rebuild its dense image from the
	// disk-backed pixel cloud and reuse the identical in-RAM calculate(). The previous bespoke
	// streaming re-implementation had drifted from calculate(): it binned intensities with
	// to_grayscale() instead of TextureFeature::bin_intensities(), and indexed the NGTDM N/S/P
	// vectors by raw grey level in the IBSI branch, which ran off the end of vectors sized to the
	// unique-intensity count (an out-of-bounds access that crashed) and produced values that
	// disagreed with the trivial path. Delegating guarantees trivial == out-of-core.
	r.rebuild_aux_image_matrix_from_cloud();

	calculate (r, s);
}

// The five features, shared with the 3D family (ngtdm_formulas.h). P and S carry one row past Ng,
// always empty, which the formulas read as a level with p = 0.
double NGTDMFeature::calc_Coarseness()
{
	return NgtdmFormulas::coarseness (P, S);
}

double NGTDMFeature::calc_Contrast()
{
	return NgtdmFormulas::contrast (I, P, S, Ngp, Nvc);
}

double NGTDMFeature::calc_Busyness()
{
	return NgtdmFormulas::busyness (I, N, P, S, Ngp);
}

double NGTDMFeature::calc_Complexity()
{
	return NgtdmFormulas::complexity (I, P, S, double(Nvp));
}

double NGTDMFeature::calc_Strength()
{
	return NgtdmFormulas::strength (I, P, S);
}

void NGTDMFeature::extract (LR& r, const Fsettings& s)
{
	NGTDMFeature f;
	f.calculate (r, s);
	f.save_value (r.fvals);
}

void NGTDMFeature::parallel_process_1_batch (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
{
	for (auto i = start; i < end; i++)
	{
		int lab = (*ptrLabels)[i];
		LR& r = (*ptrLabelData)[lab];

		if (r.has_bad_data())
			continue;

		extract (r, s);
	}
}

