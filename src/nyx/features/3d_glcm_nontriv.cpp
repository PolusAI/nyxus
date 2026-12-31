#include <algorithm>
#include <new>
#include <set>
#include <stdexcept>
#include <vector>
#include "../environment.h"
#include "3d_glcm.h"
#include "3d_ooc_volume.h"
#include "glcm.h"
#include "image_matrix_nontriv.h"

using namespace Nyxus;

// Co-occurrence counts are additive and a direction pairs a plane with itself or with the plane
// 'offset' below it, so the matrices accumulate plane by plane, two planes held at any distance.
void D3_GLCM_feature::osized_calculate (LR& r, const Fsettings& s, ImageLoader&)
{
	clear_result_buffers();

	// as in calculate()
	noval = STNGS_NAN(s);

	try
	{
		const size_t nvox = r.raw_voxels_NT.size();

		// IBSI forces no binning
		int greyInfo = STNGS_IBSI(s) ? 0 : STNGS_GLCM_GREYDEPTH(s);
		bool ibsi = STNGS_IBSI(s);
		double soft_nan = STNGS_NAN(s);
		// as in calculate(), background cells carry level 0 and every ROI voxel 1 or more
		const int off = roi_offset (r, s);
		Nyxus::OocPlanePair planes (r, Nyxus::roi_voxel_binning (r, greyInfo), 0, off);
		const auto& vol = planes.volume();
		const int W = vol.width(), H = vol.height(), Dz = vol.depth();

		// --- the grey levels I. Under radiomics binning they are the unique nonzero levels of the ROI's
		// voxels.
		PixIntens maxbin = 0;
		std::set<PixIntens> uniq = vol.levels (/*with_background=*/ false, /*drop_zero=*/ true, maxbin);

		I.clear();
		if (radiomics_grey_binning(greyInfo))
			I.assign (uniq.begin(), uniq.end());		// std::set is already sorted ascending
		else if (matlab_grey_binning(greyInfo))
		{
			int n = greyInfo;
			GLCMFeature::check_cooc_levels (n);	// before the level list is built
			I.resize (n);
			for (int i = 0; i < n; i++) I[i] = i + 1;
		}
		else
		{
			GLCMFeature::check_cooc_levels (maxbin);	// before the unsigned level count narrows to int
			int n = (int) maxbin;					// IBSI: levels 1..max
			I.resize (n);
			for (int i = 0; i < n; i++) I[i] = i + 1;
		}
		const int Ng = (int) I.size();

		// nothing to featurize: 13 blank angles, so the angled vectors and their averages line up
		if (Ng == 0 || nvox == 0)
		{
			P_matrix.allocate (1, 1);
			std::fill (P_matrix.begin(), P_matrix.end(), 0.0);
			for (int k = 0; k < 13; k++)
			{
				sum_p = 0;
				finalize_angle (soft_nan);
			}
			return;
		}

		// --- the 13 co-occurrence matrices
		std::vector<SimpleMatrix<double>> mats (13);
		for (int k = 0; k < 13; k++)
		{
			GLCMFeature::allocate_cooc (mats[k], Ng);
			std::fill (mats[k].begin(), mats[k].end(), 0.0);
		}

		const bool sym = D3_GLCM_feature::symmetric_glcm;

		// grey level -> matrix row; only radiomics binning indexes I by value, the others use level-1
		const bool radiomics = radiomics_grey_binning(greyInfo);
		std::vector<int> rowLUT;
		if (radiomics)
			rowLUT = Nyxus::ooc_row_lut (I, maxbin);

		// one (base, neighbor) pair at M.xy(neighbor, base), and its transpose when the matrix is
		// symmetric: radiomics, no binning, or symmetric_glcm
		auto add_pair = [&](SimpleMatrix<double>& M, PixIntens lvl_base, PixIntens lvl_nbr)
		{
			// a background cell holds level 0 under every binning scheme
			if (lvl_nbr == 0 || lvl_base == 0)
				return;
			int a = (int) lvl_nbr, b = (int) lvl_base;
			if (radiomics)
			{
				a = rowLUT[a];
				b = rowLUT[b];
			}
			else { a -= 1; b -= 1; }
			M.xy (a, b) += 1.0;
			if (sym || radiomics || ibsi_grey_binning(greyInfo))
				M.xy (b, a) += 1.0;
		};

		for (int lz = 0; lz < Dz; lz++)
		{
			const std::vector<PixIntens>& cur = planes.near_plane (lz);
			const std::vector<PixIntens>* farp = planes.far_plane (lz);

			for (int k = 0; k < 13; k++)
			{
				const int dx = GLCM_NEIGHBORS_3D[k].dx * off, dy = GLCM_NEIGHBORS_3D[k].dy * off, dz = GLCM_NEIGHBORS_3D[k].dz * off;
				SimpleMatrix<double>& M = mats[k];

				if (dz == 0)
				{
					// base and neighbor both on the current plane
					for (int y = 0; y < H; y++)
						for (int x = 0; x < W; x++)
						{
							int nx = x + dx, ny = y + dy;
							if (nx >= 0 && nx < W && ny >= 0 && ny < H)
								add_pair (M, cur[(size_t) y * W + x], cur[(size_t) ny * W + nx]);
						}
				}
				else if (dz < 0)
				{
					// base on current plane, neighbor 'off' planes below (the far plane)
					if (!farp) continue;
					const std::vector<PixIntens>& far = *farp;
					for (int y = 0; y < H; y++)
						for (int x = 0; x < W; x++)
						{
							int nx = x + dx, ny = y + dy;
							if (nx >= 0 && nx < W && ny >= 0 && ny < H)
								add_pair (M, cur[(size_t) y * W + x], far[(size_t) ny * W + nx]);
						}
				}
				else
				{
					// dz>0: base on the far plane (local z-off), neighbor on the current plane
					if (!farp) continue;
					const std::vector<PixIntens>& far = *farp;
					for (int y = 0; y < H; y++)
						for (int x = 0; x < W; x++)
						{
							int nx = x + dx, ny = y + dy;
							if (nx >= 0 && nx < W && ny >= 0 && ny < H)
								add_pair (M, far[(size_t) y * W + x], cur[(size_t) ny * W + nx]);
						}
				}
			}
		}

		// --- per-direction feature values
		for (int k = 0; k < 13; k++)
		{
			P_matrix = std::move (mats[k]);
			sum_p = 0;
			for (double a : P_matrix) sum_p += a;
			finalize_angle (soft_nan);
		}
	}
	catch (const std::length_error& e)
	{
		refuse_roi (r.label, STNGS_NAN(s), e.what());
	}
	catch (const std::bad_alloc& e)
	{
		refuse_roi (r.label, STNGS_NAN(s), e.what());
	}
}
