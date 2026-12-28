#include <limits.h>
#include <algorithm>
#include <set>
#include <vector>
#include "3d_ngldm.h"
#include "3d_ooc_volume.h"
#include "texture_feature.h"
#include "../environment.h"
#include "../helpers/helpers.h"

using namespace Nyxus;

// The 3D neighborhood at Chebyshev distance 1: all 26 voxels sharing a face, edge, or corner with
// the center -- the 8 in-plane neighbors plus the 9 above and the 9 below.
struct ShiftToNeighbor
{
	int dx, dy, dz;
};
const static ShiftToNeighbor shifts[] =
{
	{-1,		0,			0},		// West
	{-1,		-1,		0},		// North-West
	{0,		-1,		0},		// North
	{+1,		-1,		0},		// North-East
	{+1,		0,			0},		// East
	{+1,		+1,		0},		// South-East
	{0,		+1,		0},		// South
	{-1,		+1,		0}	,		// South-West

	{-1,		0,			+1},		// West
	{-1,		-1,		+1},		// North-West
	{0,		-1,		+1},		// North
	{+1,		-1,		+1},		// North-East
	{+1,		0,			+1},		// East
	{+1,		+1,		+1},		// South-East
	{0,		+1,		+1},		// South
	{-1,		+1,		+1},		// South-West	
	{0,		0,			+1},		// Above

	{-1,		0,			-1},		// West
	{-1,		-1,		-1},		// North-West
	{0,		-1,		-1},		// North
	{+1,		-1,		-1},		// North-East
	{+1,		0,			-1},		// East
	{+1,		+1,		-1},		// South-East
	{0,		+1,		-1},		// South
	{-1,		+1,		-1},		// South-West	
	{0,		0,			-1}		// Below
};

const static int nsh = sizeof(shifts) / sizeof(ShiftToNeighbor);

D3_NGLDM_feature::D3_NGLDM_feature() : FeatureMethod("D3_NGLDM_feature")
{
	provide_features(D3_NGLDM_feature::featureset);
}

void D3_NGLDM_feature::clear_buffers()
{
	f_LDE =
		f_HDE =
		f_LGLCE =
		f_HGLCE =
		f_LDLGLE =
		f_LDHGLE =
		f_HDLGLE =
		f_HDHGLE =
		f_GLNU =
		f_GLNUN =
		f_DCNU =
		f_DCNUN =
		f_GLCM =
		f_GLV =
		f_DCM =
		f_DCP =
		f_DCV =
		f_DCENT =
		f_DCENE = 0;
}

// LGLCE, LDLGLE and HDLGLE weigh a voxel by the inverse square of its grey level, which level 0 does not
// have. A ROI whose every voxel is at level 0 leaves them nothing to average, so they are undefined and take
// the substitute, as every feature of an empty ROI does. The other features read level 0 like any level.
void D3_NGLDM_feature::invalidate_low_grey_emphases (const std::vector<PixIntens>& U, double noval)
{
	if (U.back() == 0)
		f_LGLCE = f_LDLGLE = f_HDLGLE = noval;
}

/**
 * Calculates an NGLD-matrix over the ROI voxels.
 *
 * @param NGLDM		(output) the NGLDM
 * @param Nr		(output) Nr - max column index of non-zero element of NGLDM plus 1 for zero dependency
 * @param C			ROI voxel cloud; its voxels are the NGLDM centers
 * @param aabb		ROI bounding box, the origin of 'I' and 'roi_mask'
 * @param I			Masked ROI image matrix. (Non-ROI elements are equal to zero.)
 * @param roi_mask	Nonzero exactly at the ROI voxels of the bounding box
 * @param U			Grey levels LUT
 * @param max_inten	Maximum intensity
 */

void D3_NGLDM_feature::calc_ngld_matrix (SimpleMatrix<unsigned int>& NGLDM, int& Nr, const std::vector<Pixel3>& C, const AABB& aabb, /*not const*/ SimpleCube<PixIntens>& I, const SimpleCube<unsigned char>& roi_mask, const std::vector<PixIntens>& U, PixIntens min_inten, PixIntens max_inten, int nGrays, bool ibsi)
{
	// Temps
	auto xmin = aabb.get_xmin(),
		ymin = aabb.get_ymin(),
		zmin = aabb.get_zmin();

	// Reset the max dependency
	int max_dep = 0;

	// Every ROI voxel is a center, visited straight from the voxel cloud so the background filling
	// the rest of the bounding box costs nothing. Border voxels of the bounding box are valid centers;
	// neighbors outside the volume or outside the ROI simply do not contribute matches.
	for (const auto& p : C)
	{
		int z = (int)(p.z - zmin),
			y = (int)(p.y - ymin),
			x = (int)(p.x - xmin);

		// Raw intensity of the central voxel
		PixIntens cpi = I.zyx (z, y, x);

		// Binned intensity
		PixIntens cpi_ = TextureFeature::ngldm_roi_grey_level (cpi, min_inten, max_inten, nGrays, ibsi);	// binned 'cpi'

		// Get a dense index value for sparse binned intensity cpi_
		auto iter = std::find(U.begin(), U.end(), cpi_);
		if (iter == U.end())
			continue;
		int row = (int)(iter - U.begin());

		// Having voxel (z,y,x) as the center, iterate voxels of the neighborhood and update its histogram
		int n_matches = 0;	// (z,y,x)'s dependency -- the number of matches of center voxel (z,y,x)'s intensity in its neighborhood
		for (int i = 0; i < nsh; i++)
		{
			int nz = z + shifts[i].dz,
				ny = y + shifts[i].dy,
				nx = x + shifts[i].dx;
			if (!roi_mask.safe (nz, ny, nx) || roi_mask.zyx (nz, ny, nx) == 0)
				continue;

			PixIntens npi = I.zyx (nz, ny, nx);	// neighboring voxel intensity
			PixIntens npi_ = TextureFeature::ngldm_roi_grey_level (npi, min_inten, max_inten, nGrays, ibsi);	// binned 'npi'
			if (cpi_ == npi_)
				n_matches++;
		}
		unsigned int& binCount = NGLDM.yx(row, n_matches);
		binCount++;

		// Update the max dependency
		max_dep = std::max(max_dep, n_matches);
	}

	// The result matrix NGLDM is one column wider due to eistence of the leftmost zero-dependency column
	Nr = max_dep + 1;
}

void D3_NGLDM_feature::calculate (LR& r, const Fsettings& s)
{
	clear_buffers();

	//==== Prepare the NGLD-matrix kit: matrix itself, LUT of grey tones (0-max in IBSI mode, unique otherwise), and NGLDM's dimensions
	std::vector<PixIntens> greyLevelsLUT;
	SimpleMatrix<unsigned int> NGLDM;
	int Ng,	// number of grey levels
		Nr;	// maximum number of non-zero dependencies
	prepare_NGLDM_matrix_kit (NGLDM, greyLevelsLUT, Ng, Nr, r, STNGS_NGREYS(s), STNGS_IBSI(s));

	// A ROI with no voxels has no grey level and no dependence matrix
	if (Ng == 0)
	{
		f_LDE =
		f_HDE =
		f_LGLCE =
		f_HGLCE =
		f_LDLGLE =
		f_LDHGLE =
		f_HDLGLE =
		f_HDHGLE =
		f_GLNU =
		f_GLNUN =
		f_DCNU =
		f_DCNUN =
		f_GLCM =
		f_GLV =
		f_DCM =
		f_DCP =
		f_DCV =
		f_DCENT =
		f_DCENE = STNGS_NAN(s);

		return;
	}

	//==== Calculate vectors of totals by intensity and by dependence
	std::vector<double> Sg, Sr;
	calc_rowwise_and_columnwise_totals(Sg, Sr, NGLDM, Ng, Nr);

	//==== Calculate features
	calc_features(Sg, Sr, NGLDM, Nr, greyLevelsLUT, r.aux_area);
	invalidate_low_grey_emphases (greyLevelsLUT, STNGS_NAN(s));
}

void D3_NGLDM_feature::prepare_NGLDM_matrix_kit (SimpleMatrix<unsigned int>& NGLDM, std::vector<PixIntens>& grey_levels_LUT, int& Ng, int& Nr, LR& r, int n_greys, bool ibsi)
{
	//==== Temps
	/*const*/ SimpleCube<PixIntens> & I = r.aux_image_cube;

	//==== The ROI mask over the bounding box (which voxels of the cube are the ROI's) and the set of
	// unique binned intensities, both read off the ROI's voxels, so the background filling the rest of
	// the bounding box contributes no grey level
	SimpleCube<unsigned char> roi_mask;
	Nyxus::roi_mask_3d (roi_mask, r, I.width(), I.height(), I.depth());
	std::unordered_set<PixIntens> U;
	for (const auto& p : r.raw_pixels_3D)
		U.insert (TextureFeature::ngldm_roi_grey_level (p.inten, r.aux_min, r.aux_max, n_greys, ibsi));

	// Cast the set to vector to be able to access intensities by indices
	grey_levels_LUT.insert (grey_levels_LUT.end(), U.begin(), U.end());
	std::sort (grey_levels_LUT.begin(), grey_levels_LUT.end());
	Ng = grey_levels_LUT.size();

	int maxNr = nsh + 1;	// max number of columns in the NGLDM = max dependence 26 (due to 26 neighbors) + zero

	//==== NGLD-matrix
	NGLDM.allocate(maxNr, Ng);	// Ng rows, maxNr columns, but we may end up having fewer informative columns after the NGLD-matrix calculation
	NGLDM.fill(0);
	calc_ngld_matrix (NGLDM, Nr, r.raw_pixels_3D, r.aabb, I, roi_mask, grey_levels_LUT, r.aux_min, r.aux_max, n_greys, ibsi);	// sets the actual max dependency 'Nr'
}

void D3_NGLDM_feature::calc_rowwise_and_columnwise_totals(
	std::vector<double>& Sg,
	std::vector<double>& Sr,
	const SimpleMatrix<unsigned int>& NGLDM,
	const int Ng,
	const int Nr)
{
	// Sum dependencies of each grey level
	Sg.resize(Ng);
	for (int gray_i = 0; gray_i < Ng; gray_i++)
	{
		double sumD = 0;
		for (int r = 0; r < Nr; r++)
			sumD += NGLDM.yx(gray_i, r);
		Sg[gray_i] = sumD;
	}

	// Sum grey levels of each dependence
	Sr.resize(Nr);
	for (int r = 0; r < Nr; r++)
	{
		double sumG = 0;
		for (int gray_i = 0; gray_i < Ng; gray_i++)
			sumG += NGLDM.yx(gray_i, r);
		Sr[r] = sumG;
	}
}

void D3_NGLDM_feature::calc_features(const std::vector<double>& Sg, const std::vector<double>& Sr, SimpleMatrix<unsigned int>& NGLDM, int Nr, const std::vector<PixIntens>& U, unsigned int roi_area)
{
	// While Nr is passed as a calculated parameter, Ng is simply the number of NGLDM's rows
	auto Ng = NGLDM.height();

	// Total of all the NGLDM elements
	double Ns = 0;
	for (double grey_level_sum : Sg)
		Ns += grey_level_sum;

	// N_s^{+}: total of the NGLDM elements at a nonzero grey level. LGLCE, LDLGLE and HDLGLE weight by
	// the inverse square of the grey level, which level 0 does not have, so they are means over the
	// voxels of the other levels. The total is 0 only for a ROI with every voxel at
	// level 0, where invalidate_low_grey_emphases() replaces the three quotients by the substitute.
	double Ns_nonzero = 0;
	for (int i = 0; i < Ng; ++i)
		if (U[i] != 0)
			Ns_nonzero += Sg[i];

	// Calculate features. NGLDM column 0 means no matching neighbors, which
	// corresponds to IBSI dependence count 1 (the center voxel itself).
	for (int i = 0; i < Ng; ++i)
	{
		double grey_level = static_cast<double>(U[i]);
		for (int j = 0; j < Nr; ++j)
		{
			double dependence_count = static_cast<double>(j + 1);
			double sij = NGLDM.yx(i, j);
			double pij = sij / Ns;

			f_LDE += sij / dependence_count / dependence_count;
			f_HDE += sij * dependence_count * dependence_count;
			if (grey_level != 0.0)
			{
				f_LGLCE += sij / grey_level / grey_level;
				f_LDLGLE += sij / dependence_count / dependence_count / grey_level / grey_level;
				f_HDLGLE += sij * dependence_count * dependence_count / grey_level / grey_level;
			}
			f_HGLCE += sij * grey_level * grey_level;
			f_LDHGLE += sij * grey_level * grey_level / dependence_count / dependence_count;
			f_HDHGLE += sij * dependence_count * dependence_count * grey_level * grey_level;

			f_GLCM += grey_level * pij;	// Mean Grey Level Count
			f_DCM += dependence_count * pij;	// Mean Dependence Count
			if (pij > 0.0)
				f_DCENT -= pij * std::log(pij) / std::log(2);	// Dependence Count Entropy
			f_DCENE += pij * pij;	// Dependence Count Energy
		}
	}

	// GLNU aggregates the GREY-LEVEL (row) marginal s_{i.}, DCNU the DEPENDENCE-COUNT (column)
	// marginal s_{.j} -- the two totals calc_rowwise_and_columnwise_totals() supplies
	for (double grey_level_sum : Sg)
	{
		f_GLNU += grey_level_sum * grey_level_sum;	// Grey Level Non Uniformity
		f_GLNUN += grey_level_sum * grey_level_sum;	// Grey Level Non Uniformity Normalised
	}

	for (double dependence_count_sum : Sr)
	{
		f_DCNU += dependence_count_sum * dependence_count_sum;	// Dependence Count Non Uniformity
		f_DCNUN += dependence_count_sum * dependence_count_sum;	// Dependence Count Non Uniformity Normalised
	}

	for (int i = 0; i < Ng; ++i)
	{
		double grey_level = static_cast<double>(U[i]);
		for (int j = 0; j < Nr; ++j)
		{
			double dependence_count = static_cast<double>(j + 1);
			double sij = NGLDM.yx(i, j);
			double pij = sij / Ns;

			// Grey Level Variance	
			//	F_{\mathit{ngl.gl.var}}=  \sum_{i=1}^{N_g} \sum_{j=1}^{N_n} (i-\mu)^2 p_{ij} 
			//		where 
			//	\mu = \sum_{i=1}^{N_g} \sum_{j=1}^{N_n} i\,p_{ij}
			f_GLV += (grey_level - f_GLCM) * (grey_level - f_GLCM) * pij;

			// Dependence Count Variance
			//	F_{\mathit{ngl.dc.var}}= \sum_{i=1}^{N_g} \sum_{j=1}^{N_n} (j-\mu)^2 p_{ij}
			//		where
			//	\mu = \sum_{i=1}^{N_g} \sum_{j=1}^{N_n} j\,p_{ij}
			f_DCV += (dependence_count - f_DCM) * (dependence_count - f_DCM) * pij;
		}
	}
	f_LDE /= Ns;	// Low Dependence Emphasis	F_{\mathit{ngl.LDE}} = \frac{1}{N_s} \sum_{j=1}^{N_n} \frac{s_{.j}}{j^2}
	f_HDE /= Ns;	// High Dependence Emphasis	F_{\mathit{ngl.HDE}} = \frac{1}{N_s} \sum_{j=1}^{N_n} j^2 s_{.j}
	f_LGLCE /= Ns_nonzero;	// Low Grey Level CountEmphasis	F_{\mathit{ngl.LGLCE}}=\frac{1}{N_s^{+}} \sum_{i=1}^{N_g} \frac{s_{i.}}{i^2}
	f_HGLCE /= Ns;	// High Grey Level CountEmphasis	F_{\mathit{ngl.HGLCE}}=\frac{1}{N_s} \sum_{i=1}^{N_g} i^2 s_{i.}
	f_LDLGLE /= Ns_nonzero;	// Low Dependence Low Grey Level Emphasis	F_{\mathit{ngl.LDLGE}}=\frac{1}{N_s^{+}} \sum_{i=1}^{N_g} \sum_{j=1}^{N_n} \frac{s_{ij}}{i^2 j^2}
	f_LDHGLE /= Ns;	// Low Dependence High Grey Level Emphasis	F_{\mathit{ngl.LDHGE}}=\frac{1}{N_s} \sum_{i=1}^{N_g} \sum_{j=1}^{N_n} \frac{i^2 s_{ij}}{j^2}
	f_HDLGLE /= Ns_nonzero;	// High Dependence Low Grey Level Emphasis	F_{\mathit{ngl.HDLGE}}=\frac{1}{N_s^{+}} \sum_{i=1}^{N_g} \sum_{j=1}^{N_n} \frac{j^2 s_{ij}}{i^2}
	f_HDHGLE /= Ns;	// High Dependence High Grey Level Emphasis	F_{\mathit{ngl.HDHGE}}=\frac{1}{N_s} \sum_{i=1}^{N_g} \sum_{j=1}^{N_n} i^2 j^2 s_{ij}
	f_GLNU /= Ns;	// Grey Level Non Uniformity	F_{\mathit{ngl.GLNU}}= \frac{1}{N_s} \sum_{i=1}^{N_g} s_{i.}^2
	f_GLNUN /= (Ns * Ns);	// Grey Level Non Uniformity Normalised	F_{\mathit{ngl.GLNU.NORM}}= \frac{1}{N_s^2} \sum_{i=1}^{N_g} s_{i.}^2
	f_DCNU /= Ns;	// Dependence Count Non Uniformity	F_{\mathit{ngl.DCNU}}= \frac{1}{N_s} \sum_{j=1}^{N_n} s_{.j}^2
	f_DCNUN /= (Ns * Ns);	// Dependence Count Non Uniformity Normalised	F_{\mathit{ngl.DCNU.NORM}}= \frac{1}{N_s^2} \sum_{i=1}^{N_n} s_{.j}^2
	f_DCP = 1;		// Dependence count percentage, =1 (per IBSI Release 0.0.1 dev, p. 126)
}

void D3_NGLDM_feature::save_value(std::vector<std::vector<double>>& fvals)
{
	fvals[(int)Feature3D::NGLDM_LDE][0] = f_LDE;
	fvals[(int)Feature3D::NGLDM_HDE][0] = f_HDE;
	fvals[(int)Feature3D::NGLDM_LGLCE][0] = f_LGLCE;
	fvals[(int)Feature3D::NGLDM_HGLCE][0] = f_HGLCE;
	fvals[(int)Feature3D::NGLDM_LDLGLE][0] = f_LDLGLE;
	fvals[(int)Feature3D::NGLDM_LDHGLE][0] = f_LDHGLE;
	fvals[(int)Feature3D::NGLDM_HDLGLE][0] = f_HDLGLE;
	fvals[(int)Feature3D::NGLDM_HDHGLE][0] = f_HDHGLE;
	fvals[(int)Feature3D::NGLDM_GLNU][0] = f_GLNU;
	fvals[(int)Feature3D::NGLDM_GLNUN][0] = f_GLNUN;
	fvals[(int)Feature3D::NGLDM_DCNU][0] = f_DCNU;
	fvals[(int)Feature3D::NGLDM_DCNUN][0] = f_DCNUN;
	fvals[(int)Feature3D::NGLDM_GLM][0] = f_GLCM;
	fvals[(int)Feature3D::NGLDM_GLV][0] = f_GLV;
	fvals[(int)Feature3D::NGLDM_DCM][0] = f_DCM;
	fvals[(int)Feature3D::NGLDM_DCP][0] = f_DCP;
	fvals[(int)Feature3D::NGLDM_DCV][0] = f_DCV;
	fvals[(int)Feature3D::NGLDM_DCENT][0] = f_DCENT;
	fvals[(int)Feature3D::NGLDM_DCENE][0] = f_DCENE;
}

void D3_NGLDM_feature::reduce (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
{
	// Iterate ROIs of this batch
	for (auto i = start; i < end; i++)
	{
		// Get ahold of ROI's cached data
		int lab = (*ptrLabels)[i];
		LR& r = (*ptrLabelData)[lab];

		// Calculate feature of this ROI
		D3_NGLDM_feature f;
		f.calculate (r, s);
		f.save_value (r.fvals);
	}
}

/*static*/ void D3_NGLDM_feature::extract (LR& r, const Fsettings& s)
{
	D3_NGLDM_feature f;
	f.calculate (r, s);
	f.save_value (r.fvals);
}

void D3_NGLDM_feature::osized_add_online_pixel(size_t x, size_t y, uint32_t intensity) {}

void D3_NGLDM_feature::osized_calculate (LR& r, const Fsettings& s, ImageLoader&)
{
	// The family is defined over the ROI, not the bounding box: every ROI voxel is a centre, border
	// voxels included, and a neighbour matches only when it is itself a ROI voxel. So the 3-plane
	// window (the 26-neighbourhood spans z-1..z+1) carries the ROI mask beside each plane.
	clear_buffers();

	const int nGrays = STNGS_NGREYS(s);
	const bool ibsi = STNGS_IBSI(s);
	const PixIntens mn = r.aux_min, mx = r.aux_max;	// the same binning as calc_ngld_matrix

	// a cell holding the fill level is otherwise indistinguishable from a ROI voxel that binned to it
	const PixIntens bg = TextureFeature::ngldm_grey_level (0, mn, mx, nGrays, ibsi);
	Nyxus::OocBinnedVolume vol (r, [mn, mx, nGrays, ibsi](PixIntens v) { return TextureFeature::ngldm_roi_grey_level (v, mn, mx, nGrays, ibsi); },
		bg, 3, /*with_mask=*/ true);
	const int W = vol.width(), H = vol.height(), Dz = vol.depth();

	// --- grey-level LUT: the unique binned levels of the ROI's voxels; background contributes none
	PixIntens maxlevel = 0;
	std::set<PixIntens> uniq = vol.levels (/*with_background=*/ false, /*drop_zero=*/ false, maxlevel);
	std::vector<PixIntens> grey_levels_LUT (uniq.begin(), uniq.end());	// std::set already sorted
	int Ng = (int) grey_levels_LUT.size();

	// A ROI with no voxels has no grey level and no dependence matrix
	if (Ng == 0)
	{
		f_LDE = f_HDE = f_LGLCE = f_HGLCE = f_LDLGLE = f_LDHGLE = f_HDLGLE = f_HDHGLE =
		f_GLNU = f_GLNUN = f_DCNU = f_DCNUN = f_GLCM = f_GLV = f_DCM = f_DCP = f_DCV =
		f_DCENT = f_DCENE = STNGS_NAN(s);
		return;
	}

	const int maxNr = nsh + 1;
	SimpleMatrix<unsigned int> NGLDM;
	NGLDM.allocate (maxNr, Ng);
	NGLDM.fill (0);
	int max_dep = 0;

	// grey level -> matrix row, a table the per-voxel loop reads. One level is row 0 and needs no table,
	// which with no binning would have an entry per intensity up to the ROI's.
	std::vector<int> rowLUT;
	if (Ng > 1)
		rowLUT = Nyxus::ooc_row_lut (grey_levels_LUT, grey_levels_LUT.back());

	for (int c = 0; c < Dz; c++)
	{
		const std::vector<PixIntens>& cur = vol.plane (c);
		const std::vector<unsigned char>& curMask = vol.mask (c);

		for (int y = 0; y < H; y++)
			for (int x = 0; x < W; x++)
			{
				if (! curMask[(size_t) y * W + x])
					continue;

				PixIntens cpi = cur[(size_t) y * W + x];
				int row = Ng > 1 ? rowLUT[cpi] : 0;

				int n_matches = 0;
				for (int i = 0; i < nsh; i++)
				{
					int nz = c + shifts[i].dz, ny = y + shifts[i].dy, nx = x + shifts[i].dx;
					if (nz < 0 || nz >= Dz || ny < 0 || ny >= H || nx < 0 || nx >= W)
						continue;
					if (! vol.mask (nz)[(size_t) ny * W + nx])
						continue;
					if (cpi == vol.plane (nz)[(size_t) ny * W + nx])
						n_matches++;
				}
				NGLDM.yx (row, n_matches)++;
				max_dep = (std::max) (max_dep, n_matches);
			}
	}
	int Nr = max_dep + 1;

	std::vector<double> Sg, Sr;
	calc_rowwise_and_columnwise_totals (Sg, Sr, NGLDM, Ng, Nr);
	calc_features (Sg, Sr, NGLDM, Nr, grey_levels_LUT, r.aux_area);
	invalidate_low_grey_emphases (grey_levels_LUT, STNGS_NAN(s));
}
