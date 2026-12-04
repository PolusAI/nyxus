#include <algorithm>
#include <limits>
#include "../cache.h"
#include "convex_hull.h"
#include "erosion.h"

using namespace Nyxus;

namespace Nyxus
{
	// Erosion with the cross removes exactly the set pixels that have a background pixel among their 4
	// neighbours, so k erosions remove the pixels whose city-block distance to the nearest background
	// pixel is at most k. The count to vanish is therefore the largest such distance, which the classic
	// two-pass transform gives in one sweep down and one up instead of one image pass per erosion.
	int erosions_to_vanish (const std::vector<uint8_t>& mask, size_t w, size_t h, int cap)
	{
		if (w == 0 || h == 0)
			return 0;

		std::vector<int> d (w * h);

		// Top-left to bottom-right: distance through the neighbours above and to the left. A neighbour
		// outside the image is background, at distance 0.
		for (size_t y = 0; y < h; y++)
			for (size_t x = 0; x < w; x++)
			{
				size_t i = y * w + x;
				if (!mask[i])
				{
					d[i] = 0;
					continue;
				}
				int up = y > 0 ? d[i - w] : 0,
					left = x > 0 ? d[i - 1] : 0;
				d[i] = std::min (up, left) + 1;
			}

		// Bottom-right to top-left: the neighbours below and to the right
		int deepest = 0;
		for (size_t y = h; y-- > 0; )
			for (size_t x = w; x-- > 0; )
			{
				size_t i = y * w + x;
				if (d[i] == 0)
					continue;
				int down = y + 1 < h ? d[i + w] : 0,
					right = x + 1 < w ? d[i + 1] : 0;
				d[i] = std::min (d[i], std::min (down, right) + 1);
				deepest = std::max (deepest, d[i]);
			}

		return std::min (deepest, cap);
	}
}

#ifdef USE_GPU
namespace NyxusGpu 
{
	bool ErosionFeature_calculate_via_gpu (size_t roi_index, size_t roi_w, size_t roi_h, int max_n_erosions, int & fval, GpusideCache & devside);
}
#endif

ErosionPixelsFeature::ErosionPixelsFeature() : FeatureMethod("ErosionPixelsFeature")
{
	provide_features({ Feature2D::EROSIONS_2_VANISH, Feature2D::EROSIONS_2_VANISH_COMPLEMENT });
	add_dependencies({ Feature2D::CONVEX_HULL_AREA });	// Feature EROSIONS_2_VANISH_COMPLEMENT requires the convex hull
}

// The ROI's mask over its bounding box: 1 at its pixels, 0 elsewhere. Intensities are not used.
static std::vector<uint8_t> roi_mask (const LR& r)
{
	const size_t w = r.aabb.get_width(),
		h = r.aabb.get_height();
	const auto minx = r.aabb.get_xmin(),
		miny = r.aabb.get_ymin();

	std::vector<uint8_t> m (w * h, 0);
	for (const auto& px : r.raw_pixels)
		m[size_t(px.y - miny) * w + size_t(px.x - minx)] = 1;
	return m;
}

// Floor and ceiling of n / d for d > 0
static int64_t floor_div (int64_t n, int64_t d) { return n >= 0 ? n / d : -((-n + d - 1) / d); }
static int64_t ceil_div (int64_t n, int64_t d) { return n >= 0 ? (n + d - 1) / d : -((-n) / d); }

int ErosionPixelsFeature::complement_erosions (LR& r, const std::vector<uint8_t>& roimask) const
{
	// The hull is built from the ROI's pixel centres, as for CONVEX_HULL_AREA. The hull reduce runs only
	// when a hull feature is requested, so build it here when it is missing.
	if (r.convHull_CH.empty() && r.raw_pixels.size() >= 2)
	{
		ConvexHullFeature hull;
		hull.calculate (r, Fsettings());
	}
	const std::vector<Pixel2>& V = r.convHull_CH;
	const size_t n = V.size();
	if (n < 2)
		return 0;	// a single pixel is its own hull

	const size_t w = r.aabb.get_width(),
		h = r.aabb.get_height();
	const int64_t minx = r.aabb.get_xmin(),
		miny = r.aabb.get_ymin();

	// The hull's pixels are the pixel centres inside the hull or on its edges, the CONVEX_HULL_AREA
	// count. The hull is convex, so on each row they run from the leftmost to the rightmost point
	// where the row meets an edge, rounded inwards.
	std::vector<uint8_t> comp (w * h, 0);
	for (size_t row = 0; row < h; row++)
	{
		const int64_t y = miny + (int64_t)row;
		int64_t lo = std::numeric_limits<int64_t>::max(),
			hi = std::numeric_limits<int64_t>::min();
		for (size_t i = 0; i < n; i++)
		{
			const int64_t ax = V[i].x, ay = V[i].y,
				bx = V[(i + 1) % n].x, by = V[(i + 1) % n].y;
			if (y < std::min (ay, by) || y > std::max (ay, by))
				continue;
			if (ay == by)
			{
				lo = std::min (lo, std::min (ax, bx));
				hi = std::max (hi, std::max (ax, bx));
				continue;
			}
			// x = ax + (y - ay) (bx - ax) / (by - ay), exactly, as num / den with den > 0
			int64_t num = ax * (by - ay) + (y - ay) * (bx - ax),
				den = by - ay;
			if (den < 0)
			{
				num = -num;
				den = -den;
			}
			lo = std::min (lo, ceil_div (num, den));
			hi = std::max (hi, floor_div (num, den));
		}
		for (int64_t x = lo; x <= hi; x++)
		{
			const size_t i = row * w + size_t(x - minx);
			comp[i] = roimask[i] ? 0 : 1;
		}
	}

	return erosions_to_vanish (comp, w, h, SANITY_MAX_NUM_EROSIONS);
}

void ErosionPixelsFeature::calculate (LR& r, const Fsettings& s)
{
	const std::vector<uint8_t> m = roi_mask (r);
	numErosions = erosions_to_vanish (m, r.aabb.get_width(), r.aabb.get_height(), SANITY_MAX_NUM_EROSIONS);
	numErosionsComplement = complement_erosions (r, m);
}

void ErosionPixelsFeature::osized_add_online_pixel (size_t x, size_t y, uint32_t intensity) {} // Not supporting online for erosions

void ErosionPixelsFeature::osized_calculate (LR& r, const Fsettings& s, ImageLoader&)
{
	// Materialize the ROI's pixel cloud from the disk-backed one and reuse the in-RAM calculate():
	// the erosion count needs the whole mask at once.
	r.rebuild_raw_pixels_from_cloud();

	calculate (r, s);
}

void ErosionPixelsFeature::save_value(std::vector<std::vector<double>>& fvals)
{
	fvals[(int)Feature2D::EROSIONS_2_VANISH][0] = numErosions;
	fvals[(int)Feature2D::EROSIONS_2_VANISH_COMPLEMENT][0] = numErosionsComplement;
}

void ErosionPixelsFeature::extract (LR& r, const Fsettings& s)
{		
	ErosionPixelsFeature epix;
	epix.calculate (r, s);
	epix.save_value (r.fvals);
}

void ErosionPixelsFeature::parallel_process_1_batch (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
{
	for (auto i = start; i < end; i++)
	{
		int lab = (*ptrLabels)[i];
		LR& r = (*ptrLabelData)[lab];

		if (r.has_bad_data())
			continue;

		// Both features depend on the shape alone, so a ROI of a single intensity is measured too
		extract (r, s);
	}
}

#ifdef USE_GPU

void ErosionPixelsFeature::gpu_process_all_rois (
	const std::vector<int>& L, 
	std::unordered_map <int, LR>& RoiData,
	size_t batch_offset,
	size_t batch_len,
	GpusideCache & devside)
{
	for (size_t i = 0; i < batch_len; i++)
	{
		size_t far_i = i + batch_offset;
		auto lab = L[far_i];
		LR& r = RoiData[lab];

		ErosionPixelsFeature f;
		f.calculate_via_gpu (r, i, f.SANITY_MAX_NUM_EROSIONS, f.numErosions, devside);
		// The complement's mask is built from the hull on the host, and is eroded there too
		f.numErosionsComplement = f.complement_erosions (r, roi_mask (r));
		f.save_value(r.fvals);
	}
}

void ErosionPixelsFeature::calculate_via_gpu (LR& r, size_t roiidx, int max_n_erosions, int & fval, GpusideCache & devside)
{
	bool ok = NyxusGpu::ErosionFeature_calculate_via_gpu (roiidx, r.aabb.get_width(), r.aabb.get_height(), max_n_erosions, fval, devside);
	if (!ok)
		std::cerr << "ErosionFeature: error calculating on GPU\n";
}


#endif // USE_GPU