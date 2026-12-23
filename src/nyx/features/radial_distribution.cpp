#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
	#include <process.h>	// _getpid
#else
	#include <unistd.h>	// getpid
#endif
#include "radial_distribution.h"
#include "image_matrix.h"
#include "tiled_raster.h"
#include "../globals.h"

using namespace Nyxus;

namespace
{
	// CellProfiler's addend to a pixel's distance from the centre plus its distance to the edge. It
	// keeps the radius below 1
	constexpr double RADIUS_OFFSET = 0.001;

	// Two distances, or squared distances, that differ by less than this share of themselves are equal
	// to the choice of the centre and of an octant: at a fractional pixel size, equal ones along x and
	// along y can round apart. Whole squared distances, those of square pixels, differ by more up to 1e12
	constexpr double TIE_TOLERANCE = 1e-12;

	constexpr int N_RINGS = RadialDistributionFeature::num_bins,
		N_OCTANTS = 8;

	int process_id()
	{
	#ifdef _WIN32
		return _getpid();
	#else
		return (int) getpid();
	#endif
	}

	using Mask = TiledRaster<int32_t>;
	using Lengths = TiledRaster<double>;
	using Key = Mask::Key;

	// Turns a mask, 1 on the ROI and 0 off it, into the distance in rows from every ROI pixel to the
	// nearest background cell of its column. Each way is one walk over the tiles, which takes from a tile
	// of the row before the distances along its edge.
	void column_distances (Mask& G)
	{
		const std::vector<Key> keys = G.keys();
		auto walk = [&] (const Key& k, bool down, std::map<Key, std::vector<int32_t>>& edges)
		{
			// a cell's distance is one more than that of the cell before it
			std::vector<int32_t> d (G.tile_w, 0);
			const auto before = edges.find ({ down ? k.first - 1 : k.first + 1, k.second });
			if (before != edges.end())
				d = std::move (before->second);
			int32_t* const g = G.touch (k);
			for (size_t i = 0; i < G.tile_h; i++)
			{
				int32_t* const row = g + (down ? i : G.tile_h - 1 - i) * G.tile_w;
				for (size_t x = 0; x < G.tile_w; x++)
				{
					d[x] = row[x] ? d[x] + 1 : 0;
					row[x] = down ? d[x] : (std::min) (row[x], d[x]);
				}
			}
			edges[k] = std::move (d);
		};
		// the edges of the tile row before are all a walk needs
		std::map<Key, std::vector<int32_t>> edges;
		for (const Key& k : keys)
		{
			edges.erase (edges.begin(), edges.lower_bound ({ k.first ? k.first - 1 : 0, 0 }));
			walk (k, true, edges);
		}
		edges.clear();
		for (auto k = keys.rbegin(); k != keys.rend(); ++k)
		{
			edges.erase (edges.lower_bound ({ k->first + 2, 0 }), edges.end());
			walk (*k, false, edges);
		}
	}

	// The squared distances from the pixels of a run, neighbouring ROI pixels of one row, to the nearest
	// background cell, off their column distances. The cells at the two ends of the run are background,
	// and nearer to its pixels than any cell of a column beyond them, so the run's columns and those two
	// are all there is to search. It is the lower envelope of the parabolas (ux (x - q))^2 + (uy g(q))^2
	// (Felzenszwalb and Huttenlocher, "Distance Transforms of Sampled Functions"). exact_sqedt() has
	// square pixels only and holds a raster of the ROI's box; this takes a pixel size and one run at a
	// time. Each result is computed from whole offsets, so at ux = uy = 1 it is exact.
	class RunDistances
	{
	public:
		RunDistances (double ux, double uy) : wx (ux * ux), wy (uy * uy) {}

		// 'g' and 'sqdist' are those of the run's 'length' pixels
		void operator() (const int32_t* g, size_t length, double* sqdist)
		{
			// column 0 and column n - 1 are the background at the ends
			const size_t n = length + 2;
			line.assign (n, 0);
			std::copy (g, g + length, line.begin() + 1);
			v.resize (n);
			z.resize (n);
			auto height = [&] (size_t q) { return wy * double(line[q]) * double(line[q]) + wx * double(q) * double(q); };

			// v[0..k] are the columns whose parabolas make the envelope, z[i] where v[i] takes over
			size_t k = 0;
			v[0] = 0;
			for (size_t q = 1; q < n; q++)
			{
				double from;
				while (true)
				{
					from = (height (q) - height (v[k])) / (2.0 * wx * double(q - v[k]));
					if (k == 0 || from > z[k])
						break;
					k--;
				}
				v[++k] = q;
				z[k] = from;
			}

			const size_t last = k;
			k = 0;
			for (size_t q = 1; q + 1 < n; q++)
			{
				while (k < last && z[k + 1] < double(q))
					k++;
				const double dx = double(q) - double(v[k]),
					dy = double(line[v[k]]);
				sqdist[q - 1] = wx * dx * dx + wy * dy * dy;
			}
		}

	private:
		double wx, wy;
		std::vector<int32_t> line;
		std::vector<size_t> v;
		std::vector<double> z;
	};

	// Calls f(first, sq, w) for every stretch of tiles side by side, 'first' being the leftmost of them:
	// 'sq' has a row of 'w' cells for each row of the stretch, with the squared distance from each ROI
	// pixel to the nearest background cell and 0 on the background. A run never leaves its stretch.
	template <class F>
	void for_stretches (Mask& G, double ux, double uy, F f)
	{
		const std::vector<Key> keys = G.keys();
		RunDistances distances (ux, uy);
		std::vector<int32_t> g;
		std::vector<double> sq;
		for (size_t a = 0, b; a < keys.size(); a = b)
		{
			for (b = a + 1; b < keys.size() && keys[b].first == keys[a].first && keys[b].second == keys[b - 1].second + 1; )
				b++;
			const size_t w = (b - a) * G.tile_w;
			g.resize (w * G.tile_h);
			sq.assign (w * G.tile_h, 0.0);
			for (size_t t = a; t < b; t++)
			{
				const int32_t* const cells = G.read (keys[t]);
				for (size_t y = 0; y < G.tile_h; y++)
					std::copy_n (cells + y * G.tile_w, G.tile_w, g.begin() + y * w + (t - a) * G.tile_w);
			}
			for (size_t y = 0; y < G.tile_h; y++)
				for (size_t x = y * w, end = x + w; x < end; )
				{
					size_t to = x;
					while (to < end && g[to])
						to++;
					if (to > x)
						distances (&g[x], to - x, &sq[x]);
					x = to + 1;
				}
			f (keys[a], sq, w);
		}
	}

	// Fills D with the length of the shortest 8-connected path from cell (cx, cy) to every cell that
	// stays on positive cells of G, and leaves infinity at a cell no such path reaches.
	//
	// One tile is done at a time, by Dijkstra's algorithm from the cells its neighbours have reached it
	// at, and hands on the cells it reaches of theirs. A tile is taken up again when a shorter way into
	// it is found later. The lengths do not depend on the order: every cell ends at the least sum of
	// steps, each added to the length before it.
	void path_lengths (Mask& G, Lengths& D, size_t cx, size_t cy, double ux, double uy)
	{
		struct Arrival { uint32_t cell; double length; };
		struct Arrivals { double least; std::vector<Arrival> cells; };
		const double diag = std::hypot (ux, uy);
		const int64_t w = (int64_t) G.tile_w, h = (int64_t) G.tile_h;
		const struct { int64_t dx, dy; double length; } steps[8] = {
			{ -1, -1, diag }, { 0, -1, uy }, { 1, -1, diag }, { -1, 0, ux }, { 1, 0, ux },
			{ -1, 1, diag }, { 0, 1, uy }, { 1, 1, diag } };

		// the tiles with arrivals, the one with the shortest first
		std::map<Key, Arrivals> waiting;
		std::set<std::pair<double, Key>> queue;
		auto arrive = [&] (const Key& k, uint32_t cell, double length)
		{
			const auto [at, added] = waiting.try_emplace (k, Arrivals{ length, {} });
			Arrivals& a = at->second;
			if (added)
				queue.insert ({ length, k });
			else if (length < a.least)
			{
				queue.erase ({ a.least, k });
				queue.insert ({ length, k });
				a.least = length;
			}
			a.cells.push_back ({ cell, length });
		};

		// The frontier is kept in buckets one unit wide: no step is shorter than a unit (ux, uy >= 1), so
		// a bucket's cells have their final length within the tile when its turn comes, and they can be
		// taken in any order
		std::map<double, std::vector<uint32_t>> frontier;
		arrive ({ cy / G.tile_h, cx / G.tile_w }, uint32_t ((cy % G.tile_h) * G.tile_w + cx % G.tile_w), 0.0);
		while (! queue.empty())
		{
			const Key k = queue.begin()->second;
			queue.erase (queue.begin());
			const std::vector<Arrival> arrivals = std::move (waiting[k].cells);
			waiting.erase (k);
			const int32_t* const g = G.read (k);
			double* const dist = D.touch (k);
			auto reach = [&] (uint32_t cell, double length)
			{
				if (g[cell] && length < dist[cell])
				{
					dist[cell] = length;
					frontier[std::floor (length)].push_back (cell);
				}
			};
			for (const Arrival& a : arrivals)
				reach (a.cell, a.length);

			while (! frontier.empty())
			{
				const double bucket = frontier.begin()->first;
				const std::vector<uint32_t> cells = std::move (frontier.begin()->second);
				frontier.erase (frontier.begin());
				for (uint32_t c : cells)
				{
					const double d = dist[c];
					// a shorter path found later has put the cell in an earlier bucket too
					if (std::floor (d) != bucket)
						continue;
					const int64_t x = c % w, y = c / w;
					if (x > 0 && x < w - 1 && y > 0 && y < h - 1)
					{
						for (const auto& s : steps)
							reach (uint32_t (c + s.dy * w + s.dx), d + s.length);
						continue;
					}
					for (const auto& s : steps)
					{
						const int64_t nx = x + s.dx, ny = y + s.dy;
						const int64_t tx = nx < 0 ? -1 : nx == w, ty = ny < 0 ? -1 : ny == h;
						const uint32_t n = uint32_t ((ny - ty * h) * w + nx - tx * w);
						if (tx == 0 && ty == 0)
							reach (n, d + s.length);
						else
						{
							// off the first row or column the number wraps around, to a tile there is not
							const Key to = { k.first + (size_t) ty, k.second + (size_t) tx };
							if (! G.exists (to))
								continue;
							// what is no use to a tile in memory does not make it wait for another turn;
							// one that is not finds out when its turn comes
							const int32_t* const its_g = G.peek (to);
							const double* const its_dist = D.peek (to);
							if ((! its_g || its_g[n]) && (! its_dist || d + s.length < its_dist[n]))
								arrive (to, n, d + s.length);
						}
					}
				}
			}
		}
	}
}

RadialDistributionFeature::RadialDistributionFeature() : FeatureMethod("RadialDistributionFeature")
{
	provide_features ({ Feature2D::FRAC_AT_D, Feature2D::MEAN_FRAC, Feature2D::RADIAL_CV });
}

template <class Cloud>
void RadialDistributionFeature::measure (const Cloud& cloud, const AABB& box, const Fsettings& s, int label, size_t max_tiles)
{
	const double noval = STNGS_NAN(s);
	values_FracAtD.assign (N_RINGS, noval);
	values_MeanFrac.assign (N_RINGS, noval);
	values_RadialCV.assign (N_RINGS, noval);

	if (cloud.size() == 0)
		return;

	// distances are in units of the pixel's smaller side; a size that is not a positive number, or sides
	// so unlike that the square of a distance is out of range, has none
	const double unit = (std::min) (pixel_w, pixel_h),
		ux = pixel_w / unit,
		uy = pixel_h / unit,
		reach_x = ux * (double(box.get_width()) + 1.0),
		reach_y = uy * (double(box.get_height()) + 1.0);
	if (! (unit > 0.0) || ! std::isfinite (reach_x * reach_x + reach_y * reach_y))
		return;

	// the pixels' mask and intensities, in the coordinates of the box
	std::stringstream suffix;
	// the process too: two processes can have equal thread ids, as on macOS, and measure equal labels
	suffix << "_roi" << label << "_pid" << process_id() << "_tid" << std::this_thread::get_id() << ".tiles.nyxus";
	auto file = [&] (const char* what) { return std::string ("radial_") + what + suffix.str(); };
	const size_t W = (size_t) box.get_width(), H = (size_t) box.get_height();
	Mask G (W, H, 0, max_tiles, file ("mask"));
	TiledRaster<PixIntens> I (W, H, 0, max_tiles, file ("intensity"));
	for (const Pixel2& p : cloud)
	{
		box.require_contains (p.x, p.y);
		const size_t x = size_t (p.x - box.get_xmin()), y = size_t (p.y - box.get_ymin()),
			cell = (y % G.tile_h) * G.tile_w + x % G.tile_w;
		const Key k = { y / G.tile_h, x / G.tile_w };
		G.touch (k)[cell] = 1;
		I.touch (k)[cell] = p.inten;
	}
	column_distances (G);

	// the centre: the pixel farthest from the background, the smallest (y, x) on a tie
	size_t cx = 0, cy = 0;
	double farthest = 0.0;
	for_stretches (G, ux, uy, [&] (const Key& first, const std::vector<double>& sq, size_t w)
	{
		for (size_t i = 0; i < sq.size(); i++)
		{
			if (sq[i] == 0.0 || sq[i] < farthest * (1.0 - TIE_TOLERANCE))
				continue;
			const size_t x = first.second * G.tile_w + i % w, y = first.first * G.tile_h + i / w;
			if (sq[i] > farthest * (1.0 + TIE_TOLERANCE) || y < cy || (y == cy && x < cx))
			{
				farthest = sq[i];
				cx = x;
				cy = y;
			}
		}
	});

	Lengths D (W, H, std::numeric_limits<double>::infinity(), max_tiles, file ("paths"));
	path_lengths (G, D, cx, cy, ux, uy);

	// the pixels and the intensity of every sector, ring * N_OCTANTS + octant. The pixels no path
	// reaches are in none. The sums are whole, so they do not depend on the order
	size_t n_pixels[N_RINGS * N_OCTANTS] = {};
	uint64_t intensity[N_RINGS * N_OCTANTS] = {};
	for_stretches (G, ux, uy, [&] (const Key& first, const std::vector<double>& sq, size_t w)
	{
		for (size_t t = 0; t < w / G.tile_w; t++)
		{
			const Key k = { first.first, first.second + t };
			if (! D.exists (k))
				continue;
			const double* const from_centre = D.read (k);
			const PixIntens* const inten = I.read (k);
			for (size_t cell = 0; cell < G.tile_w * G.tile_h; cell++)
			{
				const size_t x = cell % G.tile_w, y = cell / G.tile_w;
				const double dc = from_centre[cell];
				if (std::isinf (dc))
					continue;
				const double sqedge = sq[y * w + t * G.tile_w + x],
					radius = dc / (dc + std::sqrt (sqedge) + RADIUS_OFFSET),
					dx = (double(k.second * G.tile_w + x) - double(cx)) * ux,
					dy = (double(k.first * G.tile_h + y) - double(cy)) * uy;
				const int ring = (std::min) (int (radius * N_RINGS), N_RINGS - 1),
					octant = (dy > 0) + 2 * (dx > 0) + 4 * (std::abs (dy) > std::abs (dx) * (1.0 + TIE_TOLERANCE)),
					sector = ring * N_OCTANTS + octant;
				n_pixels[sector]++;
				intensity[sector] += inten[cell];
			}
		}
	});
	tiles_held = (std::max) ({ G.peak_in_memory(), I.peak_in_memory(), D.peak_in_memory() });

	uint64_t total = 0;
	size_t n_total = 0;
	for (int k = 0; k < N_RINGS * N_OCTANTS; k++)
	{
		total += intensity[k];
		n_total += n_pixels[k];
	}

	for (int ring = 0; ring < N_RINGS; ring++)
	{
		uint64_t ring_intensity = 0;
		size_t n_ring = 0;
		double means[N_OCTANTS], sum = 0.0;
		int n_octants = 0;
		for (int k = ring * N_OCTANTS; k < (ring + 1) * N_OCTANTS; k++)
			if (n_pixels[k])
			{
				ring_intensity += intensity[k];
				n_ring += n_pixels[k];
				means[n_octants] = double(intensity[k]) / double(n_pixels[k]);
				sum += means[n_octants++];
			}

		// a share of a total intensity of 0 is not defined
		if (total > 0)
		{
			values_FracAtD[ring] = double(ring_intensity) / double(total);
			values_MeanFrac[ring] = n_ring ? values_FracAtD[ring] / (double(n_ring) / double(n_total)) : 0.0;
		}

		// a ring without pixels, or without intensity, has no variation
		values_RadialCV[ring] = 0.0;
		if (ring_intensity > 0)
		{
			const double mean = sum / n_octants;
			double sumsq = 0.0;
			for (int k = 0; k < n_octants; k++)
				sumsq += (means[k] - mean) * (means[k] - mean);
			values_RadialCV[ring] = std::sqrt (sumsq / n_octants) / mean;
		}
	}
}

template <class Cloud>
void RadialDistributionFeature::measure_or_zero (LR& r, const Cloud& cloud, const Fsettings& s, size_t max_tiles)
{
	try
	{
		measure (cloud, r.aabb, s, r.label, max_tiles);
	}
	catch (...)
	{
		// the run may go on to its output, which reads a value per ring
		values_FracAtD.assign (N_RINGS, 0.0);
		values_MeanFrac.assign (N_RINGS, 0.0);
		values_RadialCV.assign (N_RINGS, 0.0);
		save_value (r.fvals);
		throw;
	}
}

void RadialDistributionFeature::calculate (LR& r, const Fsettings& s)
{
	measure_or_zero (r, r.raw_pixels, s, Mask::NO_LIMIT);
}

void RadialDistributionFeature::osized_add_online_pixel(size_t x, size_t y, uint32_t intensity) {}

void RadialDistributionFeature::osized_calculate (LR& r, const Fsettings& s, ImageLoader& imlo)
{
	measure_or_zero (r, r.raw_pixels_NT, s, tiles_ooc (r.aabb));
}

void RadialDistributionFeature::save_value(std::vector<std::vector<double>>& fvals)
{
	fvals[(int)Feature2D::FRAC_AT_D] = values_FracAtD;
	fvals[(int)Feature2D::MEAN_FRAC] = values_MeanFrac;
	fvals[(int)Feature2D::RADIAL_CV] = values_RadialCV;
}

void RadialDistributionFeature::extract (LR& r, const Fsettings& s)
{
	RadialDistributionFeature rdf;
	rdf.calculate (r, s);
	rdf.save_value (r.fvals);
}

void RadialDistributionFeature::extract (LR& r, const Fsettings& s, double sx, double sy)
{
	RadialDistributionFeature rdf;
	rdf.pixel_w = sx;
	rdf.pixel_h = sy;
	rdf.calculate (r, s);
	rdf.save_value (r.fvals);
}

size_t RadialDistributionFeature::tiles_ooc (const AABB& box) const
{
	return ooc_tiles ? ooc_tiles : (std::max) (size_t (64), (size_t) box.get_width() / Mask::SIDE + 2);
}

void RadialDistributionFeature::extract_ooc (LR& r, const Fsettings& s, double sx, double sy)
{
	RadialDistributionFeature rdf;
	rdf.pixel_w = sx;
	rdf.pixel_h = sy;
	rdf.measure_or_zero (r, r.raw_pixels_NT, s, rdf.tiles_ooc (r.aabb));
	rdf.save_value (r.fvals);
}

void RadialDistributionFeature::parallel_process_1_batch (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
{
	// a ROI that fails does not keep the others of the batch from being measured
	std::exception_ptr failure;
	for (auto i = start; i < end; i++)
	{
		int lab = (*ptrLabels)[i];
		LR& r = (*ptrLabelData)[lab];
		try
		{
			extract (r, s);
		}
		catch (std::exception const& e)
		{
			std::cerr << "Error while computing the radial distribution over ROI " + std::to_string (lab) + " : " + e.what() + "\n";
			if (! failure)
				failure = std::current_exception();
		}
	}
	if (failure)
		std::rethrow_exception (failure);
}
