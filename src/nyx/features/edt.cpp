#include <algorithm>
#include "edt.h"

namespace Nyxus
{
	namespace
	{
		// A cell no site reaches. Distinguished from a real distance so that the row pass can leave
		// siteless columns out of its envelope instead of feeding it a sentinel magnitude.
		constexpr int64_t NO_SITE = -1;

		// Whether the rational a1/b1 is at most a2/b2, both denominators positive. Cross-multiplied
		// so that the envelope's breakpoints stay in integer arithmetic and cannot round to the
		// wrong side of a comparison.
		template <typename T>
		inline bool ratio_le (T a1, T b1, T a2, T b2)
		{
			return a1 * b2 <= a2 * b1;
		}

		// The lower envelope of the parabolas f(q) = wx*(x - q)^2 + wy*g(q)^2 over one row of W cells,
		// g(q) being the distance in rows to the nearest site of column q, or NO_SITE. 'wx' and 'wy'
		// are the squared pixel sizes. T is int64_t on the unit grid, where the envelope is integer
		// arithmetic throughout, and double for other pixel sizes.
		template <typename T>
		struct RowEnvelope
		{
			std::vector<size_t> v;		// the envelope's parabola vertices, left to right
			std::vector<T> zn, zd;		// breakpoint between v[k-1] and v[k], as a rational

			explicit RowEnvelope (size_t W) : v (W), zn (W), zd (W) {}

			// Writes the envelope's value at every cell of the row. At least one column has a site.
			void solve (const std::vector<int64_t>& g, T wx, T wy, T* row)
			{
				const size_t W = v.size();
				auto height = [&] (size_t q) { return wy * (T)(g[q] * g[q]) + wx * (T)((int64_t)q * (int64_t)q); };

				int k = -1;
				for (size_t q = 0; q < W; q++)
				{
					if (g[q] == NO_SITE)
						continue;

					if (k < 0)
					{
						k = 0;
						v[0] = q;
						continue;
					}

					while (true)
					{
						T num = height (q) - height (v[k]),
							den = 2 * wx * (T)((int64_t)q - (int64_t)v[k]);

						// The new parabola takes over left of the previous breakpoint, so that
						// breakpoint and the parabola it belonged to leave the envelope.
						if (k > 0 && ratio_le (num, den, zn[k], zd[k]))
						{
							k--;
							continue;
						}

						k++;
						v[k] = q;
						zn[k] = num;
						zd[k] = den;
						break;
					}
				}

				// Walk the row left to right, advancing through the envelope's segments.
				int kmax = k;
				k = 0;
				for (size_t q = 0; q < W; q++)
				{
					while (k < kmax && zn[k + 1] < (T)(int64_t)q * zd[k + 1])
						k++;

					int64_t dx = (int64_t)q - (int64_t)v[k],
						gv = g[v[k]];
					row[q] = wx * (T)(dx * dx) + wy * (T)(gv * gv);
				}
			}
		};

		// Indices 0..n-1 grouped by key(i) in [0, n_buckets), ascending within a group: bucket b's are
		// order[first[b]] .. order[first[b + 1] - 1]
		template <typename Key>
		void bucket (size_t n, size_t n_buckets, Key key, std::vector<size_t>& first, std::vector<size_t>& order)
		{
			first.assign (n_buckets + 1, 0);
			order.resize (n);
			for (size_t i = 0; i < n; i++)
				first[key (i) + 1]++;
			for (size_t b = 0; b < n_buckets; b++)
				first[b + 1] += first[b];
			std::vector<size_t> next (first.begin(), first.end() - 1);
			for (size_t i = 0; i < n; i++)
				order[next[key (i)]++] = i;
		}

		// exact_sqdists_to_sites() by searching the rows around each pixel, nearest first, until a row's
		// own distance is no less than the best found. Cheap for pixels near a site, however large the
		// box is. Gives up, returning false, after visiting 'max_visits' rows.
		template <typename T>
		bool sqdists_by_near_rows (
			const std::vector<Pixel2>& cloud,
			const std::vector<Pixel2>& sites,
			StatsInt ymin,
			size_t H,
			T wx,
			T wy,
			size_t max_visits,
			std::vector<double>& sqdist)
		{
			// each row's site columns, ascending
			std::vector<size_t> first, order;
			bucket (sites.size(), H, [&] (size_t i) { return (size_t)(sites[i].y - ymin); }, first, order);
			std::vector<int64_t> siteCol (sites.size());
			for (size_t i = 0; i < order.size(); i++)
				siteCol[i] = (int64_t)sites[order[i]].x;
			for (size_t y = 0; y < H; y++)
				std::sort (siteCol.begin() + first[y], siteCol.begin() + first[y + 1]);

			size_t visits = 0;
			for (size_t i = 0; i < cloud.size(); i++)
			{
				const int64_t x = (int64_t)cloud[i].x, y = (int64_t)cloud[i].y - (int64_t)ymin;
				bool found = false;
				T best = 0;
				auto visit = [&] (int64_t r, T rowDist)
				{
					if (r < 0 || r >= (int64_t)H)
						return;
					visits++;
					const auto lo = siteCol.begin() + first[r], hi = siteCol.begin() + first[r + 1],
						at = std::lower_bound (lo, hi, x);
					for (auto it : { at, at == lo ? hi : at - 1 })
						if (it != hi)
						{
							const int64_t dx = *it - x;
							const T d = wx * (T)(dx * dx) + rowDist;
							if (! found || d < best)
								best = d;
							found = true;
						}
				};
				for (int64_t dy = 0; dy < (int64_t)H; dy++)
				{
					const T rowDist = wy * (T)(dy * dy);
					if (found && rowDist >= best)
						break;
					visit (y - dy, rowDist);
					if (dy)
						visit (y + dy, rowDist);
				}
				if (visits > max_visits)
					return false;
				sqdist[i] = (double) best;
			}
			return true;
		}

		// exact_sqdists_to_sites() by row envelopes. A site row list per column, read top to bottom as
		// the rows advance, gives each row its column distances without a raster of the box.
		template <typename T>
		void sqdists_by_rows (
			const std::vector<Pixel2>& cloud,
			const std::vector<Pixel2>& sites,
			StatsInt xmin,
			StatsInt ymin,
			size_t W,
			size_t H,
			T wx,
			T wy,
			std::vector<double>& sqdist)
		{
			// Each row's pixels are a list: 'firstPixel' holds a row's first pixel and, until the row is
			// solved, a pixel's 'sqdist' holds the next one. An index of the pixels beside the result
			// would cost a large cloud as much memory again. A double holds every index exactly.
			const size_t END = cloud.size();
			std::vector<size_t> firstPixel (H, END);
			for (size_t i = cloud.size(); i-- > 0; )
			{
				size_t& first = firstPixel[(size_t)(cloud[i].y - ymin)];
				sqdist[i] = (double) first;
				first = i;
			}

			std::vector<size_t> colFirst, colSites;
			bucket (sites.size(), W, [&] (size_t i) { return (size_t)(sites[i].x - xmin); }, colFirst, colSites);

			// each column's site rows, ascending
			std::vector<int64_t> siteRow (sites.size());
			for (size_t i = 0; i < colSites.size(); i++)
				siteRow[i] = (int64_t)sites[colSites[i]].y - (int64_t)ymin;
			for (size_t x = 0; x < W; x++)
				std::sort (siteRow.begin() + colFirst[x], siteRow.begin() + colFirst[x + 1]);

			std::vector<size_t> below (colFirst.begin(), colFirst.end() - 1);	// per column, the first site at or below the row
			std::vector<int64_t> g (W);
			std::vector<T> row (W);
			RowEnvelope<T> env (W);

			for (size_t y = 0; y < H; y++)
			{
				if (firstPixel[y] == END)
					continue;

				for (size_t x = 0; x < W; x++)
				{
					size_t& s = below[x];
					while (s < colFirst[x + 1] && siteRow[s] < (int64_t)y)
						s++;
					g[x] = NO_SITE;
					if (s < colFirst[x + 1])
						g[x] = siteRow[s] - (int64_t)y;
					if (s > colFirst[x] && (g[x] == NO_SITE || (int64_t)y - siteRow[s - 1] < g[x]))
						g[x] = (int64_t)y - siteRow[s - 1];
				}

				env.solve (g, wx, wy, row.data());
				for (size_t i = firstPixel[y]; i != END; )
				{
					const size_t next = (size_t) sqdist[i];
					sqdist[i] = (double) row[(size_t)(cloud[i].x - xmin)];
					i = next;
				}
			}
		}
	}

	void exact_sqedt (
		const std::vector<Pixel2>& sites,
		StatsInt xmin,
		StatsInt ymin,
		size_t W,
		size_t H,
		std::vector<int64_t>& sqdist)
	{
		sqdist.assign (W * H, NO_SITE);

		if (W == 0 || H == 0)
			return;

		// Mark the sites falling inside the raster. A site is the only cell that ends either pass
		// holding zero, which is what the later passes recognize it by.
		bool any = false;
		for (const auto& s : sites)
		{
			int64_t x = (int64_t)s.x - (int64_t)xmin,
				y = (int64_t)s.y - (int64_t)ymin;
			if (x < 0 || y < 0 || x >= (int64_t)W || y >= (int64_t)H)
				continue;
			sqdist[(size_t)y * W + (size_t)x] = 0;
			any = true;
		}

		// With no site inside the raster every distance is undefined. Leave the buffer marked so and
		// let the caller decide, rather than inventing a finite value.
		if (! any)
			return;

		// Column pass: the vertical distance to the nearest site in the same column, by a forward and
		// a backward sweep, in place. A column with no site keeps NO_SITE throughout.
		for (size_t x = 0; x < W; x++)
		{
			int64_t d = NO_SITE;
			for (size_t y = 0; y < H; y++)
			{
				size_t i = y * W + x;
				if (sqdist[i] == 0)
					d = 0;
				else
				{
					if (d != NO_SITE)
						d++;
					sqdist[i] = d;
				}
			}

			d = NO_SITE;
			for (size_t y = H; y-- > 0; )
			{
				size_t i = y * W + x;
				if (sqdist[i] == 0)
					d = 0;
				else
				{
					if (d != NO_SITE)
						d++;
					if (d != NO_SITE && (sqdist[i] == NO_SITE || d < sqdist[i]))
						sqdist[i] = d;
				}
			}
		}

		// Row pass: the lower envelope of the parabolas f(q) = (x - q)^2 + g(q)^2 raised at every
		// column q the column pass reached. Every row has at least one, because a column carrying a
		// site is finite at every row, so every cell resolves to a finite distance.
		std::vector<int64_t> g (W);		// the row's column-pass distances, read while the row is overwritten
		RowEnvelope<int64_t> env (W);

		for (size_t y = 0; y < H; y++)
		{
			int64_t* row = &sqdist[y * W];
			std::copy (row, row + W, g.begin());

			env.solve (g, (int64_t)1, (int64_t)1, row);
		}
	}

	void exact_sqdists_to_sites (
		const std::vector<Pixel2>& cloud,
		const std::vector<Pixel2>& sites,
		double sx,
		double sy,
		std::vector<double>& sqdist)
	{
		sqdist.assign (cloud.size(), 0.0);
		if (cloud.empty() || sites.empty())
			return;

		// the box spans both, as a site need not lie within the cloud's extent
		StatsInt xmin = cloud[0].x, xmax = cloud[0].x, ymin = cloud[0].y, ymax = cloud[0].y;
		for (const auto* pixels : { &cloud, &sites })
			for (const auto& p : *pixels)
			{
				xmin = std::min (xmin, p.x);
				xmax = std::max (xmax, p.x);
				ymin = std::min (ymin, p.y);
				ymax = std::max (ymax, p.y);
			}
		const size_t W = (size_t)(xmax - xmin) + 1,
			H = (size_t)(ymax - ymin) + 1;

		// The search visits few rows when the pixels lie near sites, as in a thin ROI; the envelopes
		// pass every cell of the box's rows that hold cloud pixels, whatever the distances are. A visit
		// takes 0.3 to 0.5 of the time of a cell (disks of radius 12 to 1000), so stopping the search at
		// as many visits as there are such cells adds at most about half of the envelopes' own time.
		std::vector<char> holds_pixels (H, 0);
		for (const auto& p : cloud)
			holds_pixels[(size_t)(p.y - ymin)] = 1;
		const size_t envelope_cells = W * (size_t) std::count (holds_pixels.begin(), holds_pixels.end(), 1);
		auto measure = [&] (auto wx, auto wy)
		{
			if (! sqdists_by_near_rows (cloud, sites, ymin, H, wx, wy, envelope_cells, sqdist))
				sqdists_by_rows (cloud, sites, xmin, ymin, W, H, wx, wy, sqdist);
		};
		if (sx == 1.0 && sy == 1.0)
			measure ((int64_t)1, (int64_t)1);
		else
			measure (sx * sx, sy * sy);
	}
}
