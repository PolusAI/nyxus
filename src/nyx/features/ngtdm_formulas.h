#pragma once

#include <algorithm>
#include <cmath>
#include <vector>
#include "pixel.h"

// The five NGTDM features of a built matrix, shared by the 2D (ngtdm.cpp) and 3D (3d_ngtdm.cpp)
// families, as the IBSI reference manual defines them (ibsi.readthedocs.io, "Neighbourhood grey tone
// difference based features", IPET).
//
// Row k of the matrix holds grey level I[k] (ascending), its probability P[k] = n_k / Nvc and its
// neighbourhood-difference sum S[k]. Ngp is the number of rows with P[k] > 0, Nvc the number of
// pixels or voxels with at least one neighbour, and Nvp the number of those whose neighbourhood mean
// is positive. Every function expects a non-empty matrix (Nvc > 0); a matrix with no row is undefined
// for all five, and the callers report it as the soft-NaN value without calling these.
//
// Contrast, busyness, complexity and strength loop over every pair of rows, empty ones included.
namespace Nyxus
{
	namespace NgtdmFormulas
	{
		/// @brief Number of entries of 'N' greater than 0: the rows of the matrix that are non-empty.
		inline int count_nonempty_rows (const std::vector<int>& N)
		{
			return (int) std::count_if (N.begin(), N.end(), [](int n) { return n > 0; });
		}

		/// @brief Coarseness (QCDE), 1 / sum p_i s_i. IBSI: "Because sum p_i s_i potentially evaluates
		/// to 0, the maximum coarseness value is set to an arbitrary number of 10^6", so a sum below
		/// 10^-6 gives 10^6.
		inline double coarseness (const std::vector<double>& P, const std::vector<double>& S)
		{
			double sum = 0.0;
			for (size_t i = 0; i < P.size(); i++)
				sum += P[i] * S[i];
			if (sum < 1e-6)
				return 1e6;
			return 1.0 / sum;
		}

		/// @brief Contrast (65HE). IBSI: "If N_g,p = 1, F_ngt.contrast = 0". The normaliser
		/// Ngp (Ngp - 1) is taken in double: as an int product it overflows from 46,342 levels.
		inline double contrast (const std::vector<PixIntens>& I, const std::vector<double>& P, const std::vector<double>& S, int Ngp, double Nvc)
		{
			if (Ngp <= 1)
				return 0.0;

			double sum = 0.0;
			for (size_t i = 0; i < I.size(); i++)
			{
				double ival = (double) I[i];
				for (size_t j = 0; j < I.size(); j++)
				{
					double jval = (double) I[j];
					sum += P[i] * P[j] * (ival - jval) * (ival - jval);
				}
			}
			double term1 = sum / (double(Ngp) * double(Ngp - 1));

			double sumS = 0.0;
			for (double s : S)
				sumS += s;
			double term2 = sumS / Nvc;

			return term1 * term2;
		}

		/// @brief Busyness (NQ30), sum p_i s_i / sum_i sum_j |i p_i - j p_j| over p_i, p_j != 0. IBSI:
		/// "If N_g,p = 1, F_ngt.busyness = 0". The denominator is also 0 with more levels when every
		/// i p_i is equal; IBSI gives no value there, and busyness is 0, as MIRP and PyRadiomics return
		/// for a denominator that is exactly 0.
		///
		/// Whether every i p_i is equal is decided on the integer products i n_i (p_i = n_i / Nvc), in
		/// 64 bits, where a level and a count each fit in 32. In double, products that are equal can
		/// round apart: levels 1 and 5 at counts 5 and 1 give 1 * (5/6) - 5 * (1/6) = 1.1e-16, and the
		/// quotient about 10^16, which MIRP and PyRadiomics both return for that ROI. Where two products
		/// differ, they differ by at least 1 / Nvc, so the denominator taken in double is not near 0.
		inline double busyness (const std::vector<PixIntens>& I, const std::vector<int>& N, const std::vector<double>& P, const std::vector<double>& S, int Ngp)
		{
			if (Ngp <= 1)
				return 0.0;

			bool all_equal = true, seen = false;
			unsigned long long first = 0;
			for (size_t i = 0; i < I.size() && all_equal; i++)
			{
				if (N[i] <= 0)
					continue;
				const unsigned long long g = (unsigned long long) I[i] * (unsigned long long) N[i];
				if (!seen)
				{
					first = g;
					seen = true;
				}
				else if (g != first)
					all_equal = false;
			}
			if (all_equal)
				return 0.0;

			double sum1 = 0.0;
			for (size_t i = 0; i < P.size(); i++)
				sum1 += P[i] * S[i];

			double sum2 = 0.0;
			for (size_t i = 0; i < I.size(); i++)
			{
				double ival = (double) I[i];
				for (size_t j = 0; j < I.size(); j++)
				{
					double jval = (double) I[j];
					if (P[i] != 0 && P[j] != 0)
						sum2 += std::abs (P[i] * ival - P[j] * jval);
				}
			}

			return sum1 / sum2;
		}

		/// @brief Complexity (HDEZ). IBSI gives no special case: a matrix with one non-empty row
		/// has no pair of distinct levels, and the value is 0.
		inline double complexity (const std::vector<PixIntens>& I, const std::vector<double>& P, const std::vector<double>& S, double Nvp)
		{
			double sum = 0.0;
			for (size_t i = 0; i < I.size(); i++)
			{
				double ival = (double) I[i];
				for (size_t j = 0; j < I.size(); j++)
				{
					double jval = (double) I[j];
					if (P[i] != 0 && P[j] != 0)
						sum += std::abs (ival - jval) * (P[i] * S[i] + P[j] * S[j]) / (P[i] + P[j]);
				}
			}
			return sum / Nvp;
		}

		/// @brief Strength (1X9X). IBSI: "If sum s_i = 0, F_ngt.strength = 0".
		inline double strength (const std::vector<PixIntens>& I, const std::vector<double>& P, const std::vector<double>& S)
		{
			double sumS = 0.0;
			for (double s : S)
				sumS += s;
			if (sumS == 0)
				return 0.0;

			double sum = 0.0;
			for (size_t i = 0; i < I.size(); i++)
			{
				double ival = (double) I[i];
				for (size_t j = 0; j < I.size(); j++)
				{
					double jval = (double) I[j];
					if (P[i] != 0 && P[j] != 0)
						sum += (P[i] + P[j]) * (ival - jval) * (ival - jval);
				}
			}
			return sum / sumS;
		}
	}
}
