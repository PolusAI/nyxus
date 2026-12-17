//
//	Adaptation of Wind-Charm's adaptation of Ilya Goldberg's adaptation 
// of Michael Boland's mb_Znl.c Zernike polynomial based feature extraction (09 Dec 1998)
//                                                                          
//  Revisions:                                                              
//  9-1-04 Tom Macura <tmacura@nih.gov> modified to make the code ANSI C    
//         and work with included complex arithmetic library from           
//         Numerical Recepies in C instead of using the system's C++ STL    
//         Libraries.                                                       
//                                                                          
//  1-29-06 Lior Shamir <shamirl (-at-) mail.nih.gov> modified "factorial"  
//  to a loop, replaced input structure with ImageMatrix class.             
//  2011-04-25 Ilya Goldberg. Optimization due to this function accounting  
//    for 35% of the total wndchrm run-time.  Now ~4x faster.               
//  2012-12-13 Ilya Goldberg. Added 10x faster mb_zernike2D_2               
//    the feature values this algorithm produces are not the same as before 
//    however, the weights assigned to these features in classification     
//    are as good or better than mb_zernike2D                               
//

#define _USE_MATH_DEFINES	 // For M_PI, etc.
#include <complex>
#include <cmath>
#include <cfloat> // Has definition of DBL_EPSILON
#include <assert.h>
#include <stdio.h>
#include "specfunc.h"

#include "../environment.h"
#include "image_matrix.h"

#include <unordered_map>
#include "../roi_cache.h"
#include "zernike.h"

using namespace Nyxus;

namespace
{
	// The coefficients of Singh & Walia's three-term recurrence for the radial polynomials, indexed
	// [n][m]. They depend on n and m only, so one set serves every ROI; recurrence_tables() builds it
	// on first use as a function-local static, whose initialisation C++ runs exactly once even when
	// ROIs on several threads reach it together.
	struct ZernikeRecurrenceTables
	{
		double H1[MAX_L][MAX_L] = {}, H2[MAX_L][MAX_L] = {}, H3[MAX_L][MAX_L] = {};

		ZernikeRecurrenceTables()
		{
			for (int n = 0; n < MAX_L; n++)
				for (int m = 0; m < n; m++)
				{
					H3[n][m] = -(double)(4.0 * (m + 2.0) * (m + 1.0)) / (double)((n + m + 2.0) * (n - m));
					H2[n][m] = ((double)(H3[n][m] * (n + m + 4.0) * (n - m - 2.0)) / (double)(4.0 * (m + 3.0))) + (m + 2.0);
					H1[n][m] = ((double)((m + 4.0) * (m + 3.0)) / 2.0) - ((m + 4.0) * H2[n][m]) + ((double)(H3[n][m] * (n + m + 6.0) * (n - m - 4.0)) / 8.0);
				}
		}
	};

	const ZernikeRecurrenceTables& recurrence_tables()
	{
		static const ZernikeRecurrenceTables tables;
		return tables;
	}
}

#ifdef ZERNIKE_OF_BINARY
#define INTEN(x) x != 0 ? 1.0 : 0
#else
#define INTEN(x) x
#endif

ZernikeFeature::ZernikeFeature() : FeatureMethod("ZernikeFeature")
{
	provide_features ({ Feature2D::ZERNIKE2D });
}

void ZernikeFeature::osized_add_online_pixel (size_t x, size_t y, uint32_t intensity) {} // Not supporting

void ZernikeFeature::save_value (std::vector<std::vector<double>>& fvals)
{
	fvals[(int)Feature2D::ZERNIKE2D].clear();
	for (int i=0; i<ZernikeFeature::NUM_FEATURE_VALS; i++)
	{
		auto f = coeffs[i];
		fvals[(int)Feature2D::ZERNIKE2D].push_back(f);
	}
}

/*  
	Zernike moment generating function.  The moment of degree n and
	angular dependence l for the pixels defined by coordinate vectors
	X and Y and intensity vector P.  X, Y, and P must have the same length
*/

void ZernikeFeature::mb_Znl (double* X, double* Y, double* P, int size, double D, double m10_m00, double m01_m00, double R, double psum, double* zvalues, long* output_size)
{
	static double LUT[MAX_LUT];
	static int n_s[MAX_Z], l_s[MAX_Z];
	static char init_lut = 0;

	double x, y, p;   /* individual values of X, Y, P */
	int i, m, theZ, theLUT, numZ = 0;
	int n = 0, l = 0;
	using namespace std;

	complex<double> sum[MAX_Z];
	complex<double> Vnl;


	// The LUT indexes don't work unless D == MAX_D
	// To make it more flexible, store the LUT by [m][n][l].  Needs [(D+1)/2][D+1][D+1] of storage.
	// Other hard-coded D values should just need changing MAX_D, MAX_Z and MAX_LUT above.
	assert(D == MAX_D);

	if (! init_lut) 
	{
		theZ = 0;
		theLUT = 0;
		for (n = 0; n <= MAX_D; n++) 
		{
			for (l = 0; l <= n; l++) 
			{
				if ((n - l) % 2 == 0) 
				{
					for (m = 0; m <= (n - l) / 2; m++) 
					{
						LUT[theLUT] = pow((double)-1.0, (double)m) * ((long double)gsl_sf_fact(n - m) / ((long double)gsl_sf_fact(m) * (long double)gsl_sf_fact((n - 2 * m + l) / 2) *
							(long double)gsl_sf_fact((n - 2 * m - l) / 2)));
						theLUT++;
					}
					n_s[theZ] = n;
					l_s[theZ] = l;
					theZ++;
				}
			}
		}
		init_lut = 1;
	}

	// Get the number of Z values, and clear the sums.
	for (n = 0; n <= D; n++) 
	{
		for (l = 0; l <= n; l++) 
		{
			if ((n - l) % 2 == 0) 
			{
				sum[numZ] = complex<double>(0.0, 0.0);
				numZ++;
			}
		}
	}

	for (i = 0; i < size; i++) 
	{
		x = (X[i] - m10_m00) / R;
		y = (Y[i] - m01_m00) / R;
		double sqr_x2y2 = sqrt(x * x + y * y);
		if (sqr_x2y2 > 1.0) continue;

		p = P[i] / psum;
		double atan2yx = atan2(y, x);
		theLUT = 0;
		for (theZ = 0; theZ < numZ; theZ++) 
		{
			n = n_s[theZ];
			l = l_s[theZ];
			Vnl = complex<double>(0.0, 0.0);
			for (m = 0; m <= (n - l) / 2; m++) 
			{
				Vnl += (polar(1.0, l * atan2yx) * LUT[theLUT] * pow(sqr_x2y2, (double)(n - 2 * m)));
				theLUT++;
			}
			sum[theZ] += (conj(Vnl) * p);
		}
	}

	double preal, pimag;
	for (theZ = 0; theZ < numZ; theZ++) 
	{
		sum[theZ] *= ((n_s[theZ] + 1) / M_PI);
		preal = real(sum[theZ]);
		pimag = imag(sum[theZ]);
		zvalues[theZ] = fabs(sqrt(preal * preal + pimag * pimag));
	}

	*output_size = numZ;
}

/*
  Algorithms for fast computation of Zernike moments and their numerical stability
  Chandan Singh and Ekta Walia, Image and Vision Computing 29 (2011) 251�259

  Implemented from pseudo-code by Ilya Goldberg 2011-04-27
  This code is 10x faster than the previous code, and 50x faster than previous unoptimized code.
  200 x 200 image 2 GHz CoreDuo (ms):
  3813 previous unoptimized
   877 previous optimized
	75 this implementation
  The values of the returned features are different, but their Fischer scores are slightly
  better on average than the previous version, and they produce better classification in problems
  where zernike features are useful.
*/

void ZernikeFeature::mb_zernike2D (const ImageMatrix& Im, double order, double rad, double* zvalues, double sx, double sy) 
{
	int cols = Im.width;
	int rows = Im.height;
	readOnlyPixels I_pix_plane = Im.ReadablePixels();

	int L, D;

	// N is the smaller of Im.width and Im.height, in units of length
	double N = (std::min) (Im.width * sx, Im.height * sy);
	//--alternatively-- N = Im.width > Im.height ? Im.width : Im.height; //MM: This change is needed for bounding box implementations to ensure disk is covering the entire area of the Image

	if (order > 0) 
		L = (int)order;
	else 
		L = 15;
	assert(L < MAX_L);

	if (!(rad > 0.0)) 
		rad = N;
	D = (int)(rad * 2);

	const ZernikeRecurrenceTables& tables = recurrence_tables();
	const auto& H1 = tables.H1;
	const auto& H2 = tables.H2;
	const auto& H3 = tables.H3;

	double COST[MAX_L], SINT[MAX_L], R[MAX_L];
	double Rn, Rnm, Rnm2, Rnnm2, Rnmp2, Rnmp4;

	double a, b, x, y, area, r, r2, f, const_t;
	int n, m, i, j;

	double AR[MAX_L][MAX_L], AI[MAX_L][MAX_L];

	double sum = 0;

	// compute x/0, y/0 and 0/0 moments to center the unit circle on the centroid
	double moment10 = 0.0, moment00 = 0.0, moment01 = 0.0;
	double intensity;
	for (i = 0; i < cols; i++)
		for (j = 0; j < rows; j++) 
		{
			if (std::isnan((double)I_pix_plane.yx(j, i))) 
				continue; //MM
			intensity = INTEN(I_pix_plane.yx(j,i));
			sum += intensity;
			moment10 += (i + 1) * intensity;
			moment00 += intensity;
			moment01 += (j + 1) * intensity;
		}
	double m10_m00 = moment10 / moment00;
	double m01_m00 = moment01 / moment00;

	// Zero-out the Zernike moment accumulators
	for (n = 0; n <= L; n++) 
	{
		for (m = 0; m <= n; m++) 
		{
			AR[n][m] = AI[n][m] = 0.0;
		}
	}

	area = M_PI * rad * rad;
	for (i = 0; i < cols; i++) 
	{
		// In the paper, the center of the unit circle was the center of the image
		//	x = (double)(2*i+1-N)/(double)D;
		x = ((i + 1 - m10_m00) * sx) / rad;
		for (j = 0; j < rows; j++) 
		{
			if (std::isnan((double)I_pix_plane.yx(j, i))) 
				continue; //MM

		// In the paper, the center of the unit circle was the center of the image
		//	y = (double)(2*j+1-N)/(double)D;
			y = ((j + 1 - m01_m00) * sy) / rad;
			r2 = x * x + y * y;
			r = sqrt(r2);
			if (r > 1.0)
				continue;

			// compute contribution to Zernike moments for all
			// orders and repetitions by the pixel at (i,j)
			// In the paper, the intensity was the raw image intensity
			f = INTEN(I_pix_plane.yx(j,i)) / sum;

			// The pixel at the disk centre. Its angle is undefined, and the recurrence below divides
			// by r2, so it is summed here: R_nm(0) is (-1)^(n/2) for m = 0 and 0 for every m > 0, so
			// it adds to the m = 0 moments only, whose angular term is 1 at any angle.
			if (r < DBL_EPSILON)
			{
				for (n = 0; n <= L; n += 2)
					AR[n][0] += (n + 1) * f / M_PI * ((n / 2) % 2 == 0 ? 1.0 : -1.0);
				continue;
			}

			/*compute all powers of r and save in a table */
			R[0] = 1;
			for (n = 1; n <= L; n++) 
				R[n] = r * R[n - 1];
			// COST[m] and SINT[m] carry the angular term of repetition m, so the tables start at
			// m = 0 -- cos(0) and sin(0) -- and the angle-addition recurrence below walks them up
			// one repetition at a time from cos(theta), sin(theta).
			a = x / r;
			b = y / r;
			COST[0] = 1.0;
			SINT[0] = 0.0;
			for (m = 1; m <= L; m++) 
			{
				COST[m] = a * COST[m - 1] - b * SINT[m - 1];
				SINT[m] = a * SINT[m - 1] + b * COST[m - 1];
			}

			Rnmp2 = Rnm2 = 0;
			for (n = 0; n <= L; n++) 
			{
				// In the paper, this was divided by the area in pixels
				// seemed that pi was supposed to be the area of a unit circle.
				const_t = (n + 1) * f / M_PI;
				Rn = R[n];
				if (n >= 2) 
					Rnm2 = R[n - 2];
				for (m = n; m >= 0; m -= 2) 
				{
					if (m == n) 
					{
						Rnm = Rn;
						Rnmp4 = Rn;
					}
					else 
						if (m == n - 2) 
						{
							Rnnm2 = n * Rn - (n - 1) * Rnm2;
							Rnm = Rnnm2;
							Rnmp2 = Rnnm2;
						}
						else 
						{
							Rnm = H1[n][m] * Rnmp4 + (H2[n][m] + (H3[n][m] / r2)) * Rnmp2;
							Rnmp4 = Rnmp2;
							Rnmp2 = Rnm;
						}
					AR[n][m] += const_t * Rnm * COST[m];
					AI[n][m] -= const_t * Rnm * SINT[m];
				}
			}
		}
	}

	int numZ = 0;
	for (n = 0; n <= L; n++) 
	{
		for (m = 0; m <= n; m++) 
		{
			if ((n - m) % 2 == 0) 
			{
				AR[n][m] *= AR[n][m];
				AI[n][m] *= AI[n][m];
				zvalues[numZ] = fabs(sqrt(AR[n][m] + AI[n][m]));
				numZ++;
			}
		}
	}
}

void ZernikeFeature::calculate (LR& r, const Fsettings& s)
{
	// intercept blank ROIs
	if (r.aux_min == r.aux_max)
	{
		// assign(), not resize(): this feature method instance is reused across ROIs on the
		// out-of-core path, so coeffs may already hold NUM_FEATURE_VALS moments from a previous
		// (non-degenerate) ROI. resize() to the same length is a no-op that would leave those stale
		// values in place and report them here; assign() overwrites every element with the sentinel.
		coeffs.assign(ZernikeFeature::NUM_FEATURE_VALS, STNGS_NAN(s));
		return;
	}

	// Allocate the results buffer
	coeffs.resize (ZernikeFeature::NUM_FEATURE_VALS, 0);

	// Calculate features
	mb_zernike2D (r.aux_image_matrix, ZernikeFeature::ZERNIKE2D_ORDER, 0/*rad*/, coeffs.data(), pixel_w, pixel_h);
}

void ZernikeFeature::extract (LR& r, const Fsettings& s)
{
	ZernikeFeature f;
	f.calculate (r, s);
	f.save_value (r.fvals);
}

void ZernikeFeature::extract (LR& r, const Fsettings& s, double sx, double sy)
{
	ZernikeFeature f;
	f.pixel_w = sx;
	f.pixel_h = sy;
	f.calculate (r, s);
	f.save_value (r.fvals);
}

void ZernikeFeature::parallel_process_1_batch (size_t firstitem, size_t lastitem, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
{
	for (auto i = firstitem; i < lastitem; i++)
	{
		int lab = (*ptrLabels)[i];
		LR& r = (*ptrLabelData)[lab];
		extract (r, s);
	}
}

