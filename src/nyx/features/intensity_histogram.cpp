#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include "../constants.h"
#include "../environment.h"
#include "../helpers/helpers.h"
#include "../slideprops.h"
#include "intensity_histogram.h"
#include "pixel.h"

using namespace Nyxus;

bool IntensityHistogramFeatures::required (const FeatureSet& fs)
{
	return fs.anyEnabled (IntensityHistogramFeatures::featureset);
}

IntensityHistogramFeatures::IntensityHistogramFeatures() : FeatureMethod("IntensityHistogramFeatures")
{
	provide_features (IntensityHistogramFeatures::featureset);
}

void IntensityHistogramFeatures::fill_invalid (double nan_val)
{
	result_.clear();
	result_.reserve (featureset.size());
	for (auto fc : featureset)
		result_.push_back ({ (int)fc, nan_val });
}

// IBSI Intensity Histogram core: all 46 features are derived from a single N-bin
// histogram. Pixels are binned over the grey-level range [greyMin, greyMax]; the bin
// geometry and the _VAL features are reported in the mapped domain [minVal, maxVal].
template <class Pixelcloud>
void IntensityHistogramFeatures::compute (const Pixelcloud& pixels, double greyMin, double greyMax, size_t count, int nbins,
                                          double nan_val, double pscale, double poffset)
{
	const int N = nbins;
	const double minVal = poffset + pscale * greyMin,
		maxVal = poffset + pscale * greyMax;
	const double range = maxVal - minVal;
	const double binWidth = range / double(N);

	// --- Build the N-bin frequency histogram. A pixel's bin (0-based) is IBSI's fixed bin number,
	// floor(N (v - min) / (max - min)), clamped to [0, N-1] so that v == max folds into the last bin.
	// The map to the slide's domain is increasing and affine, so the bin is the same over the stored
	// grey level as over the mapped value, and it is taken over the grey level by fixed_bin_index(),
	// exact in 64-bit integers at any bin count. A pixel exactly on a bin edge lands in the bin that
	// edge opens, as in MIRP.
	const uint32_t greyLo = (uint32_t) greyMin,
		greySpan = (uint32_t) greyMax - greyLo;
	std::vector<double> freq ((size_t)N, 0.0);
	const size_t M = pixels.size();
	for (size_t j = 0; j < M; j++)
	{
		uint64_t idx = Nyxus::fixed_bin_index ((uint32_t) pixels[j].inten, greyLo, greySpan, (uint32_t) N);
		if (idx >= (uint64_t) N) idx = N - 1;
		freq[(size_t)idx] += 1.0;
	}

	const double totalFrequency = (double) count;

	// bin geometry
	auto binMin    = [&](int i) { return minVal + double(i) * binWidth; };
	auto binMax    = [&](int i) { return minVal + double(i + 1) * binWidth; };
	auto binCenter = [&](int i) { return minVal + (double(i) + 0.5) * binWidth; };

	// Histogram quantile (1D), interpolated within the bin, and the bin it names (0-based). The bin
	// is the one the walk stops in, except that a quantile exactly on that bin's upper edge names the
	// next bin, as a value on an edge does. It is decided from the walk's own cumulative shares
	// rather than by binning the interpolated value, which is rebuilt in floating point and can come
	// out on either side of the edge. The position within the bin is taken from pixel counts, which
	// are exact, so its rounding error does not grow when the bin holds a small share of the ROI.
	struct Quantile { double value; int index; };
	auto quantile = [&](double p) -> Quantile
	{
		double cumulated = 0.0, cumulated_prev = 0.0, p_n, f_n = 0.0, mn, mx, interval;
		if (p < 0.5)
		{
			int n = 0; p_n = 0.0;
			do
			{
				f_n = freq[(size_t)n];
				cumulated_prev = cumulated;
				cumulated += f_n;
				p_n = cumulated / totalFrequency;
				++n;
			} while (n < N && p_n < p);
			mn = binMin (n - 1); mx = binMax (n - 1); interval = mx - mn;
			const int bin = (p_n == p && n < N) ? n : n - 1;
			return { mn + ((p * totalFrequency - cumulated_prev) / f_n) * interval, bin };
		}
		else
		{
			int n = N - 1, m = 0; p_n = 1.0;
			do
			{
				f_n = freq[(size_t)n];
				cumulated_prev = cumulated;
				cumulated += f_n;
				p_n = 1.0 - cumulated / totalFrequency;
				--n; ++m;
			} while (m < N && p_n > p);
			mn = binMin (n + 1); mx = binMax (n + 1); interval = mx - mn;
			// the walk stops at the first bin whose lower edge is at or below p, so the quantile is
			// inside that bin or on its lower edge, which the bin owns
			return { mx - ((totalFrequency - p * totalFrequency - cumulated_prev) / f_n) * interval, n + 1 };
		}
	};

	// Median -> the bin where the running count first exceeds count/2; its value is that bin's
	// center (bin-center median, NOT an interpolated quantile)
	auto medianFromBins = [&]() -> int
	{
		double total = 0.0;
		double half = double (count / 2);	// integer division
		int bin = 0;
		while (total <= half && bin < N)
		{
			total += freq[(size_t)bin];
			++bin;
		}
		--bin;
		return bin;
	};

	const double Log2 = std::log (2.0);

	// Values + their bin indices; the extremes are in the first and last bins by construction
	int medianIndex = medianFromBins();             double medianValue  = binCenter (medianIndex);
	double minimumValue = minVal;                   int minimumIndex = 0;
	const auto [p10Value, p10Index] = quantile (0.10);
	const auto [p25Value, p25Index] = quantile (0.25);
	const auto [p75Value, p75Index] = quantile (0.75);
	const auto [p90Value, p90Index] = quantile (0.90);
	double maximumValue = maxVal;                   int maximumIndex = N - 1;

	// First pass: mean + robust mean (over [p10Index, p90Index])
	double meanValue = 0.0, meanIndex = 0.0;
	double robustMeanValue = 0.0, robustMeanIndex = 0.0, robustCount = 0.0;
	for (int i = 0; i < N; i++)
	{
		double f = freq[(size_t)i];
		double probability = f / totalFrequency;
		double voxelValue = binCenter (i);

		meanValue += probability * voxelValue;
		meanIndex += probability * double(i);

		if (i >= p10Index && i <= p90Index)
		{
			robustMeanValue += f * voxelValue;
			robustMeanIndex += f * double(i);
			robustCount += f;
		}
	}
	robustMeanValue /= robustCount;
	robustMeanIndex /= robustCount;

	// Accumulators for the second pass
	double varianceValue = 0, varianceIndex = 0,
		skewnessValue = 0, skewnessIndex = 0,
		kurtosisValue = 0, kurtosisIndex = 0,
		modeValue = 0, modeIndex = 0, modeFrequence = 0,
		meanAbsoluteDeviationValue = 0, meanAbsoluteDeviationIndex = 0,
		robustMeanAbsoluteDeviationValue = 0, robustMeanAbsoluteDeviationIndex = 0,
		medianAbsoluteDeviationValue = 0, medianAbsoluteDeviationIndex = 0,
		entropyValue = 0, entropyIndex = 0,
		uniformityValue = 0, uniformityIndex = 0;

	// Gradient extremes seed from the ends of the double range, so the first bin's gradient replaces
	// both whatever its sign: a histogram that never rises reports its largest (0 or negative)
	// gradient, one that never falls its smallest (0 or positive)
	double maximumGradientValue = std::numeric_limits<double>::lowest();
	double maximumGradientIndex = 0;
	double minimumGradientValue = std::numeric_limits<double>::max();
	double minimumGradientIndex = 0;
	double gradient = 0;

	for (int i = 0; i < N; i++)
	{
		double f = freq[(size_t)i];
		double probability = f / totalFrequency;
		double voxelValue = binCenter (i);

		double deltaValue = voxelValue - meanValue;
		double deltaIndex = double(i) - meanIndex;

		varianceValue += probability * deltaValue * deltaValue;
		varianceIndex += probability * deltaIndex * deltaIndex;
		skewnessValue += probability * deltaValue * deltaValue * deltaValue;
		skewnessIndex += probability * deltaIndex * deltaIndex * deltaIndex;
		kurtosisValue += probability * deltaValue * deltaValue * deltaValue * deltaValue;
		kurtosisIndex += probability * deltaIndex * deltaIndex * deltaIndex * deltaIndex;

		if (modeFrequence < f)
		{
			modeFrequence = f;
			modeValue = voxelValue;
			modeIndex = double(i);
		}
		meanAbsoluteDeviationValue += probability * std::abs (deltaValue);
		meanAbsoluteDeviationIndex += probability * std::abs (deltaIndex);
		if (i >= p10Index && i <= p90Index)
		{
			robustMeanAbsoluteDeviationValue += f * std::abs (voxelValue - robustMeanValue);
			robustMeanAbsoluteDeviationIndex += f * std::abs (double(i) - robustMeanIndex);
		}
		medianAbsoluteDeviationValue += probability * std::abs (voxelValue - medianValue);
		medianAbsoluteDeviationIndex += probability * std::abs (double(i) - double(medianIndex));
		if (probability > 0.0000001)
		{
			entropyValue -= probability * std::log (probability) / Log2;
			entropyIndex = entropyValue;
		}
		uniformityValue += probability * probability;
		uniformityIndex = uniformityValue;

		if (i == 0)
			gradient = freq[1] - freq[0];
		else if (i == N - 1)
			gradient = freq[(size_t)i] - freq[(size_t)(i - 1)];
		else
			gradient = (freq[(size_t)(i + 1)] - freq[(size_t)(i - 1)]) / 2.0;

		if (gradient > maximumGradientValue)
		{
			maximumGradientValue = gradient;
			maximumGradientIndex = i + 1;
		}
		if (gradient < minimumGradientValue)
		{
			minimumGradientValue = gradient;
			minimumGradientIndex = i + 1;
		}
	}

	skewnessValue = skewnessValue / (varianceValue * std::sqrt (varianceValue));
	skewnessIndex = skewnessIndex / (varianceIndex * std::sqrt (varianceIndex));
	kurtosisValue = kurtosisValue / (varianceValue * varianceValue) - 3;	// excess kurtosis
	kurtosisIndex = kurtosisIndex / (varianceIndex * varianceIndex) - 3;
	// The _VAL ratios are in the slide's own domain, where intensities can be negative (Hounsfield
	// units, a signed float range): the mean, or P75 + P25, can be 0, and a 0 denominator reports
	// the --noval substitute. On a fractional map a 0 comes out as a rounding residue. The quartiles
	// carry a few rounding units of the largest term of the map: either range end, or the map's
	// offset, which every bin edge carries. The mean sums N rounded products of a share and a bin
	// centre, so its residue grows with N, to the order of N of those units. A denominator within
	// 16 (N + 1) of those units is that 0. The band is capped at a millionth of a bin and at a
	// quarter of a bin over the pixel count, so that it stays narrow on a fine histogram over a wide
	// range and on a very large ROI. Within the band rounding and a real value cannot be told apart:
	// a real mean or quartile sum smaller than the band reports the --noval substitute, and, once
	// the cap applies, a rounded 0 larger than the band reports a ratio. The band reaches a cap
	// only on a map whose offset is more than about min (3e8, 7e13 / T) / N^2 times the ROI's range,
	// T the pixel count: far beyond a CT's -1024 or a float slide's scaling unless the ROI has
	// billions of pixels. The _IDX ratios divide by 1-based bin indices, at least 1.
	const double zeroBand = std::min (16.0 * double(N + 1) * std::numeric_limits<double>::epsilon()
		* std::max ({ std::abs (minVal), std::abs (maxVal), std::abs (poffset) }),
		std::min (1e-6, 0.25 / totalFrequency) * binWidth);
	double coefficientOfVariationValue = std::abs (meanValue) > zeroBand ? std::sqrt (varianceValue) / meanValue : nan_val;
	double coefficientOfVariationIndex = std::sqrt (varianceIndex) / (meanIndex + 1);
	double quantileCoefficientOfDispersionValue = std::abs (p75Value + p25Value) > zeroBand ? (p75Value - p25Value) / (p75Value + p25Value) : nan_val;
	double quantileCoefficientOfDispersionIndex = (double(p75Index) - double(p25Index)) / (double(p75Index) + 1.0 + double(p25Index) + 1.0);
	robustMeanAbsoluteDeviationValue /= robustCount;
	robustMeanAbsoluteDeviationIndex /= robustCount;

	// Emit in the exact order of 'featureset'
	double out[] =
	{
		// Value family (20)
		meanValue,
		varianceValue,
		skewnessValue,
		kurtosisValue,
		medianValue,
		minimumValue,
		p10Value,
		p90Value,
		maximumValue,
		modeValue,
		p75Value - p25Value,
		maximumValue - minimumValue,
		meanAbsoluteDeviationValue,
		robustMeanAbsoluteDeviationValue,
		medianAbsoluteDeviationValue,
		coefficientOfVariationValue,
		quantileCoefficientOfDispersionValue,
		entropyValue,
		uniformityValue,
		robustMeanValue,
		// Index family (19) -- 1-based bin indices
		meanIndex + 1,
		varianceIndex,
		skewnessIndex,
		kurtosisIndex,
		double(medianIndex) + 1,
		double(minimumIndex) + 1,
		double(p10Index) + 1,
		double(p90Index) + 1,
		double(maximumIndex) + 1,
		modeIndex + 1,
		double(p75Index) - double(p25Index),
		double(maximumIndex) - double(minimumIndex),
		meanAbsoluteDeviationIndex,
		robustMeanAbsoluteDeviationIndex,
		medianAbsoluteDeviationIndex,
		coefficientOfVariationIndex,
		quantileCoefficientOfDispersionIndex,
		entropyIndex,
		uniformityIndex,
		// gradient + bookkeeping (7)
		maximumGradientValue,
		maximumGradientIndex,
		minimumGradientValue,
		minimumGradientIndex,
		robustMeanIndex + 1,	// 1-based, like every other bin index this function emits
		double(N),
		binWidth
	};

	result_.clear();
	result_.reserve (featureset.size());
	int k = 0;
	for (auto fc : featureset)
		result_.push_back ({ (int)fc, out[k++] });
}

void IntensityHistogramFeatures::calculate (LR& r, const Fsettings& s, const Dataset& ds)
{
	double nanv = STNGS_NAN(s);

	// IBSI gate (defensive; the family is primarily gated at enablement time)
	if (! STNGS_IBSI(s))
	{
		fill_invalid (nanv);
		return;
	}

	int nbins = STNGS_MISSING(s) ? DEFAULT_NUM_HISTO_BINS : histogram_bin_count (STNGS_NGREYS(s));
	double mn = r.aux_min, mx = r.aux_max;
	size_t cnt = r.raw_pixels.size();

	// Degenerate ROI (single intensity, empty, or <2 bins): no meaningful histogram
	if (mx <= mn || nbins < 2 || cnt == 0)
	{
		fill_invalid (nanv);
		return;
	}

	double pscale, poffset;
	float_domain_map (r, ds, pscale, poffset);
	compute (r.raw_pixels, mn, mx, cnt, nbins, nanv, pscale, poffset);
}

// Undoes the slide's load-time map so the histogram is computed in the slide's own
// intensity domain -- the original float range, or absolute Hounsfield units for a CT.
// No-op (scale=1, offset=0) when the loader stored intensities natively.
void IntensityHistogramFeatures::float_domain_map (const LR& r, const Dataset& ds,
                                                   double& pscale, double& poffset)
{
	ds.intensity_domain_map (r.slide_idx, pscale, poffset);
}

void IntensityHistogramFeatures::osized_add_online_pixel (size_t x, size_t y, uint32_t intensity)
{}

void IntensityHistogramFeatures::osized_calculate (LR& r, const Fsettings& s, const Dataset& ds, ImageLoader& ldr)
{
	double nanv = STNGS_NAN(s);

	if (! STNGS_IBSI(s))
	{
		fill_invalid (nanv);
		return;
	}

	int nbins = STNGS_MISSING(s) ? DEFAULT_NUM_HISTO_BINS : histogram_bin_count (STNGS_NGREYS(s));
	double mn = r.aux_min, mx = r.aux_max;
	size_t cnt = r.raw_pixels_NT.size();

	if (mx <= mn || nbins < 2 || cnt == 0)
	{
		fill_invalid (nanv);
		return;
	}

	double pscale, poffset;
	float_domain_map (r, ds, pscale, poffset);
	compute (r.raw_pixels_NT, mn, mx, cnt, nbins, nanv, pscale, poffset);
}

void IntensityHistogramFeatures::save_value (std::vector<std::vector<double>>& fvals)
{
	for (auto& pr : result_)
		fvals[pr.first][0] = pr.second;
}

void IntensityHistogramFeatures::extract (LR& r, const Fsettings& fs, const Dataset& ds)
{
	IntensityHistogramFeatures f;
	f.calculate (r, fs, ds);
	f.save_value (r.fvals);
}

void IntensityHistogramFeatures::reduce (
	size_t start,
	size_t end,
	std::vector<int>* roi_labels,
	std::unordered_map <int, LR>* roi_data,
	const Fsettings& fsett,
	const Dataset& ds)
{
	for (auto i = start; i < end; i++)
	{
		int lab = (*roi_labels)[i];
		LR& r = (*roi_data)[lab];
		extract (r, fsett, ds);
	}
}

void IntensityHistogramFeatures::cleanup_instance()
{
	result_.clear();
}
