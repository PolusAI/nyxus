#include "../constants.h"
#include "../environment.h"
#include "histogram.h"
#include "intensity.h"
#include "pixel.h"

using namespace Nyxus;

bool PixelIntensityFeatures::required(const FeatureSet& fs)
{
	return fs.anyEnabled(
		{
			Feature2D::COV,
			Feature2D::COV_BIASED,
			Feature2D::COVERED_IMAGE_INTENSITY_RANGE,
			Feature2D::ENERGY,
			Feature2D::ENTROPY,
			Feature2D::EXCESS_KURTOSIS,
			Feature2D::HYPERFLATNESS,
			Feature2D::HYPERSKEWNESS,
			Feature2D::INTEGRATED_INTENSITY,
			Feature2D::INTERQUARTILE_RANGE,
			Feature2D::KURTOSIS,
			Feature2D::MAX,
			Feature2D::MEAN,
			Feature2D::MEAN_ABSOLUTE_DEVIATION,
			Feature2D::MEDIAN,
			Feature2D::MEDIAN_ABSOLUTE_DEVIATION,
			Feature2D::MIN,
			Feature2D::MODE,
			Feature2D::P01,
			Feature2D::P10, Feature2D::P25, Feature2D::P75, Feature2D::P90, Feature2D::P99,
			Feature2D::QCOD,
			Feature2D::RANGE,
			Feature2D::ROBUST_MEAN,
			Feature2D::ROBUST_MEAN_ABSOLUTE_DEVIATION,
			Feature2D::ROOT_MEAN_SQUARED,
			Feature2D::SKEWNESS,
			Feature2D::STANDARD_DEVIATION,
			Feature2D::STANDARD_DEVIATION_BIASED,
			Feature2D::STANDARD_ERROR,
			Feature2D::VARIANCE,
			Feature2D::VARIANCE_BIASED,
			Feature2D::UNIFORMITY,
			Feature2D::UNIFORMITY_PIU
		});
}

PixelIntensityFeatures::PixelIntensityFeatures() : FeatureMethod("PixelIntensityFeatures")
{
	provide_features (PixelIntensityFeatures::featureset);
	// Also produce the multi-valued per-ROI histogram. Kept out of the
	// PixelIntensityFeatures::featureset list (and hence out of *ALL_INTENSITY*)
	// so it is opt-in: request "HISTOGRAM" (or *ALL*) to get the per-bin columns.
	provide_features ({ Nyxus::Feature2D::HISTOGRAM });
}

void PixelIntensityFeatures::calculate (LR& r, const Fsettings & fsett, const Dataset & ds)
{
	calculate_grey_levels (r, fsett, ds);
	report_in_source_domain (r, ds);
}

// Reports every location statistic in the slide's own intensity domain. The loader stored grey
// levels u for intensities x = inten_offset + inten_scale * u, so a CT read in Hounsfield units
// is reported in Hounsfield units instead of in the offset the unsigned pixel type needed, and a
// real-valued slide is reported in its own float range instead of in quantization steps. Which
// correction each feature takes follows from that map: the location statistics are affine in it,
// the dispersions and ranges take the scale alone, the standardized moments and the histogram
// shape are invariant, and the ratios are recomputed from their already-mapped parts. Nothing
// moves on the identity map, which is every ordinary non-negative integer image.
void PixelIntensityFeatures::report_in_source_domain (const LR& r, const Dataset& ds)
{
	double s, o;
	ds.intensity_domain_map (r.slide_idx, s, o);
	if (s == 1.0 && o == 0.0)
		return;

	double n = r.aux_area;

	// ENERGY is quadratic in the map: sum (o + s*u)^2 == n*o^2 + 2*o*s*sum(u) + s^2*sum(u^2).
	// Both sums are still on hand as INTEGRATED_INTENSITY and ENERGY, so no second pass over
	// the pixel cloud is needed. It has to run before INTEGRATED_INTENSITY is mapped.
	val_ENERGY = n * o * o + 2.0 * o * s * val_INTEGRATED_INTENSITY + s * s * val_ENERGY;
	val_ROOT_MEAN_SQUARED = sqrt (val_ENERGY / n);
	val_INTEGRATED_INTENSITY = n * o + s * val_INTEGRATED_INTENSITY;

	// Affine in the map
	val_MIN = o + s * val_MIN;
	val_MAX = o + s * val_MAX;
	val_MEAN = o + s * val_MEAN;
	val_MEDIAN = o + s * val_MEDIAN;
	val_MODE = o + s * val_MODE;
	val_P01 = o + s * val_P01;
	val_P10 = o + s * val_P10;
	val_P25 = o + s * val_P25;
	val_P75 = o + s * val_P75;
	val_P90 = o + s * val_P90;
	val_P99 = o + s * val_P99;
	val_ROBUST_MEAN = o + s * val_ROBUST_MEAN;

	// Offset-invariant, linear in the scale
	val_RANGE *= s;
	val_INTERQUARTILE_RANGE *= s;
	val_MEAN_ABSOLUTE_DEVIATION *= s;
	val_MEDIAN_ABSOLUTE_DEVIATION *= s;
	val_ROBUST_MEAN_ABSOLUTE_DEVIATION *= s;
	val_STANDARD_DEVIATION *= s;
	val_STANDARD_DEVIATION_BIASED *= s;
	val_STANDARD_ERROR *= s;
	val_VARIANCE *= s * s;
	val_VARIANCE_BIASED *= s * s;

	// COVERED_IMAGE_INTENSITY_RANGE is a ratio of two grey-level ranges on the one map, so it has
	// no unit and nothing to map.

	// Ratios: same definitions as above, recomputed from the mapped parts. None of them is
	// invariant, and QCOD and PIU are not even meaningful once intensities can be negative --
	// which is a property of the measure, not something the domain should hide.
	// All four take the same zero-denominator convention the grey-level pass takes, so neither
	// path can hand out a NaN. They need not arrive at the same number, and should not: an ROI of
	// one intensity is degenerate in grey levels -- MIN, MAX, the mean and both quartiles all land
	// on 0, which is what trips the guards -- and perfectly ordinary in the slide's own domain,
	// where those parts sit at the offset and each ratio is defined. PIU there reads 100, which is
	// the honest answer for a uniform ROI.
	// Each guard tests its denominator rather than degeneracy, so a signed ROI whose parts cancel
	// takes it too. None of the four is defined on signed intensities anyway, and 0 is a better
	// answer than the infinity or NaN the division would produce.
	val_COV = val_MEAN != 0.0 ? val_STANDARD_DEVIATION / val_MEAN : 0.0;
	val_COV_BIASED = val_MEAN != 0.0 ? val_STANDARD_DEVIATION_BIASED / val_MEAN : 0.0;
	val_QCOD = (val_P75 + val_P25) != 0.0 ? (val_P75 - val_P25) / (val_P75 + val_P25) : 0.0;
	val_UNIFORMITY_PIU = (val_MAX + val_MIN) != 0.0 ? (1.0 - (val_MAX - val_MIN) / (val_MAX + val_MIN)) * 100.0 : 0.0;
}

void PixelIntensityFeatures::calculate_grey_levels (LR& r, const Fsettings & fsett, const Dataset & ds)
{
	// A constant-intensity ROI (aux_max == aux_min) used to be intercepted here, keeping only
	// MEAN/MEDIAN/MIN/MAX/RANGE and setting every other feature to the soft-NAN sentinel. That
	// discarded values which are perfectly well defined on a constant ROI (INTEGRATED_INTENSITY,
	// ENERGY, MODE, ROOT_MEAN_SQUARED, the percentiles, and the zero-valued dispersion measures)
	// and disagreed with the out-of-core path, which computes them. The general code below handles
	// a constant ROI correctly, so the interception is gone.

	// --MIN, MAX
	val_MIN = r.aux_min;
	val_MAX = r.aux_max;
	val_RANGE = val_MAX - val_MIN;

	// --COVERED_IMAGE_INTENSITY_RANGE
	val_COVERED_IMAGE_INTENSITY_RANGE = ds.covered_intensity_range (r.slide_idx, r.aux_min, r.aux_max);

	double n = r.aux_area;

	// --MEAN, ENERGY, CENTROID_XY
	double mean_ = 0.0;
	double energy = 0.0;
	double cen_x = 0.0,
		cen_y = 0.0,
		integInten = 0.0;
	for (auto& px : r.raw_pixels)
	{
		mean_ += px.inten;
		energy += double(px.inten) * px.inten;	// in double, so a 32-bit level's square does not wrap; exact while the sum stays below 2^53
		cen_x += px.x;
		cen_y += px.y;
		integInten += px.inten;
	}
	mean_ /= n;
	val_MEAN = mean_;
	val_ENERGY = energy;
	val_ROOT_MEAN_SQUARED = sqrt(val_ENERGY / n);
	val_INTEGRATED_INTENSITY = integInten;

	// --MAD, VARIANCE, STDDEV, COV
	double mad = 0.0,
		var = 0.0;
	for (auto& px : r.raw_pixels)
	{
		double diff = px.inten - mean_;
		mad += std::abs(diff);
		var += diff * diff;
	}
	val_MEAN_ABSOLUTE_DEVIATION = mad / n;
	val_VARIANCE = n>1 ? var/(n-1) : 0.0;
	val_VARIANCE_BIASED = n>1 ? var/n : 0.0;
	val_STANDARD_DEVIATION = sqrt(val_VARIANCE);
	val_STANDARD_DEVIATION_BIASED = sqrt(val_VARIANCE_BIASED);
	// An ROI whose grey levels are all 0 leaves the mean at 0, exactly as it leaves the QCOD and
	// PIU denominators below. That is an ordinary ROI once a load-time offset is in play -- the
	// map puts the slide's own minimum on grey level 0 -- and on an identity-mapped slide it is
	// any ROI that is uniformly 0. The quotient says what a zero denominator means rather than
	// emitting a NaN the output sanitizer would silently turn into the no-value substitute.
	val_COV = mean_ != 0.0 ? val_STANDARD_DEVIATION / mean_ : 0.0;
	// The IBSI coefficient of variation (7TET): the population (N) standard deviation over the mean,
	// as MIRP computes it (stat_cov). COV above keeps the sample (N-1) one.
	val_COV_BIASED = mean_ != 0.0 ? val_STANDARD_DEVIATION_BIASED / mean_ : 0.0;

	// --Standard error
	val_STANDARD_ERROR = val_STANDARD_DEVIATION / sqrt(n);

	// An ROI with no pixels has no distribution to describe. A populated ROI whose grey levels are
	// all 0 does, and used to be turned away by the same test: the offset map puts the slide's
	// minimum on grey level 0, so an ROI sitting at that minimum -- an all-air CT ROI at -1013 HU,
	// say -- reaches here constant and zero, and its histogram, percentiles, entropy and UNIFORMITY
	// are all well defined.
	if (r.raw_pixels.empty())
		return;

	// P10, 25, 75, 90, IQR, QCOD, RMAD, entropy, uniformity
	int n_radiomicsGreyBins = STNGS_MISSING(fsett) ? DEFAULT_NUM_HISTO_BINS : histogram_bin_count (STNGS_NGREYS(fsett));
	TrivialHistogram H;
	H.initialize (n_radiomicsGreyBins, r.aux_min, r.aux_max, r.raw_pixels);
	auto [median_, mode_, p01_, p10_, p25_, p75_, p90_, p99_, iqr_, rmad_, entropy_, uniformity_] = H.get_stats();
	val_HISTOGRAM = H.get_cust_frequencies (n_radiomicsGreyBins);	// per-bin frequencies
	val_MEDIAN = median_;
	val_P01 = p01_;
	val_P10 = p10_;
	val_P25 = p25_;
	val_P75 = p75_;
	val_P90 = p90_;
	val_P99 = p99_;
	// Both quartiles of a single-valued ROI at grey level 0 are 0, so the ratio is 0/0. The
	// blank-ROI guard used to turn such an ROI away before it reached here; it now describes
	// the distribution, and the quotient is what has to say what a zero denominator means.
	val_QCOD = (p75_ + p25_) != 0.0 ? (p75_ - p25_) / (p75_ + p25_) : 0.0;
	val_INTERQUARTILE_RANGE = iqr_;
	double robustMean = 0.0;
	size_t robustCount = 0;
	for (auto& px : r.raw_pixels)
	{
		if (px.inten >= p10_ && px.inten <= p90_)
		{
			robustMean += px.inten;
			robustCount++;
		}
	}
	val_ROBUST_MEAN = robustCount ? robustMean / double(robustCount) : 0.0;
	val_ROBUST_MEAN_ABSOLUTE_DEVIATION = rmad_;
	val_ENTROPY = entropy_;
	val_MODE = mode_;
	val_UNIFORMITY = uniformity_;

	// Median absolute deviation
	double medad = 0.0;
	for (auto& px : r.raw_pixels)
		medad += std::abs(px.inten - median_);
	val_MEDIAN_ABSOLUTE_DEVIATION = medad / n;

	// --Uniformity calculated as PIU, percent image uniformity - see "A comparison of five standard methods for evaluating image intensity uniformity in partially parallel imaging MRI" [https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3745492/] and https://aapm.onlinelibrary.wiley.com/doi/abs/10.1118/1.2241606
	// An ROI whose grey levels are all 0 puts 0 in the denominator, as for QCOD above.
	double piu = (r.aux_max + r.aux_min) != 0 ? (1.0 - double(r.aux_max - r.aux_min) / double(r.aux_max + r.aux_min)) * 100.0 : 0.0;
	val_UNIFORMITY_PIU = piu;

	// Skewness
	Moments4 mom;
	for (auto& px : r.raw_pixels)
		mom.add(px.inten);
	val_SKEWNESS = mom.skewness();

	// Pearson's Kurtosis
	val_KURTOSIS = mom.kurtosis();

	// Excess kurtosis
	val_EXCESS_KURTOSIS = mom.excess_kurtosis();

	double sumPow5 = 0, sumPow6 = 0;
	for (auto& px : r.raw_pixels)
	{
		double diff = px.inten - mean_;
		sumPow5 += std::pow(diff, 5.);
		sumPow6 += std::pow(diff, 6.);
	}

	// Hyperskewness
	double denom = (n * std::pow(val_STANDARD_DEVIATION, 5.));
	val_HYPERSKEWNESS = denom == 0. ? 0. : sumPow5 / denom;

	// Hyperflatness
	denom = (n * std::pow(val_STANDARD_DEVIATION, 6.));
	val_HYPERFLATNESS = denom == 0. ? 0. : sumPow6 / denom;
}

void PixelIntensityFeatures::osized_add_online_pixel(size_t x, size_t y, uint32_t intensity)
{}

void PixelIntensityFeatures::osized_calculate (LR& r, const Fsettings& stng, const Dataset& ds, ImageLoader& imloader)
{
	osized_calculate_grey_levels (r, stng, ds, imloader);
	report_in_source_domain (r, ds);
}

void PixelIntensityFeatures::osized_calculate_grey_levels (LR& r, const Fsettings& stng, const Dataset& ds, ImageLoader& imloader)
{
	// --MIN, MAX
	val_MIN = r.aux_min;
	val_MAX = r.aux_max;
	val_RANGE = val_MAX - val_MIN;

	// --COVERED_IMAGE_INTENSITY_RANGE
	val_COVERED_IMAGE_INTENSITY_RANGE = ds.covered_intensity_range (r.slide_idx, r.aux_min, r.aux_max);

	double n = r.aux_area;

	// --MEAN, ENERGY, CENTROID_XY
	double mean_ = 0.0;
	double energy = 0.0;
	double cen_x = 0.0,
		cen_y = 0.0,
		integInten = 0.0;
	for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)
	{
		Pixel2 px = r.raw_pixels_NT[i];
		mean_ += px.inten;
		energy += double(px.inten) * px.inten;	// in double, so a 32-bit level's square does not wrap; exact while the sum stays below 2^53
		cen_x += px.x;
		cen_y += px.y;
		integInten += px.inten;
	}
	mean_ /= n;
	val_MEAN = mean_;
	val_ENERGY = energy;
	val_ROOT_MEAN_SQUARED = sqrt(val_ENERGY / n);
	val_INTEGRATED_INTENSITY = integInten;

	// --MAD, VARIANCE, STDDEV, COV
	double mad = 0.0,
		var = 0.0;
	// out-of-core: dispersion is accumulated from the disk-backed pixel cloud, not from raw_pixels
	// (which an oversized ROI never populates, so these came back 0 instead of the in-RAM values)
	for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)
	{
		Pixel2 px = r.raw_pixels_NT[i];
		double diff = px.inten - mean_;
		mad += std::abs(diff);
		var += diff * diff;
	}
	val_MEAN_ABSOLUTE_DEVIATION = mad / n;
	val_VARIANCE = n > 1 ? var / (n - 1) : 0.0;
	val_VARIANCE_BIASED = n > 1 ? var / n : 0.0;
	val_STANDARD_DEVIATION = sqrt(val_VARIANCE);
	val_STANDARD_DEVIATION_BIASED = sqrt(val_VARIANCE_BIASED);
	// An ROI whose grey levels are all 0 leaves the mean at 0, exactly as it leaves the QCOD and
	// PIU denominators below. That is an ordinary ROI once a load-time offset is in play -- the
	// map puts the slide's own minimum on grey level 0 -- and on an identity-mapped slide it is
	// any ROI that is uniformly 0. The quotient says what a zero denominator means rather than
	// emitting a NaN the output sanitizer would silently turn into the no-value substitute.
	val_COV = mean_ != 0.0 ? val_STANDARD_DEVIATION / mean_ : 0.0;
	// IBSI coefficient of variation, as in the in-RAM path above.
	val_COV_BIASED = mean_ != 0.0 ? val_STANDARD_DEVIATION_BIASED / mean_ : 0.0;

	// --Standard error
	val_STANDARD_ERROR = val_STANDARD_DEVIATION / sqrt(n);

	// Emptiness, not zero-valuedness -- as in the in-RAM path above.
	if (r.raw_pixels_NT.size() == 0)
		return;

	// P10, 25, 75, 90, IQR, QCOD, RMAD, entropy, uniformity
	int n_greybins = histogram_bin_count (STNGS_NGREYS(stng));
	TrivialHistogram H;
	H.initialize (n_greybins, r.aux_min, r.aux_max, r.raw_pixels_NT);
	auto [median_, mode_, p01_, p10_, p25_, p75_, p90_, p99_, iqr_, rmad_, entropy_, uniformity_] = H.get_stats();
	val_HISTOGRAM = H.get_cust_frequencies (n_greybins);	// per-bin frequencies
	val_MEDIAN = median_;
	val_P01 = p01_;
	val_P10 = p10_;
	val_P25 = p25_;
	val_P75 = p75_;
	val_P90 = p90_;
	val_P99 = p99_;
	// Both quartiles of a single-valued ROI at grey level 0 are 0, so the ratio is 0/0. The
	// blank-ROI guard used to turn such an ROI away before it reached here; it now describes
	// the distribution, and the quotient is what has to say what a zero denominator means.
	val_QCOD = (p75_ + p25_) != 0.0 ? (p75_ - p25_) / (p75_ + p25_) : 0.0;
	val_INTERQUARTILE_RANGE = iqr_;
	double robustMean = 0.0;
	size_t robustCount = 0;
	for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)
	{
		Pixel2 px = r.raw_pixels_NT[i];
		if (px.inten >= p10_ && px.inten <= p90_)
		{
			robustMean += px.inten;
			robustCount++;
		}
	}
	val_ROBUST_MEAN = robustCount ? robustMean / double(robustCount) : 0.0;
	val_ROBUST_MEAN_ABSOLUTE_DEVIATION = rmad_;
	val_ENTROPY = entropy_;
	val_MODE = mode_;
	val_UNIFORMITY = uniformity_;

	// Median absolute deviation
	double medad = 0.0;
	// out-of-core: read from the disk-backed pixel cloud (see the dispersion loop above)
	for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)
	{
		Pixel2 px = r.raw_pixels_NT[i];
		medad += std::abs(px.inten - median_);
	}
	val_MEDIAN_ABSOLUTE_DEVIATION = medad / n;

	// --Uniformity calculated as PIU, percent image uniformity - see "A comparison of five standard methods for evaluating image
	//	intensity uniformity in partially parallel imaging MRI" [https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3745492/]
	//	and https://aapm.onlinelibrary.wiley.com/doi/abs/10.1118/1.2241606
	// An ROI whose grey levels are all 0 puts 0 in the denominator, as for QCOD above.
	double piu = (r.aux_max + r.aux_min) != 0 ? (1.0 - double(r.aux_max - r.aux_min) / double(r.aux_max + r.aux_min)) * 100.0 : 0.0;
	val_UNIFORMITY_PIU = piu;

	// Skewness
	Moments4 mom;
	for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)
	{
		Pixel2 px = r.raw_pixels_NT[i];
		mom.add(px.inten);
	}

	val_SKEWNESS = mom.skewness();

	// Kurtosis
	val_KURTOSIS = mom.kurtosis();

	// Excess kurtosis -- via Moments4 like the in-core path, not val_KURTOSIS-3. The two agree on
	// ordinary data but not on a constant ROI, where kurtosis and excess kurtosis are each guarded
	// to 0 independently, so subtracting 3 yielded -3 out-of-core against 0 in-core.
	val_EXCESS_KURTOSIS = mom.excess_kurtosis();

	// Hyperskewness / Hyperflatness from explicit central moments over the disk-backed cloud,
	// matching the in-core path's sum-of-powers definition rather than the Moments4 variant
	double sumPow5 = 0, sumPow6 = 0;
	for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)
	{
		double diff = double(r.raw_pixels_NT[i].inten) - mean_;
		sumPow5 += std::pow(diff, 5.);
		sumPow6 += std::pow(diff, 6.);
	}
	double denom5 = n * std::pow(val_STANDARD_DEVIATION, 5.);
	val_HYPERSKEWNESS = denom5 == 0. ? 0. : sumPow5 / denom5;
	double denom6 = n * std::pow(val_STANDARD_DEVIATION, 6.);
	val_HYPERFLATNESS = denom6 == 0. ? 0. : sumPow6 / denom6;
}

void PixelIntensityFeatures::save_value(std::vector<std::vector<double>>& fvals)
{
	fvals[(int)Feature2D::INTEGRATED_INTENSITY][0] = val_INTEGRATED_INTENSITY;
	fvals[(int)Feature2D::MEAN][0] = val_MEAN;
	fvals[(int)Feature2D::MEDIAN][0] = val_MEDIAN;
	fvals[(int)Feature2D::MIN][0] = val_MIN;
	fvals[(int)Feature2D::MAX][0] = val_MAX;
	fvals[(int)Feature2D::RANGE][0] = val_RANGE;
	fvals[(int)Feature2D::COVERED_IMAGE_INTENSITY_RANGE][0] = val_COVERED_IMAGE_INTENSITY_RANGE;
	fvals[(int)Feature2D::STANDARD_DEVIATION][0] = val_STANDARD_DEVIATION;
	fvals[(int)Feature2D::STANDARD_ERROR][0] = val_STANDARD_ERROR;
	fvals[(int)Feature2D::SKEWNESS][0] = val_SKEWNESS;
	fvals[(int)Feature2D::KURTOSIS][0] = val_KURTOSIS;
	fvals[(int)Feature2D::EXCESS_KURTOSIS][0] = val_EXCESS_KURTOSIS;
	fvals[(int)Feature2D::HYPERSKEWNESS][0] = val_HYPERSKEWNESS;
	fvals[(int)Feature2D::HYPERFLATNESS][0] = val_HYPERFLATNESS;
	fvals[(int)Feature2D::MEAN_ABSOLUTE_DEVIATION][0] = val_MEAN_ABSOLUTE_DEVIATION;
	fvals[(int)Feature2D::MEDIAN_ABSOLUTE_DEVIATION][0] = val_MEDIAN_ABSOLUTE_DEVIATION;
	fvals[(int)Feature2D::ENERGY][0] = val_ENERGY;
	fvals[(int)Feature2D::ROOT_MEAN_SQUARED][0] = val_ROOT_MEAN_SQUARED;
	fvals[(int)Feature2D::ENTROPY][0] = val_ENTROPY;
	fvals[(int)Feature2D::MODE][0] = val_MODE;
	fvals[(int)Feature2D::UNIFORMITY][0] = val_UNIFORMITY;
	fvals[(int)Feature2D::UNIFORMITY_PIU][0] = val_UNIFORMITY_PIU;
	fvals[(int)Feature2D::P01][0] = val_P01;
	fvals[(int)Feature2D::P10][0] = val_P10;
	fvals[(int)Feature2D::P25][0] = val_P25;
	fvals[(int)Feature2D::P75][0] = val_P75;
	fvals[(int)Feature2D::P90][0] = val_P90;
	fvals[(int)Feature2D::P99][0] = val_P99;
	fvals[(int)Feature2D::QCOD][0] = val_QCOD;
	fvals[(int)Feature2D::INTERQUARTILE_RANGE][0] = val_INTERQUARTILE_RANGE;
	fvals[(int)Feature2D::QCOD][0] = val_QCOD;
	fvals[(int)Feature2D::ROBUST_MEAN][0] = val_ROBUST_MEAN;
	fvals[(int)Feature2D::ROBUST_MEAN_ABSOLUTE_DEVIATION][0] = val_ROBUST_MEAN_ABSOLUTE_DEVIATION;
	fvals[(int)Feature2D::COV][0] = val_COV;
	fvals[(int)Feature2D::COV_BIASED][0] = val_COV_BIASED;
	fvals[(int)Feature2D::STANDARD_DEVIATION_BIASED][0] = val_STANDARD_DEVIATION_BIASED;
	fvals[(int)Feature2D::VARIANCE][0] = val_VARIANCE;
	fvals[(int)Feature2D::VARIANCE_BIASED][0] = val_VARIANCE_BIASED;

	// Multi-valued: one frequency per histogram bin. assign() grows the inner
	// vector from its default size of 1 to the bin count (empty for blank ROIs;
	// the CSV writer pads to the bin count with zeros).
	fvals[(int)Feature2D::HISTOGRAM].assign (val_HISTOGRAM.begin(), val_HISTOGRAM.end());
}

void PixelIntensityFeatures::extract (LR& r, const Fsettings & fs, const Dataset & ds)
{		
	PixelIntensityFeatures f;
	f.calculate (r, fs, ds);
	f.save_value (r.fvals);
}

void PixelIntensityFeatures::reduce (
	size_t start, 
	size_t end, 
	std::vector<int>* roi_labels, 
	std::unordered_map <int, LR>* roi_data, 
	const Fsettings & fsett,
	const Dataset & ds)
{
	for (auto i = start; i < end; i++)
	{
		int lab = (*roi_labels)[i];
		LR& r = (*roi_data)[lab];
		extract (r, fsett, ds);
	}
}

void PixelIntensityFeatures::cleanup_instance()
{
	val_INTEGRATED_INTENSITY = 0;
	val_MEAN = 0;
	val_MEDIAN = 0;
	val_MIN = 0;
	val_MAX = 0;
	val_RANGE = 0;
	val_COVERED_IMAGE_INTENSITY_RANGE = 0;
	val_STANDARD_DEVIATION = 0;
	val_STANDARD_ERROR = 0;
	val_SKEWNESS = 0;
	val_KURTOSIS = 0;
	val_EXCESS_KURTOSIS = 0;
	val_HYPERSKEWNESS = 0;
	val_HYPERFLATNESS = 0;
	val_MEAN_ABSOLUTE_DEVIATION = 0;
	val_MEDIAN_ABSOLUTE_DEVIATION = 0;
	val_ENERGY = 0;
	val_ROOT_MEAN_SQUARED = 0;
	val_ENTROPY = 0;
	val_MODE = 0;
	val_UNIFORMITY = 0;
	val_UNIFORMITY_PIU = 0;
	val_P01 = 0; 
	val_P10 = 0; 
	val_P25 = 0; 
	val_P75 = 0; 
	val_P90 = 0; 
	val_P99 = 0;
	val_QCOD = 0;
	val_INTERQUARTILE_RANGE = 0;
	val_ROBUST_MEAN = 0;
	val_ROBUST_MEAN_ABSOLUTE_DEVIATION = 0;
	val_COV = 0;
	val_COV_BIASED = 0;
	val_STANDARD_DEVIATION_BIASED = 0;
	val_VARIANCE = 0;
	val_VARIANCE_BIASED = 0;
	val_HISTOGRAM.clear();
}

