#pragma once

// The fixtures the IMQ test files share. gtest is deliberately absent: this file
// builds one ROI and asserts nothing - the files that include it bring gtest in themselves, and
// SPEC 6.3.1 keeps every golden table with the assertions that read it.

#include <algorithm>                       // std::min
#include <cstdint>                         // the LCG state of imq_lcg16_intensity
#include <utility>                         // std::pair, the spike cells
#include <vector>                          // imq_all_ones_mask, imq_spikes_intensity

#include "../src/nyx/feature_settings.h"   // Fsettings
#include "../src/nyx/featureset.h"         // FeatureIMQ
#include "../src/nyx/roi_cache.h"          // LR
#include "test_data.h"                     // NyxusPixel, im_quality_intensity, im_quality_mask
#include "test_main_nyxus.h"               // load_masked_test_roi_data

// One IMQ feature computed on an arbitrary {intensity, mask} pixel pair. The im_quality fixture is
// one caller among several - the matrix cells that live outside it (a constant ROI, a mask narrower
// than the bounding box, an ROI wide enough to clear the power-spectrum guard) are built by their
// own assertions and fed through here.
//
// Templated on the feature class so this header needs none of the feature headers - each including
// file brings its own.

// The soft-NaN the IMQ tests run with. FocusScoreFeature returns it for a LOCAL_FOCUS_SCORE no tile
// fits. It is a value no focus score can take - a population variance is never negative - so an
// assertion expecting it cannot be met by a computed score, and it compares exactly.
static const double imq_soft_nan = -1234.5;

// Settings as Environment::compile_feature_settings() lays them out, one slot per NyxSetting, with
// the soft-NaN above. Only FocusScoreFeature reads any of them.
static Fsettings imq_settings()
{
	Fsettings s ((int)NyxSetting::__COUNT__);
	s[(int)NyxSetting::SOFTNAN].rval = imq_soft_nan;
	return s;
}

template <class F>
static double calc_imq_feature_on (Nyxus::FeatureIMQ feature, const NyxusPixel* intensity,
	const NyxusPixel* mask, size_t count)
{
	LR roidata;
	F f;
	Fsettings s = imq_settings();

	Nyxus::load_masked_test_roi_data (roidata, intensity, mask, count);
	f.calculate (roidata, s);
	roidata.initialize_fvals();
	f.save_value (roidata.fvals);

	return roidata.fvals[(int)feature][0];
}

// A mask covering the whole w x h rectangle, so the ROI image matrix is the full intensity array
static std::vector<NyxusPixel> imq_all_ones_mask (size_t w, size_t h)
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < h; y++)
		for (size_t x = 0; x < w; x++)
			px.push_back (NyxusPixel {x, y, 1u});
	return px;
}

// A w x h ROI of pseudo-random 16-bit grey levels, row-major, from the 31-bit linear congruential
// generator s <- (1103515245 s + 12345) mod 2^31 seeded with 12345, each value (s >> 15) mod 65536.
// gen_imq_cellprofiler.py and gen_imq_pydom.py in tests/vetting/oracles/ build the same arrays from
// the same formulas as this builder and the three below it.
static std::vector<NyxusPixel> imq_lcg16_intensity (size_t w, size_t h)
{
	std::vector<NyxusPixel> px;
	uint64_t s = 12345;
	for (size_t y = 0; y < h; y++)
		for (size_t x = 0; x < w; x++)
		{
			s = (s * 1103515245u + 12345u) % (uint64_t(1) << 31);
			px.push_back (NyxusPixel {x, y, (unsigned int)((s >> 15) % 65536)});
		}
	return px;
}

// 96 x 80, a disk of grey level 255 and radius 25 centred on the image, on 10.
static std::vector<NyxusPixel> imq_disk_96x80_intensity()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 80; y++)
		for (size_t x = 0; x < 96; x++)
		{
			long dx = 2 * (long) x - 95, dy = 2 * (long) y - 79;
			px.push_back (NyxusPixel {x, y, dx * dx + dy * dy < 50 * 50 ? 255u : 10u});
		}
	return px;
}

// 40 x 40 of grey level 7
static std::vector<NyxusPixel> imq_constant_40x40_intensity()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 40; y++)
		for (size_t x = 0; x < 40; x++)
			px.push_back (NyxusPixel {x, y, 7u});
	return px;
}

// A mask over a 48 x 40 box, an ellipse inscribed in it: it touches all four sides, so the bounding
// box stays 48 x 40, and leaves the corners out.
static std::vector<NyxusPixel> imq_ellipse_mask_48x40_mask()
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < 40; y++)
		for (size_t x = 0; x < 48; x++)
		{
			// (2x-47)^2/48^2 + (2y-39)^2/40^2 <= 1, in integers
			long dx = 2 * (long) x - 47, dy = 2 * (long) y - 39;
			bool in = dx * dx * 40 * 40 + dy * dy * 48 * 48 <= 48L * 48 * 40 * 40;
			px.push_back (NyxusPixel {x, y, in ? 1u : 0u});
		}
	return px;
}

// The spike height of the focus-score probes: a w x h ROI that is 0 except at a few listed cells
static const unsigned int imq_spike = 6;

// A w x h ROI, 0 everywhere except the listed (x, y) cells, which hold imq_spike. Paired with
// imq_all_ones_mask, the ROI image matrix is exactly this array.
static std::vector<NyxusPixel> imq_spikes_intensity (size_t w, size_t h, const std::vector<std::pair<size_t, size_t>>& spikes)
{
	std::vector<NyxusPixel> px;
	for (size_t y = 0; y < h; y++)
		for (size_t x = 0; x < w; x++)
		{
			unsigned int v = 0;
			for (const auto& s : spikes)
				if (s.first == x && s.second == y)
					v = imq_spike;
			px.push_back (NyxusPixel {x, y, v});
		}
	return px;
}

// One IMQ feature on a spike ROI. The feature is passed at the call site, on the assertion line,
// because tests/vetting/audit/scan_imq_coverage.py attributes coverage from the line that asserts.
template <class F>
static double calc_imq_feature_on_spikes (Nyxus::FeatureIMQ feature, size_t w, size_t h,
	const std::vector<std::pair<size_t, size_t>>& spikes)
{
	std::vector<NyxusPixel> intensity = imq_spikes_intensity (w, h, spikes),
		mask = imq_all_ones_mask (w, h);
	return calc_imq_feature_on<F> (feature, intensity.data(), mask.data(), mask.size());
}

// The im_quality fixture. The mask covers the whole bounding box, so the ROI image matrix is the
// full 8 x 12 rectangle; rows 7..9 of the intensity literal repeat the coordinates of rows 1..3,
// which leaves x=3..8 there unassigned and therefore 0.
template <class F>
static double calc_imq_feature (Nyxus::FeatureIMQ feature)
{
	return calc_imq_feature_on<F> (feature, im_quality_intensity, im_quality_mask,
		sizeof(im_quality_mask) / sizeof(NyxusPixel));
}

// The 8 x 12 image of the im_quality fixture as 96 pixels, one per position, the unassigned ones 0:
// the array the oracles are given. A feature that counts the ROI's pixels needs it, because the
// literal lists some positions twice and others never, which no loaded ROI does.
static std::vector<NyxusPixel> imq_quality_image_intensity()
{
	std::vector<NyxusPixel> px;
	size_t x0 = im_quality_intensity[0].x, y0 = im_quality_intensity[0].y;
	for (const auto& p : im_quality_intensity)
	{
		x0 = std::min (x0, (size_t) p.x);
		y0 = std::min (y0, (size_t) p.y);
	}
	for (size_t y = 0; y < 12; y++)
		for (size_t x = 0; x < 8; x++)
			px.push_back (NyxusPixel {x, y, 0u});
	for (const auto& p : im_quality_intensity)
		px[(p.y - y0) * 8 + (p.x - x0)].intensity = p.intensity;
	return px;
}
