#pragma once

#include <gtest/gtest.h>
#include <cmath>
#include <functional>
#include <iostream>
#include <vector>
#include <tiffio.h>
#ifdef _WIN32
    #include <process.h>    // _getpid
#else
    #include <unistd.h>     // getpid
#endif
#include "../src/nyx/helpers/fsystem.h"
#include "../src/nyx/roi_cache.h"
#include "../src/nyx/features/texture_feature.h"    // AngleShift
#include "../src/nyx/globals.h"
#include "../src/nyx/image_loader.h"
#include "test_dsb2018_data.h"
#include "test_data.h"

namespace Nyxus
{
    /// @brief The (channel, timeframe) volume ImageLoader::stream_volume_planes delivers, assembled
    /// into X*Y*Z intensity and mask buffers ('seg' stays empty for a pair without a mask), so a
    /// test checks the voxels every volumetric consumer reads.
    static void assemble_streamed_volume (ImageLoader& il, size_t channel, size_t timeframe,
        std::vector<uint32_t>& inten, std::vector<uint32_t>& seg)
    {
        const size_t slice = il.get_full_width() * il.get_full_height(),
            n = slice * il.get_full_depth();
        inten.assign(n, 0u);
        seg.clear();
        il.stream_volume_planes(channel, timeframe,
            [&](size_t z, const std::vector<uint32_t>& I, const std::vector<uint32_t>& L)
            {
                std::copy(I.begin(), I.end(), inten.begin() + z * slice);
                if (!L.empty())
                {
                    if (seg.empty())
                        seg.assign(n, 0u);
                    std::copy(L.begin(), L.end(), seg.begin() + z * slice);
                }
            });
    }

    /// @brief Tests the agreement with ground truth up to the tolerance specified as a fraction of the ground truth
    static bool agrees_gt(double fval, double ground_truth, double frac_tolerance = 1000.)
    {
        auto diff = fval - ground_truth;
        auto tolerance = ground_truth / frac_tolerance;
        bool good = std::abs(diff) <= std::abs(tolerance);

        // Show the failure info in failed
        if (!good)
            std::cout << "\tabs of (actual=" << fval << " - groundtruth=" << ground_truth << ")=" << std::abs(diff) << " > tolerance=" << tolerance << "\n";

        return good;
    }

    static void load_test_roi_data (LR& roidata, const NyxusPixel* testData, size_t count)
    {
        // -- mocking gatherRoisMetrics():
        for (auto i=0; i<count; i++)
        {
            const NyxusPixel& px = testData[i];
            // -- mocking feed_pixel_2_metrics ():
            if (roidata.aux_area == 0)
                init_label_record_3 (roidata, px.x, px.y, px.intensity);
            else
                update_label_record_3 (roidata, px.x, px.y, px.intensity);
        }

        // -- mocking scanTrivialRois():
        for (auto i = 0; i < count; i++)
        {
            const NyxusPixel& px = testData[i];
            // -- mocking feed_pixel_2_cache ():
            roidata.raw_pixels.push_back(Pixel2(px.x, px.y, px.intensity));
        }
    }

    /// @brief bench_square12_graded: a 12x12 ROI in a 14x14 frame at levels 100 + 3 ((7x + 11y + xy)
    /// mod 37), 36 distinct over 100-208. At 20 PyRadiomics-style bins 14 of its 144 pixels sit
    /// exactly on a bin edge (5 at 127, 4 at 154, 5 at 181), and the 5 at 181 are the ones a division
    /// by the bin width sends one bin low, so it separates IBSI's fixed bin number from that formula.
    /// 2D NGLDM, 2D GLDZM and the intensity histogram all read it, which is why it lives here rather
    /// than in any one family's header; tests/vetting/oracles/square12_graded.py builds the same array
    /// for MIRP.
    static void make_2d_square12_graded_phantom (std::vector<NyxusPixel>& intensity, std::vector<NyxusPixel>& mask)
    {
        const size_t side = 14, lo = 1, hi = 12;
        intensity.clear();
        mask.clear();
        for (size_t y = 0; y < side; y++)
            for (size_t x = 0; x < side; x++)
            {
                const bool in_roi = x >= lo && x <= hi && y >= lo && y <= hi;
                const size_t xx = in_roi ? x - lo : 0, yy = in_roi ? y - lo : 0;
                const unsigned int level = in_roi ? (unsigned int) (100 + 3 * ((7 * xx + 11 * yy + xx * yy) % 37)) : 0;
                intensity.push_back (NyxusPixel {x, y, level});
                mask.push_back (NyxusPixel {x, y, in_roi ? 1u : 0u});
            }
    }

    /// @brief bench_square8_inroi_zeros and, with 'holed', bench_square8_inroi_zeros_holed: an 8x8 ROI
    /// in a 10x10 frame at levels 0..7 in which 8 pixels inside the mask have intensity 0. 'holed'
    /// leaves three pixels of nonzero intensity out of the mask, so the ROI has holes. The 2D texture
    /// families read ROI membership from the intensity by default, and from the mask under the
    /// roi_zeros_as_data setting, so the two settings read different ROIs here. Every texture family
    /// reads one of the two variants, which is why they live here rather than in any one family's
    /// header; tests/vetting/oracles/square8_inroi_zeros.py reads the two tables below for the
    /// oracles.
    static void make_2d_square8_inroi_zeros_phantom (std::vector<NyxusPixel>& intensity, std::vector<NyxusPixel>& mask, bool holed)
    {
        // square8_inroi_zeros_levels[row][column] of the ROI
        static const unsigned int square8_inroi_zeros_levels[8][8] = {
            {6, 1, 1, 0, 4, 2, 6, 7},
            {1, 0, 5, 6, 1, 7, 2, 1},
            {7, 1, 5, 4, 3, 2, 0, 7},
            {3, 3, 7, 0, 3, 4, 2, 2},
            {0, 3, 5, 3, 4, 1, 5, 2},
            {5, 2, 1, 1, 3, 0, 1, 5},
            {3, 2, 0, 1, 5, 6, 5, 2},
            {7, 4, 2, 3, 4, 7, 2, 0}};
        // (row, column) within the ROI of the pixels the holed variant leaves out of the mask
        static const int square8_inroi_zeros_holes[3][2] = {{2, 2}, {4, 4}, {6, 5}};

        const int side = 10, lo = 1, n = 8;
        intensity.clear();
        mask.clear();
        for (int y = 0; y < side; y++)
            for (int x = 0; x < side; x++)
            {
                const bool in_square = x >= lo && x < lo + n && y >= lo && y < lo + n;
                bool in_roi = in_square;
                if (in_square && holed)
                    for (const auto& h : square8_inroi_zeros_holes)
                        if (h[0] == y - lo && h[1] == x - lo)
                            in_roi = false;
                const unsigned int level = in_square ? square8_inroi_zeros_levels[y - lo][x - lo] : 0;
                intensity.push_back (NyxusPixel {(size_t) x, (size_t) y, level});
                mask.push_back (NyxusPixel {(size_t) x, (size_t) y, in_roi ? 1u : 0u});
            }
    }

    static void load_masked_test_roi_data (LR& roidata, const NyxusPixel* intensityData, const NyxusPixel* maskData, size_t count)
    {
        // -- mocking phase 1, gatherRoisMetrics():
        for (auto i = 0; i < count; i++)
        {
            // Check if pixel [i] belongs to the ROI
            const NyxusPixel& maskPixel = maskData[i];
            if (maskPixel.intensity == 0)
                continue;   // Skip this pixel
            // Pixel [i] is within the ROI, feed it to ROI shape and intensity range examiner
            const NyxusPixel& px = intensityData[i];
            // -- mocking feed_pixel_2_metrics ():
            if (roidata.aux_area == 0)
                init_label_record_3(roidata, px.x, px.y, px.intensity);
            else
                update_label_record_3(roidata, px.x, px.y, px.intensity);
        }
        // -- mocking phase 2, scanTrivialRois():
        for (auto i = 0; i < count; i++)
        {
            // Check if pixel [i] belongs to the ROI
            const NyxusPixel& maskPixel = maskData[i];
            if (maskPixel.intensity == 0)
                continue;   // Skip this pixel
            // Pixel [i] is within the ROI, feed it to ROI pixel accumulator
            const NyxusPixel& px = intensityData[i];
            // -- mocking feed_pixel_2_cache ():
            roidata.raw_pixels.push_back(Pixel2(px.x, px.y, px.intensity));
        }

        // Anisotropy (none)
        roidata.make_nonanisotropic_aabb();

        // -- allocating the image matrix (roidata.aux_image_matrix)
        //      (Phase 1 creates roidata.aabb giving us ROI's dimensions)
        roidata.aux_image_matrix.allocate(
            roidata.aabb.get_width(),
            roidata.aabb.get_height());
        // -- filling the image matrix
        roidata.aux_image_matrix.calculate_from_pixelcloud (roidata.raw_pixels, roidata.aabb);
    }

    static void load_test_roi_data(LR& roidata, int data_idx, bool allocate_IM = true)
    {
        int dummyLabel = 100;

        // -- mocking gatherRoisMetrics():
        int i = 0;
        size_t w = dsb_data[data_idx].x;
        size_t h = dsb_data[data_idx].y;
        for (auto& px : dsb_data[data_idx].pixels)
        {
            // -- mocking feed_pixel_2_metrics ():
            if (roidata.aux_area == 0)
                init_label_record_hierarchical (roidata, "theSegFname", "theIntFname", i%w, i/w, dummyLabel, px);
            else
                update_label_record_2 (roidata, i%w, i/w, dummyLabel, px);

            ++i;
        }

        // -- mocking scanTrivialRois():
        i = 0;
        for (auto& px : dsb_data[data_idx].pixels) {
            // -- mocking feed_pixel_2_cache ():
            roidata.raw_pixels.push_back(Pixel2(i%w, i/w, px));
            ++i;
        }

        // Anisotropy (none)
        roidata.make_nonanisotropic_aabb();

        // image matrix
        if (allocate_IM)
            roidata.aux_image_matrix = ImageMatrix(roidata.raw_pixels);
    }

}

// The config every 2D shape assertion is measured under -- 2 um pixels, 128 grey levels, IBSI off.
// It sits here rather than in one family's header because morphology, radial and zernike all pin
// goldens to it: one copy is what keeps the three families measuring the same thing (SPEC 6.3.1).

static Fsettings make_shape2d_settings()
{
	Fsettings s;
	s.resize(static_cast<int>(NyxSetting::__COUNT__));
	s[static_cast<int>(NyxSetting::SOFTNAN)].rval = 0.0;
	s[static_cast<int>(NyxSetting::TINY)].rval = 0.0;
	s[static_cast<int>(NyxSetting::SINGLEROI)].bval = false;
	s[static_cast<int>(NyxSetting::GREYDEPTH)].ival = 128;
	s[static_cast<int>(NyxSetting::PIXELSIZEUM)].rval = 2.0;
	s[static_cast<int>(NyxSetting::PIXELDISTANCE)].ival = 1;
	s[static_cast<int>(NyxSetting::USEGPU)].bval = false;
	s[static_cast<int>(NyxSetting::VERBOSLVL)].ival = 0;
	s[static_cast<int>(NyxSetting::IBSI)].bval = false;
	return s;
}

// A file under tests/data/ometiff. Lives here rather than in a family header because the ometiff
// tests and the out-of-core guard tests both read that directory (SPEC 6.3.1).
inline fs::path ometiff_data_path (const char* name)
{
    fs::path p (__FILE__);
    fs::path rel (std::string("/data/ometiff/") + name);
    return fs::path (p.parent_path().string() + rel.make_preferred().string());
}

// The temp-directory path of a fixture a test writes at run time, 'nyxus_ut_<stem>_p<pid><ext>'.
// The name carries the process id: the test binary is run more than once at a time -- the plain
// build and the sanitizer build are separate processes over the same temp directory -- and a
// fixture removed by its destructor under a name shared between two runs would have each of them
// truncating or deleting the other's file mid-read. Lives here rather than in a family header
// because the TIFF strip-loader tests and the real-sample tests of both dimensions write such
// files (SPEC 6.3.1).
inline std::string nyxus_ut_fixture_path (const std::string& stem, const char* ext)
{
#ifdef _WIN32
    const long pid = (long) _getpid();
#else
    const long pid = (long) getpid();
#endif
    return (fs::temp_directory_path() / ("nyxus_ut_" + stem + "_p" + std::to_string(pid) + ext)).string();
}

// Expect `attempt` to throw a std::runtime_error whose message contains `reason`. Every loader
// refusal throws that type, so the message is what says which check refused the file. Lives here
// rather than in a family header because the 2D tiled-TIFF tests and the loader-error tests of both
// dimensions assert refusals (SPEC 6.3.1).
template <typename F>
static inline void nyxus_ut_expect_refusal (F&& attempt, const char* who, const char* reason)
{
    try
    {
        attempt();
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE (std::string (e.what()).find (reason), std::string::npos)
            << who << " refused the file for another reason than '" << reason << "': " << e.what();
        return;
    }
    catch (...)
    {
        ADD_FAILURE() << who << " refused the file with something other than std::runtime_error";
        return;
    }
    ADD_FAILURE() << who << " accepted the file";
}

// One tiled 16-bit plane at the given tile size, so a test can build a grid of any shape --
// including one that is not square, which is where a row/column mix-up shows. Lives here rather
// than in a family header because tests of both dimensions build such a plane (SPEC 6.3.1).
inline void write_tiled_plane_u16 (const fs::path& f, uint32_t W, uint32_t H, uint32_t tile,
    const std::function<uint16_t(uint32_t, uint32_t)>& val)
{
    TIFF* t = TIFFOpen (f.string().c_str(), "w");
    ASSERT_NE(t, nullptr) << f.string();
    TIFFSetField (t, TIFFTAG_IMAGEWIDTH, W);
    TIFFSetField (t, TIFFTAG_IMAGELENGTH, H);
    TIFFSetField (t, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField (t, TIFFTAG_BITSPERSAMPLE, 16);
    TIFFSetField (t, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
    TIFFSetField (t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField (t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField (t, TIFFTAG_TILEWIDTH, tile);
    TIFFSetField (t, TIFFTAG_TILELENGTH, tile);
    std::vector<uint16_t> buf (tile * tile);
    for (uint32_t y0 = 0; y0 < H; y0 += tile)
        for (uint32_t x0 = 0; x0 < W; x0 += tile)
        {
            for (uint32_t r = 0; r < tile; r++)
                for (uint32_t c = 0; c < tile; c++)
                    buf[r * tile + c] = val (x0 + c, y0 + r);
            ASSERT_GE(TIFFWriteTile (t, buf.data(), x0, y0, 0, 0), 0) << f.string();
        }
    ASSERT_EQ(TIFFWriteDirectory (t), 1) << f.string();
    TIFFClose (t);
}

// Runs a 3D feature method on a literal volume rather than on a phantom read from disk, for any family
// whose calculate() reads the voxel cube and the voxel cloud of an LR. Lives here rather than in a family
// header because 3D tests of more than one family run it (SPEC 6.3.1).
// The LR carries the volume as its voxel cube, its extrema, and one Pixel3 per non-background voxel,
// which is the voxel count a percentage feature divides by. It is the same calculate() the phantom
// assertions run -- the fixture is the only thing that changes -- so a value pinned here is pinned on
// the production path, not on a re-implementation of it.
template <class FeatureMethod>
static void run_3d_feature_on_volume (
	std::vector<std::vector<double>>& fvals,
	const std::vector<PixIntens>& voxels,
	int w, int h, int d,
	const Fsettings& s,
	FeatureMethod& f)
{
	ASSERT_EQ (voxels.size(), size_t(w) * size_t(h) * size_t(d));

	// An LR starts at the empty running-extrema state (aux_min = +inf, aux_max = 0), which is what
	// the loop below accumulates into -- the same state the real prescan hands calculate().
	LR r;
	r.aux_image_cube = SimpleCube<PixIntens> (voxels, w, h, d);
	for (int z = 0; z < d; z++)
		for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				PixIntens v = r.aux_image_cube.zyx (z, y, x);
				if (!v)
					continue;   // background, outside the ROI
				r.raw_pixels_3D.push_back (Pixel3 (x, y, z, v));
				if (v < r.aux_min)
					r.aux_min = v;
				if (v > r.aux_max)
					r.aux_max = v;
			}

	// the cube is the ROI's bounding box, its corner at the origin, as the real prescan records it
	// for a feature method that places the voxel cloud in the cube through the box
	r.aabb.init_x (0);	r.aabb.update_x (w - 1);
	r.aabb.init_y (0);	r.aabb.update_y (h - 1);
	r.aabb.init_z (0);	r.aabb.update_z (d - 1);

	ASSERT_NO_THROW(r.initialize_fvals());
	ASSERT_NO_THROW(f.calculate(r, s));
	f.save_value(r.fvals);
	fvals = r.fvals;
}

// Runs feature method F over the 2D ROI 'roi_pixels' through both paths that compute it, one vector per
// feature code: 'in_ram' from calculate(), and 'ooc' from osized_calculate() on the disk-backed pixel
// cloud an oversized ROI streams. Every pixel given is a ROI pixel, one of intensity 0 included. Lives
// here because 2D tests of more than one family run it (SPEC 6.3.1).
template <class F>
static void run_2d_feature_both_paths (
	const std::vector<NyxusPixel>& roi_pixels, const Fsettings& s, const std::string& cloud_name,
	std::vector<std::vector<double>>& in_ram, std::vector<std::vector<double>>& ooc)
{
	const std::vector<NyxusPixel> mask (roi_pixels.size(), NyxusPixel {0, 0, 1});
	{
		LR r (1);
		Nyxus::load_masked_test_roi_data (r, roi_pixels.data(), mask.data(), roi_pixels.size());
		F f;
		r.initialize_fvals();
		ASSERT_NO_THROW (f.calculate (r, s));
		f.save_value (r.fvals);
		in_ram = r.fvals;
	}
	{
		LR r (1);
		Nyxus::load_masked_test_roi_data (r, roi_pixels.data(), mask.data(), roi_pixels.size());
		r.raw_pixels_NT.init (r.label, cloud_name);
		for (const auto& p : r.raw_pixels)
			r.raw_pixels_NT.add_pixel (p);
		r.raw_pixels.clear();	// an oversized ROI has no in-RAM cloud
		F f;
		ImageLoader dummy;	// osized_calculate reads the cloud, not the loader
		r.initialize_fvals();
		ASSERT_NO_THROW (f.osized_calculate (r, s, dummy));
		f.save_value (r.fvals);
		ooc = r.fvals;
		r.raw_pixels_NT.clear();	// closes the cloud and removes its backing file
	}
}

// The ROI of the w x h x d box 'voxels' (z-major, then y, then x) with its voxel cloud in RAM and on
// disk. A voxel of intensity 0 is background, unless 'zeros_are_voxels' makes every cell a ROI voxel.
// The box is the ROI's bounding box, its corner at the origin, as the prescan records it. The caller
// clears r.raw_voxels_NT.
static void make_3d_roi_both_clouds (LR& r, const std::vector<PixIntens>& voxels, int w, int h, int d, const std::string& cloud_name, bool zeros_are_voxels = false)
{
	ASSERT_EQ (voxels.size(), size_t(w) * size_t(h) * size_t(d));
	r.aabb.init_x (0); r.aabb.update_x (w - 1);
	r.aabb.init_y (0); r.aabb.update_y (h - 1);
	r.aabb.init_z (0); r.aabb.update_z (d - 1);

	r.raw_voxels_NT.init (r.label, cloud_name);
	for (int z = 0; z < d; z++)
	{
		r.raw_voxels_NT.begin_slab (z);
		for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				PixIntens v = voxels [(size_t(z) * h + y) * w + x];
				if (v == 0 && ! zeros_are_voxels)
					continue;	// background, outside the ROI
				Pixel3 p (x, y, z, v);
				r.raw_pixels_3D.push_back (p);
				r.raw_voxels_NT.add_voxel (p);
				r.aux_min = (std::min) (r.aux_min, v);
				r.aux_max = (std::max) (r.aux_max, v);
			}
	}
	r.aux_area = (unsigned int) r.raw_pixels_3D.size();
	r.aux_image_cube.calculate_from_pixelcloud (r.raw_pixels_3D, r.aabb);
}

// Runs 3D feature method F over make_3d_roi_both_clouds()'s ROI through both paths that compute it, one
// vector per feature code: 'in_ram' from calculate(), which reads the voxel cloud in RAM, and 'ooc' from
// osized_calculate(), which streams the disk-backed one a plane at a time.
template <class F>
static void run_3d_feature_both_paths (
	const std::vector<PixIntens>& voxels, int w, int h, int d, const Fsettings& s, const std::string& cloud_name,
	std::vector<std::vector<double>>& in_ram, std::vector<std::vector<double>>& ooc, bool zeros_are_voxels = false)
{
	LR r (1);
	ASSERT_NO_FATAL_FAILURE (make_3d_roi_both_clouds (r, voxels, w, h, d, cloud_name, zeros_are_voxels));
	{
		F f;
		r.initialize_fvals();
		ASSERT_NO_THROW (f.calculate (r, s));
		f.save_value (r.fvals);
		in_ram = r.fvals;
	}
	{
		F f;
		ImageLoader dummy;	// osized_calculate reads the cloud, not the loader
		r.fvals.clear();	// initialize_fvals() appends a 0 to each feature's vector
		r.initialize_fvals();
		ASSERT_NO_THROW (f.osized_calculate (r, s, dummy));
		f.save_value (r.fvals);
		ooc = r.fvals;
	}
	r.raw_voxels_NT.clear();
}

// A cube of 'side' voxels whose every line along the direction (dz,dy,dx) has a grey level of its own,
// so that two neighbors share a level along that direction and along no other
static std::vector<PixIntens> make_3d_lines_volume (int side, const AngleShift& d)
{
	auto inside = [side](int c) { return c >= 0 && c < side; };
	std::vector<PixIntens> v;
	for (int z = 0; z < side; z++)
		for (int y = 0; y < side; y++)
			for (int x = 0; x < side; x++)
			{
				int a = x, b = y, c = z;	// walk back to the line's first voxel
				while (inside (a - d.dx) && inside (b - d.dy) && inside (c - d.dz))
				{
					a -= d.dx;
					b -= d.dy;
					c -= d.dz;
				}
				v.push_back (1 + a + side * (b + side * c));
			}
	return v;
}

// The w x h ROI whose every pixel has intensity 'level'
static std::vector<NyxusPixel> make_2d_constant_roi (int w, int h, unsigned int level)
{
	std::vector<NyxusPixel> px;
	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
			px.push_back (NyxusPixel {(size_t) x, (size_t) y, level});
	return px;
}

// bench_constant_roi_2d and bench_constant_roi_3d: a ROI of one grey level, 6 x 5 and 4 x 4 x 3, every
// cell of the box a ROI pixel of intensity 7. The sides differ, so the run lengths of the directions do
// too, and 7 is a level neither binning scheme gives, so the level a family used shows.
static const int constant_roi_2d_w = 6, constant_roi_2d_h = 5;
static const int constant_roi_3d_w = 4, constant_roi_3d_h = 4, constant_roi_3d_d = 3;
static const PixIntens constant_roi_level = 7;

#include "../src/nyx/features/contour.h"

// ROI 'label' over the pixels of 'rows' ('1' = ROI) placed at (x0, y0), with a non-constant intensity,
// its contour traced: what the weighted moments and the GPU path read
static LR& gpu_test_roi (std::unordered_map<int, LR>& rois, int label, const std::vector<std::string>& rows, int x0, int y0)
{
	LR& r = rois[label];
	r.label = label;
	for (int y = 0; y < (int)rows.size(); y++)
		for (int x = 0; x < (int)rows[y].size(); x++)
		{
			if (rows[y][x] != '1')
				continue;
			const int ax = x0 + x, ay = y0 + y;
			const auto intensity = static_cast<PixIntens>(10 + 3 * ax + 5 * ay + (ax * ay) % 7);
			if (r.aux_area == 0)
				Nyxus::init_label_record_3(r, ax, ay, intensity);
			else
				Nyxus::update_label_record_3(r, ax, ay, intensity);
			r.raw_pixels.push_back(Pixel2(ax, ay, intensity));
		}
	r.make_nonanisotropic_aabb();
	r.aux_image_matrix.allocate(r.aabb.get_width(), r.aabb.get_height());
	r.aux_image_matrix.calculate_from_pixelcloud(r.raw_pixels, r.aabb);
	r.initialize_fvals();
	ContourFeature contour;
	contour.calculate(r, make_shape2d_settings());
	return r;
}

#ifdef USE_GPU
#include "../src/nyx/environment.h"

// GPU-cache fixtures. They live here rather than in a family header because the moments,
// morphology (erosion) and Gabor families each check their own GPU path through them (SPEC 6.3.1).

// A GPU cache of its own, allocated the way the segmented workflow allocates GpusideCache: the
// moments buffers unless told otherwise, erosion and Gabor (4 filters of 16 x 16 taps) if asked.
// Freed when it goes out of scope.
struct GpuCacheTestRig
{
	GpusideCache g;

	std::optional<std::string> allocate (size_t n_rois, size_t roi_area, size_t roi_w, size_t roi_h,
		bool erosion = false, bool gabor = false, bool moments = true)
	{
		return g.allocate_gpu_cache(
			g.gpu_roiclouds_2d, &g.dev_realintens, &g.dev_prereduce,
			g.gpu_featurestatebuf, g.devicereduce_temp_storage_szb, &g.dev_devicereduce_temp_storage, g.gpu_batch_len,
			&g.dev_imat1, &g.dev_imat2, g.gabor_linear_image, g.gabor_result, g.gabor_linear_kernel, g.gabor_energy_image,
			erosion, gabor, moments,
			roi_area * n_rois, n_rois, roi_area, roi_w, roi_h, 4, 16);
	}

	bool free()
	{
		return g.free_gpu_cache(g.gpu_roiclouds_2d, g.dev_realintens, g.dev_prereduce,
			g.gpu_featurestatebuf, g.dev_devicereduce_temp_storage, g.dev_imat1, g.dev_imat2,
			g.gabor_linear_image, g.gabor_result, g.gabor_linear_kernel, g.gabor_energy_image);
	}

	// sends ROIs batch_offset .. batch_offset + batch_len - 1 of 'labels'
	void send (const std::vector<int>& labels, std::unordered_map<int, LR>& rois, size_t batch_offset, size_t batch_len)
	{
		g.send_roi_batch_data_2_gpu(g.gpu_roiclouds_2d, &g.dev_realintens,
			&g.dev_prereduce, g.gpu_featurestatebuf, g.devicereduce_temp_storage_szb, &g.dev_devicereduce_temp_storage,
			labels, rois, batch_offset, batch_len);
	}

	~GpuCacheTestRig() { free(); }
};

// a filled disk of radius 'r' as mask rows
static std::vector<std::string> gpu_test_disk_rows (int r)
{
	std::vector<std::string> rows (2 * r + 1, std::string (2 * r + 1, '.'));
	for (int y = -r; y <= r; y++)
		for (int x = -r; x <= r; x++)
			if (x * x + y * y <= r * r)
				rows[y + r][x + r] = '1';
	return rows;
}

// Why a GPU cache is not ready: nothing allocated it, as on the 2.5D, 3D and array paths; an
// allocation failed part way, after every family but Gabor, and freed what it had allocated; or a free
// failed part way, one of its device frees refused.
enum class GpuUnready { never_allocated, allocation_failed_part_way, free_failed_part_way };

static const char* gpu_unready_name (GpuUnready why)
{
	switch (why)
	{
	case GpuUnready::never_allocated: return "never allocated";
	case GpuUnready::allocation_failed_part_way: return "an allocation that failed part way and freed what it had allocated";
	default: return "a free that failed part way";
	}
}

// The values reduce_trivial_rois_manual gives a disk of radius 5 with 'features' enabled, the GPU on
// and its cache not ready for the reason 'why', against those it gives with the GPU off. Callers wrap
// it in ASSERT_NO_FATAL_FAILURE.
static void gpu_unready_vs_cpu (const std::initializer_list<Nyxus::Feature2D>& features, GpuUnready why,
	std::vector<std::vector<double>>& gpu_on, std::vector<std::vector<double>>& gpu_off)
{
	for (bool on : { true, false })
	{
		Environment e;
		e.set_dim (2);
		e.theFeatureSet.enableAll (false);
		e.theFeatureSet.enableFeatures (features, true);
		ASSERT_TRUE(e.theFeatureMgr.compile());
		e.theFeatureMgr.apply_user_selection (e.theFeatureSet);
		ASSERT_TRUE(e.theFeatureMgr.init_feature_classes (e.using_gpu(), e.gaborOptions.params));
		e.compile_feature_settings();
		e.set_using_gpu (on);
		GpusideCache& g = e.devCache;
		auto allocate = [&g] ()
		{
			return g.allocate_gpu_cache(
				g.gpu_roiclouds_2d, &g.dev_realintens, &g.dev_prereduce,
				g.gpu_featurestatebuf, g.devicereduce_temp_storage_szb, &g.dev_devicereduce_temp_storage, g.gpu_batch_len,
				&g.dev_imat1, &g.dev_imat2, g.gabor_linear_image, g.gabor_result, g.gabor_linear_kernel, g.gabor_energy_image,
				true, true, true, 121, 1, 121, 11, 11, 4, 16);
		};
		if (on && why == GpuUnready::allocation_failed_part_way)
		{
			struct Reset { ~Reset() { GpusideCache::test_fail_before_gabor = false; } } reset;
			GpusideCache::test_fail_before_gabor = true;
			ASSERT_TRUE(allocate().has_value());
			ASSERT_FALSE(g.is_ready());
			ASSERT_EQ(g.gpu_roiclouds_2d.hobuffer, nullptr);
			ASSERT_EQ(g.dev_realintens, nullptr);
			ASSERT_EQ(g.dev_imat2, nullptr);
		}
		if (on && why == GpuUnready::free_failed_part_way)
		{
			ASSERT_FALSE(allocate().has_value());
			ASSERT_TRUE(g.is_ready());
			// a device pointer cudaFree refuses, in place of one of the Gabor buffers
			ASSERT_TRUE(GpusideCache::gpu_delete (g.gabor_result.devbuffer));
			static cufftDoubleComplex not_on_device;
			g.gabor_result.devbuffer = &not_on_device;
			ASSERT_FALSE(g.free_gpu_cache(g.gpu_roiclouds_2d, g.dev_realintens,
				g.dev_prereduce, g.gpu_featurestatebuf, g.dev_devicereduce_temp_storage, g.dev_imat1, g.dev_imat2,
				g.gabor_linear_image, g.gabor_result, g.gabor_linear_kernel, g.gabor_energy_image));
			cudaGetLastError();	// the refused free is CUDA's last error, which a later CUB call would report
			ASSERT_FALSE(g.is_ready());
			ASSERT_EQ(g.gabor_result.devbuffer, nullptr);
			ASSERT_EQ(g.gabor_energy_image.devbuffer, nullptr);
		}
		gpu_test_roi (e.roiData, 1, gpu_test_disk_rows (5), 2, 2);
		std::vector<int> labels { 1 };
		ASSERT_NO_THROW(Nyxus::reduce_trivial_rois_manual (labels, e));
		(on ? gpu_on : gpu_off) = e.roiData[1].fvals;
	}
}
#endif
