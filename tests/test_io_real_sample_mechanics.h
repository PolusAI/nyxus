#pragma once

#include <limits>

#include "../src/nyx/raw_tiff.h"         // RawTiffStripLoader, RawTiffTileLoader, and the <tiffio.h>, <cstring>, <string>, <vector> they include
#include "../src/nyx/grayscale_tiff.h"   // NyxusGrayscaleTiffStripLoader, NyxusGrayscaleTiffTileLoader
#include "../src/nyx/raw_nifti.h"        // RawNiftiLoader, and the nifti2_io.h it includes
#include "test_main_nyxus.h"             // nyxus_ut_fixture_path, and the <gtest/gtest.h> and fsystem.h it includes

//
// Real-valued samples (TIFF SampleFormat 3, NIfTI FLOAT32/FLOAT64) read through every loader that
// holds them in the file's own type:
//   - RawTiffStripLoader and RawTiffTileLoader, the TIFF prescan side;
//   - NyxusGrayscaleTiffStripLoader and NyxusGrayscaleTiffTileLoader, the TIFF featurize side;
//   - RawNiftiLoader, the NIfTI prescan side.
//
// What these pin down:
//   - every TIFF loader reads a 16-bit IEEE (half-precision) sample 2 bytes at a time and decodes
//     it exactly, subnormals, signed zero, infinities and NaN included, and the four agree on it;
//   - an 8-bit IEEE sample, which has no standard encoding, is refused by every TIFF loader;
//   - a real-valued sample read as an integer label (get_uint32_pixel, which the prescan reads a
//     mask through) is narrowed the way every load-time map narrows: a NaN, an infinity, a negative
//     value and a value below 1 read as 0, a fraction is truncated, and a value at or above 2^32
//     saturates at UINT32_MAX. The TIFF loaders at 16, 32 and 64 bits and the NIfTI loader at 32 and
//     64 bits give the same label for the same value.
//

// The image every fixture holds: 16 x 16, so that one 16 x 16 TIFF tile covers it, row-major.
static constexpr uint32_t NYXUS_UT_RS_SIDE = 16;
static constexpr size_t NYXUS_UT_RS_N = (size_t) NYXUS_UT_RS_SIDE * NYXUS_UT_RS_SIDE;

// RAII for a fixture file: the tests assert mid-flight, so the file is removed by the destructor
struct NyxusUtRsFile
{
    std::string path;
    explicit NyxusUtRsFile (std::string p) : path (std::move (p)) {}
    ~NyxusUtRsFile()
    {
        std::error_code ec;
        fs::remove (path, ec);
    }
};

// Write a single-channel 16 x 16 TIFF whose samples are `bitsPerSample` wide and of `sampleFormat`,
// holding the bytes `samples` in row-major order: one 16 x 16 tile when `tiled`, else 4 rows per
// strip, so the strip file is genuinely strip-based.
static inline void nyxus_ut_rs_write_tiff (const std::string& path, uint16_t bitsPerSample, uint16_t sampleFormat,
    const std::vector<uint8_t>& samples, bool tiled)
{
    const size_t rowBytes = NYXUS_UT_RS_SIDE * (bitsPerSample / 8);
    if (samples.size() != rowBytes * NYXUS_UT_RS_SIDE)
        throw std::runtime_error ("nyxus_ut_rs_write_tiff: the sample bytes do not fill a 16 x 16 image");

    TIFF* t = TIFFOpen (path.c_str(), "w");
    if (t == nullptr)
        throw std::runtime_error ("could not create TIFF: " + path);

    TIFFSetField (t, TIFFTAG_IMAGEWIDTH, NYXUS_UT_RS_SIDE);
    TIFFSetField (t, TIFFTAG_IMAGELENGTH, NYXUS_UT_RS_SIDE);
    TIFFSetField (t, TIFFTAG_BITSPERSAMPLE, bitsPerSample);
    TIFFSetField (t, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField (t, TIFFTAG_SAMPLEFORMAT, sampleFormat);
    TIFFSetField (t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField (t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField (t, TIFFTAG_COMPRESSION, COMPRESSION_NONE);

    bool ok = true;
    if (tiled)
    {
        TIFFSetField (t, TIFFTAG_TILEWIDTH, NYXUS_UT_RS_SIDE);
        TIFFSetField (t, TIFFTAG_TILELENGTH, NYXUS_UT_RS_SIDE);
        std::vector<uint8_t> tile (samples);
        ok = TIFFWriteTile (t, tile.data(), 0, 0, 0, 0) >= 0;
    }
    else
    {
        TIFFSetField (t, TIFFTAG_ROWSPERSTRIP, 4);
        std::vector<uint8_t> row (rowBytes);
        for (uint32_t y = 0; ok && y < NYXUS_UT_RS_SIDE; y++)
        {
            std::memcpy (row.data(), samples.data() + y * rowBytes, rowBytes);
            ok = TIFFWriteScanline (t, row.data(), y, 0) >= 0;
        }
    }
    TIFFClose (t);
    if (!ok)
        throw std::runtime_error ("could not write the samples of " + path);
}

// The bytes of a buffer of samples, in the machine's byte order, which is the order libtiff writes
template <class T>
static inline std::vector<uint8_t> nyxus_ut_rs_bytes (const std::vector<T>& v)
{
    std::vector<uint8_t> b (v.size() * sizeof(T));
    std::memcpy (b.data(), v.data(), b.size());
    return b;
}

// The label a real value reads as: 0 for a non-finite, negative or sub-1 value, the value
// truncated below 2^32, UINT32_MAX at or above it
static inline uint32_t nyxus_ut_rs_label (double v)
{
    if (!std::isfinite (v) || v < 1.0)
        return 0;
    if (v >= 4294967296.0)
        return (std::numeric_limits<uint32_t>::max)();
    return (uint32_t) std::floor (v);
}

// The binary16 encoding of a whole number 0..2047, each of which a half holds exactly
static inline uint16_t nyxus_ut_rs_half_of (uint32_t n)
{
    if (n == 0)
        return 0;
    int e = 0;
    while ((n >> (e + 1)) != 0)
        e++;
    return (uint16_t) (((e + 15) << 10) | ((n << (10 - e)) & 0x3ff));
}

// A 16 x 16 image of half samples: the bit patterns and the values they decode to. The first
// pixels are the cases a decoder can get wrong -- signed zero, the smallest and largest subnormal,
// the smallest normal, a fraction, a negative, the largest finite half, the infinities and a NaN --
// and the rest are distinct whole numbers, so a read at the wrong stride or offset cannot match.
static inline void nyxus_ut_rs_half_image (std::vector<uint16_t>& bits, std::vector<double>& values)
{
    const std::pair<uint16_t, double> special[] = {
        { 0x0000, 0.0 },
        { 0x8000, -0.0 },
        { 0x0001, std::ldexp (1.0, -24) },          // smallest subnormal
        { 0x03ff, std::ldexp (1023.0, -24) },       // largest subnormal
        { 0x0400, std::ldexp (1.0, -14) },          // smallest normal
        { 0x3555, 0.333251953125 },
        { 0x3c00, 1.0 },
        { 0x4248, 3.140625 },
        { 0xc000, -2.0 },
        { 0x7bff, 65504.0 },                        // largest finite
        { 0x7c00, std::numeric_limits<double>::infinity() },
        { 0xfc00, -std::numeric_limits<double>::infinity() },
        { 0x7e00, std::numeric_limits<double>::quiet_NaN() },
    };
    bits.clear();
    values.clear();
    for (const auto& s : special)
    {
        bits.push_back (s.first);
        values.push_back (s.second);
    }
    for (size_t i = bits.size(); i < NYXUS_UT_RS_N; i++)
    {
        const uint32_t n = (uint32_t) (7 * i + 3);  // at most 1788
        bits.push_back (nyxus_ut_rs_half_of (n));
        values.push_back ((double) n);
    }
}

// A 16 x 16 image of real values for the label narrowing: non-finite, negative, signed zero,
// fractions, the largest float32 below 2^32, 2^32 itself and beyond, then distinct whole numbers
static inline std::vector<double> nyxus_ut_rs_real_image()
{
    std::vector<double> v = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -1.5,
        -0.0,
        0.0,
        0.75,
        2.9,
        7.0,
        4294967040.0,       // the largest float32 below 2^32
        4294967296.0,       // 2^32
        5.0e9,
        1.0e30,
    };
    for (size_t i = v.size(); i < NYXUS_UT_RS_N; i++)
        v.push_back ((double) (11 * i + 5));
    return v;
}

// Expect two doubles to be the same value: NaN for a NaN, and the same sign for a zero when
// `sign_of_zero` is set
static inline void nyxus_ut_rs_expect_same (double got, double want, const char* who, size_t i, bool sign_of_zero = true)
{
    if (std::isnan (want))
        EXPECT_TRUE (std::isnan (got)) << who << " pixel " << i << ": " << got << ", expected NaN";
    else
    {
        EXPECT_EQ (got, want) << who << " pixel " << i;
        if (sign_of_zero)
            EXPECT_EQ (std::signbit (got), std::signbit (want)) << who << " pixel " << i << ": sign of " << got;
    }
}

// Read a 16 x 16 real-valued TIFF through both raw loaders: every pixel's value and its label
static inline void nyxus_ut_rs_assert_raw_tiff (const std::string& path, const std::vector<double>& values, const char* stem)
{
    RawTiffStripLoader strip (1 /*n_threads*/, path + ".strip.tif");
    RawTiffTileLoader tile (path + ".tile.tif");

    // A raw loader's tile buffer is released by free_tile() alone, so the guard runs it however the
    // test leaves, a failed ASSERT or a throwing read included
    struct FreeTiles
    {
        RawFormatLoader& a;
        RawFormatLoader& b;
        ~FreeTiles() { a.free_tile(); b.free_tile(); }
    } freeTiles { strip, tile };

    ASSERT_TRUE (strip.get_fp_pixels()) << stem;
    ASSERT_TRUE (tile.get_fp_pixels()) << stem;
    ASSERT_EQ (strip.tileWidth(0), (size_t) NYXUS_UT_RS_SIDE) << stem;
    ASSERT_EQ (tile.tileWidth(0), (size_t) NYXUS_UT_RS_SIDE) << stem;

    ASSERT_NO_THROW (strip.loadTileFromFile (0, 0, 0, 0, 0, 0)) << stem;
    ASSERT_NO_THROW (tile.loadTileFromFile (0, 0, 0, 0, 0, 0)) << stem;

    const std::string ws = std::string (stem) + " RawTiffStripLoader",
        wt = std::string (stem) + " RawTiffTileLoader";
    for (size_t i = 0; i < NYXUS_UT_RS_N; i++)
    {
        nyxus_ut_rs_expect_same (strip.get_dpequiv_pixel (i), values[i], ws.c_str(), i);
        nyxus_ut_rs_expect_same (tile.get_dpequiv_pixel (i), values[i], wt.c_str(), i);
        EXPECT_EQ (strip.get_uint32_pixel (i), nyxus_ut_rs_label (values[i])) << ws << " label of pixel " << i << " = " << values[i];
        EXPECT_EQ (tile.get_uint32_pixel (i), nyxus_ut_rs_label (values[i])) << wt << " label of pixel " << i << " = " << values[i];
    }
}

// Read a 16 x 16 real-valued TIFF through both featurize-side loaders on the offset map with no
// offset, where a grey level is the value truncated, and expect the label of every pixel. The
// strip loader is built the way ImageLoader::open builds a mask's; the tile loader is built as for
// an intensity image (permit_fp), because a real-valued tiled mask is refused, a refusal
// test_2d_tagless_tiled_tiff_declared_float_still_refused_mechanics pins.
static inline void nyxus_ut_rs_assert_grayscale_tiff (const std::string& path, const std::vector<double>& values, const char* stem)
{
    NyxusGrayscaleTiffStripLoader<uint32_t> strip (1 /*n_threads*/, path + ".strip.tif", Nyxus::PixelDomain::real_permitted, 0.0 /*offset*/);
    NyxusGrayscaleTiffTileLoader<uint32_t> tile (1 /*n_threads*/, path + ".tile.tif", true /*permit fp*/, 0.0 /*min*/, 1.0, 1e4);

    auto bufStrip = std::make_shared<std::vector<uint32_t>> (strip.tileWidth(0) * strip.tileHeight(0) * strip.tileDepth(0)),
        bufTile = std::make_shared<std::vector<uint32_t>> (tile.tileWidth(0) * tile.tileHeight(0));

    ASSERT_NO_THROW (strip.loadTileFromFile (bufStrip, 0, 0, 0, 0, 0, 0)) << stem;
    ASSERT_NO_THROW (tile.loadTileFromFile (bufTile, 0, 0, 0, 0, 0, 0)) << stem;

    for (size_t i = 0; i < NYXUS_UT_RS_N; i++)
    {
        EXPECT_EQ ((*bufStrip)[i], nyxus_ut_rs_label (values[i])) << stem << " NyxusGrayscaleTiffStripLoader pixel " << i << " = " << values[i];
        EXPECT_EQ ((*bufTile)[i], nyxus_ut_rs_label (values[i])) << stem << " NyxusGrayscaleTiffTileLoader pixel " << i << " = " << values[i];
    }
}

// Write the same samples as a strip file and a tiled file, '<base>.strip.tif' and '<base>.tile.tif'
struct NyxusUtRsTiffPair
{
    std::string base;
    NyxusUtRsFile strip, tile;

    NyxusUtRsTiffPair (const char* stem, uint16_t bitsPerSample, uint16_t sampleFormat, const std::vector<uint8_t>& samples)
        : base (nyxus_ut_fixture_path (stem, "")), strip (base + ".strip.tif"), tile (base + ".tile.tif")
    {
        nyxus_ut_rs_write_tiff (strip.path, bitsPerSample, sampleFormat, samples, false);
        nyxus_ut_rs_write_tiff (tile.path, bitsPerSample, sampleFormat, samples, true);
    }
};

// A 16-bit IEEE TIFF is read at 2 bytes per sample and decoded exactly by all four TIFF loaders,
// strip and tiled
void test_io_tiff_half_sample_read_mechanics()
{
    std::vector<uint16_t> bits;
    std::vector<double> values;
    nyxus_ut_rs_half_image (bits, values);

    NyxusUtRsTiffPair fx ("rs_half", 16, SAMPLEFORMAT_IEEEFP, nyxus_ut_rs_bytes (bits));
    EXPECT_NO_FATAL_FAILURE (nyxus_ut_rs_assert_raw_tiff (fx.base, values, "half"));
    EXPECT_NO_FATAL_FAILURE (nyxus_ut_rs_assert_grayscale_tiff (fx.base, values, "half"));
}

// A 32- and a 64-bit IEEE TIFF holding values no unsigned label can carry: every TIFF loader reads
// the value as written and narrows it to the same label
void test_io_tiff_real_sample_label_mechanics()
{
    const std::vector<double> values = nyxus_ut_rs_real_image();

    std::vector<float> f32;
    for (double v : values)
        f32.push_back ((float) v);
    std::vector<double> asF32 (f32.begin(), f32.end());     // the values a float32 holds
    NyxusUtRsTiffPair fx32 ("rs_f32", 32, SAMPLEFORMAT_IEEEFP, nyxus_ut_rs_bytes (f32));
    EXPECT_NO_FATAL_FAILURE (nyxus_ut_rs_assert_raw_tiff (fx32.base, asF32, "float32"));
    EXPECT_NO_FATAL_FAILURE (nyxus_ut_rs_assert_grayscale_tiff (fx32.base, asF32, "float32"));

    NyxusUtRsTiffPair fx64 ("rs_f64", 64, SAMPLEFORMAT_IEEEFP, nyxus_ut_rs_bytes (values));
    EXPECT_NO_FATAL_FAILURE (nyxus_ut_rs_assert_raw_tiff (fx64.base, values, "float64"));
    EXPECT_NO_FATAL_FAILURE (nyxus_ut_rs_assert_grayscale_tiff (fx64.base, values, "float64"));
}

// Expect `f` to throw a std::runtime_error saying the TIFF sample format 3 at 8 bits is unsupported
template <class F>
static inline void nyxus_ut_rs_expect_ieee8_refused (F&& f, const char* who)
{
    EXPECT_THROW (
        {
            try
            {
                f();
            }
            catch (const std::runtime_error& e)
            {
                EXPECT_NE (std::string (e.what()).find ("unsupported TIFF sample format 3 with 8 bits per sample"), std::string::npos)
                    << who << " refused for another reason: " << e.what();
                throw;
            }
        },
        std::runtime_error) << who;
}

// Negative: an 8-bit IEEE sample has no standard encoding and no reader, and every TIFF loader
// refuses it -- the raw loaders at construction, the featurize-side loaders on the read -- rather
// than read it through a reader of another width
void test_io_tiff_ieee8_sample_refused_mechanics()
{
    std::vector<uint8_t> samples (NYXUS_UT_RS_N);
    for (size_t i = 0; i < samples.size(); i++)
        samples[i] = (uint8_t) i;
    NyxusUtRsTiffPair fx ("rs_ieee8", 8, SAMPLEFORMAT_IEEEFP, samples);

    // precondition: the files declare what the test means them to
    for (const std::string& p : { fx.strip.path, fx.tile.path })
    {
        TIFF* t = TIFFOpen (p.c_str(), "r");
        ASSERT_NE (t, nullptr) << p;
        uint16_t bps = 0, fmt = 0;
        TIFFGetField (t, TIFFTAG_BITSPERSAMPLE, &bps);
        TIFFGetField (t, TIFFTAG_SAMPLEFORMAT, &fmt);
        TIFFClose (t);
        ASSERT_EQ (bps, 8) << p;
        ASSERT_EQ (fmt, SAMPLEFORMAT_IEEEFP) << p;
    }

    nyxus_ut_rs_expect_ieee8_refused ([&] { RawTiffStripLoader l (1, fx.strip.path); }, "RawTiffStripLoader");
    nyxus_ut_rs_expect_ieee8_refused ([&] { RawTiffTileLoader l (fx.tile.path); }, "RawTiffTileLoader");

    NyxusGrayscaleTiffStripLoader<uint32_t> strip (1, fx.strip.path, Nyxus::PixelDomain::real_permitted, 0.0);
    auto bufStrip = std::make_shared<std::vector<uint32_t>> (strip.tileWidth(0) * strip.tileHeight(0) * strip.tileDepth(0));
    nyxus_ut_rs_expect_ieee8_refused ([&] { strip.loadTileFromFile (bufStrip, 0, 0, 0, 0, 0, 0); }, "NyxusGrayscaleTiffStripLoader");

    NyxusGrayscaleTiffTileLoader<uint32_t> tile (1, fx.tile.path, true, 0.0, 1.0, 1e4);
    auto bufTile = std::make_shared<std::vector<uint32_t>> (tile.tileWidth(0) * tile.tileHeight(0));
    nyxus_ut_rs_expect_ieee8_refused ([&] { tile.loadTileFromFile (bufTile, 0, 0, 0, 0, 0, 0); }, "NyxusGrayscaleTiffTileLoader");
}

// Write a 16 x 16 x 1 NIfTI volume of `datatype` (DT_FLOAT32 or DT_FLOAT64) holding `values`
static inline void nyxus_ut_rs_write_nifti (const std::string& path, int datatype, const std::vector<double>& values)
{
    int64_t dims[8] = { 3, NYXUS_UT_RS_SIDE, NYXUS_UT_RS_SIDE, 1, 1, 1, 1, 1 };
    nifti_image* nim = nifti_make_new_nim (dims, datatype, 1);
    if (nim == nullptr)
        throw std::runtime_error ("nifti_make_new_nim failed for " + path);

    // dims past dim[0] are written as stored: this 3D volume carries 1 in dim[4], as nibabel writes
    // one (test_io_nifti_unused_dims_read_as_one_mechanics reads one that carries 0)
    nim->nt = nim->dim[4] = 1;
    for (size_t i = 0; i < values.size(); i++)
        if (datatype == DT_FLOAT32)
            ((float*) nim->data)[i] = (float) values[i];
        else
            ((double*) nim->data)[i] = values[i];
    const bool named = nifti_set_filenames (nim, path.c_str(), 0, 1) == 0;
    if (named)
        nifti_image_write (nim);
    nifti_image_free (nim);
    if (!named || !fs::exists (path))
        throw std::runtime_error ("could not write " + path);
}

// The NIfTI twin of test_io_tiff_real_sample_label_mechanics: a FLOAT32 and a FLOAT64 volume holding
// values no unsigned label can carry narrow to the labels the TIFF loaders give the same values,
// read through RawNiftiLoader (prescan side) and through NiftiLoader built as ImageLoader::open
// builds a mask's (featurize side)
void test_io_nifti_real_sample_label_mechanics()
{
    const std::vector<double> values = nyxus_ut_rs_real_image();

    std::vector<double> asF32;      // the values a float32 holds
    for (double v : values)
        asF32.push_back ((double) (float) v);

    const struct { int datatype; const char* stem; const std::vector<double>* held; } cases[] = {
        { DT_FLOAT32, "rs_nii_f32", &asF32 },
        { DT_FLOAT64, "rs_nii_f64", &values },
    };
    for (const auto& c : cases)
    {
        NyxusUtRsFile f (nyxus_ut_fixture_path (c.stem, ".nii"));
        ASSERT_NO_THROW (nyxus_ut_rs_write_nifti (f.path, c.datatype, *c.held)) << c.stem;

        RawNiftiLoader ldr (f.path);
        ASSERT_NO_THROW (ldr.loadTileFromFile (0, 0, 0, 0, 0, 0)) << c.stem;
        for (size_t i = 0; i < NYXUS_UT_RS_N; i++)
        {
            // get_dpequiv_pixel applies the header rescale, 1*v + 0 here, which turns -0 into +0
            nyxus_ut_rs_expect_same (ldr.get_dpequiv_pixel (i), (*c.held)[i], c.stem, i, false);
            EXPECT_EQ (ldr.get_uint32_pixel (i), nyxus_ut_rs_label ((*c.held)[i])) << c.stem << " label of pixel " << i << " = " << (*c.held)[i];
        }

        NiftiLoader<uint32_t> mask (f.path, 0.0, false);
        auto buf = std::make_shared<std::vector<uint32_t>> ();
        ASSERT_NO_THROW (mask.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0)) << c.stem;
        ASSERT_EQ (buf->size(), NYXUS_UT_RS_N) << c.stem;
        for (size_t i = 0; i < NYXUS_UT_RS_N; i++)
            EXPECT_EQ ((*buf)[i], nyxus_ut_rs_label ((*c.held)[i])) << c.stem << " NiftiLoader voxel " << i << " = " << (*c.held)[i];
    }
}
