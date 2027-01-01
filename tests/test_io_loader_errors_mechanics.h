#pragma once

#include <fstream>

#include "../src/nyx/raw_tiff.h"        // RawTiffStripLoader, and the <tiffio.h>, <cstring>, <string>, <vector> it includes
#include "../src/nyx/grayscale_tiff.h"   // NyxusGrayscaleTiffStripLoader, NyxusGrayscaleTiffTileLoader
#include "../src/nyx/raw_nifti.h"        // RawNiftiLoader, NiftiLoader, and the nifti2_io.h it includes
#include "test_main_nyxus.h"             // nyxus_ut_fixture_path, and the <gtest/gtest.h> and fsystem.h it includes

//
// What a loader does with a file it cannot read as written, or reads only by reading its header
// right:
//   - a NIfTI header's extents past dim[0], which the standard leaves unused and writers fill with
//     0 or 1, read as 1 in RawNiftiLoader (prescan side) and NiftiLoader (featurize side), so the
//     time-frame count of a 3D volume and the depth of a 2D one are 1 and the featurize-side read
//     holds every voxel; a volume with extents past t, which neither loader addresses, is refused,
//     and so is one whose voxel count is not the product of its x, y, z and t extents, and a file
//     nifti_image_read cannot read is refused by NiftiLoader in every build;
//   - a compressed NIfTI (.nii.gz) reads as its uncompressed twin in both NIfTI loaders, in a build
//     with or without the optional formats, and a truncated or damaged one is refused;
//   - a single-file NIfTI takes its voxels from the file that was named, whatever other files of the
//     same base name lie beside it;
//   - both NIfTI loaders refuse a volume on its header, before they read any voxel;
//   - both TIFF tile loaders refuse a tile that does not decode, naming it;
//   - NyxusGrayscaleTiffTileLoader and NyxusGrayscaleTiffStripLoader refuse a real-valued read for
//     a mask with a std::runtime_error naming the file, which every workflow and the Python binding
//     report with its text;
//   - both TIFF strip loaders close the file when their constructor refuses it.
//

// RAII for a fixture file: the tests assert mid-flight, so the file is removed by the destructor
struct NyxusUtLeFile
{
    std::string path;
    explicit NyxusUtLeFile (std::string p) : path (std::move (p)) {}
    ~NyxusUtLeFile()
    {
        std::error_code ec;
        fs::remove (path, ec);
    }
};

// Write a uint16 single-file NIfTI-1 volume with header dim[] = `dims` as given, every voxel a
// distinct value (1 + i % 4000) over the extents the standard defines, dims[1..dims[0]].
// nifti_make_new_nim normalises the dims it is handed, so the ones past dims[0] are set on the image
// afterwards: nifti_image_write stores them as they are, which is what a writer leaving them at 0 does.
static inline void nyxus_ut_le_write_nifti (const std::string& path, const int64_t (&dims)[8])
{
    nifti_image* nim = nifti_make_new_nim (dims, DT_UINT16, 1);
    if (nim == nullptr)
        throw std::runtime_error ("nifti_make_new_nim failed for " + path);
    for (int k = 1; k <= 7; k++)
        nim->dim[k] = dims[k];
    nim->nx = dims[1]; nim->ny = dims[2]; nim->nz = dims[3]; nim->nt = dims[4];
    nim->nu = dims[5]; nim->nv = dims[6]; nim->nw = dims[7];
    for (int64_t i = 0; i < nim->nvox; i++)
        ((uint16_t*) nim->data)[i] = (uint16_t) (1 + i % 4000);
    const bool named = nifti_set_filenames (nim, path.c_str(), 0, 1) == 0;
    if (named)
        nifti_image_write (nim);
    nifti_image_free (nim);
    if (!named || !fs::exists (path))
        throw std::runtime_error ("could not write " + path);
}

// The header dim[] a NIfTI file holds, as nifti_image_read reports it
static inline std::vector<int64_t> nyxus_ut_le_stored_dims (const std::string& path)
{
    nifti_image* nim = nifti_image_read (path.c_str(), 0);
    if (nim == nullptr)
        throw std::runtime_error ("could not read the header of " + path);
    std::vector<int64_t> d (nim->dim, nim->dim + 8);
    nifti_image_free (nim);
    return d;
}

// Read `path` through both NIfTI loaders and expect extents W x H x D x 1 and every voxel's value
static inline void nyxus_ut_le_assert_nifti_read (const std::string& path, size_t W, size_t H, size_t D, const char* stem)
{
    const size_t n = W * H * D;

    RawNiftiLoader raw (path);
    EXPECT_EQ (raw.fullWidth (0), W) << stem;
    EXPECT_EQ (raw.fullHeight (0), H) << stem;
    ASSERT_EQ (raw.fullDepth (0), D) << stem << " RawNiftiLoader depth";
    ASSERT_EQ (raw.fullTimestamps (0), (size_t) 1) << stem << " RawNiftiLoader time frames";
    for (size_t i = 0; i < n; i++)
        ASSERT_EQ (raw.get_uint32_pixel (i), (uint32_t) (1 + i % 4000)) << stem << " RawNiftiLoader voxel " << i;

    // built as ImageLoader::open builds a mask's: labels, no rescale, no offset
    NiftiLoader<uint32_t> ldr (path, 0.0, false);
    ASSERT_EQ (ldr.fullDepth (0), D) << stem << " NiftiLoader depth";
    ASSERT_EQ (ldr.fullTimestamps (0), (size_t) 1) << stem << " NiftiLoader time frames";
    ASSERT_EQ (ldr.tileTimestamps (0), (size_t) 1) << stem << " NiftiLoader tile time frames";
    auto buf = std::make_shared<std::vector<uint32_t>> ();
    ASSERT_NO_THROW (ldr.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0)) << stem;
    ASSERT_EQ (buf->size(), n) << stem << " the read holds every voxel";
    for (size_t i = 0; i < n; i++)
        ASSERT_EQ ((*buf)[i], (uint32_t) (1 + i % 4000)) << stem << " NiftiLoader voxel " << i;
}

// A 3D volume whose dim[4] is 0 (what nifti_clib's own writer stores) and a 2D image whose dim[3]
// and dim[4] are 0 are read with one time frame and, for the 2D one, a depth of 1, through both
// NIfTI loaders. The control is the same 3D volume with dim[4] = 1, as nibabel writes it.
void test_io_nifti_unused_dims_read_as_one_mechanics()
{
    const struct { const char* stem; int64_t dims[8]; size_t D; } cases[] = {
        { "le_nii_3d_t1", { 3, 16, 12, 4, 1, 1, 1, 1 }, 4 },
        { "le_nii_3d_t0", { 3, 16, 12, 4, 0, 0, 0, 0 }, 4 },
        { "le_nii_2d_z0", { 2, 16, 12, 0, 0, 0, 0, 0 }, 1 },
    };
    for (const auto& c : cases)
    {
        NyxusUtLeFile f (nyxus_ut_fixture_path (c.stem, ".nii"));
        ASSERT_NO_THROW (nyxus_ut_le_write_nifti (f.path, c.dims)) << c.stem;

        // precondition: the file stores the dims the case names, the zeros included
        std::vector<int64_t> stored;
        ASSERT_NO_THROW (stored = nyxus_ut_le_stored_dims (f.path)) << c.stem;
        for (int k = 0; k <= 4; k++)
            ASSERT_EQ (stored[k], c.dims[k]) << c.stem << " stored dim[" << k << "]";

        EXPECT_NO_FATAL_FAILURE (nyxus_ut_le_assert_nifti_read (f.path, 16, 12, c.D, c.stem));
    }
}

// Negative: a volume with a fifth axis of 2 holds twice the voxels of its x*y*z*t extents, which is
// more than either NIfTI loader addresses. Both refuse it at construction, naming the axes, rather
// than reading half of it (RawNiftiLoader) or writing all of it into a buffer sized for half
// (NiftiLoader).
void test_io_nifti_axes_past_t_refused_mechanics()
{
    const int64_t dims[8] = { 5, 8, 8, 2, 1, 2, 1, 1 };
    NyxusUtLeFile f (nyxus_ut_fixture_path ("le_nii_5d", ".nii"));
    ASSERT_NO_THROW (nyxus_ut_le_write_nifti (f.path, dims));
    std::vector<int64_t> stored;
    ASSERT_NO_THROW (stored = nyxus_ut_le_stored_dims (f.path));
    ASSERT_EQ (stored[0], 5) << "precondition: the file is 5D";
    ASSERT_EQ (stored[5], 2) << "precondition: its fifth axis is 2";

    nyxus_ut_expect_refusal ([&] { RawNiftiLoader l (f.path); }, "RawNiftiLoader", "dim[5..7]");
    nyxus_ut_expect_refusal ([&] { NiftiLoader<uint32_t> l (f.path, 0.0, false); }, "NiftiLoader", "dim[5..7]");
}

// Negative: a text-header NIfTI (.nia) of ndim 3 whose header stores nt = 2. Its reader takes the
// voxel count as nx*ny*nz*nt*nu*nv*nw, 256 here, while the x, y, z and t extents, read up to ndim,
// are 8 x 8 x 2 x 1, 128 voxels. Both loaders refuse it at construction, rather than reading half of
// it (RawNiftiLoader) or writing 256 voxels into a buffer of 128 (NiftiLoader).
void test_io_nifti_voxel_count_not_extents_refused_mechanics()
{
    // Written by hand: the text header is a list of name = 'value' attributes, read by
    // nifti_image_from_ascii, with the voxels at the end of the file it names as its image file
    NyxusUtLeFile f (nyxus_ut_fixture_path ("le_nia_t2", ".nia"));
    {
        std::ofstream os (f.path, std::ios::binary);
        const uint16_t one = 1;
        const bool lsbFirst = *(const uint8_t*) &one == 1;     // the voxels are written in this machine's order
        os << "<nifti_image\n  nifti_type = 'NIFTI-1A'\n"
           << "  header_filename = '" << f.path << "'\n  image_filename = '" << f.path << "'\n"
           << "  datatype = '512'\n  ndim = '3'\n"
           << "  nx = '8'\n  ny = '8'\n  nz = '2'\n  nt = '2'\n"
           << "  byteorder = '" << (lsbFirst ? "LSB_FIRST" : "MSB_FIRST") << "'\n/>\n";
        const std::vector<uint16_t> voxels (8 * 8 * 2 * 2, 7);
        os.write ((const char*) voxels.data(), (std::streamsize) (voxels.size() * sizeof(uint16_t)));
        ASSERT_TRUE (os.good()) << f.path;
    }

    nifti_image* hdr = nifti_image_read (f.path.c_str(), 0);
    ASSERT_NE (hdr, nullptr) << "precondition: the text header reads back";
    const int64_t nvox = hdr->nvox, dim0 = hdr->dim[0];
    const int ftype = hdr->nifti_type;
    nifti_image_free (hdr);
    ASSERT_EQ (ftype, NIFTI_FTYPE_ASCII) << "precondition: the file is a text-header NIfTI";
    ASSERT_EQ (dim0, 3) << "precondition: it declares 3 dimensions";
    ASSERT_EQ (nvox, 256) << "precondition: its reader counts the time axis past them";

    nyxus_ut_expect_refusal ([&] { RawNiftiLoader l (f.path); }, "RawNiftiLoader", "holds 256 voxels, not the 128");
    nyxus_ut_expect_refusal ([&] { NiftiLoader<uint32_t> l (f.path, 0.0, false); }, "NiftiLoader", "holds 256 voxels, not the 128");
}

// Negative: a NIfTI-2 header (64-bit dims) of 2^32 x 2^32. The library takes the voxel count as the
// product of the dims in int64, which wraps to 0 here, so a check that compares the count with a
// size_t product of the extents finds 0 == 0. nifti_extents refuses the extents before that
// comparison. Built as the header struct the library hands the loaders, since a file of that size
// is not needed to read its header.
void test_io_nifti_extents_past_a_64_bit_count_refused_mechanics()
{
    nifti_image nim {};
    nim.dim[0] = 2;
    nim.dim[1] = (int64_t) 1 << 32;
    nim.dim[2] = (int64_t) 1 << 32;
    nim.nvox = 0;   // what the library's int64 product of those dims wraps to
    nyxus_ut_expect_refusal ([&] { (void) Nyxus::nifti_extents (&nim, "huge.nii"); },
        "nifti_extents", "more voxels than the NIfTI library's signed 64-bit voxel count holds");

    // the control: a header within range reads as its extents
    nifti_image ok {};
    ok.dim[0] = 3; ok.dim[1] = 4; ok.dim[2] = 5; ok.dim[3] = 6;
    ok.nvox = 120;
    Nyxus::NiftiExtents e;
    ASSERT_NO_THROW (e = Nyxus::nifti_extents (&ok, "ok.nii"));
    EXPECT_EQ (e.x * e.y * e.z * e.t, (size_t) 120);
}

// Negative: a NIfTI that nifti_image_read cannot read is refused with a std::runtime_error in every
// build, by NiftiLoader's constructor (a path that does not exist) and by its read (a file deleted
// after the constructor read its header). This test binary is built without Python, like the CLI.
void test_io_nifti_unreadable_file_refused_mechanics()
{
    const std::string missing = nyxus_ut_fixture_path ("le_nii_missing", ".nii");
    std::error_code ec;
    fs::remove (missing, ec);
    ASSERT_FALSE (fs::exists (missing)) << "precondition: " << missing << " does not exist";
    nyxus_ut_expect_refusal ([&] { NiftiLoader<uint32_t> l (missing, 0.0, false); },
        "NiftiLoader (constructor)", "failed to read an image from");

    const int64_t dims[8] = { 3, 8, 8, 2, 1, 1, 1, 1 };
    NyxusUtLeFile f (nyxus_ut_fixture_path ("le_nii_deleted", ".nii"));
    ASSERT_NO_THROW (nyxus_ut_le_write_nifti (f.path, dims));
    NiftiLoader<uint32_t> ldr (f.path, 0.0, false);
    ASSERT_TRUE (fs::remove (f.path, ec)) << "precondition: the file is deleted after its header was read (" << ec.message() << ")";
    auto buf = std::make_shared<std::vector<uint32_t>> ();
    nyxus_ut_expect_refusal ([&] { ldr.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0); },
        "NiftiLoader (read)", "failed to read an image from");
}

// A gzip-compressed volume holds every voxel of its uncompressed twin, through both NIfTI loaders.
// NIfTI is a core format, so this holds in a build without the optional ones too.
void test_io_nifti_gz_reads_as_uncompressed_mechanics()
{
#ifndef HAVE_ZLIB
    GTEST_SKIP() << "built without zlib";
#endif
    const int64_t dims[8] = { 3, 16, 12, 4, 1, 1, 1, 1 };
    for (const char* ext : { ".nii", ".nii.gz" })
    {
        NyxusUtLeFile f (nyxus_ut_fixture_path ("le_nii_gz_twin", ext));
        ASSERT_NO_THROW (nyxus_ut_le_write_nifti (f.path, dims)) << ext;

        // precondition: the .gz one is gzip data, not a plain NIfTI under that name
        std::ifstream is (f.path, std::ios::binary);
        const int b0 = is.get(), b1 = is.get();
        is.close();
        ASSERT_EQ (b0 == 0x1f && b1 == 0x8b, std::string (ext) == ".nii.gz") << ext;

        EXPECT_NO_FATAL_FAILURE (nyxus_ut_le_assert_nifti_read (f.path, 16, 12, 4, ext));
    }
}

// Negative: a compressed volume cut short, with bytes of its compressed stream overwritten, or with
// another checksum than its data has, is refused by both loaders when they read the voxels. The last
// two still inflate to a whole volume: only the checksum that ends the stream tells them from a
// sound file. The overwritten one inflates to a few bytes more than the volume holds.
void test_io_nifti_gz_damaged_refused_mechanics()
{
#ifndef HAVE_ZLIB
    GTEST_SKIP() << "built without zlib";
#endif
    const int64_t dims[8] = { 3, 64, 64, 8, 1, 1, 1, 1 };
    for (const std::string what : { "cut", "overwritten", "checksum" })
    {
        NyxusUtLeFile f (nyxus_ut_fixture_path (("le_nii_gz_" + what).c_str(), ".nii.gz"));
        ASSERT_NO_THROW (nyxus_ut_le_write_nifti (f.path, dims)) << what;

        std::ifstream is (f.path, std::ios::binary);
        std::vector<char> bytes ((std::istreambuf_iterator<char> (is)), std::istreambuf_iterator<char>());
        is.close();
        ASSERT_GT (bytes.size(), (size_t) 256) << what;
        if (what == "cut")
            bytes.resize (bytes.size() / 2);
        else if (what == "overwritten")
            std::fill_n (bytes.begin() + bytes.size() / 2, 64, (char) 0xff);
        else
            bytes[bytes.size() - 8] ^= (char) 0xff;    // the CRC-32 is 8 bytes from the end
        std::ofstream os (f.path, std::ios::binary | std::ios::trunc);
        os.write (bytes.data(), (std::streamsize) bytes.size());
        os.close();

        nyxus_ut_expect_refusal ([&] { RawNiftiLoader l (f.path); }, "RawNiftiLoader", "failed to read NIfTI image from");
        nyxus_ut_expect_refusal ([&] {
                NiftiLoader<uint32_t> ldr (f.path, 0.0, false);
                auto buf = std::make_shared<std::vector<uint32_t>> ();
                ldr.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0);
            }, "NiftiLoader", "failed to read an image from");
    }
}

// A volume holds its own voxels in both NIfTI loaders when a file of the same base name, holding
// other voxels, lies in its folder: a .nii.gz beside a .nii, and a .nii beside a .nii.gz.
void test_io_nifti_named_file_read_beside_sibling_mechanics()
{
#ifndef HAVE_ZLIB
    GTEST_SKIP() << "built without zlib";
#endif
    const int64_t dims[8] = { 3, 16, 12, 4, 1, 1, 1, 1 };
    // every voxel 7, a value no voxel of the volume under test shares at index 0
    auto write_other = [&dims] (const std::string& path)
    {
        nifti_image* nim = nifti_make_new_nim (dims, DT_UINT16, 1);
        ASSERT_NE (nim, nullptr);
        std::fill_n ((uint16_t*) nim->data, nim->nvox, (uint16_t) 7);
        ASSERT_EQ (nifti_set_filenames (nim, path.c_str(), 0, 1), 0) << path;
        nifti_image_write (nim);
        nifti_image_free (nim);
    };

    for (const std::string named : { ".nii", ".nii.gz" })
    {
        const std::string other = named == ".nii" ? ".nii.gz" : ".nii";
        NyxusUtLeFile f (nyxus_ut_fixture_path ("le_nii_sibling", named.c_str()));
        NyxusUtLeFile g (f.path.substr (0, f.path.size() - named.size()) + other);
        ASSERT_NO_THROW (nyxus_ut_le_write_nifti (f.path, dims)) << named;
        ASSERT_NO_FATAL_FAILURE (write_other (g.path));
        ASSERT_TRUE (fs::exists (f.path) && fs::exists (g.path)) << named;

        EXPECT_NO_FATAL_FAILURE (nyxus_ut_le_assert_nifti_read (f.path, 16, 12, 4, named.c_str()));
    }
}

// Negative: a volume of a datatype neither loader reads (DT_COMPLEX128), and one with extents past
// t, are refused with the reason their header gives. Each is also cut down to its header: a refusal
// that names the header's reason for it has read no voxel. With the voxels present, the sanitizer
// gate's leak check covers what a refusal leaves allocated.
// A datatype nifti_image_read makes no image of (unknown 0, binary 1, undefined 999, DT_COMPLEX64) is
// refused by both loaders as a file they failed to read, under a NIfTI-1 and a NIfTI-2 header.
void test_io_nifti_refused_on_header_mechanics()
{
    const int64_t dims[8] = { 3, 16, 12, 4, 1, 1, 1, 1 };
    const int64_t dims5d[8] = { 5, 8, 8, 2, 1, 2, 1, 1 };

    auto write_complex = [&dims] (const std::string& path)
    {
        nifti_image* nim = nifti_make_new_nim (dims, DT_COMPLEX128, 1);
        ASSERT_NE (nim, nullptr);
        ASSERT_EQ (nifti_set_filenames (nim, path.c_str(), 0, 1), 0) << path;
        nifti_image_write (nim);
        nifti_image_free (nim);
    };

    for (const bool header_only : { false, true })
    {
        SCOPED_TRACE (header_only ? "header only" : "whole file");

        NyxusUtLeFile c (nyxus_ut_fixture_path ("le_nii_complex", ".nii"));
        ASSERT_NO_FATAL_FAILURE (write_complex (c.path));
        NyxusUtLeFile f (nyxus_ut_fixture_path ("le_nii_5d_hdr", ".nii"));
        ASSERT_NO_THROW (nyxus_ut_le_write_nifti (f.path, dims5d));
        if (header_only)
        {
            fs::resize_file (c.path, 352);    // where a single-file NIfTI-1 starts its voxels
            fs::resize_file (f.path, 352);
        }

        nyxus_ut_expect_refusal ([&] { RawNiftiLoader l (c.path); }, "RawNiftiLoader", "unrecognized NIFTI data type 1792");
        nyxus_ut_expect_refusal ([&] {
                NiftiLoader<uint32_t> ldr (c.path, 0.0, false);
                auto buf = std::make_shared<std::vector<uint32_t>> ();
                ldr.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0);
            }, "NiftiLoader", "unrecognized NIFTI data type 1792");
        nyxus_ut_expect_refusal ([&] { RawNiftiLoader l (f.path); }, "RawNiftiLoader", "dim[5..7]");
    }

    // `hdr` made to state `datatype`, then the empty extender and the voxels of a uint16 volume of `dims`
    auto write_datatype = [&dims] (const std::string& path, auto hdr, int16_t datatype)
    {
        hdr.datatype = datatype;
        hdr.vox_offset = sizeof (hdr) + 4;
        const std::vector<char> rest (4 + dims[1] * dims[2] * dims[3] * sizeof (uint16_t), 0);
        std::ofstream s (path, std::ios::binary);
        s.write ((const char*) &hdr, sizeof (hdr));
        s.write (rest.data(), rest.size());
        s.close();
        ASSERT_TRUE (s.good()) << path;
    };
    auto expect_datatypes_refused = [&write_datatype] (const auto& hdr, const char* stem)
    {
        SCOPED_TRACE (stem);
        NyxusUtLeFile d (nyxus_ut_fixture_path (stem, ".nii"));

        // control: the datatype field is all that differs between this file and the refused ones
        ASSERT_NO_FATAL_FAILURE (write_datatype (d.path, hdr, DT_UINT16));
        ASSERT_NO_THROW (RawNiftiLoader l (d.path));
        ASSERT_NO_THROW (NiftiLoader<uint32_t> l (d.path, 0.0, false));

        for (const int datatype : { DT_UNKNOWN, DT_BINARY, 999, DT_COMPLEX64 })
        {
            SCOPED_TRACE ("datatype " + std::to_string (datatype));
            ASSERT_NO_FATAL_FAILURE (write_datatype (d.path, hdr, (int16_t) datatype));
            nyxus_ut_expect_refusal ([&] { RawNiftiLoader l (d.path); }, "RawNiftiLoader", "failed to read NIfTI image from");
            nyxus_ut_expect_refusal ([&] { NiftiLoader<uint32_t> l (d.path, 0.0, false); }, "NiftiLoader", "failed to read an image from");
        }
    };
    const std::unique_ptr<nifti_1_header, decltype (&free)> h1 (nifti_make_new_n1_header (dims, DT_UINT16), &free);
    const std::unique_ptr<nifti_2_header, decltype (&free)> h2 (nifti_make_new_n2_header (dims, DT_UINT16), &free);
    ASSERT_TRUE (h1 && h2);
    ASSERT_NO_FATAL_FAILURE (expect_datatypes_refused (*h1, "le_nii1_datatype"));
    ASSERT_NO_FATAL_FAILURE (expect_datatypes_refused (*h2, "le_nii2_datatype"));

    // NiftiLoader's read checks the voxel count of a file replaced since its constructor, on the header
    const int64_t deeper[8] = { 3, 16, 12, 5, 1, 1, 1, 1 };
    NyxusUtLeFile f (nyxus_ut_fixture_path ("le_nii_replaced", ".nii"));
    ASSERT_NO_THROW (nyxus_ut_le_write_nifti (f.path, dims));
    NiftiLoader<uint32_t> ldr (f.path, 0.0, false);
    ASSERT_NO_THROW (nyxus_ut_le_write_nifti (f.path, deeper));
    fs::resize_file (f.path, 352);
    auto buf = std::make_shared<std::vector<uint32_t>> ();
    nyxus_ut_expect_refusal ([&] { ldr.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0); },
        "NiftiLoader (read)", "holds 960 voxels, not the 768");
}

// Write a 16 x 16 TIFF of `spp` samples per pixel, each `bps` bits of `fmt`, one 16 x 16 tile when
// `tiled`, else 4 rows per strip; every sample byte is its index
static inline void nyxus_ut_le_write_tiff (const std::string& path, uint16_t spp, uint16_t bps, uint16_t fmt, bool tiled,
    uint16_t compression = COMPRESSION_NONE)
{
    const uint32_t side = 16;
    const size_t rowBytes = (size_t) side * spp * (bps / 8);
    TIFF* t = TIFFOpen (path.c_str(), "w");
    if (t == nullptr)
        throw std::runtime_error ("could not create TIFF: " + path);
    TIFFSetField (t, TIFFTAG_IMAGEWIDTH, side);
    TIFFSetField (t, TIFFTAG_IMAGELENGTH, side);
    TIFFSetField (t, TIFFTAG_BITSPERSAMPLE, bps);
    TIFFSetField (t, TIFFTAG_SAMPLESPERPIXEL, spp);
    TIFFSetField (t, TIFFTAG_SAMPLEFORMAT, fmt);
    TIFFSetField (t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField (t, TIFFTAG_PHOTOMETRIC, spp == 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
    TIFFSetField (t, TIFFTAG_COMPRESSION, compression);
    std::vector<uint8_t> bytes (rowBytes * side);
    for (size_t i = 0; i < bytes.size(); i++)
        bytes[i] = (uint8_t) i;
    bool ok = true;
    if (tiled)
    {
        TIFFSetField (t, TIFFTAG_TILEWIDTH, side);
        TIFFSetField (t, TIFFTAG_TILELENGTH, side);
        ok = TIFFWriteTile (t, bytes.data(), 0, 0, 0, 0) >= 0;
    }
    else
    {
        TIFFSetField (t, TIFFTAG_ROWSPERSTRIP, 4);
        for (uint32_t y = 0; ok && y < side; y++)
            ok = TIFFWriteScanline (t, bytes.data() + y * rowBytes, y, 0) >= 0;
    }
    TIFFClose (t);
    if (!ok)
        throw std::runtime_error ("could not write the samples of " + path);
}

// A real-valued tiled file read for a mask (permit_fp off, which is how ImageLoader::open builds
// every tiled mask) is refused with a std::runtime_error naming the sample format. A refusal of
// another type reaches pybind11 as "Caught an unknown exception!" and the CLI's 3D path as an abort.
void test_io_tiled_float_mask_refused_as_runtime_error_mechanics()
{
    NyxusUtLeFile f (nyxus_ut_fixture_path ("le_tiled_f32", ".tif"));
    ASSERT_NO_THROW (nyxus_ut_le_write_tiff (f.path, 1, 32, SAMPLEFORMAT_IEEEFP, true));

    NyxusGrayscaleTiffTileLoader<uint32_t> mask (1, f.path, false /*permit_fp*/, 0.0, 1.0, 1e4);
    auto buf = std::make_shared<std::vector<uint32_t>> (mask.tileWidth (0) * mask.tileHeight (0));
    nyxus_ut_expect_refusal ([&] { mask.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0); },
        "NyxusGrayscaleTiffTileLoader", (f.path + " is not permitted to have TIFF sample format (3)").c_str());

    // the control: the same file read as an intensity image
    NyxusGrayscaleTiffTileLoader<uint32_t> inten (1, f.path, true /*permit_fp*/, 0.0, 1.0, 1e4);
    EXPECT_NO_THROW (inten.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0));
}

// The striped twin of the refusal above: labels_only is how ImageLoader::open and ImageLoader1x
// build every striped mask, and the refusal carries the tiled one's text.
void test_io_striped_float_mask_refused_as_runtime_error_mechanics()
{
    NyxusUtLeFile f (nyxus_ut_fixture_path ("le_striped_f32", ".tif"));
    ASSERT_NO_THROW (nyxus_ut_le_write_tiff (f.path, 1, 32, SAMPLEFORMAT_IEEEFP, false));

    NyxusGrayscaleTiffStripLoader<uint32_t> mask (1, f.path, Nyxus::PixelDomain::labels_only);
    auto buf = std::make_shared<std::vector<uint32_t>> (mask.tileWidth (0) * mask.tileHeight (0));
    nyxus_ut_expect_refusal ([&] { mask.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0); },
        "NyxusGrayscaleTiffStripLoader", (f.path + " is not permitted to have TIFF sample format (3)").c_str());

    // the control: the same file read as an intensity image
    NyxusGrayscaleTiffStripLoader<uint32_t> inten (1, f.path);
    EXPECT_NO_THROW (inten.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0));
}

// Overwrite the compressed bytes of the first tile of a tiled TIFF
static inline void nyxus_ut_le_corrupt_first_tile (const std::string& path)
{
    TIFF* t = TIFFOpen (path.c_str(), "r");
    if (t == nullptr)
        throw std::runtime_error ("could not open " + path);
    toff_t* offsets = nullptr;
    toff_t* counts = nullptr;
    const bool found = TIFFGetField (t, TIFFTAG_TILEOFFSETS, &offsets) == 1
        && TIFFGetField (t, TIFFTAG_TILEBYTECOUNTS, &counts) == 1;
    const std::streamoff at = found ? (std::streamoff) offsets[0] : 0;
    const std::streamsize n = found ? (std::streamsize) counts[0] : 0;
    TIFFClose (t);
    if (!found)
        throw std::runtime_error ("no tile offsets in " + path);

    std::fstream os (path, std::ios::binary | std::ios::in | std::ios::out);
    const std::vector<char> junk ((size_t) n, (char) 0xff);
    os.seekp (at);
    os.write (junk.data(), n);
    if (!os.good())
        throw std::runtime_error ("could not overwrite a tile of " + path);
}

// Negative: a deflate tile that does not decode is refused by both tile loaders, the prescan's and
// the featurize side's, with the file and the tile named. A tile of zeros in its place would be
// measured as pixels.
void test_io_corrupt_tiff_tile_refused_mechanics()
{
    NyxusUtLeFile f (nyxus_ut_fixture_path ("le_corrupt_tile", ".tif"));
    ASSERT_NO_THROW (nyxus_ut_le_write_tiff (f.path, 1, 16, SAMPLEFORMAT_UINT, true, COMPRESSION_ADOBE_DEFLATE));

    // the control: both loaders read the intact tile, whose sample 1 is bytes 2 and 3 of the pattern
    const uint16_t one = 1;
    const uint32_t sample1 = *(const uint8_t*) &one == 1 ? 0x0302 : 0x0203;
    {
        RawTiffTileLoader raw (f.path);
        ASSERT_NO_THROW (raw.loadTileFromFile (0, 0, 0, 0, 0, 0));
        EXPECT_EQ (raw.get_uint32_pixel (1), sample1);
        raw.free_tile();

        NyxusGrayscaleTiffTileLoader<uint32_t> grey (1, f.path, true, 0.0, 1.0, 1e4);
        auto buf = std::make_shared<std::vector<uint32_t>> (grey.tileWidth (0) * grey.tileHeight (0));
        ASSERT_NO_THROW (grey.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0));
        EXPECT_EQ ((*buf)[1], sample1);
    }

    ASSERT_NO_THROW (nyxus_ut_le_corrupt_first_tile (f.path));

    nyxus_ut_expect_refusal ([&] {
            RawTiffTileLoader raw (f.path);
            raw.loadTileFromFile (0, 0, 0, 0, 0, 0);
        }, "RawTiffTileLoader", "error reading the tile at (x,y)=(0,0)");
    nyxus_ut_expect_refusal ([&] {
            NyxusGrayscaleTiffTileLoader<uint32_t> grey (1, f.path, true, 0.0, 1.0, 1e4);
            auto buf = std::make_shared<std::vector<uint32_t>> (grey.tileWidth (0) * grey.tileHeight (0));
            grey.loadTileFromFile (buf, 0, 0, 0, 0, 0, 0);
        }, "NyxusGrayscaleTiffTileLoader", "error reading the tile at (x,y)=(0,0)");
}

// The descriptors this process holds open, or -1 where /proc/self/fd does not list them
static inline long nyxus_ut_le_open_fds()
{
#ifdef __linux__
    long n = 0;
    std::error_code ec;
    for (fs::directory_iterator it ("/proc/self/fd", ec), end; !ec && it != end; it.increment (ec))
        n++;
    return ec ? -1 : n;
#else
    return -1;
#endif
}

// Both TIFF strip loaders refuse a 3-sample file in the constructor, and close it on the way out.
// The file is deleted straight after each refusal, which Windows refuses while a handle is open on
// it, and the process's descriptors are counted where /proc/self/fd lists them.
void test_io_strip_refusal_closes_the_file_mechanics()
{
    const struct { const char* who; std::function<void(const std::string&)> open; } loaders[] = {
        { "RawTiffStripLoader", [] (const std::string& p) { RawTiffStripLoader l (1, p); } },
        { "NyxusGrayscaleTiffStripLoader", [] (const std::string& p) { NyxusGrayscaleTiffStripLoader<uint32_t> l (1, p); } },
    };
    for (const auto& L : loaders)
    {
        const std::string path = nyxus_ut_fixture_path (std::string ("le_rgb_strip_") + L.who, ".tif");
        NyxusUtLeFile f (path);
        ASSERT_NO_THROW (nyxus_ut_le_write_tiff (path, 3, 8, SAMPLEFORMAT_UINT, false)) << L.who;

        const long fdsBefore = nyxus_ut_le_open_fds();
        nyxus_ut_expect_refusal ([&] { L.open (path); }, L.who, "not grayscale");
        const long fdsAfter = nyxus_ut_le_open_fds();
        if (fdsBefore >= 0)
            EXPECT_EQ (fdsAfter, fdsBefore) << L.who << " left a descriptor open after refusing " << path;

        std::error_code ec;
        EXPECT_TRUE (fs::remove (path, ec)) << L.who << ": the refused file could not be deleted (" << ec.message() << ")";
        EXPECT_FALSE (fs::exists (path)) << L.who;
    }
}
