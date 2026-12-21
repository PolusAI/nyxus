#pragma once

// The disk-backed structures of the 2D out-of-core path: the pixel cloud of an oversized ROI
// (OutOfRamPixelCloud) and the image matrices built from it (WriteImageMatrix_nontriv and the
// power-of-2 matrix of box counting). Each is a temp file of fixed-size records reached by seeking
// to record index * record size.
//
// The byte offset passes 2 GB at about 179 million pixels of the cloud on Windows (12-byte records,
// long being 32 bits; 20-byte records and about 107 million pixels where long is 64 bits) and at
// about 16 384 x 16 384 cells of a matrix (8-byte doubles), and the cell index row * width + col
// passes INT_MAX at about 46 341 x 46 341 cells. Every seek goes through Nyxus::seek_record, the
// 64-bit seek of the platform (fseek takes a long, 32 bits on Windows), and the matrix holds its
// size, cell indices and their products in size_t.
//
// The fixtures write a record far past the start of an empty temp file. The file is made sparse
// first (make_file_sparse, in test_2d_ooc_disk_common.cc), so the bytes before the record are never written
// out: a 16 GB offset costs a few kilobytes of disk.

#include <gtest/gtest.h>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
	#include <process.h>	// _getpid
#else
	#include <unistd.h>		// getpid
#endif
#include "../src/nyx/features/image_matrix_nontriv.h"
#include "../src/nyx/helpers/fsystem.h"
#include "../src/nyx/helpers/helpers.h"	// Nyxus::seek_record

bool make_file_sparse (FILE* f);	// test_2d_ooc_disk_common.cc

// A matrix given a shape without allocate(), which would write every cell. Its records are then
// written where a test puts them, in a sparse file.
class OocDiskMatrixProbe : public WriteImageMatrix_nontriv
{
public:
	OocDiskMatrixProbe (const std::string& name, size_t w, size_t h) : WriteImageMatrix_nontriv (name, 1)
	{
		width = w;
		height = h;
	}
	bool sparse() { return make_file_sparse (pF); }
};

// A pixel cloud whose next record can be placed at any record index of a sparse file
class OocDiskCloudProbe : public OutOfRamPixelCloud
{
public:
	bool sparse() { return make_file_sparse (pF); }
	void place_next (size_t idx) { Nyxus::seek_record (pF, idx * item_size); }
};

// The name of a test's temp file with the process id appended, so test runs sharing the temp
// directory each have their own files
inline std::string ooc_disk_temp_name (const char* name)
{
#ifdef _WIN32
	return std::string (name) + "." + std::to_string (_getpid());
#else
	return std::string (name) + "." + std::to_string (getpid());
#endif
}

// A temp file that is closed and removed however the test leaves
struct OocDiskTempFile
{
	fs::path path;
	FILE* f = nullptr;
	explicit OocDiskTempFile (const char* name) : path (fs::temp_directory_path() / ooc_disk_temp_name (name))
	{
		std::error_code ec;
		fs::remove (path, ec);
		f = fopen (path.string().c_str(), "w+b");
	}
	~OocDiskTempFile()
	{
		if (f)
			fclose (f);
		std::error_code ec;
		fs::remove (path, ec);
	}
};

// The helper itself: a value written at a byte offset past 2^31 is read back from that offset
void test_2d_ooc_disk_seek_record_past_2gb_mechanics()
{
	OocDiskTempFile tmp ("nyxus_ooc_seek_record.bin");
	FILE* f = tmp.f;
	ASSERT_NE (f, nullptr);
	if (! make_file_sparse (f))
		GTEST_SKIP() << "the temp directory's file system has no sparse files";

	const size_t offset = ((size_t) 1 << 31) + 40;
	ASSERT_GT (offset, (size_t) INT32_MAX) << "the offset must exceed what a 32-bit long holds";
	const double written = 263.287;
	Nyxus::seek_record (f, offset);
	ASSERT_EQ (fwrite (&written, sizeof(written), 1, f), 1u);
	fflush (f);

	Nyxus::seek_record (f, 0);	// away from the record, so the read below has to seek back to it
	Nyxus::seek_record (f, offset);
	double read = 0;
	ASSERT_EQ (fread (&read, sizeof(read), 1, f), 1u);
	EXPECT_EQ (read, written);
}

// A seek the platform refuses is reported, not ignored: an offset past the largest signed 64-bit
// offset is negative to the seek
void test_2d_ooc_disk_seek_record_refuses_offset_mechanics()
{
	OocDiskTempFile tmp ("nyxus_ooc_seek_refused.bin");
	ASSERT_NE (tmp.f, nullptr);
	EXPECT_THROW (Nyxus::seek_record (tmp.f, SIZE_MAX), std::runtime_error);
}

// A cloud record past 2 GB is read back from its own position
void test_2d_ooc_disk_cloud_record_past_2gb_mechanics()
{
	OocDiskCloudProbe cloud;
	cloud.init (1, ooc_disk_temp_name ("ooc_disk_cloud_past_2gb"));
	if (! cloud.sparse())
	{
		cloud.clear();
		GTEST_SKIP() << "the temp directory's file system has no sparse files";
	}

	// the first record index whose byte offset passes 2^31, plus a few
	const size_t record = sizeof (Pixel2::x) + sizeof (Pixel2::y) + sizeof (Pixel2::inten),
		idx = ((size_t) 1 << 31) / record + 5;
	ASSERT_GT (idx * record, (size_t) 1 << 31);

	cloud.add_pixel (Pixel2 (7, 11, (PixIntens) 13));		// record 0
	cloud.place_next (idx);
	cloud.add_pixel (Pixel2 (40001, 39999, (PixIntens) 65000));

	Pixel2 distant = cloud.get_at (idx);
	EXPECT_EQ (distant.x, 40001);
	EXPECT_EQ (distant.y, 39999);
	EXPECT_EQ (distant.inten, 65000u);
	Pixel2 first = cloud.get_at (0);
	EXPECT_EQ (first.x, 7);
	EXPECT_EQ (first.y, 11);
	EXPECT_EQ (first.inten, 13u);

	cloud.clear();
}

// A matrix cell past 2 GB, written and read through each accessor: by index, by row and column,
// and as part of its row
void test_2d_ooc_disk_matrix_cell_past_2gb_mechanics()
{
	// 65 536 x 4 097 doubles: row 4 096 starts at byte 2^31
	const size_t W = (size_t) 1 << 16, H = 4097, row = 4096;
	OocDiskMatrixProbe m (ooc_disk_temp_name ("ooc_disk_matrix_past_2gb"), W, H);
	if (! m.sparse())
		GTEST_SKIP() << "the temp directory's file system has no sparse files";
	ASSERT_GE (row * W * sizeof(double), (size_t) 1 << 31);

	m.set_at (row * W + 3, 41.5);			// by index
	m.set_at (row, (size_t) 9, 42.5);		// by row and column
	m.set_at (row * W + W - 1, 43.5);		// the row's last cell, so the whole row is in the file

	EXPECT_EQ (m.get_at (row * W + 3), 41.5);
	EXPECT_EQ (m.yx (row, 3), 41.5);
	EXPECT_EQ (m.get_at (row * W + 9), 42.5);
	EXPECT_EQ (m.yx (row, 9), 42.5);

	std::vector<double> r;
	m.get_row (row, r);
	ASSERT_EQ (r.size(), W);
	EXPECT_EQ (r[3], 41.5);
	EXPECT_EQ (r[9], 42.5);
	EXPECT_EQ (r[W - 1], 43.5);
	EXPECT_EQ (r[0], 0.0) << "a cell never written reads 0";
}

// The cell index row * width + col of a matrix past INT_MAX cells is exact
void test_2d_ooc_disk_matrix_index_past_int_max_mechanics()
{
	// 65 536 x 32 769 cells: row 32 768 starts at cell 2^31, one past INT_MAX
	const size_t W = (size_t) 1 << 16, H = ((size_t) 1 << 15) + 1, row = (size_t) 1 << 15, col = 5;
	OocDiskMatrixProbe m (ooc_disk_temp_name ("ooc_disk_matrix_past_int_max"), W, H);
	if (! m.sparse())
		GTEST_SKIP() << "the temp directory's file system has no sparse files";
	ASSERT_EQ (m.size(), W * H);
	ASSERT_GT (row * W + col, (size_t) INT_MAX);

	m.set_at (row, col, 77.25);
	EXPECT_EQ (m.get_at (row * W + col), 77.25) << "set_at(row, col) wrote cell " << row * W + col;
	EXPECT_EQ (m.yx (row, col), 77.25);
	EXPECT_EQ (m.get_at (col), 0.0) << "nothing was written to row 0";
}

// Ordinary sizes: every cell of a small matrix and every pixel of a small cloud reads back what was
// written, through each accessor
void test_2d_ooc_disk_ordinary_sizes_unchanged_mechanics()
{
	const size_t W = 7, H = 5;
	WriteImageMatrix_nontriv m (ooc_disk_temp_name ("ooc_disk_ordinary"), 1);
	m.allocate (W, H, -1.0);
	ASSERT_EQ (m.get_width(), W);
	ASSERT_EQ (m.get_height(), H);
	ASSERT_EQ (m.size(), W * H);
	for (size_t y = 0; y < H; y++)
		for (size_t x = 0; x < W; x++)
			if ((x + y) % 2)
				m.set_at (y, x, double (100 * y + x));
	for (size_t y = 0; y < H; y++)
	{
		std::vector<double> r;
		m.get_row (y, r);
		ASSERT_EQ (r.size(), W);
		for (size_t x = 0; x < W; x++)
		{
			const double want = (x + y) % 2 ? double (100 * y + x) : -1.0;
			EXPECT_EQ (m.yx (y, x), want) << "(" << y << ", " << x << ")";
			EXPECT_EQ (m.get_at (y * W + x), want);
			EXPECT_EQ (r[x], want);
		}
	}

	OutOfRamPixelCloud c;
	c.init (1, ooc_disk_temp_name ("ooc_disk_ordinary_cloud"));
	for (int i = 0; i < 50; i++)
		c.add_pixel (Pixel2 (i, 2 * i, (PixIntens) (3 * i + 1)));
	ASSERT_EQ (c.size(), 50u);
	for (int i = 49; i >= 0; i--)	// backwards, so each read seeks
	{
		Pixel2 p = c.get_at (i);
		EXPECT_EQ (p.x, i);
		EXPECT_EQ (p.y, 2 * i);
		EXPECT_EQ (p.inten, (PixIntens) (3 * i + 1));
	}
	c.clear();
}
