#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

#ifdef __APPLE__
    #define uint64 uint64_hack_
    #define int64 int64_hack_
    #include <tiffio.h>
    #undef uint64
    #undef int64
#else
    #include <tiffio.h>
#endif

namespace Nyxus
{
	/// @brief Reads the tile of the current directory that starts at column x and row y into 'dst',
	/// which holds TIFFTileSize() bytes.
	///
	/// TIFFReadTile returns -1 for every failure, a tile that does not decode and one the file
	/// stores no data for included, so any negative result is an error: a tile that could not be
	/// read holds no pixels to measure.
	///
	/// @param loader Name of the calling loader, which opens the message
	/// @throws std::runtime_error naming the file and the tile
	inline void read_tiff_tile (TIFF* tiff, void* dst, std::size_t x, std::size_t y, const char* loader)
	{
		if (TIFFReadTile (tiff, dst, (uint32_t) x, (uint32_t) y, 0, 0) < 0)
			throw std::runtime_error (std::string(loader) + ": error reading the tile at (x,y)=(" + std::to_string(x) + ","
				+ std::to_string(y) + ") of directory " + std::to_string((unsigned long) TIFFCurrentDirectory(tiff))
				+ " of " + TIFFFileName(tiff));
	}
}
