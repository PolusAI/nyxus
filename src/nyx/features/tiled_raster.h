#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "../helpers/fsystem.h"

/// @brief A raster kept as square tiles that exist only where something was written, of which at most
/// 'max_tiles' are in memory. The others wait in a temporary file, created when the first of them has
/// to go there and removed with the raster. An empty part of the raster takes neither memory nor disk.
template <class T>
class TiledRaster
{
public:
	static constexpr size_t SIDE = 128;
	static constexpr size_t NO_LIMIT = (std::numeric_limits<size_t>::max)();

	// row and column of a tile; tiles are ordered row by row
	using Key = std::pair<size_t, size_t>;

	/// @param fill Value of the cells nothing was written to
	/// @param max_tiles_ Tiles held in memory, at least 1
	/// @param name_ Name of the temporary file for the others. The temporary directory is looked up when
	/// the first tile goes there, so a raster that fits in memory does not need one
	TiledRaster (size_t width, size_t height, T fill_, size_t max_tiles_, const std::string& name_)
		: tile_w ((std::min) (SIDE, width)), tile_h ((std::min) (SIDE, height)),
		fill (fill_), max_tiles ((std::max) (max_tiles_, size_t (1))), name (name_)
	{}
	TiledRaster (const TiledRaster&) = delete;
	TiledRaster& operator= (const TiledRaster&) = delete;
	~TiledRaster()
	{
		if (file.is_open())
		{
			file.close();
			std::error_code ec;
			std::filesystem::remove (path, ec);
		}
	}

	bool exists (const Key& k) const { return tiles.find (k) != tiles.end(); }

	/// @brief The cells of tile 'k', row by row, to read and write; made of 'fill' when it does not
	/// exist. The pointer holds until the next call of touch() or read() for another tile.
	T* touch (const Key& k)
	{
		Tile& t = load (k);
		t.changed = true;
		return t.cells.data();
	}

	/// @brief The same to read only: a tile its file has already is not written there again
	const T* read (const Key& k) { return load (k).cells.data(); }

	/// @brief The cells of tile 'k' if it is in memory, else null. Loads nothing
	const T* peek (const Key& k) const
	{
		const auto t = tiles.find (k);
		return t == tiles.end() || t->second.cells.empty() ? nullptr : t->second.cells.data();
	}

	/// @brief The tiles that exist, row by row
	std::vector<Key> keys() const
	{
		std::vector<Key> v;
		v.reserve (tiles.size());
		for (const auto& t : tiles)
			v.push_back (t.first);
		return v;
	}

	/// @brief The most tiles that were in memory at once
	size_t peak_in_memory() const { return peak; }

	/// @brief The tiles written to the file so far, each time counted
	size_t n_written() const { return written; }

	const size_t tile_w, tile_h;

private:
	struct Tile
	{
		std::vector<T> cells;	// empty while the tile is in the file
		int64_t slot = -1;		// its place in the file, -1 while it has none
		bool changed = true;	// since it was last written to the file
		std::list<Key>::iterator place;
	};

	Tile& load (const Key& k)
	{
		if (last && last_key == k)
			return *last;
		Tile& t = tiles[k];
		if (t.cells.empty())
		{
			while (in_memory.size() >= max_tiles)
				evict();
			t.cells.assign (tile_w * tile_h, fill);
			if (t.slot >= 0)
				transfer (t, false);
			in_memory.push_front (k);
			t.place = in_memory.begin();
			peak = (std::max) (peak, in_memory.size());
		}
		else
			in_memory.splice (in_memory.begin(), in_memory, t.place);
		last_key = k;
		last = &t;
		return t;
	}

	void evict()
	{
		Tile& t = tiles[in_memory.back()];
		if (t.changed)
		{
			if (t.slot < 0)
				t.slot = n_slots++;
			transfer (t, true);
			t.changed = false;
			written++;
		}
		std::vector<T>().swap (t.cells);
		in_memory.pop_back();
		last = nullptr;
	}

	void transfer (Tile& t, bool write)
	{
		if (! file.is_open())
		{
			path = Nyxus::get_temp_dir_path() + name;
			file.open (path, std::ios::in | std::ios::out | std::ios::binary | std::ios::trunc);
		}
		const std::streamsize n = std::streamsize (t.cells.size() * sizeof(T));
		file.seekg (std::streamoff (t.slot) * n);
		if (write)
			file.write (reinterpret_cast<const char*> (t.cells.data()), n);
		else
			file.read (reinterpret_cast<char*> (t.cells.data()), n);
		if (! file)
			throw std::runtime_error ("cannot " + std::string (write ? "write" : "read") + " the temporary file " + path);
	}

	const T fill;
	const size_t max_tiles;
	const std::string name;
	std::string path;	// empty until the file is made
	std::fstream file;
	int64_t n_slots = 0;
	std::map<Key, Tile> tiles;
	std::list<Key> in_memory;	// the last used first
	Key last_key;
	Tile* last = nullptr;	// std::map keeps its elements in place
	size_t peak = 0, written = 0;
};
