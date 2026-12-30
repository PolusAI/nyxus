#pragma once

// Shared OME-Zarr array layout for the two Zarr loaders (omezarr.h's NyxusOmeZarrLoader and
// raw_omezarr.h's RawOmezarrLoader). Both open the same containers and need the same answers --
// which group holds the image, which storage dimension carries which axis role, the X/Y/Z extents and chunking, the C/T
// extents, the physical voxel spacing, the pixel type and its byte order -- and both read a
// chunk the same way, so the resolution, the sample-type dispatch, the read window and the
// read itself live here once instead of in both headers.
//
// Guarded by OMEZARR_SUPPORT because it depends on z5 (and, through ome_zarr_meta.h, on
// nlohmann::json vendored with z5).

#ifdef OMEZARR_SUPPORT

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "z5/attributes.hxx"
#include "z5/dataset.hxx"
#include "z5/factory.hxx"
#include "z5/filesystem/handle.hxx"
#include "z5/multiarray/array_access.hxx"
#include "z5/multiarray/array_view.hxx"
#include "z5/types/types.hxx"

#include "ome_axes.h"
#include "ome_zarr_meta.h"

namespace Nyxus
{
	// z5 Datatype -> the "<u2"-style numpy dtype string. z5 uses '|u1'/'|i1' for the
	// single-byte types; normalize to '<u1'/'<i1' so pixel_type_from_zarr_dtype() resolves
	// both Zarr v2 (.zarray dtype) and Zarr v3 (zarr.json data_type) uniformly.
	inline std::string zarr_dtype_string_of (z5::types::Datatype dt)
	{
		switch (dt)
		{
			case z5::types::uint8:   return "<u1";
			case z5::types::uint16:  return "<u2";
			case z5::types::uint32:  return "<u4";
			case z5::types::uint64:  return "<u8";
			case z5::types::int8:    return "<i1";
			case z5::types::int16:   return "<i2";
			case z5::types::int32:   return "<i4";
			case z5::types::int64:   return "<i8";
			case z5::types::float32: return "<f4";
			case z5::types::float64: return "<f8";
			default:                 return "<u2";
		}
	}

	// Call f with a value of the C++ type that stores a sample of pixel type t, so a loader's
	// typed read is written once as a generic lambda. An unrecognized type reads as uint16.
	template <class F>
	inline void with_zarr_sample_type (PixelType t, F&& f)
	{
		switch (t)
		{
			case PixelType::UInt8:   f (std::uint8_t{});  break;
			case PixelType::UInt16:  f (std::uint16_t{}); break;
			case PixelType::UInt32:  f (std::uint32_t{}); break;
			case PixelType::UInt64:  f (std::uint64_t{}); break;
			case PixelType::Int8:    f (std::int8_t{});   break;
			case PixelType::Int16:   f (std::int16_t{});  break;
			case PixelType::Int32:   f (std::int32_t{});  break;
			case PixelType::Int64:   f (std::int64_t{});  break;
			case PixelType::Float32: f (float{});         break;
			case PixelType::Float64: f (double{});        break;
			default:                 f (std::uint16_t{}); break;
		}
	}

	// One chunk-aligned block to read: its valid extent (the last chunk along an axis may be
	// partial), the z5 read window in storage-dimension order, and where the block's samples sit
	// in the buffer that window is read into.
	struct ZarrBlock
	{
		std::size_t depth = 1, height = 0, width = 0;
		z5::types::ShapeType shape, offset;

		// Buffer stride of one step along Z, Y and X. The buffer is C-ordered in the storage
		// dimensions, so these follow the order the 'axes' block declares rather than z,y,x.
		std::size_t stride_z = 0, stride_y = 0, stride_x = 0;

		/// @brief Call f(tile_index, buffer_index) for every sample of the block. tile_index is
		/// plane-major in a tile of tile_height x tile_width planes -- plane p, row k, column j at
		/// (p*tile_height + k)*tile_width + j -- and buffer_index is where that sample sits in the
		/// read buffer. The axes are walked from the largest buffer stride to the smallest, so the
		/// buffer is read in storage order whatever order the array keeps Z, Y and X in.
		template <class F>
		void for_each_sample (std::size_t tile_height, std::size_t tile_width, F&& f) const
		{
			struct Axis { std::size_t extent, src, dst; };
			std::array<Axis, 3> a = { { { depth, stride_z, tile_height * tile_width },
				{ height, stride_y, tile_width }, { width, stride_x, 1 } } };
			std::stable_sort (a.begin(), a.end(), [] (const Axis& l, const Axis& r) { return l.src > r.src; });

			for (std::size_t u = 0; u < a[0].extent; ++u)
				for (std::size_t v = 0; v < a[1].extent; ++v)
				{
					std::size_t dst = u * a[0].dst + v * a[1].dst,
						src = u * a[0].src + v * a[1].src;
					for (std::size_t w = 0; w < a[2].extent; ++w, dst += a[2].dst, src += a[2].src)
						f (dst, src);
				}
		}
	};

	// Everything a Zarr loader needs to address the array, resolved from its metadata.
	struct ZarrLayout
	{
		// Storage-dimension index of each axis role (-1 if the axis is absent)
		int ix = -1, iy = -1, iz = -1, ic = -1, it = -1;
		std::size_t ndim = 0;             ///< Number of on-disk dimensions (2..5)

		std::size_t full_width = 0, full_height = 0, full_depth = 1;
		std::size_t tile_width = 0, tile_height = 0, tile_depth = 1;

		std::size_t n_levels = 1;         ///< Pyramid level count declared in multiscales
		std::size_t n_channels = 1;       ///< Channel (C) extent
		std::size_t n_timeframes = 1;     ///< Time (T) extent

		double phys_x = 1.0, phys_y = 1.0, phys_z = 1.0;   ///< Physical voxel spacing
		std::string phys_unit;            ///< Physical-size unit (e.g. "micrometer")

		PixelType dtype = PixelType::UInt16;
		short bits_per_sample = 0;        ///< Real bit depth (0 for an unrecognized dtype)
		bool fp_pixels = false;           ///< True for float/double arrays
		bool big_endian = false;          ///< True when multi-byte samples are stored big-endian

		/// @brief The block of chunk (tile_row, tile_col, tile_layer) in plane (c,t). A chunk
		/// may span several Z-planes (tile_depth > 1), and all of them are read at once.
		/// Throws when the chunk or the plane lies outside the array.
		ZarrBlock block_at (std::size_t tile_row, std::size_t tile_col, std::size_t tile_layer,
			std::size_t c, std::size_t t) const
		{
			const std::size_t y0 = tile_row * tile_height,
				x0 = tile_col * tile_width,
				z0 = tile_layer * tile_depth;

			if (y0 >= full_height || x0 >= full_width || z0 >= full_depth || c >= n_channels || t >= n_timeframes)
				throw std::runtime_error ("OME-Zarr: chunk (row,col,layer)=(" + std::to_string (tile_row) + "," + std::to_string (tile_col)
					+ "," + std::to_string (tile_layer) + ") of plane (c,t)=(" + std::to_string (c) + "," + std::to_string (t)
					+ ") is outside the array");

			ZarrBlock b;
			b.height = (std::min) (tile_height, full_height - y0);
			b.width = (std::min) (tile_width, full_width - x0);
			b.depth = (iz >= 0) ? (std::min) (tile_depth, full_depth - z0) : 1;

			b.shape.assign (ndim, 1);
			b.offset.assign (ndim, 0);
			b.shape[iy] = b.height;   b.offset[iy] = y0;
			b.shape[ix] = b.width;    b.offset[ix] = x0;
			if (iz >= 0) { b.shape[iz] = b.depth; b.offset[iz] = z0; }
			if (ic >= 0) b.offset[ic] = c;
			if (it >= 0) b.offset[it] = t;

			// C-order strides of the read window; C and T span one sample, so they add nothing
			std::size_t s = 1;
			for (std::size_t d = ndim; d-- > 0; s *= b.shape[d])
			{
				if ((int) d == iz) b.stride_z = s;
				if ((int) d == iy) b.stride_y = s;
				if ((int) d == ix) b.stride_x = s;
			}
			return b;
		}
	};

	/// @brief Resolve the array layout from NGFF metadata + the level-0 array's shape/chunking.
	/// Prefers the 'axes' block (so the on-disk order is honored rather than assumed to be
	/// TCZYX); falls back to a rank-safe positional mapping when 'axes' is absent or unusable.
	/// Throws if the metadata is self-inconsistent (axis count vs array rank, or an 'axes' entry
	/// that is not an axis) or if X/Y cannot be resolved -- any of these would make the read
	/// index the wrong dimension or out of bounds.
	inline ZarrLayout resolve_zarr_layout (
		const nlohmann::json& file_attributes,
		const std::vector<std::size_t>& level0Shape,
		const std::vector<std::size_t>& chunkShape,
		z5::types::Datatype dt)
	{
		ZarrLayout L;

		const std::string dtype_str = zarr_dtype_string_of (dt);
		L.dtype = pixel_type_from_zarr_dtype (dtype_str);
		L.bits_per_sample = (short) bits_of (L.dtype);
		L.fp_pixels = is_float (L.dtype);

		OmeAxes axes = parse_ome_zarr (file_attributes, level0Shape, dtype_str);
		if (axes.valid)
		{
			// Reject self-inconsistent metadata rather than guess: if the 'axes' count
			// disagrees with the array rank, indexing the shape by axis role would read
			// out of bounds.
			if (axes.storageAxes.size() != level0Shape.size())
				throw std::runtime_error("OME-Zarr: 'axes' count " + std::to_string(axes.storageAxes.size())
					+ " does not match array rank " + std::to_string(level0Shape.size()));
			L.ndim = axes.storageAxes.size();
			L.ix = axes.storageIndexOf('X'); L.iy = axes.storageIndexOf('Y');
			L.iz = axes.storageIndexOf('Z'); L.ic = axes.storageIndexOf('C');
			L.it = axes.storageIndexOf('T');
			L.n_levels = axes.numberPyramidLevels();
			L.n_channels = axes.sizeC;
			L.n_timeframes = axes.sizeT;
			// the parsed physical voxel spacing, for opt-in calibration
			L.phys_x = axes.physX; L.phys_y = axes.physY; L.phys_z = axes.physZ;
			L.phys_unit = axes.planeUnit();
		}
		else
		{
			// No usable 'axes': map by position (X,Y last; Z,C,T before) -- rank-safe.
			L.ndim = level0Shape.size();
			int n = (int) L.ndim;
			L.ix = n - 1; L.iy = n - 2;
			L.iz = (n >= 3) ? n - 3 : -1;
			L.ic = (n >= 4) ? n - 4 : -1;
			L.it = (n >= 5) ? n - 5 : -1;
			L.n_levels = 1;
			L.n_channels = (L.ic >= 0) ? level0Shape[L.ic] : 1;
			L.n_timeframes = (L.it >= 0) ? level0Shape[L.it] : 1;
		}

		// X and Y must resolve to real dimensions, else the read would index OOB.
		if (L.ix < 0 || L.iy < 0 || (std::size_t) L.ix >= level0Shape.size() || (std::size_t) L.iy >= level0Shape.size())
			throw std::runtime_error("OME-Zarr: cannot resolve X/Y axes from metadata");

		L.full_width  = level0Shape[L.ix];
		L.full_height = level0Shape[L.iy];
		L.full_depth  = (L.iz >= 0) ? level0Shape[L.iz] : 1;
		L.tile_width  = chunkShape[L.ix];
		L.tile_height = chunkShape[L.iy];
		L.tile_depth  = (L.iz >= 0) ? chunkShape[L.iz] : 1;

		return L;
	}

	/// @brief The group attributes carrying the NGFF model: 0.5 nests them under "ome", 0.4
	/// puts them at the group root. Keys outside the model (bioformats2raw.layout) appear in
	/// whichever of the two a given writer uses, so both have to be consulted.
	inline const nlohmann::json& ome_zarr_model_attributes (const nlohmann::json& groupAttrs)
	{
		auto it = groupAttrs.find ("ome");
		if (it != groupAttrs.end() && it->is_object())
			return *it;
		return groupAttrs;
	}

	/// @brief The directory of the image group that the store at 'root' means. That is the root
	/// itself unless it is a bioformats2raw root -- {"bioformats2raw.layout": <n>} and no
	/// multiscales of its own, its images in child groups named by series index -- holding one
	/// image series, which is then the image. A bioformats2raw root holding no series or several
	/// names no single image and is refused.
	inline std::filesystem::path zarr_image_group (const std::filesystem::path& root)
	{
		nlohmann::json attributes;
		z5::readAttributes (z5::filesystem::handle::File (root.string().c_str()), attributes);
		if (ome_zarr_multiscale (attributes) != nullptr
			|| ! ome_zarr_model_attributes (attributes).contains ("bioformats2raw.layout"))
			return root;

		std::vector<std::string> series;
		for (const auto& entry : std::filesystem::directory_iterator (root))
		{
			const std::string name = entry.path().filename().string();
			if (! entry.is_directory() || name.find_first_not_of ("0123456789") != std::string::npos)
				continue;
			nlohmann::json child;
			z5::readAttributes (z5::filesystem::handle::File (entry.path().string().c_str()), child);
			if (ome_zarr_multiscale (child) != nullptr)
				series.push_back (name);
		}

		if (series.size() == 1)
			return root / series[0];

		if (series.empty())
			throw std::runtime_error ("OME-Zarr: '" + root.string() + "' is a bioformats2raw store "
				"with no image series in its numbered child groups");

		// Numeric order: the names are decimal series indices
		std::sort (series.begin(), series.end(), [] (const std::string& l, const std::string& r)
			{ return l.size() != r.size() ? l.size() < r.size() : l < r; });
		std::string listed;
		for (const std::string& name : series)
			listed += (listed.empty() ? "" : ", ") + name;
		throw std::runtime_error ("OME-Zarr: '" + root.string() + "' is a bioformats2raw store that holds "
			+ std::to_string (series.size()) + " image series (" + listed + "). Copy the series you want, "
			"for example '" + (root / series[0]).string() + "', to a directory whose name ends in .zarr");
	}

	/// @brief Parse the array metadata file 'path' (.zarray or zarr.json).
	inline nlohmann::json read_zarr_array_metadata (const std::filesystem::path& path)
	{
		std::ifstream f (path);
		return nlohmann::json::parse (f);
	}

	/// @brief Open the array 'levelPath' of group 'group', setting 'big_endian' when its multi-byte
	/// samples are stored big-endian. z5 reads chunk bytes as they are: it knows only the '<' and
	/// '|' spellings of a v2 dtype, and does not apply the 'endian' of a v3 'bytes' codec. A '>'
	/// v2 array is therefore opened as its little-endian twin, and read_zarr_block() swaps the
	/// samples of either version.
	inline std::unique_ptr<z5::Dataset> open_zarr_array (const z5::filesystem::handle::File& group,
		const std::string& levelPath, bool& big_endian)
	{
		big_endian = false;
		const std::filesystem::path dir = std::filesystem::path (group.path().string()) / levelPath;

		if (std::filesystem::exists (dir / "zarr.json"))
		{
			auto ds = z5::openDataset (group, levelPath);		// refuses codecs z5 cannot decode

			const nlohmann::json meta = read_zarr_array_metadata (dir / "zarr.json");
			const nlohmann::json* codecs = &meta.at ("codecs");
			for (const auto& codec : *codecs)
				if (codec.at ("name") == "sharding_indexed")
				{
					const auto& sharding = codec.at ("configuration");
					for (const auto& index_codec : sharding.value ("index_codecs", nlohmann::json::array()))
						if (index_codec.value ("configuration", nlohmann::json::object()).value ("endian", "little") == "big")
							throw std::runtime_error ("a big-endian shard index is not supported");
					codecs = &sharding.at ("codecs");
					break;
				}
			for (const auto& codec : *codecs)
				if (codec.at ("name") == "bytes")
					big_endian = codec.value ("configuration", nlohmann::json::object()).value ("endian", "little") == "big";
			return ds;
		}

		if (std::filesystem::exists (dir / ".zarray"))
		{
			nlohmann::json meta = read_zarr_array_metadata (dir / ".zarray");
			std::string dtype = meta.value ("dtype", std::string());

			// The integer and real types; anything else is left to z5 to refuse by its own name
			if (dtype.size() > 2 && dtype[0] == '>' && std::string ("uif").find (dtype[1]) != std::string::npos)
			{
				const std::string twin = (dtype.substr (2) == "1" ? "|" : "<") + dtype.substr (1);
				if (z5::types::Datatypes::zarrToDtype().count (twin))
				{
					meta["dtype"] = twin;
					z5::DatasetMetadata metadata;
					metadata.fromJson (meta, true);
					z5::filesystem::handle::Dataset handle (group, levelPath, metadata.zarrDelimiter, 2);
					std::unique_ptr<z5::Dataset> ds;
					with_zarr_sample_type (pixel_type_from_zarr_dtype (twin), [&] (auto sample)
						{
							ds = std::make_unique<z5::filesystem::Dataset<decltype(sample)>> (handle, metadata);
						});
					big_endian = true;
					return ds;
				}
			}
		}

		return z5::openDataset (group, levelPath);
	}

	/// @brief Open the level-0 (full-resolution) array of the OME-Zarr store 'file' and resolve
	/// its layout into 'layout'. z5 detects Zarr v2 (.zarray) or v3 (zarr.json) and reports
	/// shape, chunking and dtype through the same Dataset interface for both. Throws when the
	/// store names no single image group, when that group declares no multiscales dataset to
	/// open, and when the array it names cannot be opened -- each time naming the path.
	inline std::unique_ptr<z5::Dataset> open_zarr_level0 (const z5::filesystem::handle::File& file, ZarrLayout& layout)
	{
		const std::filesystem::path root (file.path().string());
		const z5::filesystem::handle::File image (zarr_image_group (root).string().c_str());

		nlohmann::json file_attributes;
		z5::readAttributes (image, file_attributes);

		const nlohmann::json* multiscale = ome_zarr_multiscale (file_attributes);
		if (multiscale == nullptr)
			throw std::runtime_error ("OME-Zarr: '" + root.string() + "' declares no multiscales");

		const std::string levelPath = ome_zarr_level_path (*multiscale, 0);
		std::unique_ptr<z5::Dataset> ds;
		bool big_endian = false;
		try
		{
			ds = open_zarr_array (image, levelPath, big_endian);
		}
		catch (const std::exception& e)
		{
			throw std::runtime_error ("OME-Zarr: cannot open level-0 array '" + levelPath + "' of '"
				+ image.path().string() + "': " + e.what());
		}

		std::vector<std::size_t> level0Shape (ds->shape().begin(), ds->shape().end()),
			chunkShape (ds->defaultChunkShape().begin(), ds->defaultChunkShape().end());
		layout = resolve_zarr_layout (file_attributes, level0Shape, chunkShape, ds->getDtype());
		layout.big_endian = big_endian;
		return ds;
	}

	/// @brief Read block 'b' of array 'ds' into 'buffer', in the buffer order ZarrBlock
	/// describes and in the machine's byte order.
	template <typename FileType>
	inline void read_zarr_block (const z5::Dataset& ds, const ZarrLayout& layout, const ZarrBlock& b,
		std::vector<FileType>& buffer)
	{
		buffer.resize (b.depth * b.height * b.width);
		auto view = z5::multiarray::makeView (buffer.data(), b.shape);
		z5::multiarray::readSubarray<FileType> (ds, view, b.offset.begin());

		if (! layout.big_endian || sizeof (FileType) == 1)
			return;

		// A block lies within one chunk. A chunk absent from the store reads as the fill value,
		// which comes from the metadata as a number and has no stored byte order.
		z5::types::ShapeType chunk (b.offset.size());
		for (std::size_t d = 0; d < chunk.size(); ++d)
			chunk[d] = b.offset[d] / ds.defaultChunkShape()[d];
		if (! ds.chunkExists (chunk))
			return;

		for (FileType& sample : buffer)
		{
			auto* bytes = reinterpret_cast<unsigned char*> (&sample);
			std::reverse (bytes, bytes + sizeof (FileType));
		}
	}
}

#endif // OMEZARR_SUPPORT
