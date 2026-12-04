#pragma once

#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "features/aabb.h"
#include "features/image_matrix.h"
#include "features/image_matrix_nontriv.h"
#include "features/voxel_cloud_nontriv.h"
#include "features/image_cube.h"
#include "features/pixel.h"
#include "featureset.h"
#include "roi_cache_basic.h"
#include "slideprops.h"

// Label record - structure aggregating label's cached data and calculated features
#define DFLT0 -0.0	// default unassigned value
#define DFLT0i -0	// default unassigned value

enum RoiDataCacheItem
{
	RAW_PIXELS = 0,
	CONTOUR, 
	CONVEX_HULL, 
	IMAGE_MATRIX, 
	NEIGHBOR_ROI_LABELS
};

/// @brief Encapsulates ROI properties
class LR: public BasicLR
{
public:
	static constexpr const RoiDataCacheItem CachedObjects[] = { RAW_PIXELS,	CONTOUR, CONVEX_HULL, IMAGE_MATRIX, NEIGHBOR_ROI_LABELS };

	LR (int roi_label);
	LR() : BasicLR(-1) {}	
	bool nontrivial_roi (size_t n_rois, size_t max_ram_bytes);
	bool has_bad_data();
	size_t get_ram_footprint_estimate (size_t n_slide_rois) const;
	size_t get_ram_footprint_estimate_3D (size_t n_volume_rois) const;
	void recycle_aux_obj (RoiDataCacheItem itm);
	bool have_oversize_roi();
	bool caching_permitted();
	void clear_pixels_cache();

	// Materialize an oversized ROI's pixel data from its disk-backed cloud (raw_pixels_NT). A
	// feature's out-of-core path uses these to reuse its in-RAM calculate(), which the trivial ==
	// out-of-core equality invariant requires it to agree with.
	void rebuild_raw_pixels_from_cloud();
	void rebuild_aux_image_matrix_from_cloud();

	bool blacklisted = false;

	std::vector <Pixel2> raw_pixels;
	std::vector <Pixel3> raw_pixels_3D;
	std::unordered_map<int, std::vector<size_t>> zplanes;  

	OutOfRamPixelCloud raw_pixels_NT;
	// Disk-backed 3D voxel source for oversized volumetric ROIs (populated by the 3D
	// out-of-core scan). Keeps z, unlike raw_pixels_NT which is the 2D (z-less) cloud.
	OutOfRamVoxelCloud raw_voxels_NT;
	unsigned int aux_area = 0;
	// Empty running-extrema state (min = +inf, max = 0): the first intensity fed through either
	// init_label_record_* or update_label_record_* leaves both at a real value, so the blank-ROI
	// guard (aux_min == aux_max) always keys off computed extrema rather than an indeterminate scalar.
	PixIntens aux_min = (std::numeric_limits<PixIntens>::max)(), aux_max = 0;

	// One closed walk per border of the ROI (outer border of each fragment, border of each hole).
	// A walk passes a one-pixel-wide part of the ROI twice, and two borders can share a pixel.
	std::vector<std::vector<Pixel2>> multicontour_;
	// multicontour_hole_[k] is true when border k is the border of a hole. A border without an entry
	// is an outer one.
	std::vector<bool> multicontour_hole_;

	// The ROI's contour pixels, each once: the borders of multicontour_ one after another, every pixel
	// kept where it is first met. Each border that adds pixels adds one end to contour_border_ends_,
	// and its pixels are contour_pixels_[previous end .. its end) (from 0 for the first), in the order
	// of its walk; a border all of whose pixels earlier borders hold adds none, so the ends are not
	// indexed like multicontour_. The ends rise strictly and the last is contour_pixels_.size(), the
	// layout border_ends_cover() (pixel.h) checks. The whole is not a walk: it jumps between borders.
	std::vector<Pixel2> contour_pixels_;
	std::vector<size_t> contour_border_ends_;
	// Fills contour_pixels_ and contour_border_ends_ from multicontour_. ContourFeature calls it once
	// per ROI after tracing; whatever sets multicontour_ by another route calls it after.
	void merge_multicontour();

	std::vector<Pixel2> convHull_CH;

	std::vector<std::vector<StatsReal>> fvals;
	std::vector<StatsReal> get_fvals (int fcode) const;
	void initialize_fvals();

	std::vector<int> aux_neighboring_labels;

	// 2D
	ImageMatrix aux_image_matrix;	// helper for contour, erosions, texture features, radial distribution, Gabor, moments, ROI radius

	// 3D
	SimpleCube<PixIntens> aux_image_cube;	// helper for texture features and moments
};

/// @brief Encapsulates ROI data related to ROI nesting
class NestedLR: public BasicLR
{
public:
	NestedLR(const LR& r):
		BasicLR (r.label)
	{
		this->aabb = r.aabb;
		this->slide_idx = r.slide_idx;
		this->n_pixels = r.aux_area;
	}
	NestedLR(): BasicLR(-1) {} // use default label '-1'
	std::vector<int> children;
	std::string segFname;
	size_t n_pixels = 0;	// pixels (voxels in 3D) of the ROI, the weight of a child in a WMA aggregate
};
