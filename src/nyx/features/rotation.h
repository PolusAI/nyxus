#pragma once

#include <vector>
#include "aabb.h"
#include "pixel.h"

/// @brief Helper class for rotation calculations
class Rotation
{
public:
	static void rotate_around_center(
		// [in]
		const std::vector<Pixel2>& P,
		float angle_deg,
		// [out]
		std::vector<Pixel2>& P_rot);

	// Floating-point variant of rotate_around_center for the calipers: rotates P about the whole
	// pixel nearest below its centroid and returns each vertex, with its fraction, relative to that
	// pixel, so extents and widths measured on the result do not depend on where the ROI lies in the
	// image.
	static void rotate_around_center_fp(
		// [in]
		const std::vector<Pixel2>& P,
		float angle_deg,
		// [out]
		std::vector<Point2f>& P_rot);

	/// @brief A pixel cloud as a raster over its bounding box: which pixels belong to the cloud and
	/// their intensities. Built once, it serves every rotation of the cloud.
	struct CloudRaster
	{
		explicit CloudRaster (const std::vector<Pixel2>& P);
		StatsInt xmin = 0, ymin = 0, xmax = -1, ymax = -1;
		size_t w = 0, h = 0;
		std::vector<PixIntens> inten;
		std::vector<char> member;
	};

	/// @brief Rasterizes the cloud rotated by 'theta' radians about the pixel (floor(cx), floor(cy)),
	/// by nearest neighbour: a pixel of the rotated raster belongs to it, with that cloud pixel's
	/// intensity, when the inverse rotation sends the pixel's centre within half a pixel of a cloud
	/// pixel, i.e. into that pixel's rotated square. The squares tile the plane, so a solid cloud has
	/// no holes. A pixel, of the cloud or of a hole in it, whose rotated square holds no raster pixel's
	/// centre is missing from the raster: an isolated pixel or a thin line can drop out at some
	/// angles, and a one-pixel hole can close. The raster can then be empty.
	static void rotate_cloud(
		// [in]
		const CloudRaster& src,
		const double cx,
		const double cy,
		double theta,
		// [out]
		std::vector<Pixel2>& P_rot);

	/// @brief The same, for a cloud rasterized on the spot
	static void rotate_cloud(
		// [in]
		const std::vector<Pixel2>& P,
		const double cx,
		const double cy,
		double theta,
		// [out]
		std::vector<Pixel2>& P_rot);
};