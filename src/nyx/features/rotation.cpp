#define _USE_MATH_DEFINES
#include <algorithm>
#include <cmath>
#include "rotation.h"

void Rotation::rotate_around_center(
	// in 
	const std::vector<Pixel2>& P,
	float angle_deg,
	// out
	std::vector<Pixel2>& P_rot)
{
	P_rot.clear();

	// Find the center
	double cx = 0, cy = 0;
	for (auto& p : P)
	{
		cx += p.x;
		cy += p.y;
	}
	cx /= double(P.size());
	cy /= double(P.size());

	// Rotate
	float theta = angle_deg * float(M_PI) / 180.f;
	double s = sin(theta), 
		c = cos(theta);
	for (auto& p : P)
	{
		double x_rot = (p.x - cx) * c - (p.y - cy) * s + cx;
		double y_rot = (p.y - cy) * c + (p.x - cx) * s + cy;
		Pixel2 p_rot ((float)x_rot, (float)y_rot, p.inten);
		P_rot.push_back (p_rot);
	}
}

void Rotation::rotate_around_center_fp (
	// in
	const std::vector<Pixel2>& P,
	float angle_deg,
	// out
	std::vector<Point2f>& P_rot)
{
	P_rot.clear();

	// Find the center
	double cx = 0, cy = 0;
	for (auto& p : P)
	{
		cx += p.x;
		cy += p.y;
	}
	cx /= double(P.size());
	cy /= double(P.size());

	// Rotate. The angle is taken in double precision, so the sine and cosine of a right angle are 0
	// and +-1 to within 1e-16
	double theta = angle_deg * M_PI / 180.0;
	double s = std::sin (theta),
		c = std::cos (theta);
	// The rotation is about the whole pixel (ox, oy) nearest below the centroid, which differs from
	// the rotation about the centroid by a translation only. The vertices stay small, so a
	// single-precision vertex keeps its fraction wherever the ROI lies in the image, and at 0 and 90
	// degrees every vertex is a whole number, exact in single precision
	double ox = std::floor (cx),
		oy = std::floor (cy);
	for (auto& p : P)
	{
		double x_rot = (p.x - ox) * c - (p.y - oy) * s;
		double y_rot = (p.y - oy) * c + (p.x - ox) * s;
		P_rot.push_back (Point2f ((float)x_rot, (float)y_rot));
	}
}

Rotation::CloudRaster::CloudRaster (const std::vector<Pixel2>& P)
{
	if (P.empty())
		return;
	AABB bb (P);
	xmin = bb.get_xmin();
	ymin = bb.get_ymin();
	xmax = bb.get_xmax();
	ymax = bb.get_ymax();
	w = size_t(bb.get_width());
	h = size_t(bb.get_height());
	inten.assign (w * h, 0);
	member.assign (w * h, 0);
	for (auto& p : P)
	{
		size_t i = size_t(p.y - ymin) * w + size_t(p.x - xmin);
		inten[i] = p.inten;
		member[i] = 1;
	}
}

void Rotation::rotate_cloud (
	// in
	const CloudRaster& src,
	const double cx,
	const double cy,
	double theta_rad,
	// out
	std::vector<Pixel2>& P_rot)
{
	P_rot.clear();
	if (src.member.empty())
		return;

	// Rotating about a pixel keeps the raster on the pixel grid at multiples of 90 degrees
	const double ox = std::floor (cx),
		oy = std::floor (cy),
		s = std::sin (theta_rad),
		c = std::cos (theta_rad);

	// The rotated raster spans the rotated bounding box, from its corners, and a pixel more on each
	// side: x' = (x-ox)c - (y-oy)s + ox, y' = (y-oy)c + (x-ox)s + oy
	double rx0 = HUGE_VAL, rx1 = -HUGE_VAL, ry0 = HUGE_VAL, ry1 = -HUGE_VAL;
	for (double x : { (double)src.xmin, (double)src.xmax })
		for (double y : { (double)src.ymin, (double)src.ymax })
		{
			double xr = (x - ox) * c - (y - oy) * s + ox,
				yr = (y - oy) * c + (x - ox) * s + oy;
			rx0 = std::min (rx0, xr);
			rx1 = std::max (rx1, xr);
			ry0 = std::min (ry0, yr);
			ry1 = std::max (ry1, yr);
		}

	// Every raster pixel whose centre the inverse rotation sends within half a pixel of a cloud pixel
	for (StatsInt yr = (StatsInt) std::floor (ry0) - 1; yr <= (StatsInt) std::ceil (ry1) + 1; yr++)
		for (StatsInt xr = (StatsInt) std::floor (rx0) - 1; xr <= (StatsInt) std::ceil (rx1) + 1; xr++)
		{
			const double x = (xr - ox) * c + (yr - oy) * s + ox,
				y = (yr - oy) * c - (xr - ox) * s + oy;
			const StatsInt xi = (StatsInt) std::floor (x + 0.5) - src.xmin,
				yi = (StatsInt) std::floor (y + 0.5) - src.ymin;
			if (xi < 0 || xi >= (StatsInt)src.w || yi < 0 || yi >= (StatsInt)src.h)
				continue;
			const size_t i = size_t(yi) * src.w + size_t(xi);
			if (src.member[i])
				P_rot.push_back (Pixel2 (xr, yr, src.inten[i]));
		}
}

void Rotation::rotate_cloud (
	// in
	const std::vector<Pixel2>& P,
	const double cx,
	const double cy,
	double theta_rad,
	// out
	std::vector<Pixel2>& P_rot)
{
	rotate_cloud (CloudRaster(P), cx, cy, theta_rad, P_rot);
}
