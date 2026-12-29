#define _USE_MATH_DEFINES	// For M_PI, etc.
#include "../environment.h"
#include "basic_morphology.h"
#include "pixel.h"

using namespace Nyxus;

bool BasicMorphologyFeatures::required(const FeatureSet& fs) 
{
	// the inscribing and circumscribing circles are measured from the centroid
	return fs.anyEnabled (BasicMorphologyFeatures::featureset)
		|| fs.anyEnabled ({ Feature2D::DIAMETER_INSCRIBING_CIRCLE, Feature2D::DIAMETER_CIRCUMSCRIBING_CIRCLE });
}

BasicMorphologyFeatures::BasicMorphologyFeatures(): FeatureMethod("BasicMorphologyFeatures")
{
	provide_features (BasicMorphologyFeatures::featureset);
}

void BasicMorphologyFeatures::calculate (LR& r, const Fsettings& sett)
{
	double n = r.aux_area;

	// --AREA; AREA_UM2 cannot be computed without a resolution and takes the --noval substitute
	double pxsize = sett[(int)NyxSetting::PIXELSIZEUM].rval;
	val_AREA_PIXELS_COUNT = n;
	val_AREA_UM2 = pxsize > 0.0 ? n * pxsize * pxsize : STNGS_NAN(sett);

	// --DIAMETER_EQUAL_AREA
	val_DIAMETER_EQUAL_AREA = 2.0 * std::sqrt(static_cast<double>(val_AREA_PIXELS_COUNT) / M_PI);

	//==== Basic morphology :: Bounding box
	val_BBOX_XMIN = r.aabb.get_xmin();
	val_BBOX_YMIN = r.aabb.get_ymin();
	val_BBOX_WIDTH = r.aabb.get_width();
	val_BBOX_HEIGHT = r.aabb.get_height();

	//==== Basic morphology :: Centroids
	val_CENTROID_X = val_CENTROID_Y = 0;
	for (auto& px : r.raw_pixels)
	{
		val_CENTROID_X += px.x;
		val_CENTROID_Y += px.y;
	}
	val_CENTROID_X /= n;
	val_CENTROID_Y /= n;

	// --COMPACTNESS: 2 pi times the pixels' mean squared distance from the centroid over the pixel
	// count, which is 2 pi HU_M1. 1 for a disk, larger for a less compact ROI, 0 for a single pixel
	double sum_sqdist = 0;
	for (auto& px : r.raw_pixels)
	{
		double dx = static_cast<double>(px.x) - val_CENTROID_X;
		double dy = static_cast<double>(px.y) - val_CENTROID_Y;
		sum_sqdist += dx * dx + dy * dy;
	}
	val_COMPACTNESS = 2.0 * M_PI * sum_sqdist / (n * n);

	//==== Basic morphology :: Weighted centroids
	double x_mass = 0, y_mass = 0, mass = 0;

	for (auto& px : r.raw_pixels)
	{
		x_mass += px.x * px.inten;
		y_mass += px.y * px.inten;
		mass += px.inten;
	}

	if (mass > 0)
	{
		val_WEIGHTED_CENTROID_X = x_mass / mass;
		val_WEIGHTED_CENTROID_Y = y_mass / mass;
	}
	else
	{
		val_WEIGHTED_CENTROID_X = 0.0;
		val_WEIGHTED_CENTROID_Y = 0.0;
	}

	// --Mass displacement (The distance between the centers of gravity in the gray-level representation of the object and the binary representation of the object.)
	double dx = val_WEIGHTED_CENTROID_X - val_CENTROID_X,
		dy = val_WEIGHTED_CENTROID_Y - val_CENTROID_Y,
		dist = std::sqrt(dx * dx + dy * dy);
	val_MASS_DISPLACEMENT = dist;

	//==== Basic morphology :: Extent
	val_EXTENT = n / r.aabb.get_area();

	//==== Basic morphology :: Aspect ratio
	val_ASPECT_RATIO = static_cast<double>(r.aabb.get_width()) / static_cast<double>(r.aabb.get_height());
}

void BasicMorphologyFeatures::osized_add_online_pixel(size_t x, size_t y, uint32_t intensity) {} // Not providing online calculation for these group of features

void BasicMorphologyFeatures::osized_calculate (LR& r, const Fsettings& s, ImageLoader& imloader)
{
	double n = r.aux_area;

	// --AREA; AREA_UM2 cannot be computed without a resolution and takes the --noval substitute
	double pxsize = s[(int)NyxSetting::PIXELSIZEUM].rval;
	val_AREA_PIXELS_COUNT = n;
	val_AREA_UM2 = pxsize > 0.0 ? n * pxsize * pxsize : STNGS_NAN(s);

	// --DIAMETER_EQUAL_AREA
	val_DIAMETER_EQUAL_AREA = 2.0 * std::sqrt(static_cast<double>(val_AREA_PIXELS_COUNT) / M_PI);

	//==== Basic morphology :: Bounding box
	val_BBOX_XMIN = r.aabb.get_xmin();
	val_BBOX_YMIN = r.aabb.get_ymin();
	val_BBOX_WIDTH = r.aabb.get_width();
	val_BBOX_HEIGHT = r.aabb.get_height();

	//==== Basic morphology :: Centroids
	val_CENTROID_X = val_CENTROID_Y = 0;
	for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)	// for (auto& px : r.raw_pixels)
	{
		auto px = r.raw_pixels_NT.get_at(i);
		val_CENTROID_X += px.x;
		val_CENTROID_Y += px.y;
	}
	val_CENTROID_X /= n;
	val_CENTROID_Y /= n;

	// --COMPACTNESS: 2 pi times the pixels' mean squared distance from the centroid over the pixel
	// count, which is 2 pi HU_M1. 1 for a disk, larger for a less compact ROI, 0 for a single pixel
	double sum_sqdist = 0;
	for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)	// for (auto& px : r.raw_pixels)
	{
		auto px = r.raw_pixels_NT.get_at(i);
		double dx = static_cast<double>(px.x) - val_CENTROID_X;
		double dy = static_cast<double>(px.y) - val_CENTROID_Y;
		sum_sqdist += dx * dx + dy * dy;
	}
	val_COMPACTNESS = 2.0 * M_PI * sum_sqdist / (n * n);

	//==== Basic morphology :: Weighted centroids
	double x_mass = 0, y_mass = 0, mass = 0;

	for (size_t i = 0; i < r.raw_pixels_NT.size(); i++)	// for (auto& px : r.raw_pixels)
	{
		auto px = r.raw_pixels_NT.get_at(i);
		x_mass += px.x * px.inten;
		y_mass += px.y * px.inten;
		mass += px.inten;
	}

	if (mass > 0)
	{
		val_WEIGHTED_CENTROID_X = x_mass / mass;
		val_WEIGHTED_CENTROID_Y = y_mass / mass;
	}
	else
	{
		val_WEIGHTED_CENTROID_X = 0.0;
		val_WEIGHTED_CENTROID_Y = 0.0;
	}

	// --Mass displacement (The distance between the centers of gravity in the gray-level representation of the object and the binary representation of the object.)
	double dx = val_WEIGHTED_CENTROID_X - val_CENTROID_X,
		dy = val_WEIGHTED_CENTROID_Y - val_CENTROID_Y,
		dist = std::sqrt(dx * dx + dy * dy);
	val_MASS_DISPLACEMENT = dist;

	//==== Basic morphology :: Extent
	val_EXTENT = n / r.aabb.get_area();

	//==== Basic morphology :: Aspect ratio
	val_ASPECT_RATIO = static_cast<double>(r.aabb.get_width()) / static_cast<double>(r.aabb.get_height());
}

void BasicMorphologyFeatures::save_value(std::vector<std::vector<double>>& fvals)
{
	fvals[(int)Feature2D::AREA_PIXELS_COUNT][0] = val_AREA_PIXELS_COUNT;
	fvals[(int)Feature2D::AREA_UM2][0] = val_AREA_UM2;
	fvals[(int)Feature2D::ASPECT_RATIO][0] = val_ASPECT_RATIO;
	fvals[(int)Feature2D::BBOX_XMIN][0] = val_BBOX_XMIN;
	fvals[(int)Feature2D::BBOX_YMIN][0] = val_BBOX_YMIN;
	fvals[(int)Feature2D::BBOX_WIDTH][0] = val_BBOX_WIDTH;
	fvals[(int)Feature2D::BBOX_HEIGHT][0] = val_BBOX_HEIGHT;
	fvals[(int)Feature2D::CENTROID_X][0] = val_CENTROID_X;
	fvals[(int)Feature2D::CENTROID_Y][0] = val_CENTROID_Y;
	fvals[(int)Feature2D::COMPACTNESS][0] = val_COMPACTNESS;
	fvals[(int)Feature2D::DIAMETER_EQUAL_AREA][0] = val_DIAMETER_EQUAL_AREA;
	fvals[(int)Feature2D::EXTENT][0] = val_EXTENT;
	fvals[(int)Feature2D::MASS_DISPLACEMENT][0] = val_MASS_DISPLACEMENT;
	fvals[(int)Feature2D::WEIGHTED_CENTROID_X][0] = val_WEIGHTED_CENTROID_X;
	fvals[(int)Feature2D::WEIGHTED_CENTROID_Y][0] = val_WEIGHTED_CENTROID_Y;
}

void BasicMorphologyFeatures::extract (LR & r, const Fsettings & s)
{
	BasicMorphologyFeatures f;
	f.calculate (r, s);
	f.save_value (r.fvals);	
}

void BasicMorphologyFeatures::extract_weighted_centroid (LR& r, double sx, double sy)
{
	double x_sum = 0, y_sum = 0, x_mass = 0, y_mass = 0, mass = 0;
	for (auto& px : r.raw_pixels)
	{
		double x = (px.x + 0.5) * sx - 0.5,
			y = (px.y + 0.5) * sy - 0.5;
		x_sum += x;
		y_sum += y;
		x_mass += x * px.inten;
		y_mass += y * px.inten;
		mass += px.inten;
	}

	double n = (double) r.raw_pixels.size(),
		cx = x_sum / n,
		cy = y_sum / n,
		wcx = 0,
		wcy = 0;
	if (mass > 0)
	{
		wcx = x_mass / mass;
		wcy = y_mass / mass;
	}

	r.fvals[(int)Feature2D::WEIGHTED_CENTROID_X][0] = wcx;
	r.fvals[(int)Feature2D::WEIGHTED_CENTROID_Y][0] = wcy;
	r.fvals[(int)Feature2D::MASS_DISPLACEMENT][0] = std::sqrt ((wcx - cx) * (wcx - cx) + (wcy - cy) * (wcy - cy));
}

void BasicMorphologyFeatures::parallel_process_1_batch (size_t firstitem, size_t lastitem, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
{
	// Calculate the feature for each batch ROI item 
	for (auto i = firstitem; i < lastitem; i++)
	{
		int roiLabel = (*ptrLabels)[i];
		LR& r = (*ptrLabelData)[roiLabel];
		extract (r, s);
	}
}

void BasicMorphologyFeatures::cleanup_instance()
{
	val_AREA_PIXELS_COUNT = 0;
	val_AREA_UM2 = 0;
	val_CENTROID_X = 0;
	val_CENTROID_Y = 0;
	val_COMPACTNESS = 0;
	val_BBOX_XMIN = 0;
	val_BBOX_YMIN = 0;
	val_BBOX_WIDTH = 0;
	val_BBOX_HEIGHT = 0;
	val_WEIGHTED_CENTROID_X = 0;
	val_WEIGHTED_CENTROID_Y = 0;
	val_MASS_DISPLACEMENT = 0;
	val_EXTENT = 0;
	val_ASPECT_RATIO = 0;
	val_DIAMETER_EQUAL_AREA = 0;
}

