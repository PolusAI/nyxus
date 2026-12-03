#pragma once

#include <unordered_map>
#include "../dataset.h"
#include "../roi_cache.h"
#include <tuple>
#include <vector>
#include "pixel.h"
#include "../feature_method.h"
#include "../feature_settings.h"

/// @brief Class encapsulating circularity features of a ROI

class EnclosingInscribingCircumscribingCircleFeature: public FeatureMethod
{
public:
	const constexpr static std::initializer_list<Nyxus::Feature2D> featureset =
	{
		Nyxus::Feature2D::DIAMETER_MIN_ENCLOSING_CIRCLE,
		Nyxus::Feature2D::DIAMETER_INSCRIBING_CIRCLE,
		Nyxus::Feature2D::DIAMETER_CIRCUMSCRIBING_CIRCLE
	};

	EnclosingInscribingCircumscribingCircleFeature();
	void calculate (LR& r, const Fsettings& s);
	void osized_add_online_pixel(size_t x, size_t y, uint32_t intensity);
	void osized_calculate (LR& r, const Fsettings& s, ImageLoader& ldr);
	void save_value(std::vector<std::vector<double>>& feature_vals);
	static void parallel_process_1_batch (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & ds);

	// Compatibility with manual reduce
	static bool required(const FeatureSet& fs) 
	{
		return fs.anyEnabled ({ 
			Nyxus::Feature2D::DIAMETER_MIN_ENCLOSING_CIRCLE, 
			Nyxus::Feature2D::DIAMETER_INSCRIBING_CIRCLE, 
			Nyxus::Feature2D::DIAMETER_CIRCUMSCRIBING_CIRCLE });
	}

private:
	/// @brief A point of the minimum enclosing circle's fit, in double precision
	struct CirclePoint { double x = 0, y = 0; };

	double calculate_min_enclosing_circle_diam(const std::vector<Pixel2>& Contour);
	std::tuple <double, double> calculate_inscribing_circumscribing_circle(const std::vector<Pixel2>& contours, double xCentroid, double yCentroid);
	void minEnclosingCircle(
		// in:
		const std::vector<CirclePoint>& Contour,
		// out:
		CirclePoint& center,
		double& radius);
	void findMinEnclosingCircle(const std::vector<CirclePoint>& contour, CirclePoint& center, double& radius);
	void findSecondPoint(const std::vector<CirclePoint>& pts, size_t i, CirclePoint& center, double& radius);
	void findThirdPoint(const std::vector<CirclePoint>& pts, size_t i, size_t j, CirclePoint& center, double& radius);
	void findCircle3pts(const CirclePoint& p0, const CirclePoint& p1, const CirclePoint& p2, CirclePoint& center, double& radius);
	double d_minEnclo = 0, d_inscr = 0, d_circum = 0;
	const double EPS = 1.0e-4;
};
