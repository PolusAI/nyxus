#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include "circle.h"

using namespace Nyxus;

EnclosingInscribingCircumscribingCircleFeature::EnclosingInscribingCircumscribingCircleFeature() : FeatureMethod("EnclosingInscribingCircumscribingCircleFeature")
{
    provide_features (EnclosingInscribingCircumscribingCircleFeature::featureset);
    add_dependencies({ Feature2D::PERIMETER, Feature2D::CENTROID_X, Feature2D::CENTROID_Y });    // Availability of feature 'PERIMETER' ensures availability of LR::contour
}

void EnclosingInscribingCircumscribingCircleFeature::calculate (LR& r, const Fsettings& s)
{
    d_minEnclo = calculate_min_enclosing_circle_diam (r.contour_pixels_);

    // The inscribing and circumscribing circles are measured from the centroid to the ROI's outer
    // borders: the external contour imea reads (cv2.findContours with RETR_EXTERNAL). The border of
    // a hole is not part of that outline. A ROI of several fragments has one outer border per
    // fragment, and the circles are measured to all of them.
    std::vector<Pixel2> outer;
    for (size_t k = 0; k < r.multicontour_.size(); k++)
        if (k >= r.multicontour_hole_.size() || !r.multicontour_hole_[k])
            outer.insert (outer.end(), r.multicontour_[k].begin(), r.multicontour_[k].end());

    if (outer.empty())
        d_inscr = d_circum = 0;
    else
        std::tie(d_inscr, d_circum) = calculate_inscribing_circumscribing_circle (outer, r.fvals[(int)Feature2D::CENTROID_X][0], r.fvals[(int)Feature2D::CENTROID_Y][0]);
}

void EnclosingInscribingCircumscribingCircleFeature::save_value(std::vector<std::vector<double>>& fvals)
{
    fvals[(int)Nyxus::Feature2D::DIAMETER_MIN_ENCLOSING_CIRCLE][0] = d_minEnclo;
    fvals[(int)Nyxus::Feature2D::DIAMETER_INSCRIBING_CIRCLE][0] = d_inscr;
    fvals[(int)Nyxus::Feature2D::DIAMETER_CIRCUMSCRIBING_CIRCLE][0] = d_circum;
}

double EnclosingInscribingCircumscribingCircleFeature::calculate_min_enclosing_circle_diam (const std::vector<Pixel2>& Contour)
{
    // Inspired by https://git.rwth-aachen.de/ants/sensorlab/imea/-/blob/master/imea/measure_2d/macro.py#L166

    // Find the minimum enclosing circle of an object. The fit runs in double precision on the contour
    // taken relative to its first pixel, so the centre and the radius keep their precision wherever
    // the ROI lies in the image and however large it is. Shifting the points does not change the radius.
    std::vector<CirclePoint> local;
    local.reserve (Contour.size());
    for (auto& p : Contour)
        local.push_back ({ double(p.x - Contour[0].x), double(p.y - Contour[0].y) });

    // Welzl's incremental fit takes expected linear time when the points come in random order. In
    // the tracer's order nearly every point of a long convex stretch falls outside the circle so
    // far and restarts the inner loops, and the cost approaches cubic in the contour length. The
    // points are therefore taken in a pseudo-random order: a Fisher-Yates shuffle driven by a
    // fixed-seed std::mt19937, whose output the standard defines, so every run and every platform
    // takes the same order. The smallest enclosing circle does not depend on the order; the fit's
    // 1e-4 slack on the radius can settle on a circle up to that much larger in one order than in
    // another.
    std::mt19937 rng (5489u);
    for (size_t i = local.size(); i > 1; i--)
        std::swap (local[i - 1], local[rng() % i]);

    CirclePoint center;
    double radius = 0;
    minEnclosingCircle(local, center, radius);

    // Diameter of the minimum circumference of the projection area.
    double diameter_min_enclosing_circle = 2 * radius;
    return diameter_min_enclosing_circle;
}

void EnclosingInscribingCircumscribingCircleFeature::findCircle3pts (const CirclePoint& p0, const CirclePoint& p1, const CirclePoint& p2, CirclePoint& center, double& radius)
{
    // 2 edges of the triangle v1, v2
    const double v1x = p1.x - p0.x, v1y = p1.y - p0.y,
        v2x = p2.x - p0.x, v2y = p2.y - p0.y;

    // Center is intersection of midperpendicular lines of the two edges v1, v2
    //      a1*x + b1*y = c1 where a1 = v1.x, b1 = v1.y
    //      a2*x + b2*y = c2 where a2 = v2.x, b2 = v2.y

    const double c1 = (p0.x + p1.x) / 2.0 * v1x + (p0.y + p1.y) / 2.0 * v1y,
        c2 = (p0.x + p2.x) / 2.0 * v2x + (p0.y + p2.y) / 2.0 * v2y,
        det = v1x * v2y - v1y * v2x;
    if (std::fabs(det) <= EPS)
    {
        // v1 and v2 are colinear, so the longest distance between any 2 points is the diameter of the minimum enclosing circle
        const double d1 = std::hypot (p0.x - p1.x, p0.y - p1.y),    // lengths of the three sides
            d2 = std::hypot (p0.x - p2.x, p0.y - p2.y),
            d3 = std::hypot (p1.x - p2.x, p1.y - p2.y);
        radius = std::max(d1, std::max(d2, d3)) * 0.5 + EPS;
        if (d1 >= d2 && d1 >= d3)
            center = { (p0.x + p1.x) / 2.0, (p0.y + p1.y) / 2.0 };
        else if (d2 >= d1 && d2 >= d3)
            center = { (p0.x + p2.x) / 2.0, (p0.y + p2.y) / 2.0 };
        else
            center = { (p1.x + p2.x) / 2.0, (p1.y + p2.y) / 2.0 };
        return;
    }
    center = { (c1 * v2y - c2 * v1y) / det, (v1x * c2 - v2x * c1) / det };
    radius = std::hypot (center.x - p0.x, center.y - p0.y) + EPS;
}

void EnclosingInscribingCircumscribingCircleFeature::findThirdPoint (const std::vector<CirclePoint>& pts, size_t i, size_t j, CirclePoint& center, double& radius)
{
    center = { (pts[j].x + pts[i].x) / 2.0, (pts[j].y + pts[i].y) / 2.0 };
    radius = std::hypot (pts[j].x - pts[i].x, pts[j].y - pts[i].y) / 2.0 + EPS;

    for (size_t k = 0; k < j; k++)
    {
        if (std::hypot (center.x - pts[k].x, center.y - pts[k].y) < radius)
            continue;
        CirclePoint new_center;
        double new_radius = 0;
        findCircle3pts (pts[i], pts[j], pts[k], new_center, new_radius);
        if (new_radius > 0)
        {
            radius = new_radius;
            center = new_center;
        }
    }
}

void EnclosingInscribingCircumscribingCircleFeature::findSecondPoint (const std::vector<CirclePoint>& pts, size_t i, CirclePoint& center, double& radius)
{
    center = { (pts[0].x + pts[i].x) / 2.0, (pts[0].y + pts[i].y) / 2.0 };
    radius = std::hypot (pts[0].x - pts[i].x, pts[0].y - pts[i].y) / 2.0 + EPS;

    for (size_t j = 1; j < i; j++)
    {
        if (std::hypot (center.x - pts[j].x, center.y - pts[j].y) < radius)
            continue;
        CirclePoint new_center;
        double new_radius = 0;
        findThirdPoint (pts, i, j, new_center, new_radius);
        if (new_radius > 0)
        {
            radius = new_radius;
            center = new_center;
        }
    }
}

void EnclosingInscribingCircumscribingCircleFeature::findMinEnclosingCircle (const std::vector<CirclePoint>& contour, CirclePoint& center, double& radius)
{
    center = { (contour[0].x + contour[1].x) / 2.0, (contour[0].y + contour[1].y) / 2.0 };
    radius = std::hypot (contour[0].x - contour[1].x, contour[0].y - contour[1].y) / 2.0 + EPS;

    for (size_t i = 2; i < contour.size(); i++)
    {
        if (std::hypot (contour[i].x - center.x, contour[i].y - center.y) < radius)
            continue;
        CirclePoint new_center;
        double new_radius = 0;
        findSecondPoint (contour, i, new_center, new_radius);
        if (new_radius > 0)
        {
            radius = new_radius;
            center = new_center;
        }
    }
}

// See Welzl, Emo. Smallest enclosing disks (balls and ellipsoids). Springer Berlin Heidelberg, 1991.
void EnclosingInscribingCircumscribingCircleFeature::minEnclosingCircle(
	// in:
	const std::vector<CirclePoint>& Contour,
	// out:
	CirclePoint& _center, double& _radius)
{
    _center = {};
    _radius = 0;

    switch (Contour.size())
    {
        case 0:
            break;
        case 1:
            _center = Contour[0];
            _radius = EPS;
            break;
        case 2:
            _center = { (Contour[0].x + Contour[1].x) / 2.0, (Contour[0].y + Contour[1].y) / 2.0 };
            _radius = std::hypot (Contour[0].x - Contour[1].x, Contour[0].y - Contour[1].y) / 2.0 + EPS;
            break;
        default:
            findMinEnclosingCircle (Contour, _center, _radius);
            break;
    }
}


std::tuple <double, double> EnclosingInscribingCircumscribingCircleFeature::calculate_inscribing_circumscribing_circle (const std::vector<Pixel2> & contours, double xCentroid, double yCentroid)
{
    //-----------------circumscribing and inscribing circle ---------------------------
    //https://git.rwth-aachen.de/ants/sensorlab/imea/-/blob/master/imea/measure_2d/macro.py#L199

    // the contour and the centroid are both in absolute pixel coordinates
    std::vector <double> distances;

    for (size_t j = 0; j < contours.size(); j++)
    {
        double tmpx = (contours[j].x - xCentroid);
        double tmpy = (contours[j].y - yCentroid);
        double distance = sqrt(tmpx * tmpx + tmpy * tmpy);
        distances.push_back(distance);
    }

    double radius_circumscribing_circle = *std::max_element(distances.begin(), distances.end());
    double radius_inscribing_circle = *std::min_element(distances.begin(), distances.end());

    double diameter_circumscribing_circle = 2 * radius_circumscribing_circle;
    double diameter_inscribing_circle = 2 * radius_inscribing_circle;

    return { diameter_inscribing_circle, diameter_circumscribing_circle };
}

void EnclosingInscribingCircumscribingCircleFeature::parallel_process_1_batch (size_t start, size_t end, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
{
    for (auto i = start; i < end; i++)
    {
        int lab = (*ptrLabels)[i];
        LR& r = (*ptrLabelData)[lab];

        if (r.has_bad_data())
            continue;

        // Skip if the contour, convex hull, and neighbors are unavailable, otherwise the related features will be == NAN. Those feature will be equal to the default unassigned value.
        if (r.multicontour_.empty() || r.multicontour_[0].empty())
            continue;

        EnclosingInscribingCircumscribingCircleFeature f;
        f.calculate (r, s);
        f.save_value (r.fvals);
    }
}

// Not using the online mode for this feature
void EnclosingInscribingCircumscribingCircleFeature::osized_add_online_pixel(size_t x, size_t y, uint32_t intensity) {} // Not supporting the online mode for this class

void EnclosingInscribingCircumscribingCircleFeature::osized_calculate (LR& r, const Fsettings& s, ImageLoader& ldr)
{
    calculate (r, s);
}