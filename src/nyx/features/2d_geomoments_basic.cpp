#include "../environment.h"
#ifdef USE_GPU
    #include "../cache.h"
    #include "../gpu/geomoments.cuh"
#endif
#include <future>
#include "2d_geomoments.h"
#include "edt.h"

using namespace Nyxus;

#ifdef USE_GPU

    void save_values_from_gpu_buffer(
        std::unordered_map <int, LR>& roidata,
        const std::vector<int>& roilabels,
        const GpuCache<gpureal>& intermediate_already_hostside,
        size_t batch_offset,
        size_t batch_len);

#endif

/// @brief Weighs each pixel's intensity by its distance to the ROI's contour. Saves the result in 'realintens'
void BasicGeomoms2D::apply_dist2contour_weighting(
    // output
    reintenvec& realintens,
    // input
    const pixcloud& cloud,
    const pixcloud& contour)
{
    // the squared distances to the nearest contour pixel, in units of length, each then turned into its
    // pixel's weight in place, as a large ROI's cloud leaves little memory for a second vector
    Nyxus::exact_sqdists_to_sites (cloud, contour, pixel_w, pixel_h, realintens);
    for (size_t i = 0; i < cloud.size(); i++)
        realintens[i] = contour_weight (INTEN(double(cloud[i].inten)), std::sqrt(realintens[i]));
}

/// @brief Weighs each pixel's intensity by its distance to the slide's edge. Saves the result in 'realintens'
void BasicGeomoms2D::apply_dist2contour_weighting_wholeslide(
    // output
    reintenvec& realintens,
    // input
    const pixcloud& cloud)
{
    // The slide's first and last columns and rows, from its pixels: a whole slide's cloud holds every
    // pixel of the slide, while its box may end one past the last column and row (AABB::init_from_wh)
    auto [xmin, ymin, xmax, ymax] = AABB::from_pixelcloud (cloud);

    realintens.resize (cloud.size());
    for (size_t i = 0; i < cloud.size(); i++)
    {
        auto& p = cloud[i];

        // distance to the nearest edge column or row, in units of length
        double dist = std::min (
            double(std::min (p.x - xmin, xmax - p.x)) * pixel_w,
            double(std::min (p.y - ymin, ymax - p.y)) * pixel_h);

        realintens[i] = contour_weight (INTEN(double(p.inten)), dist);
    }
}

void BasicGeomoms2D::calc_weights (LR& r, bool wholeslide, reintenvec& realintens)
{
    if (wholeslide)
        apply_dist2contour_weighting_wholeslide (realintens, r.raw_pixels);
    else
        apply_dist2contour_weighting (realintens, r.raw_pixels, r.contour_pixels_);
}

void BasicGeomoms2D::for_batch_weights (const std::vector<int>& labels, std::unordered_map <int, LR>& roidata,
    size_t batch_offset, size_t batch_len, bool wholeslide, intenfunction ifun, int n_threads,
    const std::function<bool (size_t, const reintenvec&)>& use)
{
    const size_t group = (std::max) (n_threads, 1);
    for (size_t first = 0; first < batch_len; first += group)
    {
        // the group's ROIs, each on its own thread, this one included
        std::vector<reintenvec> weights ((std::min) (group, batch_len - first));
        auto weigh = [&] (size_t i)
        {
            BasicGeomoms2D m;
            m.INTEN = ifun;
            m.calc_weights (roidata.at (labels[batch_offset + first + i]), wholeslide, weights[i]);
        };
        std::vector<std::future<void>> others;
        for (size_t i = 1; i < weights.size(); i++)
            others.push_back (std::async (std::launch::async, weigh, i));
        weigh (0);
        for (auto& f : others)
            f.get();

        for (size_t i = 0; i < weights.size(); i++)
            if (! use (first + i, weights[i]))
                return;
    }
}

void BasicGeomoms2D::calculate(LR& r, const Fsettings& s, intenfunction ifun, double sx, double sy)
{
    INTEN = ifun;
    pixel_w = sx;
    pixel_h = sy;
  
    // Cache ROI frame of reference
    baseX = r.aabb.get_xmin();
    baseY = r.aabb.get_ymin();

    // -- non-weighted moments
    auto& c = r.raw_pixels;
    calcOrigins(c);
    calcRawMoments(c);
    calcCentralMoments(c);
    calcNormRawMoments(c);
    calcNormCentralMoments(c);
    calcHuInvariants(c);

    // -- prepare weighted pixel cloud
    reintenvec w;
    calc_weights (r, STNGS_SINGLEROI(s), w);

    // -- weighted moments
    calcOrigins(c, w);
    calcWeightedRawMoments(c, w);
    calcWeightedCentralMoments(c, w);
    calcWeightedNormCentralMoms(c, w);
    calcWeightedHuInvariants(c, w);

}

double BasicGeomoms2D::moment(const pixcloud& cloud, int p, int q)
{
    // a pixel weighs its intensity times its area, at its offset from the box's first pixel in units of length
    double q_ = q, p_ = p, sum = 0, area = pixel_w * pixel_h;
    for (auto& pxl : cloud)
        sum += INTEN(double(pxl.inten)) * area * pow(double(pxl.x - baseX) * pixel_w, p_) * pow(double(pxl.y - baseY) * pixel_h, q_);
    return sum;
}

double BasicGeomoms2D::moment(const pixcloud& c, const reintenvec& real_intens, int p, int q)
{
    // weighed and placed as in moment(cloud, p, q)
    double q_ = q, p_ = p, sum = 0.0, area = pixel_w * pixel_h;
    size_t n = c.size();
    for (size_t i = 0; i < n; i++)
    {
        const Pixel2& pxl = c[i];
        double I = real_intens[i] * area;
        sum += I * pow(double(pxl.x - baseX) * pixel_w, p_) * pow(double(pxl.y - baseY) * pixel_h, q_);
    }
    return sum;
}

void BasicGeomoms2D::calcOrigins(const pixcloud& cloud)
{
    double m00 = moment(cloud, 0, 0),
        m10 = moment(cloud, 1, 0),
        m01 = moment(cloud, 0, 1);
    originOfX = m10 / m00;
    originOfY = m01 / m00;
}

void BasicGeomoms2D::calcOrigins(const pixcloud& cloud, const reintenvec& real_valued_intensities)
{
    double m00 = moment(cloud, real_valued_intensities, 0, 0);
    originOfX = moment(cloud, real_valued_intensities, 1, 0) / m00;
    originOfY = moment(cloud, real_valued_intensities, 0, 1) / m00;
}

inline double int_pow (double a, int b)
{
    double retval = 1.0;
    for (int i = 0; i < b; i++)
        retval *= a;
    return retval;
}

/// @brief Calculates the central 2D moment of order q,p of ROI pixel cloud
double BasicGeomoms2D::centralMom(const pixcloud& cloud, int p, int q)
{
    // weighed and placed as in moment(), whose ratios put the origin in the same units
    double sum = 0, area = pixel_w * pixel_h;
    for (auto& pxl : cloud)
    {
        double I = INTEN(double(pxl.inten)) * area;
        sum += I * int_pow(double(pxl.x - baseX) * pixel_w - originOfX, p) * int_pow(double(pxl.y - baseY) * pixel_h - originOfY, q);
    }
    return sum;
}

/// @brief Calculates the central 2D moment of order q,p of ROI pixel cloud using real-valued intensities
double BasicGeomoms2D::centralMom(const pixcloud& cloud, const reintenvec& realintens, int p, int q)
{
    // weighed and placed as in moment(cloud, realintens, p, q)
    double sum = 0, area = pixel_w * pixel_h;
    size_t n = cloud.size();
    for (size_t i = 0; i < n; i++)
    {
        auto& pxl = cloud[i];
        sum += realintens[i] * area * int_pow(double(pxl.x - baseX) * pixel_w - originOfX, p) * int_pow(double(pxl.y - baseY) * pixel_h - originOfY, q);
    }
    return sum;
}

/// @brief Calculates the normalized spatial 2D moment of order q,p of ROI pixel cloud
double BasicGeomoms2D::normRawMom(const pixcloud& cloud, int p, int q)
{
    double k = ((double(p) + double(q)) / 2.0) + 1.0;
    double retval = moment(cloud, p, q) / pow(moment(cloud, 0, 0), k);
    return retval;
}

/// @brief Calculates the normalized central 2D moment of order q,p of ROI pixel cloud
double BasicGeomoms2D::normCentralMom(const pixcloud& cloud, int p, int q)
{
    double temp = ((double(p) + double(q)) / 2.0) + 1.0;
    double retval = centralMom(cloud, p, q) / pow(moment(cloud, 0, 0), temp);
    return retval;
}

/// @brief Calculates the normalized central 2D moment of order q,p of ROI pixel cloud using real-valued intensities 'realintens'
double BasicGeomoms2D::normCentralMom(const pixcloud& cloud, const reintenvec& realintens, int p, int q)
{
    double temp = ((double(p) + double(q)) / 2.0) + 1.0;
    double retval = centralMom(cloud, realintens, p, q) / pow(moment(cloud, realintens, 0, 0), temp);
    return retval;
}

// Hu-1962 invariants
// _02, _03, _11, _12, _20, _21, _30 are normed central moments
std::tuple<double, double, double, double, double, double, double> BasicGeomoms2D::calcHu_imp(double _02, double _03, double _11, double _12, double _20, double _21, double _30)
{
    double h1 = _20 + _02;
    double h2 = int_pow((_20 - _02), 2) + 4 * (int_pow(_11, 2));
    double h3 = int_pow((_30 - 3 * _12), 2) +
        int_pow((3 * _21 - _03), 2);
    double h4 = int_pow((_30 + _12), 2) +
        int_pow((_21 + _03), 2);
    double h5 = (_30 - 3 * _12) *
        (_30 + _12) *
        (int_pow(_30 + _12, 2) - 3 * int_pow(_21 + _03, 2)) +
        (3 * _21 - _03) * (_21 + _03) *
        (3 * int_pow(_30 + _12, 2) - int_pow(_21 + _03, 2));	// FIX: was int_pow(3*(_30+_12), 2) == 9*(eta30+eta12)^2; Hu's I5 second bracket is 3*(eta30+eta12)^2 - (eta21+eta03)^2 (cf. the correct bracket in h7 below)
    double h6 = (_20 - _02) * (int_pow(_30 + _12, 2) -
        int_pow(_21 + _03, 2)) +
        4 * _11 * (_30 + _12) * (_21 + _03);	// FIX: was 4*_11*(_30+_12)*_21 + _03 - precedence error left "+_03" outside the product, so the stray raw eta03 term dominated h6; Hu's I6 last term is 4*eta11*(eta30+eta12)*(eta21+eta03)
    double h7 = (3 * _21 - _03) * (_30 + _12) * (int_pow(_30 + _12, 2) -
        3 * int_pow(_21 + _03, 2)) - (_30 - 3 * _12) * (_21 + _03) *
        (3 * int_pow(_30 + _12, 2) - int_pow(_21 + _03, 2));

    return { h1, h2, h3, h4, h5,h6, h7 };
}

// Prerequisite: precalculated normed central moments 'nu02 ... nu30'
void BasicGeomoms2D::calcHuInvariants(const pixcloud& cloud)
{
    std::tie(hm1, hm2, hm3, hm4, hm5, hm6, hm7) = calcHu_imp(nu02, nu03, nu11, nu12, nu20, nu21, nu30);
}

// Prerequisite: precalculated weighted normed central moments 'wncm02 ... wncm30'
void BasicGeomoms2D::calcWeightedHuInvariants(const pixcloud& cloud, const reintenvec& realintens)
{
    std::tie(whm1, whm2, whm3, whm4, whm5, whm6, whm7) = calcHu_imp(wncm02, wncm03, wncm11, wncm12, wncm20, wncm21, wncm30);
}

void BasicGeomoms2D::calcRawMoments(const pixcloud& cloud)
{
    m00 = moment(cloud, 0, 0);
    m01 = moment(cloud, 0, 1);
    m02 = moment(cloud, 0, 2);
    m03 = moment(cloud, 0, 3);
    m10 = moment(cloud, 1, 0);
    m11 = moment(cloud, 1, 1);
    m12 = moment(cloud, 1, 2);
    m13 = moment(cloud, 1, 3);
    m20 = moment(cloud, 2, 0);
    m21 = moment(cloud, 2, 1);
    m22 = moment(cloud, 2, 2);
    m23 = moment(cloud, 2, 3);
    m30 = moment(cloud, 3, 0);
}

void BasicGeomoms2D::calcWeightedRawMoments(const pixcloud& cloud, const reintenvec& real_intens)
{
    wm00 = moment(cloud, real_intens, 0, 0);
    wm01 = moment(cloud, real_intens, 0, 1);
    wm02 = moment(cloud, real_intens, 0, 2);
    wm03 = moment(cloud, real_intens, 0, 3);
    wm10 = moment(cloud, real_intens, 1, 0);
    wm11 = moment(cloud, real_intens, 1, 1);
    wm12 = moment(cloud, real_intens, 1, 2);
    wm20 = moment(cloud, real_intens, 2, 0);
    wm21 = moment(cloud, real_intens, 2, 1);
    wm30 = moment(cloud, real_intens, 3, 0);
}

void BasicGeomoms2D::calcCentralMoments(const pixcloud& cloud)
{
    mu00 = centralMom(cloud, 0, 0);
    mu01 = centralMom(cloud, 0, 1);
    mu02 = centralMom(cloud, 0, 2);
    mu03 = centralMom(cloud, 0, 3);

    mu10 = centralMom(cloud, 1, 0);
    mu11 = centralMom(cloud, 1, 1);
    mu12 = centralMom(cloud, 1, 2);
    mu13 = centralMom(cloud, 1, 3);

    mu20 = centralMom(cloud, 2, 0);
    mu21 = centralMom(cloud, 2, 1);
    mu22 = centralMom(cloud, 2, 2);
    mu23 = centralMom(cloud, 2, 3);

    mu30 = centralMom(cloud, 3, 0);
    mu31 = centralMom(cloud, 3, 1);
    mu32 = centralMom(cloud, 3, 2);
    mu33 = centralMom(cloud, 3, 3);
}

void BasicGeomoms2D::calcWeightedCentralMoments(const pixcloud& cloud, const reintenvec& realintens)
{
    wmu02 = centralMom(cloud, realintens, 0, 2);
    wmu03 = centralMom(cloud, realintens, 0, 3);
    wmu11 = centralMom(cloud, realintens, 1, 1);
    wmu12 = centralMom(cloud, realintens, 1, 2);
    wmu20 = centralMom(cloud, realintens, 2, 0);
    wmu21 = centralMom(cloud, realintens, 2, 1);
    wmu30 = centralMom(cloud, realintens, 3, 0);
}

void BasicGeomoms2D::calcNormCentralMoments(const pixcloud& cloud)
{
    nu02 = normCentralMom(cloud, 0, 2);
    nu03 = normCentralMom(cloud, 0, 3);
    nu11 = normCentralMom(cloud, 1, 1);
    nu12 = normCentralMom(cloud, 1, 2);
    nu20 = normCentralMom(cloud, 2, 0);
    nu21 = normCentralMom(cloud, 2, 1);
    nu30 = normCentralMom(cloud, 3, 0);
}

void BasicGeomoms2D::calcWeightedNormCentralMoms(const pixcloud& cloud, const reintenvec& realintens)
{
    wncm20 = normCentralMom(cloud, realintens, 2, 0);
    wncm02 = normCentralMom(cloud, realintens, 0, 2);
    wncm11 = normCentralMom(cloud, realintens, 1, 1);
    wncm30 = normCentralMom(cloud, realintens, 3, 0);
    wncm12 = normCentralMom(cloud, realintens, 1, 2);
    wncm21 = normCentralMom(cloud, realintens, 2, 1);
    wncm03 = normCentralMom(cloud, realintens, 0, 3);
}

void BasicGeomoms2D::calcNormRawMoments(const pixcloud& cloud)
{
    w00 = normRawMom(cloud, 0, 0);
    w01 = normRawMom(cloud, 0, 1);
    w02 = normRawMom(cloud, 0, 2);
    w03 = normRawMom(cloud, 0, 3);

    w10 = normRawMom(cloud, 1, 0);
    w11 = normRawMom(cloud, 1, 1);
    w12 = normRawMom(cloud, 1, 2);
    w13 = normRawMom(cloud, 1, 3);

    w20 = normRawMom(cloud, 2, 0);
    w21 = normRawMom(cloud, 2, 1);
    w22 = normRawMom(cloud, 2, 2);
    w23 = normRawMom(cloud, 2, 3);

    w30 = normRawMom(cloud, 3, 0);
    w31 = normRawMom(cloud, 3, 1);
    w32 = normRawMom(cloud, 3, 2);
    w33 = normRawMom(cloud, 3, 3);
}

