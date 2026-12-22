#include <cstdlib>
#include <numeric>
#include "pixel.h"
#include "../helpers/helpers.h"

bool operator == (const Pixel2& p1, const Pixel2& p2)
{
	if (p1.x != p2.x || p1.y != p2.y || p1.inten != p2.inten)
		return false;
	return true;
}

// exact minimum squared distance via a full linear scan (no ordered-contour assumption)
double Pixel2::exact_min_sqdist(const std::vector<Pixel2>& cloud) const
{
	if (cloud.empty())
		return 0.0;

	auto extrem_d = sqdist(cloud[0]);
	for (size_t n = cloud.size(), i = 1; i < n; i++)
	{
		auto dist = sqdist(cloud[i]);
		if (dist < extrem_d)
			extrem_d = dist;
	}
	return extrem_d;
}

double Pixel2::angle(const Pixel2& other) const
{
	double dotProd = double(this->x * other.x) + double(this->y * other.y),
		magThis = std::sqrt(this->x * this->x + this->y * this->y),
		magOther = std::sqrt(other.x * other.x + other.y * other.y),
		cosVal = dotProd / (magThis * magOther),
		ang = std::acos(cosVal);
	return ang;
}

bool Pixel2::belongs_to(const std::vector<Pixel2>& cloud) const
{
	for (auto& px : cloud)
		if (this->colocating(px) && this->inten == px.inten)
			return true;
	return false;
}

double Pixel2::sqdist_to_segment (const Pixel2& p1, const Pixel2& p2) const
{
	double x21 = p2.x - p1.x,
		y21 = p2.y - p1.y;
	double retval = (x21 * (p1.y - this->y) - (p1.x - this->x) * y21) / std::sqrt(x21 * x21 + y21 * y21);
	return std::abs(retval);
}

double Pixel2::sum_sqdist(const std::vector<Pixel2>& cloud) const
{
	double retval = 0.0;
	for (auto& px : cloud)
	{
		double sqd = this->sqdist(px);
		retval += sqd;
	}
	return retval;
}

double Pixel2::sqdist(const Pixel2& px) const
{
	double retval = sqdist(px.x, px.y);
	return retval;
}

double Pixel2::sqdist(int x, int y) const
{
	double dx = (double)x - double(this->x),
		dy = (double)y - double(this->y);
	double retval = dx * dx + dy * dy;
	return retval;
}

/*static*/ std::tuple<double, double, double> Pixel3::centroid(const std::vector<Pixel3>& A)
{
	double n = A.size(), 
		cx = std::accumulate (A.begin(), A.end(), 0.0, [](double sum, const Pixel3& p) {return sum + p.x;}),
		cy = std::accumulate (A.begin(), A.end(), 0.0, [](double sum, const Pixel3& p) {return sum + p.y;}), 
		cz = std::accumulate (A.begin(), A.end(), 0.0, [](double sum, const Pixel3& p) {return sum + p.z;});
	cx /= n;
	cy /= n;
	cz /= n;
	return { cx, cy, cz };
}

/*static*/ void Pixel3::calc_cov_matrix (double Sigma[3][3], const std::vector<Pixel3>& cloud)
{
	auto [ccx, ccy, ccz] = Pixel3::centroid (cloud);
	double n = cloud.size();
	std::vector<std::vector<double>> table;
	for (auto vox : cloud)
	{
		std::vector<double> voxRow = { (double)vox.x - ccx, (double)vox.y - ccy, (double)vox.z - ccz };
		table.push_back({ voxRow });
	}

	Nyxus::calc_cov_matrix (Sigma, table);
}



