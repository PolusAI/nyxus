#pragma once

#include <cfloat>
#include <fstream>
#include <string>
#include <vector>
#include "pixel.h"
#include "aabb.h"
#include "moments.h"
#include "../helpers/helpers.h"

// functor to call add on a reference using the () operator
// for example, using Eigen: ReadablePixels().unaryExpr (Moments4func(stats)).sum();
// N.B.: The sum() in the expression above is to force evaluation of all of the coefficients.
// The return value of Eigen's unaryExpr is a unaryExpr, which doesn't actually do anything until its assigned to something.
class Moments2func {
	Moments2& moments;
public:
	Moments2func(Moments2& in_moments) : moments(in_moments) { in_moments.reset(); }
	double operator()(const double& x) const 
	{
		return (moments.add(x));
	}
};

/// @brief Number of cells of a row-major matrix of width w and height h, taken in size_t so that a
/// matrix of more than INT_MAX cells is sized whole
inline size_t matrix_cells (int w, int h)
{
	return size_t(w) * size_t(h);
}

/// @brief Offset of cell (x, y) of a row-major matrix of width w, = w * y + x, taken in size_t so
/// that every cell of a matrix of more than INT_MAX cells can be addressed
inline size_t matrix_offset (int w, int x, int y)
{
	return size_t(w) * size_t(y) + size_t(x);
}

/// @brief Generic pixel matrix class
/// @tparam T - pixel intensity class (int, uint, float, etc)
template <class T>
class SimpleMatrix : public std::vector<T>
{
public:
	SimpleMatrix(int _w, int _h) : W(_w), H(_h)
	{
		this->resize (matrix_cells(W, H), 0);
	}

	SimpleMatrix() {}

	// Updates matrice's width and geight from the parapeters
	void allocate(int _w, int _h)
	{
		W = _w;
		H = _h;
		this->resize (matrix_cells(W, H));
	}

	// Returns size in bytes
	size_t szb()
	{
		return sizeof(T) * W * H;
	}

	// = W * y + x
	inline T& xy(int x, int y)
	{
		#ifdef NYX_CHECK_BUFFER_BOUNDS
		if (x >= W || y >= H)
		{
			std::string msg = "index (";
			msg += std::to_string(x) + ",";
			msg += std::to_string(y) + ") is out of range (";
			msg += std::to_string(W) + ",";
			msg += std::to_string(H) + ") at ";
			msg += __FILE__ ":" + std::to_string(__LINE__);
			#ifdef WITH_PYTHON_H
				throw std::out_of_range(msg.c_str());
			#else
				std::cerr << "\nError: " << msg << '\n';
				std::exit(1);
			#endif
		}
		#endif

		return this->at(matrix_offset(W, x, y));
	}
	// = W * y + x
	inline T xy (int x, int y) const
	{
		#ifdef NYX_CHECK_BUFFER_BOUNDS
		if (x >= W || y >= H)
		{
			std::string msg = "index ";
			msg += std::to_string(x) + ",";
			msg += std::to_string(y) + " is out of range ";
			msg += std::to_string(W) + ",";
			msg += std::to_string(H) + " at ";
			msg += __FILE__ ":" + std::to_string(__LINE__);
			throw std::out_of_range(msg.c_str());
			return -1;	// Special value indicating invalid intensity
		}
		#endif

		T val = this->at(matrix_offset(W, x, y));
		return val;
	}

	inline T yx (int y, int x) const
	{
		return xy (x,y);
	}

	inline T& yx (int y, int x)
	{
		return xy (x,y);
	}

	// y - strided index, x - nonstrided; 1-based x and y
	inline T matlab (int y, int x) const
	{
		return xy(x - 1, y - 1);
	}

	bool safe(int x, int y) const
	{
		if (x >= W || y >= H)
			return false;
		else
			return true;
	}

	void fill (T val)
	{
		std::fill(this->begin(), this->end(), val);
	}

	int width() const { return W; }
	int height() const { return H; }

private:
	int W = 0, H = 0;
};

/// @brief Pixel plane of image matrices
class pixData : public std::vector<PixIntens>
{
public:
	pixData(int _w, int _h) : W(_w), H(_h) {}

	/// @brief The image matrix buffer consuming an externally allocated buffer
	void allocate_via_external_buffer (PixIntens* start_ptr, PixIntens* end_ptr)
	{
		assign (start_ptr, end_ptr);
	}

	/// @brief Allocates and initializes
	void allocate_and_initialize (int width, int height, PixIntens val)
	{
		W = width;
		H = height;
		std::vector<PixIntens>::resize (matrix_cells(width, height), val);
	}

	/// @brief Only initializes the image matrix buffer but does not allocate it. 
	void initialize_without_allocation (int width, int height, PixIntens val)
	{
		W = width;
		H = height;
		for (size_t n=matrix_cells(W, H), i=0; i<n; i++)
			at(i) = val;
	}
	
	// = W * y + x
	inline PixIntens & yx /*operator()*/ (int y, int x)
	{
		#ifdef NYX_CHECK_BUFFER_BOUNDS
		if (x >= W || y >= H)
		{
			std::string msg = "index ";
			msg += std::to_string(x) + ",";
			msg += std::to_string(y) + " is out of range ";
			msg += std::to_string(W) + ",";
			msg += std::to_string(H) + " at ";
			msg += __FILE__ ":" + std::to_string(__LINE__);
			throw std::out_of_range(msg.c_str());
		}
		#endif

		return this->at(matrix_offset(W, x, y));
	}
	// = W * y + x
	inline PixIntens yx /*operator()*/ (int y, int x) const
	{
		#ifdef NYX_CHECK_BUFFER_BOUNDS
		if (x >= W || y >= H)
		{
			std::string msg = "index ";
			msg += std::to_string(x) + ",";
			msg += std::to_string(y) + " is out of range ";
			msg += std::to_string(W) + ",";
			msg += std::to_string(H) + " at ";
			msg += __FILE__ ":" + std::to_string(__LINE__);
			throw std::out_of_range(msg.c_str());
			return -1;	// Special value indicating invalid intensity
		}
		#endif

		PixIntens val = this->at (matrix_offset(W, x, y));
		return val;
	}
	
	bool safe (int y, int x) const
	{
		if (x < 0 || x >= W || y < 0 || y >= H)
			return false;
		else
			return true;
	}

	int get_width() const { return W; }
	int get_height() const { return H; }

private:
	int W, H;
};

typedef const pixData & readOnlyPixels;
typedef pixData & writeablePixels;

/// @brief General purpose matrix of single-channel pixel intensities
class ImageMatrix
{
public:
	ImageMatrix(): _pix_plane(0,0) {}

	ImageMatrix(const ImageMatrix & I, const AABB& aabb): 
		original_aabb(aabb),
		_pix_plane(0,0)
	{
		this->allocate(I.width, I.height);
		this->_pix_plane = I._pix_plane;
	}

	ImageMatrix(const std::vector <Pixel2>& labels_raw_pixels, AABB & aabb) :
		original_aabb (aabb),
		_pix_plane(aabb.get_width(), aabb.get_height())
	{
		// Dimensions
		width = aabb.get_width();
		height = aabb.get_height();
		size_t n = matrix_cells (width, height);

		// Zero the matrix
		_pix_plane.reserve(n);
		for (size_t i = 0; i < n; i++)
			_pix_plane.push_back(0);

		// Read pixels
		for (auto& pxl : labels_raw_pixels)
		{
			aabb.require_contains (pxl.x, pxl.y);
			auto x = pxl.x - aabb.get_xmin(),
				y = pxl.y - aabb.get_ymin();
			_pix_plane[matrix_offset(width, x, y)] = pxl.inten;
		}
	}

	ImageMatrix(const std::vector <Pixel2>& labels_raw_pixels):
		original_aabb(labels_raw_pixels), 
		_pix_plane(original_aabb.get_width(), original_aabb.get_height())
	{
		// Dimensions
		width = original_aabb.get_width();
		height = original_aabb.get_height();
		size_t n = matrix_cells (width, height);

		// Zero the matrix
		_pix_plane.reserve(n);
		for (size_t i = 0; i < n; i++)
			_pix_plane.push_back(0);

		// Read pixels
		for (auto& pxl : labels_raw_pixels)
		{
			auto x = pxl.x - original_aabb.get_xmin(),
				y = pxl.y - original_aabb.get_ymin();
			_pix_plane[matrix_offset(width, x, y)] = pxl.inten;
		}
	}

	void bind_to_buffer (PixIntens* startitem_ptr, PixIntens* enditem_ptr)
	{
		_pix_plane.assign (startitem_ptr, enditem_ptr);
	}

	void calculate_from_pixelcloud (const std::vector <Pixel2>& labels_raw_pixels, const AABB& aabb)
	{
		original_aabb = aabb;

		// Dimensions
		width = original_aabb.get_width();
		height = original_aabb.get_height();

		// Zero the matrix
		_pix_plane.initialize_without_allocation (width, height, 0);	

		// Read pixels
		auto xmin = original_aabb.get_xmin(),
			ymin = original_aabb.get_ymin();
		for (auto& pxl : labels_raw_pixels)
		{
			original_aabb.require_contains (pxl.x, pxl.y);
			auto x = pxl.x - xmin,
				y = pxl.y - ymin;
			_pix_plane[matrix_offset(width, x, y)] = pxl.inten;
		}
	}

	/*
	* Example:
	* 
	*		PixIntens fantom[] = {
	*			5 , 2 , 5 , 4 , 4,
	*			3 , 3 , 3 , 1 , 3,
	*			2 , 1 , 1 , 1 , 3,
	*			4 , 2 , 2 , 2 , 3,
	*			3 , 5 , 3 , 3 , 2 };
	*		ImageMatrix im;
	*		im.calculate_from_array(fantom, sizeof(fantom) / sizeof(fantom[0]), 5, 5);
	*/
	void calculate_from_array (const PixIntens* ptr, const size_t len, int w, int h);

	void allocate(int w, int h)
	{
		width = w;
		height = h;
		_pix_plane.allocate_and_initialize (width, height, 0);
	}

	void clear()
	{
		_pix_plane.clear();
		width = height = 0;
	}

	void GetStats(Moments2& moments2) const
	{
		// Feed all the image pixels into the Moments2 object:
		moments2.reset();
		for (auto intens : _pix_plane)
			moments2.add(intens);
	}

	inline const pixData& /*readOnlyPixels*/ ReadablePixels() const
	{
		return _pix_plane;
	}

	inline pixData& WriteablePixels()
	{
		return _pix_plane;
	}

	PixIntens* writable_data_ptr() { return _pix_plane.data(); }

	// by default, based on computed min and max
	void histogram(double* bins, unsigned short nbins, bool imhist = false, const Moments2& in_stats = Moments2()) const; 

	// Based on X.Shu, Q.Zhang, J.Shi and Y.Qi - "A Comparative Study on Weighted Central Moment and Its Application in 2D Shape Retrieval" (2016) https://pdfs.semanticscholar.org/8927/2bef7ba9496c59081ae102925ebc0134bceb.pdf
	void apply_distance_to_contour_weights(const std::vector<Pixel2>& raw_pixels, const std::vector<Pixel2>& contour_pixels);

	// Returns chord length at x
	int get_chlen(int col);

	// Support of fractal dimension calculation
	bool tile_contains_signal (int tile_row, int tile_col, int tile_side);

	// min, max, mean, std computed in single pass, median in separate pass
	Moments2 stats;

	StatsInt height = 0, width = 0;
	AABB original_aabb;
	
	//std::vector<PixIntens> _pix_plane;	// [ height * width ]
	pixData _pix_plane;

	/// Diagnostic methods not meant for performance
	using PrintablePoint = std::tuple<int, int, std::string>;
	void print(const std::string& head = "", const std::string& tail = "", std::vector<PrintablePoint> special_points = {});
	void print(std::ofstream& f, const std::string& head = "", const std::string& tail = "", std::vector<PrintablePoint> special_points = {});
};

/// @brief Padded image matrix
class Power2PaddedImageMatrix : public ImageMatrix
{
public:
	/// @brief Use base_level=0 and attenuation >0 and <1 e.g. 0.5 to build an imag of a specific intensity distribution. Or base_level=1 and attenuation 1 to build an image of the mask
	/// @param labels_raw_pixels ROI pixel cloud
	/// @param aabb ROI axis aligned bounding box
	/// @param base_level Set {0,1}
	/// @param attenuation Value in the interval (0,1]
	Power2PaddedImageMatrix(const std::vector <Pixel2>& labels_raw_pixels, const AABB& aabb, PixIntens base_level, double attenuation):
		ImageMatrix ()
	{
		// Cache AABB
		original_aabb = aabb;

		// The ROI's bounding box, placed at the origin of the power-of-2 box grid (box counting is
		// registration sensitive; the ROI is never centred). The grid's square of side
		// ceil_pow2(longer side) is not stored: its boxes beyond the bounding box hold no ROI pixel,
		// and a long thin ROI would need a square far larger than itself.
		allocate (aabb.get_width(), aabb.get_height());

		int padOffsetX = 0;
		int padOffsetY = 0;

		for (auto& pxl : labels_raw_pixels)
		{
			auto x = pxl.x - original_aabb.get_xmin() + padOffsetX,
				y = pxl.y - original_aabb.get_ymin() + padOffsetY;
			_pix_plane[matrix_offset(width, x, y)] = PixIntens(double(pxl.inten) * attenuation + base_level);
		}
	}
};

/// @brief Applies to distance-to-contour weighting to intensities of pixel cloud 
void apply_dist2contour_weighting(
	// input & output
	std::vector<Pixel2>& cloud,
	// input
	const std::vector<Pixel2>& contour,
	const double epsilon);

