#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "sharpness.h"

using namespace Nyxus;

namespace
{
    // Offset of the median differences, and half the width of the window they are summed over
    const int64_t half_window = 2;

    // An edge pixel is sharp when its median differences sum to at least this many times its contrast
    const int64_t sharpness_threshold = 2;

    // A pixel is an edge pixel when its gradient exceeds this fraction of the largest one
    const double edge_threshold = 0.0001;

    // Keeps the divisions by the largest gradient and by the number of edge pixels defined
    const double eps = 1e-8;

    // The image filtered with a 3 x 3 median, its border pixels repeated outward
    std::vector<PixIntens> median_3x3 (const std::vector<PixIntens>& img, int64_t rows, int64_t cols)
    {
        std::vector<PixIntens> out (img.size());
        for (int64_t r = 0; r < rows; r++)
        {
            const PixIntens* line[3] = {
                img.data() + std::max (r - 1, int64_t(0)) * cols,
                img.data() + r * cols,
                img.data() + std::min (r + 1, rows - 1) * cols };
            for (int64_t c = 0; c < cols; c++)
            {
                const int64_t left = std::max (c - 1, int64_t(0)), right = std::min (c + 1, cols - 1);
                PixIntens w[9];
                for (int k = 0; k < 3; k++)
                {
                    w[3 * k] = line[k][left];
                    w[3 * k + 1] = line[k][c];
                    w[3 * k + 2] = line[k][right];
                }
                std::nth_element (w, w + 4, w + 9);
                out[r * cols + c] = w[4];
            }
        }
        return out;
    }

    // The fraction of edge pixels that are sharp along one axis of the image: n_lines lines of len
    // pixels each, consecutive pixels of a line step apart and consecutive lines line_step apart.
    // img is the image, med its median-filtered copy. Pixels past either end of a line are 0.
    //
    // The sums are integers, so a pixel whose ratio is exactly the threshold counts as sharp whatever
    // the grey-level scale.
    double sharp_edge_fraction (const std::vector<PixIntens>& img, const std::vector<PixIntens>& med,
        int64_t n_lines, int64_t line_step, int64_t len, int64_t step)
    {
        // Pixel i of the line that starts at 'line'
        auto at = [len, step] (const PixIntens* line, int64_t i)
        {
            return i < 0 || i >= len ? int64_t(0) : int64_t(line[i * step]);
        };
        // Central difference
        auto gradient = [&at] (const PixIntens* line, int64_t i)
        {
            return double(at (line, i + 1) - at (line, i - 1)) / 2;
        };

        // The gradients are scaled by the largest rise
        double max_gradient = 0;
        for (int64_t l = 0; l < n_lines; l++)
            for (int64_t i = 0; i < len; i++)
                max_gradient = std::max (max_gradient, gradient (img.data() + l * line_step, i));

        size_t n_edge = 0, n_sharp = 0;
        std::vector<char> edge (len);
        std::vector<int64_t> ddom (len), contrast (len);
        for (int64_t l = 0; l < n_lines; l++)
        {
            const PixIntens* raw = img.data() + l * line_step, * m = med.data() + l * line_step;
            for (int64_t i = 0; i < len; i++)
            {
                edge[i] = std::abs (gradient (raw, i)) / (max_gradient + eps) > edge_threshold;
                n_edge += edge[i];

                // The difference of the differences between medians two pixels apart
                ddom[i] = std::abs ((at (m, i + half_window) - at (m, i)) - (at (m, i) - at (m, i - half_window)));
                // The contrast is measured on edge pixels only
                contrast[i] = edge[i] ? std::abs (at (m, i) - at (m, i - 1)) : 0;
            }

            // The window of pixel i is [i - half_window, i + half_window)
            for (int64_t i = half_window; i < len - half_window; i++)
            {
                if (!edge[i])
                    continue;
                int64_t num = 0, den = 0;
                for (int64_t k = i - half_window; k < i + half_window; k++)
                {
                    num += ddom[k];
                    den += contrast[k];
                }
                if (den > 0 && num >= sharpness_threshold * den)
                    n_sharp++;
            }
        }

        return double(n_sharp) / (double(n_edge) + eps);
    }
}

SharpnessFeature::SharpnessFeature() : FeatureMethod("SharpnessFeature") {
    provide_features({FeatureIMQ::SHARPNESS});
}

void SharpnessFeature::calculate (LR& r, const Fsettings& s) 
{
    // Get ahold of the ROI image matrix
    const ImageMatrix& Im0 = r.aux_image_matrix;
    sharpness_ = sharpness(Im0);
}

void SharpnessFeature::osized_calculate (LR& r, const Fsettings& s, ImageLoader&)
{
    // The ROI's image matrix is rebuilt in memory from the pixel cloud on disk and measured as
    // calculate() measures it
    r.rebuild_aux_image_matrix_from_cloud();
    calculate (r, s);
}

void SharpnessFeature::extract (LR& r, const Fsettings& s)
{
	SharpnessFeature f;
	f.calculate (r, s);
	f.save_value (r.fvals);
}

void SharpnessFeature::parallel_process_1_batch (size_t firstitem, size_t lastitem, std::vector<int>* ptrLabels, std::unordered_map <int, LR>* ptrLabelData, const Fsettings & s, const Dataset & _)
{
	// Calculate the feature for each batch ROI item 
	for (auto i = firstitem; i < lastitem; i++)
	{
		// Get ahold of ROI's label and cache
		int roiLabel = (*ptrLabels)[i];
		LR& r = (*ptrLabelData)[roiLabel];

		// Skip the ROI if its data is invalid to prevent nans and infs in the output
		if (r.has_bad_data())
			continue;

		// Calculate the feature and save it in ROI's csv-friendly b uffer 'fvals'
		extract (r, s);
	}
}

bool SharpnessFeature::required(const FeatureSet& fs) 
{ 
    return fs.isEnabled (FeatureIMQ::SHARPNESS); 
}

void SharpnessFeature::save_value(std::vector<std::vector<double>>& feature_vals) {
    feature_vals[(int)FeatureIMQ::SHARPNESS][0] = sharpness_;
}

double SharpnessFeature::sharpness (const ImageMatrix& Im)
{
    const pixData& image = Im.ReadablePixels();
    const int64_t rows = Im.height, cols = Im.width;

    const std::vector<PixIntens> med = median_3x3 (image, rows, cols);

    const double rx = sharp_edge_fraction (image, med, cols, 1, rows, cols),
        ry = sharp_edge_fraction (image, med, rows, cols, cols, 1);

    return std::sqrt (rx * rx + ry * ry);
}