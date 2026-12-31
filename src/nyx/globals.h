#pragma once
#include <functional>

#include <climits>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include "cache.h"
#include "dataset.h"
#include "dirs_and_files.h"
#include "environment.h"
#include "featureset.h"
#include "image_loader.h"
#include "results_cache.h"
#include "roi_cache.h"
#include "save_option.h"

class FeatureMethod;	// forward decl for is_3d_ooc_supported()
#include "arrow_output_stream.h"
#include "cli_nested_roi_options.h"

#ifdef WITH_PYTHON_H
	#include <pybind11/pybind11.h>
	#include <pybind11/stl.h>
	#include <pybind11/numpy.h>
	namespace py = pybind11;
#endif

namespace Nyxus
{
	using Uniqueids = std::unordered_set<int>;
	using Roidata = std::unordered_map<int, LR>;

	// Permanent column names of the feature output table
	const char colname_intensity_image[] = "intensity_image",
		colname_mask_image[] = "mask_image",
		colname_roi_label[] = "ROI_label",
		colname_t_index[] = "t_index",
		colname_c_index[] = "c_index",		// channel index column, mirrors t_index
		colname_phys_unit[] = "phys_unit",	// physical-size unit (leading string column)
		colname_phys_x[] = "phys_x",		// physical voxel spacing columns (numeric)
		colname_phys_y[] = "phys_y",
		colname_phys_z[] = "phys_z";

	// segmented 2D workflow
	int processDataset_2D_segmented(
		Environment& env,
		const std::vector<std::string>& intensFiles,
		const std::vector<std::string>& labelFiles,
		int numReduceThreads,
		const SaveOption saveOption,
		const std::string& outputPath);

	// What the segmented 2D workflow sizes the GPU cache by, for its ROIs as the trivial pipeline
	// holds them: the largest ROI's pixel count and the most pixels a batch's clouds hold
	struct GpuCacheSizes
	{
		size_t roi_area, roicloud_len;
	};
	GpuCacheSizes gpu_cache_sizes (const Environment& env);

	// single-segment 2D workflow
	int processDataset_2D_wholeslide(
		Environment & env,
		const std::vector<std::string>& intensFiles,
		int n_threads,
		const SaveOption saveOption,
		const std::string& outputPath);

	// segmented 3D workflow
	int processDataset_3D_segmented(
		Environment & env, 
		const std::vector <Imgfile3D_layoutA>& intensFiles,
		const std::vector <Imgfile3D_layoutA>& labelFiles,
		int numReduceThreads,
		const SaveOption saveOption,
		const std::string& outputPath);

	// single-segment 3D workflow
	std::tuple<bool, std::optional<std::string>> processDataset_3D_wholevolume(
		Environment & env,
		const std::vector <std::string>& intensFiles,
		int n_threads,
		const SaveOption saveOption,
		const std::string& outputPath);

	std::string getPureFname(const std::string& fpath);
	bool gatherRoisMetrics(int slide_idx, const std::string& intens_fpath, const std::string& label_fpath, Environment & env, ImageLoader & L);
	bool gather_wholeslide_metrics(const std::string& intens_fpath, ImageLoader& L, LR& roi);
	bool gatherRoisMetrics_25D (Environment& env, size_t sidx, const std::string& intens_fpath, const std::string& mask_fpath, const std::vector<std::string>& z_indices);
	bool gatherRoisMetrics_3D (Environment& env, size_t sidx, const std::string& intens_fpath, const std::string& mask_fpath, size_t t_index, size_t channel);
	bool processTrivialRois (Environment& env, const std::vector<int>& trivRoiLabels, const std::string& intens_fpath, const std::string& label_fpath, size_t memory_limit);
	bool processTrivialRois_25D (Environment & env, const std::vector<int>& trivRoiLabels, const std::string& intens_fpath, const std::string& label_fpath, size_t memory_limit, const std::vector<std::string>& z_indices);
	bool processTrivialRois_3D (Environment & env, size_t sidx, size_t t_index, size_t channel, const std::vector<int>& trivRoiLabels, const std::string& intens_fpath, const std::string& label_fpath, size_t memory_limit);
	bool processNontrivialRois (Environment& env, const std::vector<int>& nontrivRoiLabels, const std::string& intens_fpath, const std::string& label_fpath);
	bool processNontrivialRois_3D (Environment& env, const std::vector<int>& nontrivRoiLabels, const std::string& intens_fpath, const std::string& label_fpath, size_t channel, size_t timeframe);
	// Allow-list of 3D feature classes whose osized_calculate() streams from the disk-backed voxel
	// cloud; used by processNontrivialRois_3D()'s per-feature out-of-core guard, and independently
	// unit-testable (see TEST_3D_OOC_GUARD_REJECTS_UNSUPPORTED_FEATURE).
	bool is_3d_ooc_supported (FeatureMethod* f);
	// Why a loader cannot feed an out-of-core pass, and what to do about it: shared by the
	// segmented and whole-volume refusals so the two cannot drift apart. The caller prefixes what
	// it was trying to featurize.
	std::string ooc_unstreamable_reason (ImageLoader& imlo);
	// Streams r.raw_voxels_NT from 'imlo' plane-by-plane; when wholevolume is true every voxel is
	// kept (no mask), otherwise only voxels matching r.label -- or, when singleroi is true, every
	// nonzero mask voxel, which is the ROI single-ROI mode's phase 1 measured. The cloud is on the grid the
	// volume was acquired on, whatever its spacing (r.spacing_*). Shared by the segmented and whole-volume
	// out-of-core paths (processNontrivialRois_3D, workflow_3d_whole.cpp's oversized branch).
	// Returns false without touching the cloud when the loader cannot be streamed within a bounded
	// footprint (it delivers the whole cube in one read, e.g. NIfTI), and false after
	// Nyxus::stream_volume_checked has reported an intensity/mask shape mismatch itself -- which is
	// why the callers' own refusal message is guarded by ImageLoader::streams_bounded().
	bool populate_3d_voxel_cloud (ImageLoader& imlo, LR& r, size_t channel, size_t timeframe, bool wholevolume,
		bool singleroi, const std::string& intens_fpath, const std::string& mask_fpath);
	// Runs every requested feature's out-of-core path over an already-populated r.raw_voxels_NT,
	// guarded by is_3d_ooc_supported(); writes into r.fvals via save_value(). Shared the same way.
	// Returns false once a feature fails (on the CLI build; under Python it raises), and the
	// callers then write no row for the ROI.
	bool run_3d_ooc_features (Environment& env, LR& r, ImageLoader& imloader);
	// Featurizes one slide of the whole-volume workflow and returns its status by value. Declared
	// here so a test can drive it directly: its refusal of a slide whose loader will not open is
	// not reachable through processDataset_3D_wholevolume, whose prescan rejects such a slide first.
	int featurize_3d_wv_thread (Environment& env, const std::vector<std::string>& intensFiles,
		const std::vector<std::string>& labelFiles, size_t slide_idx, size_t nf,
		const std::string& outputPath, bool write_apache, Nyxus::SaveOption saveOption);
	// Featurizes one slide of the 2D whole-slide workflow, reporting its status through 'rv'.
	// Declared here so a test can drive it directly: its refusal of a slide whose loader will
	// not open is not reachable through processDataset_2D_wholeslide, whose prescan rejects
	// such a slide first.
	void featurize_wsi_thread (Environment& env, const std::vector<std::string>& intensFiles,
		const std::vector<std::string>& labelFiles, size_t slide_idx, size_t nf,
		const std::string& outputPath, bool write_apache, Nyxus::SaveOption saveOption, int& rv);
	bool scan_trivial_wholeslide (LR& vroi, const std::string& intens_fpath, ImageLoader& ldr);	// reads pixels of whole slide 'intens_fpath' into virtual ROI 'vroi'
	bool scan_trivial_wholeslide_anisotropic (LR& vroi, const std::string& intens_fpath, ImageLoader& ldr, double aniso_x, double aniso_y);

	// Splits a 2D feature selection by what each family measures. 'on_grid' gets the families
	// defined on the image grid -- first-order (HISTOGRAM included), the intensity histogram, the
	// texture families, Gabor and the image-quality families -- which an anisotropic run computes
	// on the pixels as acquired.
	// 'as_acquired' gets the intensity-weighted features of the geometric families -- the EDGE_*
	// statistics, WEIGHTED_CENTROID_X/Y, MASS_DISPLACEMENT, the intensity moments IMOM_*, the radial
	// distribution and ZERNIKE2D -- which an anisotropic run measures on the pixels as acquired, as
	// pixels of the spacing's size (measure_as_acquired_2d): resampling copies some pixels and drops
	// others, and so would reweigh their intensities.
	// 'geometric' gets every other feature, each a measurement of the ROI's geometry in physical
	// space, which an anisotropic run computes on the cloud resampled by the spacing.
	void split_2d_selection (const FeatureSet& requested, FeatureSet& on_grid, FeatureSet& as_acquired, FeatureSet& geometric);
	// Measures the features 'as_acquired' enables over the ROI's cached pixels as acquired, as pixels
	// of size (ax, ay), and saves them to the ROI: coordinates, distances and angles are taken in
	// units of length, and a pixel weighs its intensity times its area. The edge statistics and
	// the moments take the contour of these pixels, which this traces; the radial distribution takes
	// the pixels alone; ZERNIKE2D takes the ROI's image matrix, which the caller builds.
	void measure_as_acquired_2d (const Environment& env, LR& r, const FeatureSet& as_acquired, double ax, double ay);
	// The as-acquired features (see split_2d_selection) of the contour and basic-morphology methods;
	// the moment, radial and Zernike methods' features are all as-acquired.
	constexpr std::initializer_list<Feature2D> as_acquired_contour_2d = { Feature2D::EDGE_INTEGRATED_INTENSITY,
		Feature2D::EDGE_MAX_INTENSITY, Feature2D::EDGE_MIN_INTENSITY, Feature2D::EDGE_MEAN_INTENSITY, Feature2D::EDGE_STDDEV_INTENSITY,
		Feature2D::EDGE_STDDEV_INTENSITY_BIASED };
	constexpr std::initializer_list<Feature2D> as_acquired_basic_morphology_2d = { Feature2D::WEIGHTED_CENTROID_X,
		Feature2D::WEIGHTED_CENTROID_Y, Feature2D::MASS_DISPLACEMENT };
	// The values of the features 'as_acquired' enables. The geometric pass runs the methods that
	// provide them whenever it needs the methods' other features, which overwrites them, so a caller
	// holds them across that pass and puts them back with restore_as_acquired_2d.
	std::vector<std::vector<double>> hold_as_acquired_2d (const LR& r, const FeatureSet& as_acquired);
	void restore_as_acquired_2d (LR& r, const FeatureSet& as_acquired, const std::vector<std::vector<double>>& held);
	// The RAM a trivial 2D ROI needs at once: on an anisotropic run the larger of its two passes,
	// the one over the pixels as acquired, which phase 1 measured, and the one over the cloud
	// resampled by aniso_x * aniso_y.
	size_t trivial_footprint_2d (const Environment& env, const LR& r, size_t n_rois);
	// Takes a 2D ROI's box and pixel count from the cloud the anisotropic scan just cached, for the
	// geometric families to measure. Returns false, touching nothing, for a ROI the resampling left
	// with no pixel.
	bool adopt_resampled_cloud_2d (LR& r);
	// Reports the geometric features 'geometric' enables as not available (NaN, which the writers
	// emit as the soft-NaN value) for a ROI the resampling at (ax, ay) left with no pixel, with a
	// warning that names it. Its grid features are measured as usual.
	void report_unmeasurable_geometry_2d (LR& r, const FeatureSet& geometric, double ax, double ay);
	// Whether a 2D feature method belongs to a family defined on the image grid (see
	// split_2d_selection): the out-of-core pass runs these over the pixels as acquired and every
	// other requested method, dependencies included, over the resampled ROI.
	bool is_grid_method_2d (FeatureMethod* f);
	// Whether every feature a 2D feature method provides is an as-acquired one (see
	// split_2d_selection), so the out-of-core resampled pass has nothing to run it for.
	bool is_as_acquired_method_2d (FeatureMethod* f);

	// The effective voxel spacing of slide `sidx`. Explicit --aniso* wins; else, when
	// --use-physical-spacing is on, the slide's OME PhysicalSize* ratio-normalized (min=1).
	// Returns false (and ax=ay=az=1) when the grid is effectively isotropic.
	bool resolve_slide_anisotropy (const Environment& env, size_t sidx, double& ax, double& ay, double& az);

	// The whole-volume ROI of slide 'sidx' as the prescan described it: extent, voxel count and
	// grey-level range, on the grid the volume was acquired on, and its voxel spacing.
	void init_wholevolume_vroi (const SlideProps& p, size_t sidx, LR& vroi);
	// The same rule for a caller that has the slide's properties but no Environment (the prescan).
	bool resolve_anisotropy (const AnisotropyOptions& aniso, bool use_physical_spacing, const SlideProps& p, double& ax, double& ay, double& az);

	// channel/timeframe select which C/T plane the whole-volume read assembles
	bool scan_trivial_wholevolume (LR& vroi, const std::string& intens_fpath, ImageLoader& ldr, size_t channel, size_t timeframe);

	bool scanTrivialRois_3D (Environment& env, const std::vector<int>& batch_labels, const std::string& intens_fpath, const std::string& label_fpath, size_t t_index, size_t channel);

	// Streams plane (channel, t_index) of the pair open in 'ilo' to 'sink' Z-plane by Z-plane
	// (ImageLoader::stream_volume_planes; the mask at the plane that pairs with it), refusing a
	// mask with more voxels than the intensity. A refusal is raised under Python and printed
	// otherwise, and false is returned. 'mask_fpath' is empty in whole-volume mode.
	bool stream_volume_checked (ImageLoader& ilo, size_t channel, size_t t_index, const std::string& intens_fpath, const std::string& mask_fpath,
		const std::function<void(size_t z, const std::vector<uint32_t>& int_plane, const std::vector<uint32_t>& seg_plane)>& sink);

	// Opens an intensity-mask pair in env.theImLoader with the intensity domain the prescan recorded
	// for slide 'slide_idx' (its range and load-time map). A bare SlideProps carries neither, and a
	// pair opened with one maps its grey levels differently from the prescan and from every other
	// pass over the slide. An index that names no scanned slide opens the pair bare.
	bool open_scanned_pair (Environment& env, int slide_idx, const std::string& intens_fpath, const std::string& label_fpath);
	void dump_roi_metrics (const int dim, const std::string& output_dir, const size_t ram_limit, const std::string& seg_fpath, const Uniqueids& uniqueLabels, const Roidata& roiData);
	void dump_roi_pixels (const int dim, const std::string& output_dir, const std::vector<int>& batch_labels, const std::string& seg_fpath, const Uniqueids& uniqueLabels, const Roidata& roiData);
	void dump_2d_image_with_halfcontour(
		const std::vector<PixIntens>& I, // border image
		const std::list<Pixel2>& unordered, // unordered contour pixels
		const std::vector<Pixel2>& ordered, // already ordered pixels
		const Pixel2& pxTip, // tip of ordering
		const int W,
		const int H,
		const std::string& head,
		const std::string& tail);
	void dump_2d_image_with_vertex_chain(
		const std::vector<PixIntens>& I,
		const std::vector<Pixel2>& V,
		const int W,
		const int H,
		const std::string& head,
		const std::string& tail);
	void dump_2d_image_with_vertex_set (
		const std::vector<PixIntens>& I,
		const std::list<Pixel2>& U,
		const int W,
		const int H,
		const std::string& head,
		const std::string& tail);
	void dump_2d_image_1d_layout(const std::vector<PixIntens>& I, const int W, const int H, const std::string& head, const std::string& tail);
	// Shows a message in CLI ('send_to_stderr': stdout or stderr) or Python terminal
	void sureprint(const std::string& msg, bool send_to_stderr=false);

	// in-memory functions
#ifdef WITH_PYTHON_H
	bool gatherRoisMetricsInMemory (Environment& env, const py::array_t<unsigned int, py::array::c_style | py::array::forcecast>& intens_image, const py::array_t<unsigned int, py::array::c_style | py::array::forcecast>& label_image, int start_idx);
	bool processIntSegImagePairInMemory (const std::string& intens_fpath, const std::string& label_fpath, int filepair_index, const std::string& intens_name, const std::string& seg_name);
	std::optional<std::string> processMontage (Environment& env, const py::array_t<unsigned int, py::array::c_style | py::array::forcecast>& intensFiles, const py::array_t<unsigned int, py::array::c_style | py::array::forcecast>& labelFiles, int numReduceThreads, const std::vector<std::string>& intensity_names,
		const std::vector<std::string>& seg_names, const SaveOption saveOption,  const std::string& outputPath="");
	bool processTrivialRoisInMemory (Environment& env, const std::vector<int>& trivRoiLabels, const py::array_t<unsigned int, py::array::c_style | py::array::forcecast>& intens_fpath, const py::array_t<unsigned int, py::array::c_style | py::array::forcecast>& label_fpath, int start_idx, size_t memory_limit);
	bool scanTrivialRoisInMemory (const std::vector<int>& batch_labels, const py::array_t<unsigned int, py::array::c_style | py::array::forcecast>& intens_images, const py::array_t<unsigned int, py::array::c_style | py::array::forcecast>& label_images, int start_idx, Environment & env);
#endif

	// 2 scenarios of saving a result of feature calculation of a label-intensity file pair: saving to a CSV-file and saving to a matrix to be later consumed by a Python endpoint
	std::string get_feature_output_fname (Environment& env, const std::string& intFpath, const std::string& segFpath);
	// thread c_index alongside t_index so the output carries the channel column
	bool save_features_2_csv (Environment & env, const std::string & intFpath, const std::string & segFpath, const std::string & outputDir, size_t t_index, size_t c_index, bool need_aggregation);
	bool save_features_2_csv_wholeslide (Environment & env, const LR & r, const std::string & ifpath, const std::string & mfpath, const std::string & outdir, size_t t_index, size_t c_index);
	bool save_features_2_buffer (ResultsCache &results_cache, Environment &env, size_t t_index, size_t c_index);
	bool save_features_2_buffer_wholeslide(
		ResultsCache& rescache,
		Environment& env,
		const LR& r,
		const std::string& ifpath,
		const std::string& mfpath,
		size_t t_index,
		size_t c_index);
	std::tuple<bool, std::optional<std::string>> save_features_2_apache_wholeslide (Environment & env, const LR & wsi_roi, const std::string & wsi_path, size_t t_index, size_t c_index);

	std::vector<FTABLE_RECORD> get_feature_values (
		Environment & env,
		const FeatureSet & user_selected_features,
		const Uniqueids & uniqueLabels,
		const Roidata & roiData,
		const Dataset & dataset,
		size_t t_index,
		size_t c_index);

	std::vector<FTABLE_RECORD> get_feature_values_roi (
		Environment & env,
		const FeatureSet & fset,
		const LR& r,
		const std::string & ifpath,
		const std::string & mfpath,
		size_t t_index,
		size_t c_index);

	std::vector<std::string> get_header (Environment & env);
	/// @brief Number of output columns of a per-direction 3D code (plain 3D GLCM and GLRLM), 0 for any other code
	int n_direction_columns_3d (int fc);

	// Pads 'vv' with zeros to the number of columns the writers give feature 'fc'
	void pad_to_columns (std::vector<double>& vv, Environment& env, int fc);
	std::string get_arrow_filename(const std::string& output_path, const std::string& default_filename, const SaveOption& arrow_file_type);

	void init_slide_rois (std::unordered_set<int> & uniqueLabels, std::unordered_map<int, LR> & roiData);
	void clear_slide_rois (Uniqueids& L, Roidata& D);

	void update_label(int x, int y, int label, PixIntens intensity);
	void update_label_parallel(int x, int y, int label, PixIntens intensity);

	void print_label_stats();
	void print_by_label(const char* featureName, std::unordered_map<int, StatsInt> L, int numColumns = 8);
	void print_by_label(const char* featureName, std::unordered_map<int, StatsReal> L, int numColumns = 4);

	void reduce_by_feature (Environment & env, int nThr, int min_online_roi_size);
	void reduce_trivial_rois (std::vector<int>& PendingRoisLabels);
	void reduce_trivial_rois_manual (std::vector<int>& PendingRoisLabels, Environment & env);
	void reduce_trivial_wholeslide (Environment & env, LR & slideroi);
	void reduce_trivial_3d_wholevolume (Environment & env, LR& r);
	void reduce_neighbors_and_dependencies_manual (Environment & env);

	void init_label_record_hierarchical (LR& lr, const std::string& segFile, const std::string& intFile, int x, int y, int label, PixIntens intensity);
	void init_label_record_3(LR& lr, int x, int y, PixIntens intensity);
	void init_label_record_3D (
		/*out*/
		LR& roi, 
		/*in*/
		int x, int y, int z, int label, PixIntens intensity);
	void update_label_record_2(LR& lr, int x, int y, int label, PixIntens intensity);
	void update_label_record_3(LR& lr, int x, int y, PixIntens intensity);
	void update_label_record_3D (LR& lr, int x, int y, int z, int label, PixIntens intensity);

	void allocateTrivialRoisBuffers (const std::vector<int>& roi_labels, Roidata& roi_data, CpusideCache& hostside);
	void allocateTrivialRoisBuffers_3D (const std::vector<int>& roi_labels, Roidata& roiData, CpusideCache& hostside);
	void freeTrivialRoisBuffers (const std::vector<int>& roi_labels, Roidata& roi_data);
	void freeTrivialRoisBuffers_3D (const std::vector<int>& roi_labels, Roidata& roi_data);

	// Label data
	/// @brief Feeds a pixel to image measurement object to gauge the image RAM footprint without caching the pixel. Updates 'uniqueLabels' and 'roiData'.
	/// @param x -- x-coordinate of the pixel in the image
	/// @param y -- y-coordinate of the pixel in the image
	/// @param label -- label of pixel's segment 
	/// @param intensity -- pixel's intensity
	void feed_pixel_2_metrics (
		// modified
		std::unordered_set<int> & uniqueLabels,
		std::unordered_map <int, LR> & roiData,
		// in
		int x, int y, PixIntens intensity, int label, int slide_idx);
	void feed_pixel_2_metrics_3D (
		// modified
		std::unordered_set<int> & uniqueLabels,
		std::unordered_map <int, LR> & roiData,
		// in
		int x, int y, int z, PixIntens intensity, int label, int sidx);

	/// @brief Copies a pixel to the ROI's cache. 
	/// @param x -- x-coordinate of the pixel in the image
	/// @param y -- y-coordinate of the pixel in the image
	/// @param label -- label of pixel's segment 
	/// @param intensity -- pixel's intensity
	void feed_pixel_2_cache_LR (int x, int y, PixIntens intensity, LR& r);
	void feed_pixel_2_cache_3D_LR (int x, int y, int z, PixIntens intensity, LR& r);

	// Nested ROI

	using NestableRois = std::unordered_map<int, NestedLR>;
	extern std::unordered_map <std::string, NestableRois> nestedRoiData;
	void save_nested_roi_info(std::unordered_map <std::string, NestableRois>& dst_nestedRoiData, const std::unordered_set<int>& src_labels, std::unordered_map <int, LR>& src_roiData, const Dataset& ds);

	bool mine_segment_relations2 (Environment& env, const std::vector <std::string>& label_files);

	/// @brief Writes the nested feature table of parents 'P' and their children 'C' to
	/// 'outdir'/'parentFname'_nested_features.csv, reading each ROI's record from its feature CSV.
	bool aggregate_features2 (Environment& env, NestableRois& P, NestableRois& C, const std::string& outdir, const std::string& parentFname, const NestedRoiOptions::Aggregations& aggr, int verbose_level);

} // namespace Nyxus
