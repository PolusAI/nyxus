#include <algorithm>
#include <sstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_set>
#include <unordered_map>

#ifdef WITH_PYTHON_H
	#include <pybind11/pybind11.h>
#endif

#include "../nested_roi.h"
#include "../dirs_and_files.h"
#include "../image_loader1x.h"
#include "../results_cache.h"
#include "../volume_walk.h"
#include "../helpers/fsystem.h"
#include "../helpers/helpers.h"

namespace Nyxus
{
	/// @brief ROI cache structure initializer for nested ROI functionality (Python class NyxusHie, nyxushie CLI)
	void init_label_record_hierarchical (HieLR& r, const std::string& segFile, const std::string& intFile, int x, int y, int label, PixIntens intensity, unsigned int tile_index)
	{
		r.init_aabb(x, y);
		r.n_pixels = 1;

		// Cache the ROI label
		r.label = label;

		// File names
		r.segFname = segFile;
	}

	/// @brief ROI cache structure updater for nested ROI functionality (Python class NyxusHie, nyxushie CLI)
	void update_label_record_2 (HieLR& lr, int x, int y, int label, PixIntens intensity, unsigned int tile_index)
	{
		lr.update_aabb(x, y);
		lr.n_pixels++;
	}

	/// @brief Pixel feeder for nested ROI functionality (Python class NyxusHie, nyxushie CLI)
	void feed_pixel_2_metrics_H(
		std::unordered_set <int>& UL, // unique labels
		std::unordered_map <int, HieLR>& RD,	// ROI data
		int x, int y, int label, unsigned int tile_index)
	{
		if (UL.find(label) == UL.end())
		{
			// Remember this label
			UL.insert(label);

			// Initialize the ROI label record
			HieLR newData;
			init_label_record_hierarchical (newData, theParFname, "no2ndfile", x, y, label, 999/*dummy intensity*/, tile_index);
			RD[label] = newData;
		}
		else
		{
			// Update basic ROI info (info that doesn't require costly calculations)
			HieLR& existingData = RD[label];
			update_label_record_2(existingData, x, y, label, 999/*dummy intensity*/, tile_index);
		}
	}

	void readDirectoryFiles_2D(const std::string& dir, const std::string& file_pattern, std::vector<std::string>& fullpaths, std::vector<std::string>& purefnames);

}

using namespace Nyxus;

/// @brief Gathers online morphological properties for nested ROI functionality (Python class NyxusHie, nyxushie CLI)
bool gatherRoisMetrics_H(const std::string& fpath, std::unordered_set <int>& uniqueLabels, std::unordered_map <int, HieLR>& roiData)
{
	Nyxus::theParFname = fpath;

	int lvl = 0, // Pyramid level
		lyr = 0; //	Layer

	// Open a mask image
	ImageLoader1x imlo;
	FpImageOptions fpopt;
	fpopt.set_target_dyn_range(1e4);	// some default range
	bool ok = imlo.open (fpath, fpopt);
	if (!ok)
	{
		std::stringstream ss;
		ss << "Error opening file " << fpath;
#ifdef WITH_PYTHON_H
		throw std::runtime_error (ss.str());
#endif
		std::cerr << ss.str() << "\n";
		return false;
	}

	// Read the tiff
	size_t ntHor = imlo.get_num_tiles_hor(),	// tiles across a row
		ntVert = imlo.get_num_tiles_vert(),	// tiles down a column
		th = imlo.get_tile_height(),
		tw = imlo.get_tile_width(),
		fullwidth = imlo.get_full_width(),
		fullheight = imlo.get_full_height();

	int cnt = 1;
	for (unsigned int row = 0; row < ntVert; row++)
		for (unsigned int col = 0; col < ntHor; col++)
		{
			// Fetch the tile 
			ok = imlo.load_tile(row, col);
			if (!ok)
			{
				std::stringstream ss;
				ss << "Error fetching tile row=" << row << " col=" << col;
#ifdef WITH_PYTHON_H
				throw std::runtime_error (ss.str());
#endif	
				std::cerr << ss.str() << "\n";
				return false;
			}

			// Get ahold of tile's pixel buffer
			auto tileIdx = row * ntHor + col;
			auto data = imlo.get_tile_buffer();

			// 1st image -> uniqueLabels1, roiData1, from the tile's pixels inside the image
			Nyxus::walk_tile_pixels (row, col, tw, th, fullwidth, fullheight, [&](size_t i, size_t x, size_t y)
			{
				// Skip non-mask pixels
				auto label = data[i];
				if (label != 0)
				{
					// Update pixel's ROI metrics
					Nyxus::feed_pixel_2_metrics_H(uniqueLabels, roiData, (int) x, (int) y, label, tileIdx); // Updates 'uniqueLabels' and 'roiData'
				}
			});

#ifdef WITH_PYTHON_H
			if (PyErr_CheckSignals() != 0)
				throw pybind11::error_already_set();
#endif

			// Show stayalive progress info
			//--disabled for nested ROI cli and py-api-- if (cnt++ % 4 == 0) VERBOSLVL1(std::cout << "\t" << int((row * ntHor + col) * 100 / float(ntHor * ntVert) * 100) / 100. << "%\t" << uniqueLabels.size() << " ROIs" << "\n");
		}

	imlo.close();
	return true;
}

/// @brief Scans a pair of mask image files 'par_fname' (parent segments) and 'chi_fname' (child segments) and searches segments in 'par_fname' enveloping segments in 'chi_fname'
/// @param P Output vector of segments in 'par_fname' enveloping at least 1 segment in 'chi_fname'
/// @param par_fname Mask image of parent segments e.g. cell membrane
/// @param chi_fname Mask image of child segments e.g. cell nuclei
/// @return Vector of parent segment labels 'P'
bool find_hierarchy (std::vector<int>& P, const std::string& par_fname, const std::string& chi_fname, int verbosity_level)
{
	if (verbosity_level >= 1)
		std::cout << "\nUsing \n\t" << par_fname << " as container (parent) segment provider, \n\t" << chi_fname << " as child segment provider\n";

	// Cache the file names to be picked up by labels to know their file origin
	fs::path parPath(par_fname), chiPath(chi_fname);

	// scan parent segments
	gatherRoisMetrics_H(parPath.string(), uniqueLabels1, roiData1);

	// scan child segments
	gatherRoisMetrics_H(chiPath.string(), uniqueLabels2, roiData2);

	size_t n_orphans = 0, n_non_orphans = 0;
	for (auto l_chi : Nyxus::uniqueLabels2)
	{
		HieLR& r_chi = Nyxus::roiData2[l_chi];
		bool parFound = false;
		for (auto l2 : Nyxus::uniqueLabels1)
		{
			HieLR& r_par = Nyxus::roiData1[l2];

			// A child belongs to a parent whose pixel box contains the child's: the boxes the
			// gather fills (ph_aabb), in the masks' pixel coordinates
			if (r_par.ph_aabb.contains (r_chi.ph_aabb))
			{
				r_par.child_segs.push_back(l_chi);
				n_non_orphans++;
				parFound = true;
			}
		}

		if (parFound == false)
			n_orphans++;
	}

	// Build the parents set
	if (verbosity_level >= 1)
		std::cout << "Containers (parents):\n";
	int ordn = 1;
	for (auto l_par : Nyxus::uniqueLabels1)
	{
		HieLR& r_par = Nyxus::roiData1[l_par];
		if (r_par.child_segs.size())
		{
			P.push_back(l_par);
			//--Diagnostic--	std::cout << "\t(" << ordn++ << ")\t" << l_par << " : " << r_par.child_segs.size() << " ch\n";
		}
	}

	// Optional - find the max # of child segments to know how many children columns we have across the image
	size_t max_n_children = 0;
	for (auto l_par : Nyxus::uniqueLabels1)
	{
		HieLR& r_par = Nyxus::roiData1[l_par];
		max_n_children = std::max(max_n_children, r_par.child_segs.size());
	}
	if (verbosity_level >= 1)
		std::cout << "\n# explained = " << n_non_orphans << "\n# orphans = " << n_orphans << "\nmax # children per container = " << max_n_children << "\n";

	return true;
}

/// @brief Save results of one set of parents to the results cache
bool 	output_roi_relational_table_2_rescache (
	const std::vector<int>& P, 
	ResultsCache& rescache)
{
	// One row per relation (none when no child lies in a parent), in the header's order: Image, Child_Image, Parent_Label, Child_Label, Child_Pixels
	for (auto l_par : P)
	{
		HieLR& r = Nyxus::roiData1[l_par];
		for (auto l_chi : r.child_segs)
		{
			const HieLR& r_chi = Nyxus::roiData2[l_chi];
			rescache.add_string(r.segFname);
			rescache.add_string(r_chi.segFname);
			rescache.add_numeric(l_par);
			rescache.add_numeric(l_chi);
			rescache.add_numeric((double) r_chi.n_pixels);
			rescache.inc_num_rows();
		}
	}

	return true;
}

/// @brief Finds related (nested) segments and sets global variables 'pyHeader', 'pyStrData', and 'pyNumData' consumed by Python binding function findrelations_imp()
//
// note: requires a cleared results buffer
//
bool mine_segment_relations (
	ResultsCache & theResultsCache,
	const std::string& label_dir,
	const std::string& parent_file_pattern,
	const std::string& child_file_pattern,
	int verbosity_level)
{

	std::vector<std::string> parentFiles, pureFnames;
	readDirectoryFiles_2D (label_dir, parent_file_pattern, parentFiles, pureFnames);

	std::vector<std::string> childFiles;
	readDirectoryFiles_2D (label_dir, child_file_pattern, childFiles, pureFnames);

	// The i-th parent mask pairs with the i-th child mask in name order; a directory lists its
	// files in an order of the file system's own
	std::sort (parentFiles.begin(), parentFiles.end());
	std::sort (childFiles.begin(), childFiles.end());

	// Check if the dataset is meaningful
	if (parentFiles.size() == 0)
	{
		throw std::runtime_error("No parent files to process");
	}

	if (childFiles.size() == 0)
	{
		throw std::runtime_error("No child files to process");
	}

	if(childFiles.size() != parentFiles.size())
	{
		throw std::runtime_error("Parent and child channels must have the same number of files");
	}

	// Prepare the header
	theResultsCache.clear();
	theResultsCache.add_to_header({ "Image", "Child_Image", "Parent_Label", "Child_Label", "Child_Pixels" });

	// Mine parent-child relations 
	for (int i = 0; i < parentFiles.size(); ++i)
	{
		auto parFname = parentFiles[i];
		auto chiFname = childFiles[i];

		// Diagnostic
		//if (verbosity_level >= 1)
		//	std::cout << stem << "\t" << parent_channel << ":" << child_channel << "\n";	

		// Clear reference tables
		uniqueLabels1.clear();
		uniqueLabels2.clear();
		roiData1.clear();
		roiData2.clear();

		// Analyze geometric relationships and recognize the hierarchy
		std::vector<int> P;	// parents
		bool ok = find_hierarchy(P, parFname, chiFname, verbosity_level);
		if (!ok)
		{
			std::stringstream ss;
			ss << "Error finding hierarchy based on files " << parFname << " as parent and " << chiFname << " as children";
			throw std::runtime_error(ss.str());
		}

		// Output the relational table to object 'theResultsCache'
		ok = output_roi_relational_table_2_rescache (P, theResultsCache);
		if (!ok)
			throw std::runtime_error("Error creating relational table of segments");
	}

	return true;	// success
}