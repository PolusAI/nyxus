#pragma once

// Shared fixture for the 3D NGTDM tests: the phantom the oracle assertions run on, the settings
// recipes, and the mock 3D workflow that turns a phantom plus a settings vector into computed
// feature values.
//
// Fixtures only, no reference data (SPEC 6.3.1) -- the oracle file and the regression file each keep
// their own table beside the assertions that read it.

// What this header includes is what it spells. <string>, <tuple> and <vector> stay because nothing
// here supplies them explicitly -- they are reachable only by accident through roi_cache.h, which is
// the case the include-hygiene rule says to keep rather than strip. The three files that include
// this one repeat none of it.
#include <gtest/gtest.h>
#include <algorithm>                          // std::min, std::max in make_ngtdm_3d_edge_roi
#include <string>                             // the helpers' parameters and return types
#include <tuple>                              // get_3d_compat_ngtdm_phantom's return type
#include <vector>

#include "../src/nyx/features/3d_ngtdm.h"     // D3_NGTDM_feature, and SimpleCube / PixIntens with it
#include "../src/nyx/helpers/fsystem.h"       // fs::path, fs::exists
#include "test_main_nyxus.h"                  // agrees_gt, <cmath>, <iostream>, and the Environment / globals / roi_cache graph

// The 4x4x3 NGTDM compatibility phantom: one populated slice of 16 voxels between two all-zero
// slices, every voxel labelled 57. Its intensities are the discrete levels 0..5, and binWidth=1
// discretisation maps those to 1..6 -- the same levels Nyxus' numbering from 1 at the ROI's lowest
// produces, which is what makes a PyRadiomics run and a Nyxus run directly comparable on it.
//
// The mask has no background voxel at all, which PyRadiomics' own loader rejects; the generator
// reaches RadiomicsNGTDM directly for that reason
// (tests/vetting/audit/ngtdm_3d_pyradiomics_vetting_report.md).
static std::tuple<std::string, std::string, int> get_3d_compat_ngtdm_phantom()
{
	// physical paths of the phantoms
	fs::path this_fpath(__FILE__);
	fs::path pp = this_fpath.parent_path();

	fs::path f1("/data/nifti/compat_int/compat_int_ngtdm_3d.nii");
	fs::path i_phys_path = (pp.string() + f1.make_preferred().string());

	fs::path f2("/data/nifti/compat_seg/compat_seg_ngtdm_3d.nii");
	fs::path m_phys_path = (pp.string() + f2.make_preferred().string());

	std::string ipath = i_phys_path.string(),
		mpath = m_phys_path.string();

	return { ipath, mpath, 57 };
}

// The NGTDM ball phantom, 9x9x9, which holds three ROIs.
//
// Label 57 is a digital ball of radius 3 -- 123 voxels in a 7x7x7 bounding box, so 64% of the box is
// background, and 18 of the ROI's own voxels are at intensity 0, the value the cube gives background.
// It is the fixture the phantom above cannot be: a neighbourhood that reached past the ROI into its
// bounding box, or that told ROI from background by value, moves every number this one produces.
// Intensities are 0..5 as above, so binWidth=1 and Nyxus' numbering from 1 at the ROI's lowest
// again agree on 1..6.
//
// Label 58 is two voxels at opposite corners of the volume, (0,0,0) at 0 and (8,8,8) at 2. Neither
// is within any neighbourhood of the other, so no voxel of that ROI has a neighbour.
//
// Label 59 (get_3d_ngtdm_ball_phantom_mixed_label) is a ROI with both kinds of voxel: a chain of three
// along x at (0,0,5..7), levels 3, 0, 3, each with a neighbour in the chain, and a lone voxel at
// (8,0,0), level 2, that no other voxel of the ROI reaches at radius 1. Level 2 is the lone voxel's
// alone, so its NGTDM row is empty while the ROI still has a matrix.
//
// All three are made by tests/vetting/oracles/gen_ngtdm3d_pyradiomics.py (make_ball_phantom), which
// also checks the committed files against it.
static std::tuple<std::string, std::string, int, int> get_3d_ngtdm_ball_phantom()
{
	fs::path this_fpath(__FILE__);
	fs::path pp = this_fpath.parent_path();

	fs::path f1("/data/nifti/compat_int/compat_int_ngtdm_3d_ball.nii");
	fs::path f2("/data/nifti/compat_seg/compat_seg_ngtdm_3d_ball.nii");

	return { pp.string() + f1.make_preferred().string(), pp.string() + f2.make_preferred().string(), 57, 58 };
}

static int get_3d_ngtdm_ball_phantom_mixed_label() { return 59; }

// The settings a 3D NGTDM assertion runs on. 'ngtdm_greydepth' is the family's own binning
// (0 = none, i.e. the raw levels; a positive value is a MATLAB-style bin count) and 'ngtdm_radius'
// is the Chebyshev radius of the neighbourhood.
//
// NGTDM_RADIUS must be >= 1. At 0 the neighbourhood loop visits only the centre voxel, which it
// skips, so no voxel gets a dependency, the matrix stays empty and every feature comes back NaN.
// A settings vector built here starts zero-filled, so every caller states the radius; the default a
// real run gets is Environment::compile_feature_settings()' business, and
// test_3d_ngtdm_default_radius_mechanics is what holds it to 1.
static Fsettings make_ngtdm3d_settings (int greydepth, int ngtdm_greydepth, int ngtdm_radius)
{
	Fsettings s;
	s.resize((int)NyxSetting::__COUNT__);
	s[(int)NyxSetting::SOFTNAN].rval = 0.0;
	s[(int)NyxSetting::TINY].rval = 0.0;
	s[(int)NyxSetting::SINGLEROI].bval = false;
	s[(int)NyxSetting::GREYDEPTH].ival = greydepth;
	s[(int)NyxSetting::PIXELSIZEUM].rval = 100;
	s[(int)NyxSetting::PIXELDISTANCE].ival = 5;
	s[(int)NyxSetting::USEGPU].bval = false;
	s[(int)NyxSetting::VERBOSLVL].ival = 0;
	s[(int)NyxSetting::IBSI].bval = false;
	s[(int)NyxSetting::NGTDM_GREYDEPTH].ival = ngtdm_greydepth;
	s[(int)NyxSetting::NGTDM_RADIUS].ival = ngtdm_radius;
	return s;
}

// The NGTD matrix a run built, copied out of the feature object: the grey levels it indexed, their
// n_i, p_i and s_i, the count of voxels having a neighbour, and Ngp, the count of levels whose row is
// non-empty. The five features are contractions of this table, so an assertion on it is an assertion
// on what produced them.
struct Ngtdm3dMatrix
{
	std::vector<PixIntens> I;
	std::vector<int> N;
	std::vector<double> P, S;
	int Nvp = 0;
	int Ngp = 0;
};

// One row of an NGTDM as an oracle table pins it: the grey level, the number of voxels carrying it
// that have at least one neighbour, that count as a fraction of all such voxels, and the sum over them
// of the absolute difference between the level and its neighbourhood mean.
struct Ngtdm3dMatrixRow
{
	unsigned int level;
	int n;
	double p;
	double s;
};

// Mocks the 3D workflow on one phantom ROI, copying the computed feature values into 'fvals' (indexed
// by Nyxus 3D feature code) and the ROI's voxel cube into 'cube'. One place for the four-step prescan
// / metrics / voxel-cloud / buffer sequence, so the oracle and regression assertions cannot drift
// apart in it.
//
// The cube is handed back so an assertion about the NGTD matrix works from the voxels this
// featurisation actually read, rather than from a second, hand-written copy of them: two assertions
// that describe one run have to be reading one run (SPEC 5.2). 'matrix', when asked for, is the
// matrix that run built -- the state the five feature values came out of, not a rebuild of it.
static void extract_3d_ngtdm (
	std::vector<std::vector<double>>& fvals,
	SimpleCube<PixIntens>& cube,
	const std::string& ipath,
	const std::string& mpath,
	int label,
	const Fsettings& s,
	Ngtdm3dMatrix* matrix = nullptr)
{
	ASSERT_TRUE(fs::exists(ipath));
	ASSERT_TRUE(fs::exists(mpath));

	Environment e;

	// (1) slide -> dataset -> prescan
	e.dataset.dataset_props.reserve(1);
	SlideProps& sp = e.dataset.dataset_props.emplace_back(ipath, mpath);
	ASSERT_TRUE(scan_slide_props(sp, 3, e.anisoOptions, e.use_physical_spacing(), e.fpimageOptions, e.resultOptions.need_annotation()));
	e.dataset.update_dataset_props_extrema();

	// (2) properties of specific ROIs sitting in 'e.uniqueLabels'
	clear_slide_rois(e.uniqueLabels, e.roiData);
	ASSERT_TRUE(gatherRoisMetrics_3D(e, 0/*slide_index*/, ipath, mpath, 0/*t_index*/, 0/*channel*/));

	// (3) voxel clouds
	std::vector<int> batch = { label };   // expecting this roi label after metrics gathering
	ASSERT_TRUE(scanTrivialRois_3D(e, batch, ipath, mpath, 0/*t_index*/, 0/*channel*/));

	// (4) buffers
	ASSERT_NO_THROW(allocateTrivialRoisBuffers_3D(batch, e.roiData, e.hostCache));

	// (5) feature extraction
	LR& r = e.roiData[label];
	ASSERT_NO_THROW(r.initialize_fvals());
	D3_NGTDM_feature f;
	ASSERT_NO_THROW(f.calculate(r, s));
	f.save_value(r.fvals);

	fvals = r.fvals;
	cube = r.aux_image_cube;

	if (matrix)
		*matrix = { f.get_levels(), f.get_N(), f.get_P(), f.get_S(), f.get_Nvp(), f.get_Ngp() };
}

// bench_ngtdm3d_edge_rois: small volumes that reach the edges of the NGTDM definitions, built in
// memory rather than read from a file. Each is a list of planes, z = 0 first; each plane is rows of
// characters, '.' outside the ROI and a digit the voxel's intensity. None fills its bounding box and
// none is symmetric. tests/vetting/oracles/ngtdm_edge_rois.py parses these arrays out of this file,
// so the oracle generators and the tests read the same voxels.
//
// shape: three planes, levels 1..4, every voxel with a ROI neighbour.
static const std::vector<std::vector<std::string>> ngtdm_3d_edge_roi_shape =
{
	{ "1223",
	  "3141",
	  "22.." },
	{ "4313",
	  ".432",
	  "13.." },
	{ "213.",
	  "42..",
	  "...." }
};

// constant: two planes of one intensity. Every s_i is 0 and N_g,p is 1.
static const std::vector<std::vector<std::string>> ngtdm_3d_edge_roi_constant =
{
	{ "555",
	  "5.." },
	{ "55.",
	  "..." }
};

// single_active_level: a 2x2 block of level 1 and a voxel of level 2 with no ROI neighbour, so N_g,p
// is 1 although the ROI has two levels.
static const std::vector<std::vector<std::string>> ngtdm_3d_edge_roi_single_active_level =
{
	{ "11..2",
	  "11..." }
};

// equal_weighted_levels: four voxels of level 1 and two of level 2, all with a ROI neighbour, so
// 1 * p_1 = 2 * p_2 and the denominator of busyness is 0 while N_g,p is 2.
static const std::vector<std::vector<std::string>> ngtdm_3d_edge_roi_equal_weighted_levels =
{
	{ "1112",
	  "1..2" }
};

// The ROI an edge volume describes, every intensity raised by 'offset', as the 3D workflow would hand
// it to the feature: the voxel cloud, the bounding box, the intensity range, the dense cube, and the
// disk-backed cloud osized_calculate() streams. 'tag' names the disk-backed cloud's file.
static void make_ngtdm_3d_edge_roi (LR& r, const std::vector<std::vector<std::string>>& planes, unsigned int offset, const std::string& tag)
{
	bool first = true;
	for (size_t z = 0; z < planes.size(); z++)
		for (size_t y = 0; y < planes[z].size(); y++)
			for (size_t x = 0; x < planes[z][y].size(); x++)
			{
				if (planes[z][y][x] == '.')
					continue;
				const PixIntens v = (PixIntens) (planes[z][y][x] - '0') + offset;
				r.raw_pixels_3D.push_back (Pixel3 (x, y, z, v));
				if (first)
				{
					r.aabb.init_x ((StatsInt) x); r.aabb.init_y ((StatsInt) y); r.aabb.init_z ((StatsInt) z);
					r.aux_min = r.aux_max = v;
					first = false;
				}
				else
				{
					r.aabb.update_x ((StatsInt) x); r.aabb.update_y ((StatsInt) y); r.aabb.update_z ((StatsInt) z);
					r.aux_min = (std::min) (r.aux_min, v);
					r.aux_max = (std::max) (r.aux_max, v);
				}
			}
	r.aux_area = (unsigned int) r.raw_pixels_3D.size();
	r.aux_image_cube.calculate_from_pixelcloud (r.raw_pixels_3D, r.aabb);

	r.raw_voxels_NT.init (r.label, tag);
	for (StatsInt z = r.aabb.get_zmin(); z <= r.aabb.get_zmax(); z++)
	{
		r.raw_voxels_NT.begin_slab ((size_t) z);
		for (const auto& p : r.raw_pixels_3D)
			if (p.z == z)
				r.raw_voxels_NT.add_voxel (p);
	}
}

// The five 3D NGTDM values of an edge volume under 's', in RAM (calculate) or streamed from the
// disk-backed cloud (osized_calculate), indexed by Feature3D.
static std::vector<std::vector<double>> ngtdm_3d_edge_roi_values (const std::vector<std::vector<std::string>>& planes,
	unsigned int offset, const Fsettings& s, bool out_of_core)
{
	LR r (1);
	make_ngtdm_3d_edge_roi (r, planes, offset, "ngtdm3d_edge_roi");
	r.initialize_fvals();
	D3_NGTDM_feature f;
	if (out_of_core)
	{
		ImageLoader dummy;	// osized_calculate reads the cloud, not the loader
		f.osized_calculate (r, s, dummy);
	}
	else
		f.calculate (r, s);
	f.save_value (r.fvals);
	r.raw_voxels_NT.clear();
	return r.fvals;
}

// The settings and paths the edge volumes are asserted under: no binning and IBSI mode, at the ROI's
// own intensities and raised by 9, in RAM and out of core. IBSI and PyRadiomics number the grey
// levels from 1 at the ROI's lowest, so one reference value holds for all eight. The soft-NaN value
// is a sentinel no NGTDM feature takes, so a feature IBSI defines as 0 cannot pass by coming out
// undefined.
struct Ngtdm3dEdgeConfig
{
	std::string name;
	Fsettings s;
	unsigned int offset;
	bool out_of_core;
};

static std::vector<Ngtdm3dEdgeConfig> ngtdm_3d_edge_configs()
{
	Fsettings raw = make_ngtdm3d_settings (100/*greydepth*/, 0/*no ngtdm binning*/, 1/*radius*/);
	raw[(int)NyxSetting::SOFTNAN].rval = -12345.0;
	Fsettings ibsi = raw;
	ibsi[(int)NyxSetting::IBSI].bval = true;

	std::vector<Ngtdm3dEdgeConfig> out;
	for (bool ooc : { false, true })
		for (unsigned int offset : { 0u, 9u })
		{
			const std::string where = std::string (ooc ? "ooc" : "ram") + (offset ? "+9" : "");
			out.push_back ({ "greydepth0 " + where, raw, offset, ooc });
			out.push_back ({ "ibsi " + where, ibsi, offset, ooc });
		}
	return out;
}

// Resolves a 3D feature name to its code and checks it is the one the caller expects, so a renamed
// or re-ordered enum cannot silently move an assertion onto a different feature.
static void resolve_3d_ngtdm_fcode (int& fcode, const Nyxus::Feature3D& expecting_fcode, const std::string& fname)
{
	Environment e;
	fcode = -1;
	ASSERT_TRUE(e.theFeatureSet.find_3D_FeatureByString(fname, fcode));
	ASSERT_TRUE((int)expecting_fcode == fcode);
}
