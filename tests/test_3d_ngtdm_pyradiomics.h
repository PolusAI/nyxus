#pragma once

// 3D NGTDM vs PyRadiomics 3.0.1 on the NGTDM compatibility phantom.
//
// Recipe ngtdm3d.pyradiomics_binwidth1: bench_compat_ngtdm_3d (label 57) with binWidth=1,
// distances=[1], no resampling, imageType=Original; on the Nyxus side GREYDEPTH=100, IBSI=false,
// NGTDM_GREYDEPTH=0 (no binning) and NGTDM_RADIUS=1. Both sides work on the grey levels 1..6.
//
// Recipe ngtdm3d.pyradiomics_binwidth1_r2 is the same phantom and the same binning at
// NGTDM_RADIUS=2, against PyRadiomics distances=[1, 2]. PyRadiomics' distances names Chebyshev
// shells rather than a radius, so distances=[2] would be the shell at exactly 2 and would drop the
// 26 offsets at distance 1, while Nyxus scans the solid cube -2..2; the generator measures both
// readings so the recipe's distances list is a measurement and not a reading of the documentation.
//
// Recipe ngtdm3d.pyradiomics_binwidth1_ball is the radius-1 recipe on the NGTDM ball phantom, a ROI
// that does not fill its bounding box. The compatibility phantom is its own bounding box, so only
// this recipe holds the neighbourhood to the ROI.
//
// Goldens and their reproduction: tests/vetting/oracles/gen_ngtdm3d_pyradiomics.py, which also
// re-verifies every pin below. Measurements and the PyRadiomics-loader limitation this phantom runs
// into: tests/vetting/audit/ngtdm_3d_pyradiomics_vetting_report.md.

// Only what nothing this file already includes supplies: <algorithm> and <unordered_set> for the
// sorted-unique-level list the matrix assertion builds, <iomanip> for the dump helper's
// setprecision, <utility> for the edge-volume list. <iostream>, <string>, <vector> and gtest arrive
// through the common header and are not repeated.
#include <algorithm>
#include <iomanip>
#include <unordered_set>
#include <utility>

#include "test_3d_ngtdm_common.h"  // gtest, <iostream>, the phantom, the settings recipe, extract_3d_ngtdm, agrees_gt
#include "test_ref_vals.h"         // ref_vals_map, ref_vals_list

static const ref_vals_map<double> ngtdm_3d_pyradiomics_ref_vals
{
	{"3NGTDM_BUSYNESS", 4.553401556426767},         // original_ngtdm_Busyness
	{"3NGTDM_COARSENESS", 0.030118770647251797},    // original_ngtdm_Coarseness
	{"3NGTDM_COMPLEXITY", 32.13037220400344},       // original_ngtdm_Complexity
	{"3NGTDM_CONTRAST", 0.23138014315250832},       // original_ngtdm_Contrast
	{"3NGTDM_STRENGTH", 1.245800596888454}          // original_ngtdm_Strength
};

// The NGTDM of the phantom itself, from PyRadiomics' P_ngtdm array -- the table it builds before any
// feature formula runs. All five features above are contractions of these eighteen numbers, so a
// scalar assertion alone cannot tell a correct matrix from two errors in it that cancel.
static const ref_vals_list<Ngtdm3dMatrixRow> ngtdm_3d_pyradiomics_matrix_ref_vals
{
	{ 1, 32, 0.6666666666666666, 47.05118411000764 },
	{ 2, 6, 0.125, 0.8266145619086798 },
	{ 3, 2, 0.041666666666666664, 2.358288770053476 },
	{ 4, 4, 0.08333333333333333, 9.10880296174414 },
	{ 5, 1, 0.020833333333333332, 3.1923076923076925 },
	{ 6, 3, 0.0625, 12.916289592760181 }
};

// The same five features at NGTDM_RADIUS=2 -- the neighbourhood widened from 3x3x3 to 5x5x5, and
// nothing else about the recipe changed. A radius is not a scale factor on any of them: coarseness
// rises by half, busyness falls by a third, and complexity by a third, so a family that ignored the
// setting and a family that honours it are far apart in every one of these numbers.
static const ref_vals_map<double> ngtdm_3d_pyradiomics_r2_ref_vals
{
	{"3NGTDM_BUSYNESS", 2.939225091018405},         // original_ngtdm_Busyness
	{"3NGTDM_COARSENESS", 0.046659528581847694},    // original_ngtdm_Coarseness
	{"3NGTDM_COMPLEXITY", 21.8284982055839},        // original_ngtdm_Complexity
	{"3NGTDM_CONTRAST", 0.17445848889575338},       // original_ngtdm_Contrast
	{"3NGTDM_STRENGTH", 1.6522756918969699}         // original_ngtdm_Strength
};

// The radius-2 NGTDM of the phantom, again from PyRadiomics' P_ngtdm array. The levels and their
// n_i are the radius-1 table's -- every voxel of this phantom has a neighbour at either radius, so
// only the s_i move -- which is what makes this table the direct reading of what widening the
// neighbourhood does.
static const ref_vals_list<Ngtdm3dMatrixRow> ngtdm_3d_pyradiomics_r2_matrix_ref_vals
{
	{ 1, 32, 0.6666666666666666, 29.490811316343237 },
	{ 2, 6, 0.125, 0.7983867196633154 },
	{ 3, 2, 0.041666666666666664, 1.98021978021978 },
	{ 4, 4, 0.08333333333333333, 8.832148702361469 },
	{ 5, 1, 0.020833333333333332, 3.2127659574468086 },
	{ 6, 3, 0.0625, 12.576899696048631 }
};

// Recipe ngtdm3d.pyradiomics_binwidth1_ball: the five features on the NGTDM ball phantom (label 57)
// at NGTDM_RADIUS=1, otherwise the recipe above. PyRadiomics' public extractor loads this phantom,
// and the generator checks it against RadiomicsNGTDM and the plain-numpy NGTDM before pinning.
static const ref_vals_map<double> ngtdm_3d_pyradiomics_ball_ref_vals
{
	{"3NGTDM_BUSYNESS", 2.804391213158604},         // original_ngtdm_Busyness
	{"3NGTDM_COARSENESS", 0.03033180259044324},     // original_ngtdm_Coarseness
	{"3NGTDM_COMPLEXITY", 20.665572546932825},      // original_ngtdm_Complexity
	{"3NGTDM_CONTRAST", 0.30598032301206524},       // original_ngtdm_Contrast
	{"3NGTDM_STRENGTH", 0.3556109624351716}         // original_ngtdm_Strength
};

// The ball's NGTDM, from PyRadiomics' P_ngtdm array. The n_i count ROI voxels only, 123 of them.
static const ref_vals_list<Ngtdm3dMatrixRow> ngtdm_3d_pyradiomics_ball_matrix_ref_vals
{
	{ 1, 18, 0.14634146341463414, 47.02647653000595 },
	{ 2, 24, 0.1951219512195122, 35.764102564102565 },
	{ 3, 24, 0.1951219512195122, 11.88543352072764 },
	{ 4, 15, 0.12195121951219512, 9.567521367521367 },
	{ 5, 21, 0.17073170731707318, 34.076051007815714 },
	{ 6, 21, 0.17073170731707318, 57.427350427350426 }
};

// The 4x4 image PyRadiomics' NGTDM documentation works through by hand, driven here as a
// single-slice volume. Its published s_i carry three significant figures; these are the
// full-precision values of a PyRadiomics run on the same image, which the generator also reproduces
// from the IBSI definition in exact rational arithmetic. Grey level 4 is absent from the image, and
// both tools drop empty levels, so the table has four rows and not five.
static const ref_vals_list<Ngtdm3dMatrixRow> ngtdm_3d_pyradiomics_docmatrix_ref_vals
{
	{ 1, 6, 0.375, 13.35 },
	{ 2, 2, 0.125, 2.0 },
	{ 3, 4, 0.25, 3.033333333333333 },
	{ 5, 4, 0.25, 10.075 }
};

// The 4x4 image the table above is the NGTDM of.
static const std::vector<PixIntens> ngtdm_3d_pyradiomics_doc_image
{
	1, 2, 5, 2,
	3, 5, 1, 3,
	1, 3, 5, 5,
	3, 1, 1, 1
};

// rel=1e-9: agrees_gt divides the golden by this, so a larger argument is a tighter band. Nyxus and
// PyRadiomics discretise this phantom to the same six levels and build the same neighbourhood, so
// there is no convention residual to accommodate; the measured worst case over the five features
// and the eighteen matrix entries is at the last bit.
static const double ngtdm_3d_pyradiomics_frac_tolerance = 1e9;

// One feature of one phantom ROI at one neighbourhood radius, against the table pinning that
// recipe's goldens.
static void assert_3d_ngtdm_feature_pyradiomics_on (
	const Nyxus::Feature3D& expecting_fcode,
	const std::string& fname,
	const std::string& ipath,
	const std::string& mpath,
	int label,
	int radius,
	const ref_vals_map<double>& expected)
{
	SCOPED_TRACE ("NGTDM_RADIUS " + std::to_string (radius) + ", label " + std::to_string (label));

	// a name with no golden is a failure, not a comparison against whatever a lookup would invent
	auto iter = expected.find(fname);
	ASSERT_TRUE(iter != expected.end());

	int fcode = -1;
	ASSERT_NO_FATAL_FAILURE(resolve_3d_ngtdm_fcode (fcode, expecting_fcode, fname));

	Fsettings s = make_ngtdm3d_settings (100/*greydepth*/, 0/*no ngtdm binning*/, radius);
	std::vector<std::vector<double>> fvals;
	SimpleCube<PixIntens> cube;
	ASSERT_NO_FATAL_FAILURE(extract_3d_ngtdm (fvals, cube, ipath, mpath, label, s));

	ASSERT_TRUE (agrees_gt (fvals[fcode][0], iter->second,
	                        ngtdm_3d_pyradiomics_frac_tolerance)) << fname;
}

// The same, on the 4x4x3 compatibility phantom.
static void assert_3d_ngtdm_feature_pyradiomics_at (
	const Nyxus::Feature3D& expecting_fcode,
	const std::string& fname,
	int radius,
	const ref_vals_map<double>& expected)
{
	auto [ipath, mpath, label] = get_3d_compat_ngtdm_phantom();
	ASSERT_NO_FATAL_FAILURE(assert_3d_ngtdm_feature_pyradiomics_on (
		expecting_fcode, fname, ipath, mpath, label, radius, expected));
}

void assert_3d_ngtdm_feature_pyradiomics (const Nyxus::Feature3D& expecting_fcode, const std::string& fname)
{
	ASSERT_NO_FATAL_FAILURE(assert_3d_ngtdm_feature_pyradiomics_at (
		expecting_fcode, fname, 1, ngtdm_3d_pyradiomics_ref_vals));
}

// The same five features one radius out. Asserting them separately rather than only asserting that
// the two runs differ is what pins the widened neighbourhood to the oracle's arithmetic instead of
// to the fact that something changed.
void assert_3d_ngtdm_feature_pyradiomics_r2 (const Nyxus::Feature3D& expecting_fcode, const std::string& fname)
{
	ASSERT_NO_FATAL_FAILURE(assert_3d_ngtdm_feature_pyradiomics_at (
		expecting_fcode, fname, 2, ngtdm_3d_pyradiomics_r2_ref_vals));
}

// The same five features on the ball, the ROI that does not fill its bounding box. The compatibility
// phantom's assertions pass whether or not the neighbourhood is confined to the ROI, since that
// phantom has no background; these are the ones that fail if it is not.
void assert_3d_ngtdm_feature_pyradiomics_ball (const Nyxus::Feature3D& expecting_fcode, const std::string& fname)
{
	auto [ipath, mpath, label, isolated_label] = get_3d_ngtdm_ball_phantom();
	ASSERT_NO_FATAL_FAILURE(assert_3d_ngtdm_feature_pyradiomics_on (
		expecting_fcode, fname, ipath, mpath, label, 1, ngtdm_3d_pyradiomics_ball_ref_vals));
}

// Asserts one NGTD matrix against a pinned oracle table, level by level. 'expected_nvp' is the
// number of voxels the run should have found a neighbour for.
static void assert_3d_ngtdm_matrix_rows (
	const Ngtdm3dMatrix& m,
	const ref_vals_list<Ngtdm3dMatrixRow>& expected,
	size_t expected_nvp)
{
	ASSERT_EQ (m.I.size(), expected.size());
	ASSERT_EQ (m.N.size(), expected.size());
	ASSERT_EQ (m.P.size(), expected.size());
	ASSERT_EQ (m.S.size(), expected.size());
	ASSERT_EQ ((size_t)m.Nvp, expected_nvp);

	for (size_t k = 0; k < expected.size(); k++)
	{
		const Ngtdm3dMatrixRow& row = expected[k];
		SCOPED_TRACE ("grey level " + std::to_string (row.level));
		ASSERT_EQ (m.I[k], row.level);
		ASSERT_EQ (m.N[k], row.n);
		ASSERT_TRUE (agrees_gt (m.P[k], row.p, ngtdm_3d_pyradiomics_frac_tolerance));
		ASSERT_TRUE (agrees_gt (m.S[k], row.s, ngtdm_3d_pyradiomics_frac_tolerance));
	}
}

// The matrix the five features are contractions of, as the featurisation itself built it: the run
// is the same extract_3d_ngtdm() the five oracle assertions make, and the table asserted here is the
// one calculate() left behind, read back off the feature object. So this assertion and those five
// describe one run and one matrix -- nothing here rebuilds the levels, the neighbourhoods or the
// binning, and a preamble that changed any of them moves these numbers.
static void assert_3d_ngtdm_phantom_matrix_pyradiomics (
	int radius,
	const ref_vals_list<Ngtdm3dMatrixRow>& expected)
{
	SCOPED_TRACE ("NGTDM_RADIUS " + std::to_string (radius));

	auto [ipath, mpath, label] = get_3d_compat_ngtdm_phantom();
	Fsettings s = make_ngtdm3d_settings (100/*greydepth*/, 0/*no ngtdm binning*/, radius);
	std::vector<std::vector<double>> fvals;
	SimpleCube<PixIntens> cube;
	Ngtdm3dMatrix m;
	ASSERT_NO_FATAL_FAILURE(extract_3d_ngtdm (fvals, cube, ipath, mpath, label, s, &m));

	// every voxel of this phantom has a neighbour, so the valid-voxel count is the voxel count
	ASSERT_EQ (cube.size(), size_t(4 * 4 * 3));
	ASSERT_NO_FATAL_FAILURE(assert_3d_ngtdm_matrix_rows (m, expected, cube.size()));
}

void test_3d_ngtdm_matrix_pyradiomics()
{
	assert_3d_ngtdm_phantom_matrix_pyradiomics (1, ngtdm_3d_pyradiomics_matrix_ref_vals);
}

// The matrix the radius-2 features are contractions of. The two tables share their levels and their
// n_i and differ only in s_i, so this is where a neighbourhood that widened by the wrong amount --
// a shell instead of a solid cube, say -- shows up as itself rather than as five moved scalars.
void test_3d_ngtdm_matrix_r2_pyradiomics()
{
	assert_3d_ngtdm_phantom_matrix_pyradiomics (2, ngtdm_3d_pyradiomics_r2_matrix_ref_vals);
}

// The ball's matrix, from the same run its five feature assertions make. Its n_i add up to the 123
// ROI voxels, not to the 343 cells of the bounding box, and its levels and n_i are the ROI's alone:
// background cells taken for centres, or a level-0 ROI voxel taken for background, change the counts
// here before they change any feature.
void test_3d_ngtdm_matrix_ball_pyradiomics()
{
	auto [ipath, mpath, label, isolated_label] = get_3d_ngtdm_ball_phantom();
	Fsettings s = make_ngtdm3d_settings (100/*greydepth*/, 0/*no ngtdm binning*/, 1/*radius*/);
	std::vector<std::vector<double>> fvals;
	SimpleCube<PixIntens> cube;
	Ngtdm3dMatrix m;
	ASSERT_NO_FATAL_FAILURE(extract_3d_ngtdm (fvals, cube, ipath, mpath, label, s, &m));

	// the bounding box is 7x7x7 and every one of the ROI's 123 voxels has a neighbour
	ASSERT_EQ (cube.size(), size_t(7 * 7 * 7));
	ASSERT_NO_FATAL_FAILURE(assert_3d_ngtdm_matrix_rows (m, ngtdm_3d_pyradiomics_ball_matrix_ref_vals, 123));
}

// The doc example keeps a literal, and for it that is the right shape: the 4x4 image IS the
// fixture -- it is published, there is no file to read it from, and the generator runs
// PyRadiomics on the same literal.
//
// With no file there is no featurisation to read a matrix off, so this one is an INDEPENDENT
// RECONSTRUCTION through the production helpers: it calls gather_zones() and calc_NGTDM() itself
// and asserts what they return. It therefore covers those two and not calculate()'s preamble --
// the binning, the level list and the numbering from 1 are the test's here, whereas the phantom
// assertions above observe all of it.
void test_3d_ngtdm_docmatrix_pyradiomics()
{
	const std::vector<PixIntens>& raw = ngtdm_3d_pyradiomics_doc_image;
	SimpleCube<PixIntens> D (raw, 4/*width*/, 4/*height*/, 1/*depth*/);

	// sorted unique intensities, which is the row order calc_NGTDM indexes into
	std::unordered_set<PixIntens> U (raw.begin(), raw.end());
	Ngtdm3dMatrix m;
	m.I.assign (U.begin(), U.end());
	std::sort (m.I.begin(), m.I.end());

	// the doc example's ROI is the whole image
	SimpleCube<unsigned char> M;
	M.allocate (4/*width*/, 4/*height*/, 1/*depth*/);
	M.fill (1);

	std::vector<std::pair<PixIntens, double>> Zones;
	D3_NGTDM_feature::gather_zones (Zones, D, M, 1/*radius*/);
	m.Nvp = (int) D3_NGTDM_feature::calc_NGTDM (m.N, m.P, m.S, Zones, m.I);

	ASSERT_NO_FATAL_FAILURE(assert_3d_ngtdm_matrix_rows (
		m, ngtdm_3d_pyradiomics_docmatrix_ref_vals, raw.size()));
}

// Regenerates every golden in ngtdm_3d_pyradiomics_ref_vals at full precision, in the shape the
// table wants. Run it with
//     runAllTests --gtest_filter=*3D_NGTDM_DUMP_PYRADIOMICS*
// It prints Nyxus' own values at the recipe the assertions use, which is what makes the residual
// against the pinned PyRadiomics goldens readable without a debugger.
void test_3d_ngtdm_dump_pyradiomics()
{
	auto [ipath, mpath, label] = get_3d_compat_ngtdm_phantom();
	Fsettings s = make_ngtdm3d_settings (100/*greydepth*/, 0/*no ngtdm binning*/, 1/*radius*/);
	std::vector<std::vector<double>> fvals;
	SimpleCube<PixIntens> cube;
	ASSERT_NO_FATAL_FAILURE(extract_3d_ngtdm (fvals, cube, ipath, mpath, label, s));

	Environment e;
	std::cout << "[3DNGTDM-PYRAD]\n";
	for (const auto& nv : ngtdm_3d_pyradiomics_ref_vals)
	{
		int fcode = -1;
		ASSERT_TRUE(e.theFeatureSet.find_3D_FeatureByString(nv.first, fcode));
		std::cout << "[3DNGTDM-PYRAD]\t{\"" << nv.first << "\", "
		          << std::setprecision(17) << fvals[fcode][0] << "},\tpinned "
		          << std::setprecision(17) << nv.second << "\n";
	}
}

void test_3d_ngtdm_busyness_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics (Nyxus::Feature3D::NGTDM_BUSYNESS, "3NGTDM_BUSYNESS");
}

void test_3d_ngtdm_coarseness_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics (Nyxus::Feature3D::NGTDM_COARSENESS, "3NGTDM_COARSENESS");
}

void test_3d_ngtdm_complexity_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics (Nyxus::Feature3D::NGTDM_COMPLEXITY, "3NGTDM_COMPLEXITY");
}

void test_3d_ngtdm_contrast_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics (Nyxus::Feature3D::NGTDM_CONTRAST, "3NGTDM_CONTRAST");
}

void test_3d_ngtdm_strength_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics (Nyxus::Feature3D::NGTDM_STRENGTH, "3NGTDM_STRENGTH");
}

void test_3d_ngtdm_busyness_r2_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics_r2 (Nyxus::Feature3D::NGTDM_BUSYNESS, "3NGTDM_BUSYNESS");
}

void test_3d_ngtdm_coarseness_r2_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics_r2 (Nyxus::Feature3D::NGTDM_COARSENESS, "3NGTDM_COARSENESS");
}

void test_3d_ngtdm_complexity_r2_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics_r2 (Nyxus::Feature3D::NGTDM_COMPLEXITY, "3NGTDM_COMPLEXITY");
}

void test_3d_ngtdm_contrast_r2_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics_r2 (Nyxus::Feature3D::NGTDM_CONTRAST, "3NGTDM_CONTRAST");
}

void test_3d_ngtdm_strength_r2_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics_r2 (Nyxus::Feature3D::NGTDM_STRENGTH, "3NGTDM_STRENGTH");
}

void test_3d_ngtdm_busyness_ball_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics_ball (Nyxus::Feature3D::NGTDM_BUSYNESS, "3NGTDM_BUSYNESS");
}

void test_3d_ngtdm_coarseness_ball_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics_ball (Nyxus::Feature3D::NGTDM_COARSENESS, "3NGTDM_COARSENESS");
}

void test_3d_ngtdm_complexity_ball_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics_ball (Nyxus::Feature3D::NGTDM_COMPLEXITY, "3NGTDM_COMPLEXITY");
}

void test_3d_ngtdm_contrast_ball_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics_ball (Nyxus::Feature3D::NGTDM_CONTRAST, "3NGTDM_CONTRAST");
}

void test_3d_ngtdm_strength_ball_pyradiomics() {
	assert_3d_ngtdm_feature_pyradiomics_ball (Nyxus::Feature3D::NGTDM_STRENGTH, "3NGTDM_STRENGTH");
}

// Recipe ngtdm3d.pyradiomics_edges: the volumes of bench_ngtdm3d_edge_rois (test_3d_ngtdm_common.h),
// built in memory, against RadiomicsNGTDM with binWidth=1 and distances=[1], at the ROI's own levels
// and raised by 9; generator=tests/vetting/oracles/gen_ngtdm3d_pyradiomics.py, which checks that the
// two give the same five values. PyRadiomics numbers its bins from 1 at the ROI's lowest intensity, so
// the same pins hold for Nyxus with no binning and in IBSI mode, at both offsets, in RAM and out of
// core. Every voxel of these volumes has a ROI neighbour, the case in which PyRadiomics and IBSI build
// one matrix.
//
// The degenerate values are PyRadiomics' and IBSI's alike (ibsi.readthedocs.io, "Neighbourhood grey
// tone difference based features"): coarseness 10^6 where sum p_i s_i = 0 (QCDE), contrast and
// busyness 0 where N_g,p = 1 (65HE, NQ30), strength 0 where sum s_i = 0 (1X9X), and busyness 0 where
// its denominator is 0 with N_g,p = 2, a case IBSI gives no value for. Values are keyed
// <feature>__<roi>.
static const ref_vals_map<double> ngtdm_3d_pyradiomics_edges_ref_vals
{
	{"3NGTDM_COARSENESS__shape", 0.1661705362461043},
	{"3NGTDM_CONTRAST__shape", 0.18431390668782452},
	{"3NGTDM_BUSYNESS__shape", 1.5364886862857188},
	{"3NGTDM_COMPLEXITY__shape", 5.458308373079606},
	{"3NGTDM_STRENGTH__shape", 0.7509288815460395},

	{"3NGTDM_COARSENESS__constant", 1000000.0},
	{"3NGTDM_CONTRAST__constant", 0.0},
	{"3NGTDM_BUSYNESS__constant", 0.0},
	{"3NGTDM_COMPLEXITY__constant", 0.0},
	{"3NGTDM_STRENGTH__constant", 0.0},

	{"3NGTDM_COARSENESS__equal_weighted_levels", 1.2857142857142856},
	{"3NGTDM_CONTRAST__equal_weighted_levels", 0.06172839506172839},
	{"3NGTDM_BUSYNESS__equal_weighted_levels", 0.0},
	{"3NGTDM_COMPLEXITY__equal_weighted_levels", 0.25925925925925924},
	{"3NGTDM_STRENGTH__equal_weighted_levels", 1.2}
};

// SPEC 7's exact tier, an absolute band (several goldens are exactly 0, which a relative band cannot
// hold). The measured worst residual is 0, in every configuration and on both paths.
static const double ngtdm_3d_pyradiomics_edges_abs_tolerance = 1e-9;

static void assert_3d_ngtdm_feature_edges_pyradiomics (const Nyxus::Feature3D& expecting_fcode, const std::string& fname)
{
	int fcode = -1;
	ASSERT_NO_FATAL_FAILURE(resolve_3d_ngtdm_fcode (fcode, expecting_fcode, fname));

	const std::pair<std::string, const std::vector<std::vector<std::string>>*> rois[] =
	{
		{ "shape", &ngtdm_3d_edge_roi_shape },
		{ "constant", &ngtdm_3d_edge_roi_constant },
		{ "equal_weighted_levels", &ngtdm_3d_edge_roi_equal_weighted_levels }
	};

	for (const auto& roi : rois)
	{
		const std::string key = fname + "__" + roi.first;
		auto iter = ngtdm_3d_pyradiomics_edges_ref_vals.find (key);
		ASSERT_TRUE (iter != ngtdm_3d_pyradiomics_edges_ref_vals.end()) << key;

		for (const auto& cfg : ngtdm_3d_edge_configs())
		{
			SCOPED_TRACE ("PYRADIOMICS_ORACLE_EDGES__" + key + " " + cfg.name);
			const auto fvals = ngtdm_3d_edge_roi_values (*roi.second, cfg.offset, cfg.s, cfg.out_of_core);
			ASSERT_NEAR (fvals[fcode][0], iter->second, ngtdm_3d_pyradiomics_edges_abs_tolerance)
				<< key << " actual=" << std::setprecision(17) << fvals[fcode][0];
		}
	}
}

void test_3d_ngtdm_busyness_edges_pyradiomics() {
	assert_3d_ngtdm_feature_edges_pyradiomics (Nyxus::Feature3D::NGTDM_BUSYNESS, "3NGTDM_BUSYNESS");
}

void test_3d_ngtdm_coarseness_edges_pyradiomics() {
	assert_3d_ngtdm_feature_edges_pyradiomics (Nyxus::Feature3D::NGTDM_COARSENESS, "3NGTDM_COARSENESS");
}

void test_3d_ngtdm_complexity_edges_pyradiomics() {
	assert_3d_ngtdm_feature_edges_pyradiomics (Nyxus::Feature3D::NGTDM_COMPLEXITY, "3NGTDM_COMPLEXITY");
}

void test_3d_ngtdm_contrast_edges_pyradiomics() {
	assert_3d_ngtdm_feature_edges_pyradiomics (Nyxus::Feature3D::NGTDM_CONTRAST, "3NGTDM_CONTRAST");
}

void test_3d_ngtdm_strength_edges_pyradiomics() {
	assert_3d_ngtdm_feature_edges_pyradiomics (Nyxus::Feature3D::NGTDM_STRENGTH, "3NGTDM_STRENGTH");
}
