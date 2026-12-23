#pragma once

// The two ROIs the 2D radial intensity-distribution tests share. gtest is deliberately absent: this
// file builds ROIs and a settings bundle and asserts nothing - the files that include it bring gtest
// in themselves, and SPEC 6.3.1 keeps every golden table with the assertions that read it.

// Every include below is named for a symbol this file uses directly rather than left to arrive
// transitively: <vector> for the pixel lists.
#include <vector>

#include "../src/nyx/feature_settings.h"                // Fsettings
#include "../src/nyx/features/radial_distribution.h"    // RadialDistributionFeature
#include "../src/nyx/roi_cache.h"                       // LR
#include "test_data.h"                                  // NyxusPixel, shape2d_morphology_{intensity,mask}
#include "test_main_nyxus.h"                            // load_masked_test_roi_data, make_shape2d_settings

// The ROI the family is compared with CellProfiler on, recipe radial.cellprofiler_8bin: 234 pixels of
// one label in two fragments, 212 and 22. The large one has a slit cut in from the right, which paths
// from the centre go around, and a hole. One pixel, (x, y) = (12, 10), lies farther from the background
// than any other, so CellProfiler's centre does not depend on how it breaks a tie, and all 8 rings
// hold pixels. The label keeps off the border of the grid, which CellProfiler does not take for an
// edge. gen_radial_cellprofiler.py reads both tables from here.
constexpr int radial_2d_cp_W = 26, radial_2d_cp_H = 20;

static const char* const radial_2d_cp_mask[radial_2d_cp_H] = {
	"..........................",
	"........####..............",
	".....#########............",
	"....#####.................",
	"...######.................",
	"..###############.........",
	"..################...###..",
	".#################...####.",
	".#################...####.",
	".##################..####.",
	".##################..####.",
	".#################....###.",
	".###...###########........",
	"..##....##########........",
	"..##...##########.........",
	"...#############..........",
	"....###########...........",
	"......########............",
	"..........................",
	"..........................",
};

static const unsigned int radial_2d_cp_intensity[radial_2d_cp_H][radial_2d_cp_W] = {
	{217,285,17,420,437,237,17,126,248,189,22,317,338,460,4,386,175,202,19,245,153,317,224,60,4,163},
	{214,122,259,404,484,32,229,247,114,337,552,324,328,483,446,322,7,88,40,260,239,208,172,61,299,195},
	{15,208,27,138,176,318,429,359,585,317,1,606,328,20,197,279,68,236,237,175,119,196,270,309,304,135},
	{120,382,126,136,182,468,51,182,322,357,210,731,362,46,92,166,70,216,188,261,300,123,172,164,173,76},
	{349,267,229,456,540,211,355,612,557,581,242,225,82,568,29,404,3,294,15,124,318,278,139,116,109,69},
	{75,506,146,139,277,565,410,718,201,801,423,380,722,361,502,511,421,491,215,104,149,3,260,295,113,83},
	{27,161,368,114,47,194,172,30,608,246,16,264,817,424,233,256,172,147,81,354,41,217,218,26,179,26},
	{92,125,207,407,193,59,803,661,921,277,977,23,765,72,564,169,448,361,458,377,97,95,18,105,241,198},
	{5,82,509,319,188,711,681,99,518,70,740,567,200,561,272,594,298,491,117,423,197,259,183,291,254,80},
	{219,285,314,83,511,751,731,276,651,367,168,440,714,150,484,7,63,229,444,428,261,226,2,81,204,225},
	{54,271,101,235,461,455,621,836,228,584,724,403,446,29,298,333,348,62,389,206,133,30,305,283,119,141},
	{98,206,393,612,601,602,499,53,213,524,439,529,260,291,275,413,431,497,75,109,365,117,187,99,94,119},
	{278,106,136,488,572,252,43,150,391,69,412,303,471,312,200,397,275,148,234,330,173,318,67,45,231,179},
	{191,67,121,439,521,329,318,598,33,293,549,443,392,194,67,429,457,377,217,52,272,25,237,210,202,223},
	{140,280,94,493,492,371,398,384,611,657,661,619,376,77,300,465,318,116,399,77,141,108,317,248,105,177},
	{299,332,260,264,394,312,24,259,135,472,188,51,44,396,96,261,430,242,212,217,175,322,278,192,53,75},
	{267,190,117,247,250,38,367,423,239,393,369,131,299,426,6,267,225,148,146,100,197,150,213,261,139,127},
	{212,64,4,69,337,317,82,17,297,293,22,376,377,209,13,167,303,135,285,204,228,5,97,144,294,191},
	{11,286,235,2,155,352,251,398,3,306,363,314,214,347,270,286,299,176,228,147,90,14,194,71,37,59},
	{100,157,142,297,118,242,140,130,205,95,321,312,65,228,264,170,249,37,120,263,147,105,11,157,220,49},
};

// The features of the pixels already loaded into 'roidata', of pixel size (sx, sy)
static void calculate_radial_2d (LR& roidata, double sx = 1.0, double sy = 1.0)
{
	roidata.initialize_fvals();
	RadialDistributionFeature::extract(roidata, make_shape2d_settings(), sx, sy);
}

static void load_radial_2d_pixels (LR& roidata, const std::vector<NyxusPixel>& px)
{
	load_masked_test_roi_data(roidata, px.data(), std::vector<NyxusPixel>(px.size(), NyxusPixel{ 0, 0, 1 }).data(), px.size());
}

// The 8x8 shape2d fixture at make_shape2d_settings() - a single 26-pixel concave ROI with one
// interior hole, carrying an asymmetric intensity gradient, whose largest distance to the background
// is shared by 8 pixels. Recipe radial.shape2d_native in tests/vetting/config_recipes.md.
static void build_radial_2d_roi (LR& roidata)
{
	load_masked_test_roi_data(
		roidata,
		shape2d_morphology_intensity,
		shape2d_morphology_mask,
		sizeof(shape2d_morphology_mask) / sizeof(NyxusPixel));
	calculate_radial_2d(roidata);
}

static void build_radial_2d_cp_roi (LR& roidata)
{
	std::vector<NyxusPixel> px;
	for (int y = 0; y < radial_2d_cp_H; y++)
		for (int x = 0; x < radial_2d_cp_W; x++)
			if (radial_2d_cp_mask[y][x] == '#')
				px.push_back({ (size_t)x, (size_t)y, radial_2d_cp_intensity[y][x] });
	load_radial_2d_pixels(roidata, px);
	calculate_radial_2d(roidata);
}
