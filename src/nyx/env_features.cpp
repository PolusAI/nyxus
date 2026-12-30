#include <algorithm>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <typeinfo>
#include <vector>

#include "environment.h"
#include "featureset.h"

#include "features/basic_morphology.h"
#include "features/chords.h"
#include "features/convex_hull.h"
#include "features/erosion.h"
#include "features/caliper.h"
#include "features/circle.h"
#include "features/ellipse_fitting.h"
#include "features/euler_number.h"
#include "features/extrema.h"
#include "features/fractal_dim.h"
#include "features/geodetic_len_thickness.h"
#include "features/gabor.h"
#include "features/glcm.h"
#include "features/gldm.h"
#include "features/gldzm.h"
#include "features/glrlm.h"
#include "features/glszm.h"
#include "features/hexagonality_polygonality.h"
#include "features/2d_geomoments.h"
#include "features/intensity.h"
#include "features/intensity_histogram.h"
#include "features/neighbors.h"
#include "features/ngldm.h"
#include "features/ngtdm.h"
#include "features/radial_distribution.h"
#include "features/roi_radius.h"
#include "features/zernike.h"

#include "features/3d_surface.h"
#include "features/3d_glcm.h"
#include "features/3d_gldm.h"
#include "features/3d_ngldm.h"
#include "features/3d_ngtdm.h"
#include "features/3d_gldzm.h"
#include "features/3d_glrlm.h"
#include "features/3d_glszm.h"
#include "features/3d_intensity.h"
#include "features/3d_surface.h"

#include "features/focus_score.h"
#include "features/power_spectrum.h"
#include "features/saturation.h"
#include "features/sharpness.h"

#include "helpers/helpers.h"
#include "helpers/system_resource.h"
#include "helpers/timing.h"
#include "version.h"

using namespace Nyxus;

// The purpose of this methos is checking user's feature request but not changing the state of the Environment instance.
// Specifically, it:
// (1) splits 'comma_separated_fnames' into identifiers, 
// (2) checks if they are known feature and group names in the corresponding context (2D or 3D), and 
// (3) saves them in vector 'fnames'
bool Environment::spellcheck_raw_featurelist (const std::string & comma_separated_fnames, std::vector<std::string> & fnames)
{
	fnames.clear();

	// Missing user input about desired features ?
	if (comma_separated_fnames.length() == 0)
	{
		if (dim() == 2)
		{
			auto gname = theFeatureSet.findGroupNameByCode(Fgroup2D::FG2_ALL);
			std::cout << "Warning: no features specified, defaulting to " << gname << "\n";
			fnames.push_back(gname);
			return true;
		}

		if (dim() == 3)
		{
			auto gname = theFeatureSet.findGroupNameByCode(Fgroup3D::FG3_ALL);
			std::cout << "Warning: no features specified, defaulting to " << gname << "\n";
			fnames.push_back(gname);
			return true;
		}

		// unexpected dimensionality
		std::cout << "Error: unsupported dimensionality " << dim() << " @ " << __FILE__ << ':' << __LINE__ << "\n";
		return false;

	}

	// Chop the comma-separated feature list
	bool success = true;
	std::vector<std::string> strings;
	parse_delimited_string (comma_separated_fnames, ",", strings);

	// Check names of features and feature-groups
	for (const std::string & s : strings)
	{
		// Forgive user's typos of consecutive commas e.g. MIN,MAX,,MEDIAN
		if (s.empty())
			continue;

		auto s_uppr = Nyxus::toupper(s);

		if (dim() == 2)
		{
			//==== feature group ?
			
			int _; // feature code, unused
			bool gfound1 = theFeatureSet.find_2D_GroupByString (s_uppr, _),
				gfound2 = theFeatureSet.find_IMQ_GroupByString (s_uppr, _);

			// if 's' is recognized as a group, register it and skip checking it as an individual feature name
			if (gfound1 || gfound2)
			{
				// set the IMQ flag if applicable
				if (gfound2)
					set_imq (true);

				fnames.push_back (s_uppr);
				continue;
			}

			//==== individual feature ?

			bool ffound1 = theFeatureSet.find_2D_FeatureByString (s_uppr, _),
				ffound2 = theFeatureSet.find_IMQ_FeatureByString (s_uppr, _);

			// if a feature is found, register it
			if (! (ffound1 || ffound2))
			{
				success = false;
				std::cerr << "Error: expecting " + s + " to be a proper 2D feature name or feature file path\n";
			}
			else
			{
				// set the IMQ flag if applicable
				if (ffound2)
					set_imq (true);

				fnames.push_back(s_uppr);
			}

		} // 2D

		if (dim() == 3)
		{
			// Is feature found among 3D features?
			int afg; // Fgroup3D
			bool gnameExists = theFeatureSet.find_3D_GroupByString (s_uppr, afg);

			// If a group is found, register it
			if (gnameExists)
			{
				fnames.push_back (s_uppr);
				continue;
			}

			int af; // Feature3D
			bool fnameExists = theFeatureSet.find_3D_FeatureByString (s_uppr, af);

			if (! fnameExists)
			{
				success = false;
				std::cerr << "Error: expecting '" << s << "' to be a proper 3D feature name or feature file path\n";
			}
			else
				fnames.push_back (s_uppr);
		} // 3D
	}

	// Missing user input due to commas and no features specified ?
	if (success && fnames.size() == 0)
	{
		success = false;
		std::cerr << "Error: no features specified\n";
	}

	// Show help on available features if necessary
	if (!success)
		show_featureset_help();

	return success;
}

// Sets every 2D code except those of 'excluded', the family an *ALL_BUT_...* group leaves out
static void enable_all_2D_but (FeatureSet & fset, const std::initializer_list<Feature2D> & excluded, bool enable)
{
	for (int i = (int) Feature2D::_FIRST_; i < (int) Feature2D::_COUNT_; i++)
		if (std::find (excluded.begin(), excluded.end(), (Feature2D) i) == excluded.end())
			fset.enableFeature (i, enable);
}

// Returns:
//		true if s is recognized as a group name
//		false if not recognized (s may be an individual feature name)
//
bool Environment::expand_2D_featuregroup (const std::string & s)
{
	int fgcode;
	bool enable;
	if (! theFeatureSet.find_2D_GroupByString(s, fgcode, enable))
		return false; // 's' is a feature name

	if ((Fgroup2D)fgcode == Fgroup2D::FG2_ALL)
	{
		// enable just the 2D part of the feature set
		for (int i = (int) Nyxus::Feature2D::_FIRST_; i < (int) Nyxus::Feature2D::_COUNT_; i++)
			theFeatureSet.enableFeature (i, enable);
		return true;
	}

	if ((Fgroup2D)fgcode == Fgroup2D::FG2_BUT_GABOR)
	{
		enable_all_2D_but (theFeatureSet, GaborFeature::featureset, enable);
		return true;
	}

	if ((Fgroup2D)fgcode == Fgroup2D::FG2_ALL_BUT_GLCM)
	{
		enable_all_2D_but (theFeatureSet, GLCMFeature::featureset, enable);
		return true;
	}

	if ((Fgroup2D)fgcode == Fgroup2D::FG2_WHOLESLIDE)
	{
		theFeatureSet.enableFeatures (ContourFeature::featureset, enable);
		theFeatureSet.enableFeatures (PixelIntensityFeatures::featureset, enable);
		theFeatureSet.enableFeatures (GLCMFeature::featureset, enable);
		theFeatureSet.enableFeatures (GLDMFeature::featureset, enable);
		theFeatureSet.enableFeatures (GLRLMFeature::featureset, enable);
		theFeatureSet.enableFeatures (GLSZMFeature::featureset, enable);
		theFeatureSet.enableFeatures (NGLDMfeature::featureset, enable);
		theFeatureSet.enableFeatures (NGTDMFeature::featureset, enable);
		theFeatureSet.enableFeatures (GaborFeature::featureset, enable);
		theFeatureSet.enableFeatures(Imoms2D_feature::featureset, enable);
		theFeatureSet.enableFeatures (RadialDistributionFeature::featureset, enable);
		theFeatureSet.enableFeatures (ZernikeFeature::featureset, enable);
		return true;
	}

	if ((Fgroup2D) fgcode == Fgroup2D::FG2_NEIG)
	{
		theFeatureSet.enableFeatures (NeighborsFeature::featureset, enable);
		return true;
	}

	if ((Fgroup2D) fgcode == Fgroup2D::FG2_INTENSITY)
	{
		theFeatureSet.enableFeatures (PixelIntensityFeatures::featureset, enable);
		return true;
	}
	if ((Fgroup2D) fgcode == Fgroup2D::FG2_IH)
	{
		// IBSI intensity-histogram family. Requested here; if IBSI mode is off it
		// gets stripped at the end of expand_featuregroups() (available only in IBSI mode).
		theFeatureSet.enableFeatures (IntensityHistogramFeatures::featureset, enable);
		return true;
	}
	if ((Fgroup2D) fgcode == Fgroup2D::FG2_MORPHOLOGY)
	{
		theFeatureSet.enableFeatures (BasicMorphologyFeatures::featureset, enable);
		theFeatureSet.enableFeatures (EnclosingInscribingCircumscribingCircleFeature::featureset, enable);
		theFeatureSet.enableFeatures (ContourFeature::featureset, enable);
		theFeatureSet.enableFeatures (ConvexHullFeature::featureset, enable);	
		theFeatureSet.enableFeatures (FractalDimensionFeature::featureset, enable);
		theFeatureSet.enableFeatures (GeodeticLengthThicknessFeature::featureset, enable);	
		theFeatureSet.enableFeatures (NeighborsFeature::featureset, enable);
		theFeatureSet.enableFeatures (RoiRadiusFeature::featureset, enable);
		theFeatureSet.enableFeatures (EllipseFittingFeature::featureset, enable);
		theFeatureSet.enableFeatures (EulerNumberFeature::featureset, enable);
		theFeatureSet.enableFeatures (ExtremaFeature::featureset, enable);
		theFeatureSet.enableFeatures (ErosionPixelsFeature::featureset, enable);
		theFeatureSet.enableFeatures (CaliperFeretFeature::featureset, enable);
		theFeatureSet.enableFeatures (CaliperMartinFeature::featureset, enable);
		theFeatureSet.enableFeatures (CaliperNassensteinFeature::featureset, enable);
		theFeatureSet.enableFeatures (ChordsFeature::featureset, enable);
		theFeatureSet.enableFeatures (HexagonalityPolygonalityFeature::featureset, enable);

		return true;
	}
	if ((Fgroup2D)fgcode == Fgroup2D::FG2_BASIC_MORPHOLOGY)
	{
		theFeatureSet.enableFeatures (BasicMorphologyFeatures::featureset, enable);
		return true;
	}
	if ((Fgroup2D)fgcode == Fgroup2D::FG2_GLCM)
	{
		theFeatureSet.enableFeatures (GLCMFeature::featureset, enable);
		return true;
	}
	if ((Fgroup2D)fgcode == Fgroup2D::FG2_GLRLM)
	{
		theFeatureSet.enableFeatures (GLRLMFeature::featureset, enable);
		return true;
	}
	if ((Fgroup2D)fgcode == Fgroup2D::FG2_GLDZM)
	{
		theFeatureSet.enableFeatures (GLDZMFeature::featureset, enable);
		return true;
	}
	if ((Fgroup2D)fgcode == Fgroup2D::FG2_GLSZM)
	{
		theFeatureSet.enableFeatures (GLSZMFeature::featureset, enable);
		return true;
	}
	if ((Fgroup2D)fgcode == Fgroup2D::FG2_GLDM)
	{
		theFeatureSet.enableFeatures(GLDMFeature::featureset, enable);
		return true;
	}
	if ((Fgroup2D)fgcode == Fgroup2D::FG2_NGLDM)
	{
		theFeatureSet.enableFeatures (NGLDMfeature::featureset, enable);
		return true;
	}
	if ((Fgroup2D)fgcode == Fgroup2D::FG2_NGTDM)
	{
		theFeatureSet.enableFeatures (NGTDMFeature::featureset, enable);
		return true;
	}

	if ((Fgroup2D)fgcode == Fgroup2D::FG2_GEOMOMENTS)
	{
		theFeatureSet.enableFeatures (Smoms2D_feature::featureset, enable);
		theFeatureSet.enableFeatures (Imoms2D_feature::featureset, enable);
		return true;
	}

	if ((Fgroup2D)fgcode == Fgroup2D::FG2_GEOMOMENTS_I)
	{
		theFeatureSet.enableFeatures (Imoms2D_feature::featureset, enable);
		return true;
	}

	if ((Fgroup2D)fgcode == Fgroup2D::FG2_GEOMOMENTS_S)
	{
		theFeatureSet.enableFeatures (Smoms2D_feature::featureset, enable);
		return true;
	}

	// unrecognized feature group
	return false;
}

// Returns:
//		true if s is recognized as a group name
//		false if not recognized (s may be an individual feature name)
//
bool Environment::expand_3D_featuregroup (const std::string& s)
{
	int fgcode;
	bool enable;
	if (!theFeatureSet.find_3D_GroupByString(s, fgcode, enable))
		return false; // 's' is a feature name

	// mutually exclusive groups:
	if ((Fgroup3D)fgcode == Fgroup3D::FG3_ALL)
	{
		theFeatureSet.enableFeatures (D3_VoxelIntensityFeatures::featureset, enable);
		theFeatureSet.enableFeatures (D3_SurfaceFeature::featureset, enable);
		theFeatureSet.enableFeatures (D3_GLCM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_GLDM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_GLDZM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_GLRLM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_GLSZM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_NGLDM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_NGTDM_feature::featureset, enable);

		return true;
	}

	if ((Fgroup3D)fgcode == Fgroup3D::FG3_INTENSITY)
	{
		theFeatureSet.enableFeatures (D3_VoxelIntensityFeatures::featureset, enable);
		return true;
	}

	if ((Fgroup3D)fgcode == Fgroup3D::FG3_MORPHOLOGY)
	{
		theFeatureSet.enableFeatures (D3_SurfaceFeature::featureset, enable);
		return true;
	}

	if ((Fgroup3D)fgcode == Fgroup3D::FG3_TEXTURE)
	{
		theFeatureSet.enableFeatures (D3_GLCM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_GLDM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_GLDZM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_GLRLM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_GLSZM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_NGLDM_feature::featureset, enable);
		theFeatureSet.enableFeatures (D3_NGTDM_feature::featureset, enable);
		return true;
	}

	if ((Fgroup3D)fgcode == Fgroup3D::FG3_GLCM)
	{
		theFeatureSet.enableFeatures (D3_GLCM_feature::featureset, enable);
		return true;
	}

	if ((Fgroup3D)fgcode == Fgroup3D::FG3_GLDM)
	{
		theFeatureSet.enableFeatures (D3_GLDM_feature::featureset, enable);
		return true;
	}

	if ((Fgroup3D)fgcode == Fgroup3D::FG3_NGLDM)
	{
		theFeatureSet.enableFeatures (D3_NGLDM_feature::featureset, enable);
		return true;
	}

	if ((Fgroup3D)fgcode == Fgroup3D::FG3_NGTDM)
	{
		theFeatureSet.enableFeatures (D3_NGTDM_feature::featureset, enable);
		return true;
	}

	if ((Fgroup3D)fgcode == Fgroup3D::FG3_GLDZM)
	{
		theFeatureSet.enableFeatures (D3_GLDZM_feature::featureset, enable);
		return true;
	}

	if ((Fgroup3D)fgcode == Fgroup3D::FG3_GLSZM)
	{
		theFeatureSet.enableFeatures (D3_GLSZM_feature::featureset, enable);
		return true;
	}	
	
	if ((Fgroup3D)fgcode == Fgroup3D::FG3_GLRLM)
	{
		theFeatureSet.enableFeatures (D3_GLRLM_feature::featureset, enable);
		return true;
	}

	// unrecognized feature group
	return false;
}

// Returns:
//		true if s is recognized as a group name
//		false if not recognized (s may be an individual feature name)
//
bool Environment::expand_IMQ_featuregroup (const std::string & s)
{
	int gc;
	bool enable;
	if (!theFeatureSet.find_IMQ_GroupByString (s, gc, enable))
		return false; // 's' is a feature name

	if ((FgroupIMQ)gc == FgroupIMQ::ALL_IMQ)
	{
		theFeatureSet.enableAllIMQ (enable);
		return true;
	}

	return false;
}

void Environment::expand_featuregroups()
{
	// initially, no features are enabled
	theFeatureSet.enableAll(false);

	// enable/disable feature groups and individual features according to user's choice, in the
	// order given; every name is expanded, and one that is not valid for the run raises
	for (auto& s : recognizedFeatureNames)
	{
		bool enable;

		if (is_imq()) {
			if (expand_IMQ_featuregroup (s))
				continue;

			int a;
			if (!theFeatureSet.find_IMQ_FeatureByString(s, a, enable))
				throw std::invalid_argument("Error: '" + s + "' is not a valid Image Quality feature name \n");

			theFeatureSet.enableFeature (a, enable);
			continue;
		}

		// try to interpret 's' as a group name

		if (dim() == 2)
		{
			if (expand_2D_featuregroup (s))
				continue;
		}

		if (dim() == 3)
		{
			if (expand_3D_featuregroup (s))
				continue;
		}

		// 's' is an individual feature name, not feature group name. Process it now

		if (dim() == 2)
		{
			int fcode; // Feature2D
			if (!theFeatureSet.find_2D_FeatureByString (s, fcode, enable))
				throw std::invalid_argument("Error: '" + s + "' is not a valid 2D feature name \n");

			theFeatureSet.enableFeature (fcode, enable);

			continue;
		}

		if (dim() == 3)
		{
			int a; // Feature3D
			if (!theFeatureSet.find_3D_FeatureByString(s, a, enable))
				throw std::invalid_argument("Error: '" + s + "' is not a valid 3D feature name \n");
			theFeatureSet.enableFeature (a, enable);
			continue;
		}
	}

	// IBSI gate: the Intensity-Histogram family (46 features) is available ONLY when
	// IBSI mode is on. If IBSI is off, strip any IH features the user requested
	// (individually or via *ALL_IH* / *ALL*).
	if (dim() == 2 && !ibsi_compliance)
	{
		bool anyIH = std::ranges::any_of (IntensityHistogramFeatures::featureset,
			[this](auto fc) { return theFeatureSet.isEnabled (fc); });
		if (anyIH)
		{
			theFeatureSet.enableFeatures (IntensityHistogramFeatures::featureset, false);
			if (get_verbosity_level() > 0)
				std::cout << "Warning: Intensity Histogram (IH_*) features require IBSI mode; "
				             "they are disabled because IBSI compliance is off.\n";
		}
	}
}

void Environment::check_feature_names (const std::vector<std::string>& names)
{
	// Names are resolved by expanding them, which rewrites the selection, so it is put back on both
	// ways out. The check is silent: the expansion that applies the names prints its own warnings.
	const auto ownNames = recognizedFeatureNames;
	const auto ownSet = theFeatureSet;
	const int ownVerbosity = get_verbosity_level();
	auto restore = [&]()
	{
		recognizedFeatureNames = ownNames;
		theFeatureSet = ownSet;
		set_verbosity_level (ownVerbosity);
	};

	try
	{
		recognizedFeatureNames = names;
		set_verbosity_level (0);
		expand_featuregroups();
	}
	catch (...)
	{
		restore();
		throw;
	}
	restore();
}

// 'names' is a copy: a caller may pass recognizedFeatureNames, which the check rewrites
void Environment::select_features (std::vector<std::string> names)
{
	check_feature_names (names);
	recognizedFeatureNames = names;
	expand_featuregroups();
	theFeatureMgr.apply_user_selection (theFeatureSet);
}

void Environment::show_featureset_help()
{
	const int W = 40;   // width

	if (dim() == 2)
	{
		std::cout << "\nAvailable 2D features: \n";

		for (auto f = Nyxus::UserFacingFeatureNames.begin(); f != Nyxus::UserFacingFeatureNames.end(); ++f) 
		{
			auto idx = std::distance(Nyxus::UserFacingFeatureNames.begin(), f);

			std::cout << std::setw(W) << f->first << " ";
			if ((idx + 1) % 4 == 0)
				std::cout << "\n";
		}
		std::cout << "\n";

		std::cout << "\nAvailable 2D feature groups:" << "\n";

		for (const auto& f : Nyxus::UserFacing2dFeaturegroupNames)
			std::cout << std::setw(W) << f.first << "\n";
		std::cout << "\n";
	}
	else
		if (dim() == 3)
		{
			std::cout << "\nAvailable 3D features: \n";

			for (auto f = Nyxus::UserFacing_3D_featureNames.begin(); f != Nyxus::UserFacing_3D_featureNames.end(); ++f) 
			{
				auto idx = std::distance(Nyxus::UserFacing_3D_featureNames.begin(), f);

				std::cout << std::setw(W) << f->first << " ";
				if ((idx + 1) % 4 == 0)
					std::cout << "\n";
			}
			std::cout << "\n";

			std::cout << "\nAvailable 3D feature groups:" << "\n";

			for (const auto& f : Nyxus::UserFacing3dFeaturegroupNames)
				std::cout << std::setw(W) << f.first << "\n";
			std::cout << "\n";
		}
		else
			std::cout << "No features for dimensionality " << dim() << '\n';
}

void Environment::compile_feature_settings()
{
	// every vector is filled anew below, so no metaparameter stays in force
	own_greydepth_.clear();

	f_settings_.push_back (fsett_PixelIntensity);
		feature2settings_ [typeid(PixelIntensityFeatures)] = f_settings_.size() - 1;
		// The intensity histogram family shares the intensity settings vector: the in-RAM reduce
		// (reduce_trivial_rois.cpp) hands IntensityHistogramFeatures::reduce fsett_PixelIntensity,
		// so the oversized-ROI path resolves to the same vector rather than a vector of its own.
		feature2settings_ [typeid(IntensityHistogramFeatures)] = f_settings_.size() - 1;

	f_settings_.push_back (fsett_BasicMorphology);
		feature2settings_ [typeid(BasicMorphologyFeatures)] = f_settings_.size() - 1;

	f_settings_.push_back (fsett_Neighbors);
		feature2settings_ [typeid(NeighborsFeature)] = f_settings_.size() - 1;

	f_settings_.push_back (fsett_Contour);
		feature2settings_ [typeid(ContourFeature)] = f_settings_.size() - 1;

	f_settings_.push_back (fsett_ConvexHull);
		feature2settings_[typeid(ConvexHullFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_EllipseFitting);
		feature2settings_ [typeid(EllipseFittingFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_Extrema);
		feature2settings_ [typeid(ExtremaFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_EulerNumber);
		feature2settings_ [typeid(EulerNumberFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_CaliperFeret);
		feature2settings_ [typeid(CaliperFeretFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_CaliperMartin);
		feature2settings_ [typeid(CaliperMartinFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_CaliperNassenstein);
		feature2settings_ [typeid(CaliperNassensteinFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_Chords);
		feature2settings_ [typeid(ChordsFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_HexagonalityPolygonality);
		feature2settings_ [typeid(HexagonalityPolygonalityFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_EnclosingInscribingCircumscribingCircle);
		feature2settings_ [typeid(EnclosingInscribingCircumscribingCircleFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_GeodeticLengthThickness);
		feature2settings_ [typeid(GeodeticLengthThicknessFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_RoiRadius);
		feature2settings_ [typeid(RoiRadiusFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_ErosionPixels);
		feature2settings_ [typeid(ErosionPixelsFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_FractalDimension);
		feature2settings_ [typeid(FractalDimensionFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_GLCM);
		feature2settings_ [typeid(GLCMFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_GLRLM);
		feature2settings_ [typeid(GLRLMFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_GLDZM);
		feature2settings_ [typeid(GLDZMFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_GLSZM);
		feature2settings_ [typeid(GLSZMFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_GLDM);
		feature2settings_ [typeid(GLDMFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_NGLDM);
		feature2settings_ [typeid(NGLDMfeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_NGTDM);
		feature2settings_ [typeid(NGTDMFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_Imoms2D);
		feature2settings_ [typeid(Imoms2D_feature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_Smoms2D);
		feature2settings_ [typeid(Smoms2D_feature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_Gabor);
		feature2settings_ [typeid(GaborFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_Zernike);
		feature2settings_ [typeid(ZernikeFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_RadialDistribution);
		feature2settings_ [typeid(RadialDistributionFeature)] = f_settings_.size() - 1;

		// 3D
	f_settings_.push_back(fsett_D3_VoxelIntensity);
		feature2settings_ [typeid(D3_VoxelIntensityFeatures)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_D3_Surface);
		feature2settings_ [typeid(D3_SurfaceFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_D3_GLCM);
		feature2settings_ [typeid(D3_GLCM_feature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_D3_GLDM);
		feature2settings_ [typeid(D3_GLDM_feature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_D3_GLDZM);
		feature2settings_ [typeid(D3_GLDZM_feature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_D3_NGLDM);
		feature2settings_ [typeid(D3_NGLDM_feature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_D3_NGTDM);
		feature2settings_ [typeid(D3_NGTDM_feature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_D3_GLSZM);
		feature2settings_ [typeid(D3_GLSZM_feature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_D3_GLRLM);
		feature2settings_ [typeid(D3_GLRLM_feature)] = f_settings_.size() - 1;

		// 2D image quality
	f_settings_.push_back(fsett_FocusScore);
		feature2settings_ [typeid(FocusScoreFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_PowerSpectrum);
		feature2settings_ [typeid(PowerSpectrumFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_Saturation);
		feature2settings_ [typeid(SaturationFeature)] = f_settings_.size() - 1;

	f_settings_.push_back(fsett_Sharpness);
		feature2settings_ [typeid(SharpnessFeature)] = f_settings_.size() - 1;

		for (auto& wrapd_s : f_settings_)
		{
			auto& s = wrapd_s.get();
			s.clear();
			s.resize((int)NyxSetting::__COUNT__);
			s[(int)NyxSetting::SOFTNAN].rval = resultOptions.noval();
			s[(int)NyxSetting::TINY].rval = resultOptions.tiny();
			s[(int)NyxSetting::SINGLEROI].bval = singleROI;
			s[(int)NyxSetting::USEGPU].bval = using_gpu();
			s[(int)NyxSetting::ROI_ZEROS_AS_DATA].bval = roi_zeros_as_data;
			// GLCM-specific defaults (otherwise zero-initialised). GLCM_OFFSET=0 would make
			// dx=dy=0 -> every pixel co-occurs with itself -> degenerate diagonal matrix
			// (CONTRAST=0). Default the co-occurrence distance to 1 (IBSI delta=1).
			s[(int)NyxSetting::GLCM_OFFSET].ival = 1;
			s[(int)NyxSetting::GLCM_NUMANG].ival = (int)GLCMFeature::angles.size();
			// NGTDM-specific default (otherwise zero-initialised). NGTDM_RADIUS=0 empties the
			// neighbourhood - the scan visits only the voxel of consideration and skips it - so no
			// voxel is recorded as having a neighbour, the matrix stays empty and every 3D NGTDM
			// feature divides by zero. Default the Chebyshev neighbourhood radius to 1 (IBSI
			// delta=1), which is what set_metaparam("3ngtdm/radius=...") overrides.
			s[(int)NyxSetting::NGTDM_RADIUS].ival = 1;
		}

	refresh_feature_settings_options();
	refresh_feature_settings_resolution();
}

void Environment::refresh_feature_settings_singleroi()
{
	for (auto& wrapd_s : f_settings_)
	{
		auto& s = wrapd_s.get();
		if (!s.empty())
			s[(int)NyxSetting::SINGLEROI].bval = singleROI;
	}
}

// The slots that copy the run options Python can change on a constructed object. The other slots, the
// metaparameters among them, keep their values.
void Environment::refresh_feature_settings_options()
{
	for (auto& wrapd_s : f_settings_)
	{
		auto& s = wrapd_s.get();
		if (s.empty())
			continue;
		s[(int)NyxSetting::PIXELDISTANCE].ival = get_pixel_distance();
		s[(int)NyxSetting::VERBOSLVL].ival = get_verbosity_level();
		s[(int)NyxSetting::IBSI].bval = ibsi_compliance;
		s[(int)NyxSetting::FPIMG_TARGET_DR].rval = fpimageOptions.target_dyn_range();
		s[(int)NyxSetting::FPIMG_MIN].rval = fpimageOptions.min_intensity();
		s[(int)NyxSetting::FPIMG_MAX].rval = fpimageOptions.max_intensity();
		s[(int)NyxSetting::FPIMG_ACTIVE].bval = ! fpimageOptions.empty();

		// The per-family grey depths follow the common one, so the coarse grey depth bins every texture
		// family, except in a family whose own metaparameter ("3glrlm/greydepth=...") overrides it.
		s[(int)NyxSetting::GREYDEPTH].ival = get_coarse_gray_depth();
		if (own_greydepth_.count (&s))
			continue;
		for (auto slot : { NyxSetting::GLCM_GREYDEPTH, NyxSetting::GLDM_GREYDEPTH, NyxSetting::GLRLM_GREYDEPTH,
			NyxSetting::GLSZM_GREYDEPTH, NyxSetting::NGTDM_GREYDEPTH })
			s[(int)slot].ival = get_coarse_gray_depth();
	}
}

// The resolution slot PIXELSIZEUM: the pixel size in micrometers, 0 when no resolution is given.
void Environment::refresh_feature_settings_resolution()
{
	for (auto& wrapd_s : f_settings_)
	{
		auto& s = wrapd_s.get();
		if (s.empty())
			continue;
		s[(int)NyxSetting::PIXELSIZEUM].rval = pixelSizeUm > 0.0 ? pixelSizeUm : 0.0;
	}
}

const Fsettings& Environment::get_feature_settings (const std::type_info& ftype) const
{
	// A type with no entry has no settings vector of its own, and f_settings_[0] - the intensity
	// settings - is not a substitute for one: handing it to a texture family would run that family
	// at the intensity vector's grey depth, co-occurrence offset and neighbourhood radius. Refuse
	// instead, naming the type, so a feature registered in FeatureManager but not in
	// compile_feature_settings() is reported rather than silently misconfigured.
	auto it = feature2settings_.find (std::type_index(ftype));
	if (it == feature2settings_.end())
		throw std::runtime_error (std::string("No feature settings are registered for ") + ftype.name()
			+ ". Check Environment::compile_feature_settings()");

	const Fsettings& s = f_settings_.at (it->second);
	return s;
}


