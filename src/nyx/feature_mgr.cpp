#include <string>
#include "feature_mgr.h"
#include "featureset.h"
#include "environment.h"

using namespace Nyxus;

FeatureManager::~FeatureManager()
{
	for (auto f : full_featureset)
		delete f;
	full_featureset.clear();

	user_requested_features.clear();
}

void FeatureManager::register_feature (FeatureMethod* fm)
{
	full_featureset.push_back(fm);
}

bool FeatureManager::compile()
{
	if (! check_11_correspondence())
	{
		std::cout << "Error compiling features: the 1:1 correspondence check failed\n";
		return false;
	}

	if (!gather_dependencies())	// The result will be in 'xdeps'
	{
		std::cout << "Error compiling features: the cycle check failed\n";
		return false;
	}

	return true;
}

// After compiling, returns the number of user-requested features
int FeatureManager::get_num_requested_features()
{
	return (int) user_requested_features.size();
}

// Returns the pointer to a feature method instance
FeatureMethod* FeatureManager::get_feature_method(int idx)
{
	return user_requested_features[idx];
}

void FeatureManager::apply_user_selection (FeatureSet & fset)
{
	build_user_requested_set (fset);	// the result will be stored in member 'user_requested_features'
}

// This test checks every feature code
bool FeatureManager::check_11_correspondence()
{
	FeatureSet fset;
	bool success = true;

	// check the 2D featureset
	for (int i_fcode = 0; i_fcode < (int) Nyxus::Feature2D::_COUNT_; i_fcode++)
	{
		int nProviders = 0;
		for (const auto fm : full_featureset)
		{
			if (fm->provides (i_fcode))
				nProviders++;
		}

		if (nProviders == 1)
			continue;	// OK
		else
			if (nProviders > 1)	// error - ambiguous provider (as a class 'XYZ_feature') of a feature (as a code)
			{
				success = false;
				std::cout << "Error: ambiguous provider of feature " << fset.findFeatureNameByCode((Feature2D)i_fcode) << " (code " << i_fcode << ").  (Feature is provided by multiple feature methods.) \n";
			}
			else	// error - no providers
			{
				success = false;
				std::cout << "Error: feature " << fset.findFeatureNameByCode((Feature2D)i_fcode) << " (code " << i_fcode << ") is not provided by any feature method. Check constructor of class FeatureManager\n";
			}
	}

	// check the 3D featureset
	for (int i_fcode = (int) Nyxus::Feature3D::_FIRST_; i_fcode < (int) Nyxus::Feature3D::_COUNT_; i_fcode++)
	{
		int nProviders = 0;
		for (const auto fm : full_featureset)
		{
			if (fm->provides (i_fcode))
				nProviders++;
		}

		if (nProviders == 1)
			continue;	// OK
		else
			if (nProviders > 1)	// error - ambiguous provider (as a class 'XYZ_feature') of a feature (as a code)
			{
				success = false;
				std::cout << "Error: ambiguous provider of feature " << fset.findFeatureNameByCode((Feature3D)i_fcode) << " (code " << i_fcode << ").  (Feature is provided by multiple feature methods.) \n";
			}
			else	// error - no providers
			{
				success = false;
				std::cout << "Error: feature " << fset.findFeatureNameByCode((Feature3D)i_fcode) << " (code " << i_fcode << ") is not provided by any feature method. Check constructor of class FeatureManager\n";
			}
	}

	// check the image quality featureset
	for (int i_fcode = (int) Nyxus::FeatureIMQ::_FIRST_; i_fcode < (int) Nyxus::FeatureIMQ::_COUNT_; i_fcode++)
	{
		int nProviders = 0;
		for (const auto fm : full_featureset)
		{
			if (fm->provides (i_fcode))
				nProviders++;
		}

		if (nProviders == 1)
			continue;	// OK
		success = false;
		if (nProviders > 1)
			std::cout << "Error: ambiguous provider of feature " << fset.findFeatureNameByCode((FeatureIMQ)i_fcode) << " (code " << i_fcode << ").  (Feature is provided by multiple feature methods.) \n";
		else
			std::cout << "Error: feature " << fset.findFeatureNameByCode((FeatureIMQ)i_fcode) << " (code " << i_fcode << ") is not provided by any feature method. Check constructor of class FeatureManager\n";
	}

	return success;
}

// This test checks for cyclic feature dependencies
bool FeatureManager::gather_dependencies ()
{
	FeatureSet fset;

	xdeps.clear();

	bool success = true;	// Success in terms of no cycles

	for (const auto fm : full_featureset)
	{
		std::vector<int> extendedDependencies;
		std::vector<const FeatureMethod*> path;
		int n_deps = get_num_fmethods_dependencies (fm, extendedDependencies, path);

		// Any cycle (negative number of depends) ?
		if (n_deps < 0)
		{
			std::cout << "Error: feature method " << fm->feature_info << " has a cyclic dependency \n";
			success = false;
			continue;
		}

#ifdef _DEBUG
		// Feature method instance is good
		std::cout << fm->feature_info << ": " << n_deps << " depends\n";

		// Show the user method's extended dependencies 
		for (auto fcode : extendedDependencies)
		{
			std::string fn = fcode < (int)Feature2D::_COUNT_ ? fset.findFeatureNameByCode((Feature2D)fcode)
				: fcode < (int)Feature3D::_COUNT_ ? fset.findFeatureNameByCode((Feature3D)fcode)
				: fset.findFeatureNameByCode((FeatureIMQ)fcode);
			std::cout << "\t" << fn << "\n";
		}
#endif

		// Bind 'fm' to feature methods implementing fm's extended dependency set
		xdeps.push_back (extendedDependencies);
	}

	return success;
}

// Collects in 'all_dependencies' the feature codes 'fm' depends on, directly or through another
// dependency, each once. 'path' holds the methods from the one being checked down to fm's parent: a
// dependency provided by a method on it, or by 'fm' itself, closes a cycle. A dependency reached along
// two paths is not one. Returns the number of codes added, or -1 if there is a cycle.
int FeatureManager::get_num_fmethods_dependencies (const FeatureMethod * fm, std::vector<int> & all_dependencies, std::vector<const FeatureMethod*> & path)
{
	int n_deps = 0;
	path.push_back (fm);

	for (auto fcode : fm->dependencies)
	{
		const FeatureMethod* provider = get_feature_method_by_code (fcode);

		if (provider == nullptr)
			std::cout << "Error: no registered provider for feature " << fcode << " referenced as dependency by feature method " << fm->feature_info << "\n";
		else
			if (std::find (path.begin(), path.end(), provider) != path.end())
				return -1;

		// Already collected along another path, with its own dependencies
		if (std::find (all_dependencies.begin(), all_dependencies.end(), fcode) != all_dependencies.end())
			continue;

		all_dependencies.push_back (fcode);
		n_deps++;

		if (provider)
		{
			int n_child_deps = get_num_fmethods_dependencies (provider, all_dependencies, path);
			if (n_child_deps < 0)
				return -1;
			n_deps += n_child_deps;
		}
	}

	path.pop_back();
	return n_deps;
}

FeatureMethod* FeatureManager::get_feature_method_by_code (int fcode)
{
	for (FeatureMethod* fm : full_featureset)
	{
		for (int providedFcode : fm->provided_features)
			if (providedFcode == fcode)
				return fm;
	}

	return nullptr;
}

// Appends 'fm' to 'user_requested_features' after every method it depends on, directly or through
// another dependency, so the list runs each method after the ones whose results it reads.
// 'visiting' holds the methods on the current dependency path. compile() rejects a cycle; the guard
// keeps one from recursing without end in a manager that was not compiled.
void FeatureManager::add_with_dependencies (FeatureMethod* fm, std::vector<FeatureMethod*> & visiting)
{
	if (std::find(user_requested_features.begin(), user_requested_features.end(), fm) != user_requested_features.end()
		|| std::find(visiting.begin(), visiting.end(), fm) != visiting.end())
		return;

	visiting.push_back (fm);
	for (auto depend_fc : fm->dependencies)
	{
		FeatureMethod* depend_fm = get_feature_method_by_code ((int)depend_fc);
		if (depend_fm == nullptr)
			throw (std::runtime_error("Feature " + std::to_string((int)depend_fc) + " is not provided by any feature method. Check constructor of class FeatureManager"));
		add_with_dependencies (depend_fm, visiting);
	}
	visiting.pop_back();

	user_requested_features.push_back (fm);
}

// Builds the requested set: the feature methods providing the features enabled in 'fset', each
// preceded by its dependencies, closed transitively
void FeatureManager::build_user_requested_set (FeatureSet & fset)
{
	user_requested_features.clear();

	// Requested feature codes (as integer constants)
	std::vector<std::tuple<std::string, int>> rfc = fset.getEnabledFeatures();

	// Find feature methods implementing them
	std::vector<FeatureMethod*> visiting;
	for (auto f_info : rfc)
	{
		int fc = std::get<1>(f_info);
		FeatureMethod* fm = get_feature_method_by_code (fc);

		if (fm == nullptr)
			throw (std::runtime_error("Feature " + std::to_string(fc) + " is not provided by any feature method. Check constructor of class FeatureManager"));

		add_with_dependencies (fm, visiting);
	}
}

