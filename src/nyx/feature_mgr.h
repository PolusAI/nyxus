#pragma once

#include "features/gabor_params.h"
#include <vector>
#include "feature_method.h"

/// @brief Dispatcher of feature calculation in the order of their mutual dependence
class FeatureManager
{
public:

	FeatureManager();
	~FeatureManager();

	// Registers a feature method
	void register_feature (FeatureMethod*);
	
	// Performs the 1:1 correspondence and cyclic dependency checks and sets up the set of user-requested features
	bool compile();

	void apply_user_selection (FeatureSet & fset);

	// Initializes feature classes' GPU-side state (the Gabor filter bank on the
	// device); a run without the GPU initializes nothing and needs no CUDA device
	bool init_feature_classes (bool using_gpu, const GaborParams& gabor);

	// After compiling, returns the number of user-requested features
	int get_num_requested_features();

	// Returns the pointer to a feature method instance
	FeatureMethod* get_feature_method (int idx);

	// Returns a feature method pointer or null
	//		fcode is Feature2D or Feature3D
	FeatureMethod* get_feature_method_by_code (int fcode);

private:

	// This test checks if there exists a feature code in Nyxus::Feature2D implemented by multiple feature methods
	bool check_11_correspondence();

	// This test checks for cyclic feature dependencies and populates 'xdeps' 
	bool gather_dependencies ();

	int get_num_fmethods_dependencies (const FeatureMethod* fm, std::vector<int> & all_dependencies, std::vector<const FeatureMethod*> & path);

	// Builds the requested set by copying items of 'featureset' requested via the command line into 'user_requested_features' along with the feature methods they depend on, directly or transitively
	void build_user_requested_set (FeatureSet & fset);
	void add_with_dependencies (FeatureMethod* fm, std::vector<FeatureMethod*> & visiting);

	void external_test_init();
	std::vector<FeatureMethod*> full_featureset;
	std::vector<FeatureMethod*> user_requested_features;	// Ordered set of FMs implementing user's feature selection
	std::vector<std::vector<int>> xdeps;	// Vector of 'full_featureset' items' extended dependencies (as feature codes)

};



