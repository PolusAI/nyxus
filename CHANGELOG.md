# Changelog

## [0.14.0](https://github.com/PolusAI/nyxus/compare/v0.13.0...v0.14.0) (2027-01-01)


### ⚠ BREAKING CHANGES

* **io:** a floating-point TIFF label image stored in strips is refused; save the labels as integers. A tiled TIFF with a tile that stores no data (a sparse file) stops the run instead of reading that tile as 0.
* **python:** code that called set_params() with features, ibsi or neighbor_distance now gets the columns and values of the new settings, where it got those of the constructor. set_params() raises ValueError for an unknown feature name, a neighbor_distance or n_feature_calc_threads of 0 or less and a negative verbose, and an empty features list, which was ignored, computes no features.
* **texture:** the 30 3D GLCM and 16 3D GLRLM plain columns are renamed and multiplied by thirteen; the former value of a column is <code>_0. *3D_ALL* gives 767 feature columns instead of 215. 3D GLCM values held by direction slot are in a new order.
* **3d glcm:** on a ROI with such a direction, 3GLCM_CORRELATION_AVE reports the mean over the directions that have voxel pairs, undefined ones entering as the substitute. In Arrow and Parquet files 3GLCM_CORRELATION in such a direction is the substitute.
* **gabor:** GABOR values change for command-line runs without --gaborfreqs and --gabortheta, and for CPU runs with an odd --gaborkersize (Python gabor_kersize). Runs with an even kernel size and explicit or Python-default pairs give the same values.
* **morphology:** COMPACTNESS takes new values on every ROI of more than one pixel. It is dimensionless, 1 for a disk, and larger for a less compact ROI.
* **3d gldm:** without binning (coarse grey depth 0 or IBSI mode), the 3GLDM_* features of a ROI that holds a voxel of intensity 0 change: those voxels are counted, and every grey level of the ROI is one higher.
* **texture:** GLCM, GLRLM, GLSZM, GLDM, GLDZM and NGTDM features, 2D and 3D, can change at a positive coarse grey depth, the default included, for a ROI that holds an intensity exactly on a level edge. NGLDM, zero and negative grey depths and IBSI mode keep their values.
* **texture:** GLRLM, GLSZM, GLDM, GLDZM and NGLDM features, 2D and 3D, of a ROI of one intensity are now computed values instead of the --noval substitute, except LGLCE, LDLGLE and HDLGLE of NGLDM when that ROI is at grey level 0. Out of core, 2D NGLDM also changes for every ROI that holds a pixel of intensity 2^32 - 1, constant or not: the mask keeps those pixels, so the values are the in-RAM ones.
* **gldzm:** GLDZM_SDE, GLDZM_LDE, GLDZM_SDLGLE, GLDZM_SDHGLE, GLDZM_LDLGLE, GLDZM_LDHGLE, GLDZM_ZDNU, GLDZM_ZDNUN, GLDZM_ZDM, GLDZM_ZDV and GLDZM_ZDE can change for an ROI that does not fill its bounding box or that holds pixels of intensity 0, and in whole-slide mode. With roi_zeros_as_data on, pixels of intensity 0 in the ROI change nothing. An ROI that fills its bounding box and has no pixel of intensity 0 keeps its values, as do the features that read no distance, to within rounding.
* **ngldm:** NGLDM_LGLCE, NGLDM_LDLGLE, NGLDM_HDLGLE, 3NGLDM_LGLCE, 3NGLDM_LDLGLE and 3NGLDM_HDLGLE rise on every ROI that has pixels of grey level 0, by the ratio of all its pixels to those of nonzero level.
* **moments:** the values of the 62 distance-weighted moments change.
* **features:** all 24 FRAC_AT_D_*, MEAN_FRAC_* and RADIAL_CV_* columns change value. No other column changes.
* **image quality:** SHARPNESS takes new values, between 0 and sqrt(2), on every ROI with an edge. MIN_SATURATION and MAX_SATURATION change for a ROI that does not fill its bounding box and in whole-image mode, where pixels outside the ROI are no longer counted, and MIN_SATURATION of a constant ROI is 1 instead of 0.
* **intensity histogram:** in IBSI mode the values of IH_P10, IH_P90, IH_INTERQUANTILE_RANGE, IH_QUANTILE_COEFFICIENT_OF_DISPERSION, IH_ROBUST_MEAN and IH_ROBUST_MEAN_ABSOLUTE_DEVIATION change, in both the _IDX and _VAL forms. In a ROI of two pixels the four robust features return the --noval substitute.
* **features:** on such degenerate ROIs these columns change at the default --noval=0: an infinite IH ratio reads 0 and a flat-hull Martin residue reads 0.
* **features:** count the pixel at the Zernike disk centre in the m = 0 moments

### Bug Fixes

* **3d glcm:** report the substitute for an undefined correlation ([f75616a](https://github.com/PolusAI/nyxus/commit/f75616a65f01c41da3de81334ebd6e054b66442f))
* **3d gldm:** count ROI voxels of intensity 0 when intensities are not binned ([750a4f8](https://github.com/PolusAI/nyxus/commit/750a4f8fc0aabfd3a36eb6e4fe61ee8f3a27c16c))
* **build:** read .nii.gz in every build and carry the release version in version.h ([2b707e4](https://github.com/PolusAI/nyxus/commit/2b707e4124ea59b1179eea4cf1bb959d1185509b))
* **cli:** refuse an unsupported or repeated --glcmAngles entry ([5adccc8](https://github.com/PolusAI/nyxus/commit/5adccc8a49e77ec49f6ed83661e644ff84246bf9))
* **features:** count the pixel at the Zernike disk centre in the m = 0 moments ([9321167](https://github.com/PolusAI/nyxus/commit/93211673971eb44372f802e68eeb32e7136632f2))
* **features:** fit the enclosing circle in linear time and report --noval for flat calipers and zero histogram denominators ([206e54e](https://github.com/PolusAI/nyxus/commit/206e54eba38405477f3ce5c0782a1b712b31e9ae))
* **features:** make feature selection follow every requested name ([13f9253](https://github.com/PolusAI/nyxus/commit/13f9253e4ec6f0860e931e115574fbe8f653de5d)), closes [#489](https://github.com/PolusAI/nyxus/issues/489) [#519](https://github.com/PolusAI/nyxus/issues/519)
* **features:** measure the 2D radial distribution as CellProfiler does ([3e94d0c](https://github.com/PolusAI/nyxus/commit/3e94d0c5a3159f6efa5f83a4a7a89ea8751ede29))
* **gabor:** centre odd Gabor kernels and use one default filter set ([579a554](https://github.com/PolusAI/nyxus/commit/579a55447955f39663186c17c28437b9491dccd0))
* **gldzm:** measure the 2D zone distance to the nearest pixel outside the ROI ([69744e5](https://github.com/PolusAI/nyxus/commit/69744e58e110769d06c011eed980e896dbd1105e))
* **image quality:** compute SHARPNESS as the DOM measure and count saturations over the ROI ([29fef3d](https://github.com/PolusAI/nyxus/commit/29fef3d9dc191d6187d8bdba1ec6c51367a54b64))
* **intensity histogram:** take the IH percentiles between ranks of the bin values, as MIRP does ([84c4803](https://github.com/PolusAI/nyxus/commit/84c480315efa031caa8b72a9ec2add46e838d67d))
* **io:** name the label image in the refusal of its floating-point pixels ([938dcb2](https://github.com/PolusAI/nyxus/commit/938dcb2cf0880358b9a41e50280d720d5d47d635))
* **io:** pair images by the mapping file in a shared folder and resolve bare 3D names ([01e0853](https://github.com/PolusAI/nyxus/commit/01e08531189fd9225958dd1373a4647934b25dd7))
* **io:** read big-endian OME-Zarr arrays and single-series bioformats2raw roots ([f135441](https://github.com/PolusAI/nyxus/commit/f135441d098fa3ad69405d7c1097b39619fb65d7))
* **io:** refuse unreadable TIFF tiles and floating-point striped label images ([fc791a7](https://github.com/PolusAI/nyxus/commit/fc791a74a04d9935772557a12351855475bef9a2))
* **moments:** weigh the weighted moments by ln(1 + d) of the exact distance to the contour ([7f3f5c6](https://github.com/PolusAI/nyxus/commit/7f3f5c6c3fac115beea1acba4cd1ec242f5d8fd0))
* **morphology:** make COMPACTNESS a dimensionless compactness measure, 1 for a disk ([e61a298](https://github.com/PolusAI/nyxus/commit/e61a2989cfd51a62a59c75d31cc7c91ccb78ffbe))
* **ngldm:** average the low grey level emphases over the pixels of nonzero level ([e6e3c38](https://github.com/PolusAI/nyxus/commit/e6e3c380a51cf2bd6ed1566f55cb5e54e959cc1c))
* **nifti:** read the named file's voxels and refuse a volume on its header ([21672b2](https://github.com/PolusAI/nyxus/commit/21672b2e08fe1c84fe6c09a179e29a8fe4d96b2f))
* **nifti:** refuse a header the NIfTI library cannot convert instead of ending the process ([f918db5](https://github.com/PolusAI/nyxus/commit/f918db5fcb9b0afc27f65cdbf791fa174158be12))
* **ooc:** reset NGTDM grey levels between ROIs and seek 2D temp files past 2 GB ([8a0bca4](https://github.com/PolusAI/nyxus/commit/8a0bca4a37c1f8efb780c48557aaf4cd147ce432)), closes [#512](https://github.com/PolusAI/nyxus/issues/512)
* **python:** make set_params() change the features computed, not only what get_params() reports ([bf355ef](https://github.com/PolusAI/nyxus/commit/bf355ef6dd5ea6252a8efd74e9e0146e7fd097e9))
* **texture:** compute MATLAB-style grey levels exactly ([7b2a9b6](https://github.com/PolusAI/nyxus/commit/7b2a9b615817fbdf9e363108d8688bb735444678))
* **texture:** compute the texture features of a constant ROI ([a92371c](https://github.com/PolusAI/nyxus/commit/a92371c0dc322494baacb9697e7e2bc8af7bb572))
* **texture:** write every direction of the 3D GLCM and GLRLM codes in one slot order ([8fbe3a4](https://github.com/PolusAI/nyxus/commit/8fbe3a46201b1cb3fae7f32e8dfcf9c34940227e))


### Documentation

* **conventions:** explain how float images are quantized before texture binning ([4dcd469](https://github.com/PolusAI/nyxus/commit/4dcd469deaa9a30353178b226256e0a4e41527e0))
* list the 3D GLCM and GLRLM per-direction columns ([ed717d8](https://github.com/PolusAI/nyxus/commit/ed717d8aa3f0c8c556fb8406c74faa2ed88dcd46))
* **validation:** name the first-order statistics MIRP vets ([a62daa3](https://github.com/PolusAI/nyxus/commit/a62daa3b662a2b0720619762b3f5ae59402f32e3))


### Code Refactoring

* **globals:** remove the unused image matrix buffer globals ([45a8226](https://github.com/PolusAI/nyxus/commit/45a8226141ac6830447b16cfb4f8af99fe891486))
* **ngtdm:** keep the IBSI grey-level loop and rely on clear_buffers alone ([025ad77](https://github.com/PolusAI/nyxus/commit/025ad77d75a7eed89a21be699cfce47e6696b3f8))

## [0.13.0](https://github.com/PolusAI/nyxus/compare/v0.12.1...v0.13.0) (2026-12-18)


### ⚠ BREAKING CHANGES

* **texture:** with the default settings, 2D GLRLM, GLSZM, GLDZM and NGTDM no longer count the pixels of the bounding box outside the mask, mask holes or ROI pixels of intensity 0 as grey level 1, and 2D NGLDM leaves ROI pixels of intensity 0 out. Their default values change on ROIs that do not fill their bounding box or hold pixels of intensity 0. With raw levels too (a grey depth of 0, or IBSI mode), 2D GLDZM zone percentage and NGLDM change on ROIs that hold pixels of intensity 0. A 2D ROI of one nonzero intensity with pixels of intensity 0 now returns the constant-ROI values in every texture family, and under a positive grey depth 2D GLCM returns them for any ROI with such pixels whose nonzero intensities share one level.
* **features:** AREA_UM2 is now AREA_PIXELS_COUNT * pixel_size^2 whenever a resolution is given. The Python pixels_per_micron of Nyxus, Nyxus3D and ImageQuality defaults to None (no resolution) instead of 1.0, and get_params() reports 0 for it. set_params() and set_environment_params() raise ValueError for a value out of range, including the -1 that used to mean no change, and cannot remove a resolution once given. --pixelsPerCentimeter refuses values sscanf used to accept, such as 10,000 or 20000px.
* **features:** bin a grey level on a bin edge into the bin it opens
* **python:** features of an in-memory int8 or int16 image spanning more than half its type's range, of any ImageQuality.featurize image with negative values, of a floating-point image holding NaN or an infinity, and of a non-negative image in a stack that also holds a negative image change. Each image of a stack is now shifted by its own minimum, not by the stack's.
* **image quality:** compute POWER_SPECTRUM_SLOPE as CellProfiler's power log-log slope
* **nested:** Nested.find_relations returns Image, Child_Image, Parent_Label, Child_Label and Child_Pixels. Nested.featurize takes the featurize_directory/featurize_files table unmodified (do not rename ROI_label to label), requires the relations' Child_Image and Child_Pixels columns, and returns one row per parent indexed by (Image, Parent_Label) instead of one per child label.
* **erosion:** EROSIONS_2_VANISH changes for most ROIs: a ROI that fills its bounding box no longer reports 1000, small boxes no longer report 0, a ROI of a single intensity no longer reports 0, and the value no longer depends on the ROI's orientation. EROSIONS_2_VANISH_COMPLEMENT is no longer always 0.
* **morphology:** exact enclosing circle and calipers, Feret over 0-170 degrees, hole-free chords
* **3d-shape:** 3VOXEL_VOLUME of a segmented ROI is the exact voxel count times the voxel volume, 2.34e-6 relative above the previous value. In whole-volume mode, and with single_roi=True, the three axis lengths, 3ELONGATION and 3FLATNESS report the box's values instead of 0.
* **ngtdm:** NGTDM_* and 3NGTDM_* values change for ROIs that reach these edges. With default settings only NGTDM_COARSENESS of a ROI whose neighbourhood differences are all 0 changes (from the --noval substitute to 10^6). With no binning: NGTDM_BUSYNESS for a ROI whose lowest non-zero intensity is above 1, 3NGTDM_BUSYNESS for one whose lowest intensity is above 1, or in IBSI mode is not 0; NGTDM_CONTRAST for a ROI holding a level whose pixels have no neighbour. In every mode, every NGTDM_* and 3NGTDM_* feature of a ROI of one grey level or with no grey-tone difference, and NGTDM_BUSYNESS / 3NGTDM_BUSYNESS of a ROI whose i p_i are equal but round apart in double (from about 10^16 to 0).
* **intensity:** divide the covered range by the whole image and sum squares in double
* **glcm:** average the _AVE codes over the directions that have pairs
* **glcm:** with the default binning GLCM_CLUPROM, GLCM_CLUSHADE, GLCM_CLUTEND, GLCM_SUMVARIANCE, GLCM_JVAR and GLCM_INFOMEAS1, their _AVE columns and their 3GLCM_ twins take new values; a constant 2D ROI reports --noval in its GLCM columns; and the output gains GLCM_HOM2_AVE and 3GLCM_HOM2_AVE.
* **contour:** every contour-based feature, in RAM and out of core, changes value on ROIs with holes, several fragments or one-pixel-wide parts, and the following change on every ROI: ROI_RADIUS_*, the inscribing and circumscribing circle diameters, the radial distribution (FRAC_AT_D, MEAN_FRAC, RADIAL_CV, whole-slide mode included), and all 62 weighted moments. With the contour on the ROI's edge pixels the weighted mass of a disk is negative up to a radius of about 11, so for such ROIs the odd-order weighted normalized central moments and weighted Hu invariants 3 to 7, shape and intensity, return 0, and near the sign change they are very large (on a disk of radius 12 WT_NORM_CTR_MOM_30 is -33355).

### Features

* **intensity:** add COV_BIASED, 3COV_BIASED and EDGE_STDDEV_INTENSITY_BIASED ([9828dc0](https://github.com/PolusAI/nyxus/commit/9828dc0076e9a142cfb54a90ac46b7556a361473))
* **texture:** add roi_zeros_as_data to read 2D ROI membership from the mask ([e73a232](https://github.com/PolusAI/nyxus/commit/e73a23225d90cefc884f4e1a6176e3c888df0d8d))


### Bug Fixes

* **2d features:** keep one-pixel and long thin ROIs from crashing or reading stale values ([2411943](https://github.com/PolusAI/nyxus/commit/24119436bf572b416bbbc1c1c3101c2410eeca0c))
* **3d-shape:** count voxels for 3VOXEL_VOLUME and give a whole-volume box its principal axes ([d55899c](https://github.com/PolusAI/nyxus/commit/d55899c5f4fdf99eee6b0a93894b14f7b9169ca5))
* **arrow:** raise when the Arrow or Parquet output file cannot be opened ([4221b80](https://github.com/PolusAI/nyxus/commit/4221b80bec4a831e0d826f627f66229e7289c085))
* **build:** default MSVC Ninja builds to Release and publish an sdist ([c041284](https://github.com/PolusAI/nyxus/commit/c04128464db8b9813d313c8c83211d0e01cc546d))
* **ci:** leave the build type as on main and drop the CI-code tests ([8560243](https://github.com/PolusAI/nyxus/commit/85602436bd142943e5dc2e4689833bb3feb9f44a))
* **ci:** publish the sdist only beside a full wheel grid ([e578bc4](https://github.com/PolusAI/nyxus/commit/e578bc48a7076525d7c95e74413d831ca4e6c507))
* **ci:** report missing release wheels instead of publishing an sdist ([28a113c](https://github.com/PolusAI/nyxus/commit/28a113c5e975901709515deb7f6e45ef52fe8fb3))
* **contour:** trace every ROI border in order, in absolute coordinates ([6552ee5](https://github.com/PolusAI/nyxus/commit/6552ee551c2c8715d172d232ae2b21a23ce7a8cc))
* **erosion:** count erosions of the whole mask and compute the complement ([6507b40](https://github.com/PolusAI/nyxus/commit/6507b404cacf294ab31d6074dbae60c257f06170))
* **features:** bin a grey level on a bin edge into the bin it opens ([0e1a2cd](https://github.com/PolusAI/nyxus/commit/0e1a2cdf5b3f2b0a60d1db8c602e8569a292adec))
* **features:** compute AREA_UM2 from --pixelsPerCentimeter and pixels_per_micron ([b2bd46e](https://github.com/PolusAI/nyxus/commit/b2bd46ebde4f333a03eb93d69d122b9f68e6c16f))
* **features:** size and address matrix and cube buffers in size_t ([068e2df](https://github.com/PolusAI/nyxus/commit/068e2df0e79a2f602896a279b59f2b9688d1afdd))
* **fractal:** walk each border separately for FRACT_DIM_PERIMETER ([bdb006b](https://github.com/PolusAI/nyxus/commit/bdb006b4dde32d4abbb6d3a45e0640d71e1cf2a3))
* **glcm:** average the _AVE codes over the directions that have pairs ([8b84384](https://github.com/PolusAI/nyxus/commit/8b843842cb03fa5e55cbbf50c1877cf3f28fc31e))
* **glcm:** follow the IBSI definitions on the default one-order matrix ([310417c](https://github.com/PolusAI/nyxus/commit/310417c0bec98aa864a151d575a70bd76461af99))
* **glcm:** keep computing a 3D ROI of one grey level ([6f2e336](https://github.com/PolusAI/nyxus/commit/6f2e33645e8efee95e5920754013244dc65b23bf))
* **glcm:** refuse a ROI whose 2D co-occurrence matrix cannot be held on its own ([fe93a90](https://github.com/PolusAI/nyxus/commit/fe93a90530e3c1ddb0b52739ec98bd17dc4e1105))
* **glcm:** use grey levels, not matrix rows, when PyRadiomics binning leaves bins empty ([405982c](https://github.com/PolusAI/nyxus/commit/405982c41a0e8ba66102be9972241dfb28b9722a)), closes [#510](https://github.com/PolusAI/nyxus/issues/510)
* **glszm:** grow 2D zones through all eight neighbours ([777760c](https://github.com/PolusAI/nyxus/commit/777760cbc7a2486d0e3a7bcfa4c277e7ba7b0645))
* **image quality:** compute POWER_SPECTRUM_SLOPE as CellProfiler's power log-log slope ([1463d02](https://github.com/PolusAI/nyxus/commit/1463d02fb0fedc131ece3d42c49df4211e1191e1)), closes [#514](https://github.com/PolusAI/nyxus/issues/514)
* **intensity:** divide the covered range by the whole image and sum squares in double ([9e639aa](https://github.com/PolusAI/nyxus/commit/9e639aa21b09e1bb3bddef8d500e6c1223529fd0))
* **io:** detect whole-slide mode by comparing the directories, not their spellings ([61318a5](https://github.com/PolusAI/nyxus/commit/61318a5e0d02b15047c30ae24c903d001135d9ea))
* **io:** read a real-valued label sample without an undefined conversion ([dfc062c](https://github.com/PolusAI/nyxus/commit/dfc062c5a3b268574d06e861e20f8a7dd6afbb0b))
* **io:** report load-time errors instead of crashing or aborting ([f4174d1](https://github.com/PolusAI/nyxus/commit/f4174d1d40070f41e2912f54d1ee697dc6da0c0f))
* **morphology:** exact enclosing circle and calipers, Feret over 0-170 degrees, hole-free chords ([9e57529](https://github.com/PolusAI/nyxus/commit/9e57529f054bfe1102c55b2ac01198c80b795d45))
* **nested:** relate each child to its own parent, weight WMA by pixel count, aggregate per parent ([38b8b3d](https://github.com/PolusAI/nyxus/commit/38b8b3ddb6807292e360aaf8a0a058f3615dc200))
* **ngtdm:** follow the IBSI definitions at the NGTDM edges, number levels from 1 ([49198f0](https://github.com/PolusAI/nyxus/commit/49198f0c6b16b9773cc0eb05ccd9232d14643251))
* **nifti:** quantize float NIfTI volumes with fractional values instead of truncating them ([da58722](https://github.com/PolusAI/nyxus/commit/da58722cbfeb05989dbfd2a4d8809f4f87670dee))
* **omezarr:** place each sample by the declared order of Z, Y and X ([7d40a32](https://github.com/PolusAI/nyxus/commit/7d40a3283e69ea59d79fc43bf7aa0891308f9fd2)), closes [#522](https://github.com/PolusAI/nyxus/issues/522)
* **omezarr:** zero the tile past a partial chunk ([509acfa](https://github.com/PolusAI/nyxus/commit/509acfa484fa6d155c71ba86ee9003d58ee76f57))
* **ooc:** make every contour-based feature out of core equal its in-memory value ([e3474e5](https://github.com/PolusAI/nyxus/commit/e3474e5bb719b5d10d0e59f77869f0887a21740d))
* **ooc:** skip the part of a partial edge tile past the image in the 2D out-of-core scan ([a8bd953](https://github.com/PolusAI/nyxus/commit/a8bd9537648cfa90e8b67b0dbcb3de995ee24268))
* **python:** leave the caller's array unchanged in featurize and raise the Arrow error text ([a0d1bce](https://github.com/PolusAI/nyxus/commit/a0d1bceb77a2352571d4647a2db877d535d12d8b))
* **python:** shift negative intensity arrays without overflow in Nyxus and ImageQuality ([af8982d](https://github.com/PolusAI/nyxus/commit/af8982dbd4069bfcaaa6b1fad2e301805fe6e8b7))
* **texture:** treat intensity 0 as background in every 2D texture family by default ([a109135](https://github.com/PolusAI/nyxus/commit/a109135545736645c97c606f596c4545d2637b69))
* **tiff:** zero-fill partial strip tiles and walk only a tile's in-image pixels ([a2be144](https://github.com/PolusAI/nyxus/commit/a2be14466bd95f5367e290d32c486bd62f80a684))


### Performance Improvements

* **features:** zero a new SimpleCube once ([3f90da6](https://github.com/PolusAI/nyxus/commit/3f90da68b6ef1e16c50133f32d1abbb02d4bf5c2))


### Documentation

* **building:** drop the Git usr\bin PATH step for the Windows script ([478dfa0](https://github.com/PolusAI/nyxus/commit/478dfa08c2ff19bea036a01dddd6f44e9ed12178))
* **formats:** state the floating-point label rule without a forecast ([d26691e](https://github.com/PolusAI/nyxus/commit/d26691e4a625e00afb824fbbd82f3d2ea0e96374))
* **glcm:** regenerate the feature reference for the PyRadiomics GLCM tests ([5925fb0](https://github.com/PolusAI/nyxus/commit/5925fb0ed01b8da927cf004f2c36b446b2be2b04))
* **glrlm:** describe directions that cross a thin ROI in the _AVE columns ([05f1883](https://github.com/PolusAI/nyxus/commit/05f188377a62b5a7372ad1bd588250fd029dbe42))
* **installation:** reduce the installation page to plain install instructions ([1c850f8](https://github.com/PolusAI/nyxus/commit/1c850f870e982942254d269be8dabb6d03648f3a))
* **intensity histogram:** state HISTOGRAM's bin-edge difference without a forecast ([c86d741](https://github.com/PolusAI/nyxus/commit/c86d741d6770232b325c52458bfc74d2d6c5941f))
* name 0.12.1 among the Debug-built conda-forge Windows packages ([17bf68f](https://github.com/PolusAI/nyxus/commit/17bf68f184e191506767d9628664b8cb17644d49))
* say which releases carry an sdist and which wheels require all extras ([7a173a1](https://github.com/PolusAI/nyxus/commit/7a173a1a40e31b64470b1e4cb7dd40f0f5013d31))
* state on the index page which Nyxus version the pages describe ([7d0d7ba](https://github.com/PolusAI/nyxus/commit/7d0d7ba9345a7d8803ed297afdb31b8d8517d95e))
* state the Windows package facts of 0.12.0 and 0.12.1 ([e85a0ff](https://github.com/PolusAI/nyxus/commit/e85a0ffb163b952572d35ef6d065af80be9a3d38))
* **vetting:** count the Arrow open-failure tests in not_covered.md ([d679b7f](https://github.com/PolusAI/nyxus/commit/d679b7f6fe0a543d53b8b85a6c96cd553ced437f))


### Code Refactoring

* **features:** gate AREA_UM2 on PIXELSIZEUM and leave XYRES unwritten ([2a7c2bc](https://github.com/PolusAI/nyxus/commit/2a7c2bc655962be742486a208a4f26a52c1483e5))
* **features:** remove the unused XYRES feature setting ([f4f5ea0](https://github.com/PolusAI/nyxus/commit/f4f5ea03c41f89049d25636cb34195068bc483f1))
* **glcm:** drop the identity k-value vectors and record the gap-levels recipe ([fc296fc](https://github.com/PolusAI/nyxus/commit/fc296fca7ad246644012b73b3754fc45f41bc332))
* **helpers:** remove fft.h, which nothing includes ([781e664](https://github.com/PolusAI/nyxus/commit/781e664116f70fa9df0b77ec95cb12e4ee805704))
* **intensity:** record a montage's intensity range once ([9dbc5e5](https://github.com/PolusAI/nyxus/commit/9dbc5e55e83d5a5ae2fdb4bf67f26dc233da4a9b))
* **morphology:** remove the rotations no feature calls ([73e6443](https://github.com/PolusAI/nyxus/commit/73e644345a86c53f99a9a9c6b3193f01d04a0e1d))
* **nested:** remove the module's unreachable CSV output ([2ef0943](https://github.com/PolusAI/nyxus/commit/2ef0943d2928a27257229cd3ac0c3459d36b7e21))

## [0.12.1](https://github.com/PolusAI/nyxus/compare/v0.12.0...v0.12.1) (2026-11-10)


### Bug Fixes

* **ci:** build the macOS prereqs without OpenSSL ([697eaeb](https://github.com/PolusAI/nyxus/commit/697eaeb15d12edc45111213144eb4ab5c67edeb5))
* **ci:** name the CUDA wheels nyxus-cuda11x / nyxus-cuda12x again ([6224be6](https://github.com/PolusAI/nyxus/commit/6224be6f7ee365a4a740b1a30fdffd021af49ef9))
* **ci:** run the macOS arm64 jobs on macos-15 ([74b4c20](https://github.com/PolusAI/nyxus/commit/74b4c208d3bcff61b5372cf1718ec5423c1ff5c4))

## [0.12.0](https://github.com/PolusAI/nyxus/compare/0.11.0...v0.12.0) (2026-11-05)


### ⚠ BREAKING CHANGES

* **intensity:** P01, P10, P25, P75, P90, P99, INTERQUARTILE_RANGE, QCOD, ROBUST_MEAN and ROBUST_MEAN_ABSOLUTE_DEVIATION, and their 3D twins (3P01 ... 3ROBUST_MEAN_ABSOLUTE_DEVIATION), are now exact sample percentiles by numpy's linear rule instead of values read off a 100-bin histogram, so they change value on most ROIs. There is no setting that restores the previous rule.
* **3d morphology:** 3AREA is now the marching-cubes mesh area instead of the voxel-face count, and 3AREA_2_VOLUME, 3COMPACTNESS1, 3COMPACTNESS2, 3SPHERICAL_DISPROPORTION and 3SPHERICITY are now computed over 3AREA and 3MESH_VOLUME instead of the face count and 3VOXEL_VOLUME. All six features change value on every 3D ROI. There is no setting that restores the previous definitions.
* **binning:** 3D GLRLM, GLSZM, GLDM and NGTDM now bin at the coarse grey depth, so their default output moves from unbinned raw levels to 64 MATLAB-style levels. Pass --coarseGrayDepth=0 (coarse_gray_depth=0 in Python), or set 3<family>/greydepth=0 for one family, to get the previous unbinned output. Python's set_params() and set_environment_params() now raise ValueError for a coarse_gray_depth other than the object's current one; pass a different depth to the constructor.
* **omezarr:** OME-Zarr support now requires z5 3.0.1 and C++20; xtensor/xsimd are no longer used.

### Features

* **3d morphology:** take 3AREA and its ratios on the marching-cubes mesh, as IBSI defines them ([a229951](https://github.com/PolusAI/nyxus/commit/a22995113d39a2a41d5f1c9d73fd19eae8edf5b9))
* **helpers:** add ceil_pow2 (tight next power of two) ([d0992dc](https://github.com/PolusAI/nyxus/commit/d0992dcfadec673712aa8f4fb3a9353a6a06224b))
* **hounsfield:** --preserve-hu CT/Hounsfield intensity preservation ([1b5667f](https://github.com/PolusAI/nyxus/commit/1b5667fd85d9f9abcb3bbebdd583fcbee23ab5b0))
* **hounsfield:** keep HU offset base at scanned slide min under fp-options; enable bare CLI --preserve-hu ([43f8063](https://github.com/PolusAI/nyxus/commit/43f80638c65f9682afac75a78ee4327483de1c60))
* **hounsfield:** wire --preserve-hu through the 3D NIfTI loader ([65c9ad9](https://github.com/PolusAI/nyxus/commit/65c9ad9be90f0fc2ad03757b62441d1558d2871c))
* **intensity:** take the percentiles exactly, by numpy's linear rule ([c868d54](https://github.com/PolusAI/nyxus/commit/c868d54c646b0f74fa8ff3aa1c6250b4743136d9))
* **io:** add the OME metadata, plane addressing and out-of-core machinery ([e500077](https://github.com/PolusAI/nyxus/commit/e5000777a78ac0fbc216b6ab962f0d6cea9e0a4e))
* **io:** read every pass through one streamed path, addressed by channel and timeframe ([773ea75](https://github.com/PolusAI/nyxus/commit/773ea7556adc13d0ba32c7df3dbe0a9060dc97bf))
* **io:** stream oversized 3D volumetric ROIs out-of-core across all texture families ([04857e2](https://github.com/PolusAI/nyxus/commit/04857e20729d5f9d8afb7315fbcb8dea9c276074))
* **omezarr:** migrate to z5 3.0.1 ArrayView API, drop xtensor ([225b9b9](https://github.com/PolusAI/nyxus/commit/225b9b917103f79dc8d27ff7ce4c2390c60db3ae))
* **vetting:** check_coverage CLI (--check/--write) + drift guard ([0ad65ee](https://github.com/PolusAI/nyxus/commit/0ad65eeb72e846129630f269b46253f6f2dae607))
* **vetting:** check_coverage registry load + schema/token validation ([44d2bfa](https://github.com/PolusAI/nyxus/commit/44d2bfa834ff40126b96f87ea6ec571da36405ed))
* **vetting:** coverage stats + markdown report generation ([0f85581](https://github.com/PolusAI/nyxus/commit/0f85581e62480a807d4303ded3988b4adf3c659d))


### Bug Fixes

* **2d zernike:** seed the angular tables at repetition 0, not 1 ([2eb3cc3](https://github.com/PolusAI/nyxus/commit/2eb3cc31988f41de103bf22d0355fb4d5d8c5d1d))
* **3d gldzm:** hold the ROI mark in the distance cube, and index the vetted features ([334936c](https://github.com/PolusAI/nyxus/commit/334936c34ade2b110f57f0e6c6eef9f6c4ed9219))
* **3d gldzm:** keep a ROI voxel whose grey level is zero, and say what the family costs ([ea9dd3a](https://github.com/PolusAI/nyxus/commit/ea9dd3a5f6cda073b2c1c04554451e5cdd487865))
* **3d gldzm:** over the ROI, at 26-connectivity, at the IBSI distance ([cf5d971](https://github.com/PolusAI/nyxus/commit/cf5d971a5d1a453f34c117aa2e20eaf139dfdbf9))
* **3d gldzm:** refuse an out-of-core box whose border distance outgrows its 16-bit buffer ([2eed988](https://github.com/PolusAI/nyxus/commit/2eed9881585e8543fdd920cd835b326f4436686d))
* **3d morphology:** compute 3MESH_VOLUME out-of-core too, and keep 3AREA as on main ([d457455](https://github.com/PolusAI/nyxus/commit/d45745576f11661b80ac6bed72badc51f4db2e4b))
* **3d morphology:** hull the mesh vertices, and sum both volumes exactly ([8cbe064](https://github.com/PolusAI/nyxus/commit/8cbe064e5351ec713ea401503c22976844f9056f))
* **3d morphology:** integrate the ROI surface mesh, and build the hull in double ([9b9be52](https://github.com/PolusAI/nyxus/commit/9b9be522c395ad4f2ed7e8e4ab03b905df80add1))
* **3d morphology:** make the convex hull exact on lattice voxels ([8b7ba7c](https://github.com/PolusAI/nyxus/commit/8b7ba7c4ba8ecc0efa8081f39f1392722b64fc2a))
* **3d ngtdm:** confine the neighbourhood to the ROI ([ea3ec4c](https://github.com/PolusAI/nyxus/commit/ea3ec4cdcd07a4de7fc2d11df585ee57dc16ca45))
* **3d ngtdm:** count only non-empty rows in Ngp ([962f7f5](https://github.com/PolusAI/nyxus/commit/962f7f53cd02a1814addf3135bbac970ff48d0af))
* **3d ngtdm:** default the neighbourhood radius so the family is not NaN ([53b04b5](https://github.com/PolusAI/nyxus/commit/53b04b53846e1b830cedbe0f7560a356c6d17dbc))
* **3d-ngldm:** DCNU/DCNUN summed the wrong marginal (== GLNU) ([d3198e5](https://github.com/PolusAI/nyxus/commit/d3198e5d80992ad93692ca93480f7e38d9efdd83))
* **3d-shape:** correct mislabeled axis lengths + vet 7 morphology features ([0af100b](https://github.com/PolusAI/nyxus/commit/0af100bc3eb8dd17fa5796b50c22998b5548293d))
* **3d:** compute 3ROBUST_MEAN (was hardcoded 0) + vet 18 3D first-order features ([79d0974](https://github.com/PolusAI/nyxus/commit/79d097404f9b627b720dd49eb53dad43da83e985))
* **anisotropy:** measure an oversized 2D ROI's geometry on the resampled ROI ([933d243](https://github.com/PolusAI/nyxus/commit/933d2432f8b641601432a8f1d565acd728d42e93))
* **anisotropy:** measure intensity and texture on the voxels as acquired ([62a0f88](https://github.com/PolusAI/nyxus/commit/62a0f880e851c41c6ef431409ff15b63966b65a2))
* **anisotropy:** measure the intensity-weighted 2D geometry on the pixels as acquired ([3949f10](https://github.com/PolusAI/nyxus/commit/3949f1027f04b4e2cec8fd7174ca79e296926a5a))
* **anisotropy:** size an anisotropic whole slide for its pass as acquired ([427fa9c](https://github.com/PolusAI/nyxus/commit/427fa9ce9f7fb19a21001e86cdd9796c76a6bb66))
* **anisotropy:** split the 2D passes by feature method, and carry on past an emptied ROI ([10b346e](https://github.com/PolusAI/nyxus/commit/10b346efabac97aea91907cf2f4d0af469923bd2))
* audit and fix 2D feature tests 1/n ([c5cf260](https://github.com/PolusAI/nyxus/commit/c5cf260353a5cf5e118d095f72dddbf401693d0a))
* **binning:** honour the coarse grey depth and its sign in every family ([254ed5a](https://github.com/PolusAI/nyxus/commit/254ed5adc154d5b021835ebe0f546f9ed18d3e16))
* **build:** keep the macOS wheels' Arrow private from pyarrow's ([daa736b](https://github.com/PolusAI/nyxus/commit/daa736b8e4b819d7a2fdb9858534dc04971e5e58))
* **caliper:** correct Martin/Nassenstein diameters + vet 12 features vs imea ([bc3e92a](https://github.com/PolusAI/nyxus/commit/bc3e92a6ec7235a6a42ab35613cd98a3eb092afb))
* **caliper:** float-precision hull rotation + address PR [#381](https://github.com/PolusAI/nyxus/issues/381) review ([3377183](https://github.com/PolusAI/nyxus/commit/33771833d21cd8488f54f330b48edf030b697b8a))
* categorize and name feature unit tests and expected values ([d854679](https://github.com/PolusAI/nyxus/commit/d854679ef2a67bdde682b8bf5e37a3c4b63b6d40))
* **chords:** correct max-chord angle index and all-chords histogram source ([bd9a930](https://github.com/PolusAI/nyxus/commit/bd9a93009154cacfd462bc44aa6689aac6f6794d))
* **cli:** run a GPU build without --useGpu on a host with no CUDA device ([d26dc8a](https://github.com/PolusAI/nyxus/commit/d26dc8a5a8f0f4533c250143aee0b6e725c7bef5))
* **contour:** allocate the out-of-core contour's border image instead of re-allocating its padded image ([400d173](https://github.com/PolusAI/nyxus/commit/400d173f1506ece306eef28b8a2821e0def9f4b8))
* **convex-hull:** Pick's-theorem hull area so SOLIDITY &lt;= 1 ([0319932](https://github.com/PolusAI/nyxus/commit/03199326b71473e06805f6e482fe7c786fbedb4f))
* **docker:** make the published image build, start and run on CPU-only hosts ([8dede06](https://github.com/PolusAI/nyxus/commit/8dede0626f92d04bede52ab3c1a7a4be590775d7))
* **docker:** ship DCMTK's data dictionary and test the image on pull requests ([734ca96](https://github.com/PolusAI/nyxus/commit/734ca96eb5096b010fe5d11e0ebe806635cdae05))
* **feature settings:** resolve a feature's settings by its dynamic type ([981add1](https://github.com/PolusAI/nyxus/commit/981add198413720b6a3d0d795f8c54b95aafef7c))
* **feature settings:** resolve the oversized 3D pass's settings by the dynamic type ([2828f8f](https://github.com/PolusAI/nyxus/commit/2828f8fc2e2d0f16a49082e844021a3a53ae8210))
* **feature_mgr:** extend check_11_correspondence() to Feature3D ([b188e50](https://github.com/PolusAI/nyxus/commit/b188e50c31014392057d98efb168f40f8d2cf63f))
* **feature_mgr:** loop 3D correspondence check from Feature3D::_FIRST_ ([9287f3c](https://github.com/PolusAI/nyxus/commit/9287f3ca2b369899e7f47c23acc4833d69f2edc4))
* **fractal-dim:** adaptive box counting and a clean divider perimeter ([c981743](https://github.com/PolusAI/nyxus/commit/c9817432087cc9694781663cf365d123d2d38657))
* **fractal-dim:** address PR review comments ([98a4f2d](https://github.com/PolusAI/nyxus/commit/98a4f2d25fa23a4c53cfa5a4a569d2dc48093200))
* **fractal-dim:** align the ROI to the box-counting grid ([98e53ec](https://github.com/PolusAI/nyxus/commit/98e53ec77af6f8da13a462f3835193bf1552e41f))
* **fractal-dim:** mean log-log slope for box-count, Richardson D for perimeter ([af37142](https://github.com/PolusAI/nyxus/commit/af37142895b2f02f6f4ee81962494da790f7b8f3))
* **gabor:** keep filter-response magnitudes real-valued, then vet GABOR vs scikit-image ([2b2c7d7](https://github.com/PolusAI/nyxus/commit/2b2c7d7d84752d57883642ccfef738b55196287b))
* **glcm:** default co-occurrence offset to 1 and exclude background ([02c5a75](https://github.com/PolusAI/nyxus/commit/02c5a75eb900c8f233574f843a5581d81274752a))
* **glcm:** normalize HOM2/ENTROPY by sum_p (2D+3D) + fully oracle-vet GLCM ([60a1ebb](https://github.com/PolusAI/nyxus/commit/60a1ebbefb1ddc51ed1f7fcbbec0529ec65890a7))
* **gldm:** exclude background from the dependence matrix ([f1f8eb4](https://github.com/PolusAI/nyxus/commit/f1f8eb4fdf99fd0c0c1ad29d44337488364371b0))
* **gldzm:** build zones from the full 8-neighbourhood ([fc0bbde](https://github.com/PolusAI/nyxus/commit/fc0bbde8a1757e4a37804425685d7f51f9053013))
* **hexagonality,lstsq:** use std::abs so gcc/Linux doesn't truncate doubles to int ([88a6f53](https://github.com/PolusAI/nyxus/commit/88a6f53f788ab25d901e6e176549a7912c3f8856))
* **imq:** average LOCAL_FOCUS_SCORE over every tile, and return on a thin ROI ([feb8603](https://github.com/PolusAI/nyxus/commit/feb86037ce03e1297a97de73a2b7db7ca6f49c5f))
* **imq:** correct FOCUS_SCORE overflow + abs()-variance, vet 4 imq features vs OpenCV and CellProfiler ([7eed701](https://github.com/PolusAI/nyxus/commit/7eed70173cb88070962a9cddca169a55c1fe7d9f))
* **imq:** score oversized ROIs like in-RAM ones and give a thin ROI the soft-NaN ([76c0b59](https://github.com/PolusAI/nyxus/commit/76c0b59eee2eb5a71c1710a7b2c62920ee672237))
* **intensity_histogram:** report IH_ROBUST_MEAN_IDX as a 1-based bin index ([0527f48](https://github.com/PolusAI/nyxus/commit/0527f485bec818c35b73222eb46066a6e954e5fa))
* **intensity:** keep a header-rescaled slide's stored integers, and carry the rescale in the inverse ([c79c822](https://github.com/PolusAI/nyxus/commit/c79c8224cbc41bed55ce7cf4a9475a30642d84e4))
* **intensity:** make the recorded map match what the loaders actually store ([ce5f74b](https://github.com/PolusAI/nyxus/commit/ce5f74b5d4194a4db7a3b6d8d7bbd005c60023ae))
* **intensity:** mirror the loaders' upper clamp, and survive degenerate input ([6bf9735](https://github.com/PolusAI/nyxus/commit/6bf9735afe342012d6b0c7df641008cb89b81405))
* **intensity:** one narrowing for every load-time map, saturated at both ends ([ed36627](https://github.com/PolusAI/nyxus/commit/ed36627660c0e3cb23edf72dc3aefac5e39cad7d))
* **intensity:** report first-order features in the slide's own intensity domain ([1a4e956](https://github.com/PolusAI/nyxus/commit/1a4e956b707c6c8308222c8ed2622f59f44dd1ad))
* **intensity:** restore the HU rounding, and finish the guards it skipped ([b243ff5](https://github.com/PolusAI/nyxus/commit/b243ff50e11cced9cb6de1fd6e0d169b729cbd04))
* **intensity:** settle a slide that measured nothing, and close the last unguarded cast ([f25d7e1](https://github.com/PolusAI/nyxus/commit/f25d7e1dc55f76ad7744efddf0e118438f29f687))
* **io:** read compressed striped TIFFs past the first strip, and refuse a failed scanline ([a02393a](https://github.com/PolusAI/nyxus/commit/a02393a6092fe9e3c9a3fbc19cde8135114c45c5))
* **io:** refuse an unsupported file type at every loader dispatch ([fe5586b](https://github.com/PolusAI/nyxus/commit/fe5586b0b2c86351f48fb69914e7b260313870cf))
* **io:** refuse the complex TIFF sample formats in all four loaders ([b413ffd](https://github.com/PolusAI/nyxus/commit/b413ffdc3b6f3c93fba494889c1e2dd1dd7c29b1))
* **io:** release the pair an image loader holds when it opens another ([71aa025](https://github.com/PolusAI/nyxus/commit/71aa02580d04e8b36844cf57be60399c36e84a77))
* **io:** stream a single-ROI mask's whole foreground, and fail a pair whose out-of-core feature fails ([9e24e70](https://github.com/PolusAI/nyxus/commit/9e24e7045e40ad103d3a2b1c4d8397165c606072))
* **io:** write the CLI test's volume fixture as Z-planes, not RGBA ([e06fc2f](https://github.com/PolusAI/nyxus/commit/e06fc2f7896fcfb75b265647d3e3e92d70561142))
* **loader:** clamp negative signed-int pixels so int16 CT doesn't wrap to a huge unsigned value ([fac1bac](https://github.com/PolusAI/nyxus/commit/fac1bac7df856c0809f04cd14c13c6c6f11d68f4))
* **moments:** correct Hu invariant h5/h6 formulas (9x bracket, stray +eta03) ([73f6ca8](https://github.com/PolusAI/nyxus/commit/73f6ca813b2c2fae7c34a7524f8a3cd604aca301))
* **moments:** use fractional centroid in 2D central moments (drop (int) truncation) ([5cbf94a](https://github.com/PolusAI/nyxus/commit/5cbf94af7d46995e4062a4056e327e107fcb4afb))
* **morphology:** geodetic length/thickness from real perimeter (was size_t-truncated) ([ce7716f](https://github.com/PolusAI/nyxus/commit/ce7716ff2b853e96158f1a7885d1d62622638689))
* **morphology:** report ROI radii as distances, taken exactly ([5bb289b](https://github.com/PolusAI/nyxus/commit/5bb289b0d48358a10076ee82d4d6b87983fe9696))
* **neighbors:** exact min distance for the touch/radius test (PERCENT_TOUCHING) ([92de774](https://github.com/PolusAI/nyxus/commit/92de774785302364eeb48170c4f3eabb9dd73a8e))
* **neighbors:** implement closest-neighbor dist/ang and cap PERCENT_TOUCHING ([4322c88](https://github.com/PolusAI/nyxus/commit/4322c88a45e88825cbfee494b6915126ae979a7f))
* **nested:** carry every non-feature column into the nested-ROI table ([f60d8d0](https://github.com/PolusAI/nyxus/commit/f60d8d07c9acdd39f0afbfc438ac32137ce48ff1))
* **ngldm:** compute the 3D NGLDM over the ROI, over 26 neighbours, at the IBSI dependence count ([558aa79](https://github.com/PolusAI/nyxus/commit/558aa79464697208a5982d9c4efeaf550213cb10))
* **ome:** read only named TIFF extensions and keep X and Y units apart ([8ec6b03](https://github.com/PolusAI/nyxus/commit/8ec6b03c800d6bc8232e589348418dd5682d4b11))
* **ome:** refuse a plane count past size_t and a non-object Zarr axis ([9dada69](https://github.com/PolusAI/nyxus/commit/9dada6971313c80a97c37587c5cc6c554f0ca2ec))
* **omezarr:** say why a store will not open, and where its image is ([455c13a](https://github.com/PolusAI/nyxus/commit/455c13ac282e181ed7c290c9831ce5fac7e49f9c))
* **ooc:** bound the out-of-core tile scan's rows by the vertical tile count and index a tile by its row stride ([69dfcf2](https://github.com/PolusAI/nyxus/commit/69dfcf2c60080f364c8ce5dba85e15a39764cabb))
* **ooc:** make the 2D out-of-core feature paths match the in-RAM path ([9a9ad02](https://github.com/PolusAI/nyxus/commit/9a9ad02e49f936f96f5b9e06dd9cfac2f104d61b))
* **ooc:** take the out-of-core tile scan's column from the tile index modulo, not its quotient ([a187019](https://github.com/PolusAI/nyxus/commit/a187019496dc491d2b23f1c680e52f77801253ce))
* **python:** release an instance's Environment so a recycled id() cannot inherit it ([6dd550f](https://github.com/PolusAI/nyxus/commit/6dd550f340a6a396256a5abf0529e4ffb79d2ba8))
* remove redundant calculations and avoid flushing valid old values ([cdf48cf](https://github.com/PolusAI/nyxus/commit/cdf48cfc5ab345a1013bc7394dff0734e72c415f))
* review comments on PR 352 ([ec42edc](https://github.com/PolusAI/nyxus/commit/ec42edc4e6a400f98ad33428c0b43b4eb0115e05))
* **roi buffers:** refuse a pixel outside the box that sizes its buffer ([2273638](https://github.com/PolusAI/nyxus/commit/2273638c6141c58bac3198034f3b654b18ce2458))
* **texture:** square zone sizes, run lengths and grey levels in double ([50ac80d](https://github.com/PolusAI/nyxus/commit/50ac80d1d4deabe9516287ab8ff04ca3d649f27d))
* upgrade Docker build to CUDA 12.6 and Python 3.11 ([80b548d](https://github.com/PolusAI/nyxus/commit/80b548d42322a301c1da824f7ce55b945aa8da63))
* **vetting:** band the 3D GLSZM entropy pin for a platform, not for a machine ([ab8573e](https://github.com/PolusAI/nyxus/commit/ab8573e67d9d486c7906305b5ddc159a1d71e561))
* **vetting:** correct radial follow-up records ([7c4657a](https://github.com/PolusAI/nyxus/commit/7c4657a10d5e420db19a379ca3a8c25b23b82815))
* **vetting:** let the NGTDM coverage scanner read one-line TEST registrations ([51df88e](https://github.com/PolusAI/nyxus/commit/51df88ee0a2ca67464f44f2b234004d2afaf67a4))
* **vetting:** normalize oracle_coverage.csv to LF, drop dead current_test notes ([7dc26ed](https://github.com/PolusAI/nyxus/commit/7dc26edb73069495bb12168920cb062a54e2ee31))
* **vetting:** write every generated CSV and report with LF ([91eb35e](https://github.com/PolusAI/nyxus/commit/91eb35e466658dd8e1a70564c073ac681ebcdf25))


### Performance Improvements

* **3d gldzm:** gather the ROI's mark and grey levels in one pass ([c37f58b](https://github.com/PolusAI/nyxus/commit/c37f58b9e97cd7dfbfcbdabc2a5b60c900255415))
* **imq:** read the out-of-core focus-score image a row at a time ([d418b9d](https://github.com/PolusAI/nyxus/commit/d418b9d500dad615cdc78a5203580ec1b4015fb9))
* **io:** decode each row of a striped TIFF once per tile-row scan ([c1bacd1](https://github.com/PolusAI/nyxus/commit/c1bacd1972cc63ba0e7c078a6c4e0f32ad8ee867))
* **morphology:** read ROI radii from a distance transform where it is cheaper ([14a67eb](https://github.com/PolusAI/nyxus/commit/14a67ebf61e108032c2669fb101e666687d4a1bf))
* **ngldm:** build the 3D NGLDM from the ROI's voxels, in one pass for the mask and grey levels ([685da53](https://github.com/PolusAI/nyxus/commit/685da533e2d64ad18d8665aba0782e280766ddaf))
* **omezarr:** open the z5 dataset once, not per tile ([9b36f84](https://github.com/PolusAI/nyxus/commit/9b36f84bad3d86e663005bf35e3301844894e291))


### Documentation

* **3d gldzm:** record what the retired coverage sweep checked, and what it did not ([483dbbc](https://github.com/PolusAI/nyxus/commit/483dbbc9e9faa72f667378c2844914291e0f70ac))
* **3d morphology:** compare 3MESH_VOLUME with PyRadiomics MeshVolume ([75a2ea7](https://github.com/PolusAI/nyxus/commit/75a2ea7e86b94b2459fe34e7e70b5f36a5bc0c3e))
* **3d morphology:** correct the PyRadiomics mesh comparison ([69fb83d](https://github.com/PolusAI/nyxus/commit/69fb83debacbd27cf6cf68f23eeeb255509c695a))
* **3d morphology:** correct the PyRadiomics mesh comparison for orientation and spacing ([202f9f9](https://github.com/PolusAI/nyxus/commit/202f9f93a388644a87224e7503ffd580a6bbf078))
* **3d morphology:** tighten the PyRadiomics mesh comparison ([4ea101d](https://github.com/PolusAI/nyxus/commit/4ea101d3d9af2aeea483205bd31435e71327ce31))
* **3d ngldm:** say what the generator verifies, and what the Ns agreement proves ([9310932](https://github.com/PolusAI/nyxus/commit/93109320316d82059713f59c760903a9479f6e28))
* **3d ngtdm:** describe the neighbourhood confined to the ROI ([8e150ab](https://github.com/PolusAI/nyxus/commit/8e150ab542e48c1f4df00b8cbaa9803be8835d13))
* add CLAUDE.md codebase and workflow guide ([e301fe6](https://github.com/PolusAI/nyxus/commit/e301fe6e9d27650e70264f383cc29c267f46f4dc))
* answer the second review of the pages, scripts and registry ([f3f54c3](https://github.com/PolusAI/nyxus/commit/f3f54c3676e02642a5d955c70117341dea9350b8))
* **api:** rewrite the Python docstrings in numpydoc style and check them against the code ([c76f641](https://github.com/PolusAI/nyxus/commit/c76f641fabd0c97171edafa0b7e466b4a9d8a00d))
* **binning:** describe the coarse grey depth every texture family reads ([cf024f6](https://github.com/PolusAI/nyxus/commit/cf024f6baad674aacb0e5160acbd5f43c7d4ff16))
* **build:** build the site without the compiled extension and fail CI on warnings ([1ded975](https://github.com/PolusAI/nyxus/commit/1ded975734921f2617e350b11eeacd00f680f691))
* **caliper:** correct inaccurate/stale comments (no code change) ([cc5b4de](https://github.com/PolusAI/nyxus/commit/cc5b4dea602157d8c85bb7cbb47fda22054a0181))
* **CLAUDE:** add git workflow and tests/vetting conformance rules ([a548b57](https://github.com/PolusAI/nyxus/commit/a548b578b1e248d1c319e550b473decca8e8edaa))
* **CLAUDE:** address PR [#388](https://github.com/PolusAI/nyxus/issues/388) review — C++20; agentic git workflow ([466c038](https://github.com/PolusAI/nyxus/commit/466c038d2f47be5ea9ee000145906c4e3d379914))
* **CLAUDE:** address PR [#388](https://github.com/PolusAI/nyxus/issues/388) review — generalize paths, drop z5py pin, add no-local-paths rule ([4235e0c](https://github.com/PolusAI/nyxus/commit/4235e0c8345a87cbd5229b95950ec85587c82268))
* **cli:** generate the command-line reference and correct the usage pages ([428b1f8](https://github.com/PolusAI/nyxus/commit/428b1f8395ece539af8df94cfa57c657d0efaa12))
* correct the pages, scripts and registry rows named in review ([2c2f295](https://github.com/PolusAI/nyxus/commit/2c2f2951d85242642f82c39504745012d6ea21df))
* **devguide:** rewrite the developer guide and correct the project notes ([8fccc2b](https://github.com/PolusAI/nyxus/commit/8fccc2bf8239a46ad6e753ada81e52d11e19ccaf))
* **features:** add the 3D intensity, shape and texture pages ([c92ac6b](https://github.com/PolusAI/nyxus/commit/c92ac6b346a48fa0356a64f2e02da2323df5ee1e))
* **features:** generate the feature list, the groups and the family indexes ([91c3573](https://github.com/PolusAI/nyxus/commit/91c3573f7780d85cde2eca945e718a701bc5e9f4))
* **features:** list the analytic oracle in the GLRLM and GLSZM references ([afd74b2](https://github.com/PolusAI/nyxus/commit/afd74b281160458047067314d7551e24db62dd00))
* **features:** rewrite the 2D intensity, histogram and image quality pages ([e2b0286](https://github.com/PolusAI/nyxus/commit/e2b02865b5d6b8b34cf5336f11d977d374387699))
* **features:** rewrite the 2D morphology, erosion, fractal and radial pages ([3cd4a4d](https://github.com/PolusAI/nyxus/commit/3cd4a4d4a11983b16e059b1e9e9507af434385d5))
* **features:** rewrite the GLCM, GLRLM and GLSZM pages ([0eaa6f3](https://github.com/PolusAI/nyxus/commit/0eaa6f393f8959a2b495caea790dc4472cf4f4e7))
* **features:** rewrite the GLDM, GLDZM, NGLDM and NGTDM pages ([0a87b6e](https://github.com/PolusAI/nyxus/commit/0a87b6ea3374bd3daa695486de7726385a7543da))
* **features:** rewrite the moments, Zernike and Gabor pages ([cb7616e](https://github.com/PolusAI/nyxus/commit/cb7616ee2495d2a61c422232bbdd2c745c1ee484))
* **guide:** add IBSI mode, validation and troubleshooting pages ([dde7609](https://github.com/PolusAI/nyxus/commit/dde7609d0192b27c02ecd44f2c76459a081e1699))
* **imq:** say in the matrix that this pass vets the in-RAM paths only ([1591760](https://github.com/PolusAI/nyxus/commit/159176052b51214b9c208f1a25342eb77d7b3a8c))
* **io:** describe the supported formats, the output and the shared conventions ([9c2e03b](https://github.com/PolusAI/nyxus/commit/9c2e03bfbcad6f663be85c7bd6672f12a4cd594b))
* **io:** state the strip band's memory footprint and that ram_limit omits it ([ab01215](https://github.com/PolusAI/nyxus/commit/ab01215bcae3c7c6d79634a58e1e125952451f84))
* link the known defects to their issues ([8b23ce6](https://github.com/PolusAI/nyxus/commit/8b23ce6e905a487f5f6a12284a3dc17fa9b9766b))
* **morphology:** describe the ROI radius features rather than the change to them ([edb9f5d](https://github.com/PolusAI/nyxus/commit/edb9f5db5b303a80d34840759610e5516d182e2f))
* **readme:** slim the README and add the entry pages ([494352d](https://github.com/PolusAI/nyxus/commit/494352dfcddea0e4b113cbbacb123a2e8645f77b))
* **scale:** document large images, volumes and GPU acceleration ([2daf705](https://github.com/PolusAI/nyxus/commit/2daf7051e0f15d82c837199db3ece3f45fff9279))
* **test:** correct IQR/QCoD _IDX framing — discrete percentile is IBSI-conformant, not a bug ([29214ba](https://github.com/PolusAI/nyxus/commit/29214ba7ef60c3fa80a4bee66037c53cc161efe2))
* **tests:** add vetting audit baseline, fraclac oracle, and README ([e5232c0](https://github.com/PolusAI/nyxus/commit/e5232c05095d13bac0674fd47fecdeb75070c91a))
* **tests:** box-count golden is FracLac-vetted, not a self-consistency pin ([8ccc76b](https://github.com/PolusAI/nyxus/commit/8ccc76b043391593bd9c2e9f082c435901979ca8))
* **tests:** neighbor features are partly tool-vetted (CellProfiler), not analytic-only ([7910549](https://github.com/PolusAI/nyxus/commit/79105490154d4c9672207e10fcc534df36598497))
* **tests:** oracle tool local-setup research (TOOLS.md) ([65e0b79](https://github.com/PolusAI/nyxus/commit/65e0b790d5df5f498d0068e1de65889f9de283ad))
* **tests:** spec for the oracle-vetting test framework ([f44ff25](https://github.com/PolusAI/nyxus/commit/f44ff251e25e3009c0a6a71c4e1acd49f9f86320))
* **texture:** describe GLRLM and GLSZM emphases without the 32-bit limits ([8c281c8](https://github.com/PolusAI/nyxus/commit/8c281c8a1d25bb3d40445690bbd0f88e00740a0e))
* **vetting:** add skimage to the SPEC 4 oracle-token set ([3ee1dfd](https://github.com/PolusAI/nyxus/commit/3ee1dfd851ee07c785de5283a6b43ff207cbab62))
* **vetting:** add the 2D morphology CellProfiler vetting report ([9d0db5f](https://github.com/PolusAI/nyxus/commit/9d0db5f5be865f1ef44863f635c1e6b8e83c3497))
* **vetting:** add the missing radial config matrix ([fe4ef56](https://github.com/PolusAI/nyxus/commit/fe4ef56eb260a0ef92e310f7e22588bb1d6b0e5c))
* **vetting:** audit the 2D GLCM goldens against fresh oracle runs ([0484103](https://github.com/PolusAI/nyxus/commit/0484103d1bf3661e39b81a54339722768119546f))
* **vetting:** audit the 2D GLRLM goldens against fresh oracle runs ([67f24ed](https://github.com/PolusAI/nyxus/commit/67f24ed946b99295a8d5fc14e2ed15a76b664c8c))
* **vetting:** correct 3D first-order oracle accounting ([f6ad06a](https://github.com/PolusAI/nyxus/commit/f6ad06a7d817886e80a2a04bbc1d117bb4236ad8))
* **vetting:** correct split to 16 ibsi + 4 analytic; file IQR_IDX flooring bug ([726b082](https://github.com/PolusAI/nyxus/commit/726b0826c8672b1b7a57cef16b8308e87abaccab))
* **vetting:** correct the 3D NGLDM report's file-inventory claim, and widen the generator's shift ([1a762a1](https://github.com/PolusAI/nyxus/commit/1a762a199c73f23f0a5cb8c053fb954fe76dae0b))
* **vetting:** correct what the 3D first-order MATLAB oracle backs ([2ccd560](https://github.com/PolusAI/nyxus/commit/2ccd5608e46163ffa9849d360cb28bbb063aa7fe))
* **vetting:** design for IBSI-vetted IH dispersion/index tests ([07b1b75](https://github.com/PolusAI/nyxus/commit/07b1b75f2a5476b20f65836fc09fcde7648287f2))
* **vetting:** drop the references to the deleted 3D morphology MATLAB header ([071b52d](https://github.com/PolusAI/nyxus/commit/071b52d2df60e370521b299460ff794496859776))
* **vetting:** fix stale token count in plan example (16 ibsi + 4 analytic) ([3255fef](https://github.com/PolusAI/nyxus/commit/3255fef34af9d54e846ad9ae2d617e27de72ba08))
* **vetting:** give the constant-ROI cell a SPEC disposition, not an invented one ([834e59d](https://github.com/PolusAI/nyxus/commit/834e59da923f60c9dbebce20764017a4d7c39d95))
* **vetting:** give the neighbour rows a tier, a test name, a benchmark and a matrix ([7981b2a](https://github.com/PolusAI/nyxus/commit/7981b2a86e1b1b111d91b2c55e218d387167964b))
* **vetting:** implementation plan for IBSI-vetted IH dispersion/index tests ([4dfb1ff](https://github.com/PolusAI/nyxus/commit/4dfb1ff9d3b2f98e26379c228e65dd2ec0e08642))
* **vetting:** lead the 3D first-order report with the current state ([004bfc5](https://github.com/PolusAI/nyxus/commit/004bfc51caf8570b29e24905cc40a40950d28b01))
* **vetting:** lead the 3D first-order report with the current state ([25c57f2](https://github.com/PolusAI/nyxus/commit/25c57f272d64c856557ed6821fa7960a9d1af3fe))
* **vetting:** migration map + seeded oracle_coverage.csv (Phase 1, no code changes) ([77f3d07](https://github.com/PolusAI/nyxus/commit/77f3d07abf1377fcf9248d237deba5de06e1005c))
* **vetting:** name BasicMorphologyFeatures as MASS_DISPLACEMENT's producer ([d33a168](https://github.com/PolusAI/nyxus/commit/d33a1681698289e7d99d9714ce2d29cfab03b721))
* **vetting:** name Octave wherever the matlab oracle is presented ([d70e3fe](https://github.com/PolusAI/nyxus/commit/d70e3fe79c2fa43508f01d63adab6e557928c945))
* **vetting:** narrow what the 3D coverage sweep asserts that nothing else does ([2a75d34](https://github.com/PolusAI/nyxus/commit/2a75d34e47e9c890db99f26c2c66266ae1f2a9d0))
* **vetting:** point each 32-bit range fixture at its recipe ([0ac19f6](https://github.com/PolusAI/nyxus/commit/0ac19f671030b3d075fc709e5a48d4329e537620))
* **vetting:** point the IMQ mechanics-guard comment at scan_other_tests ([bb1981c](https://github.com/PolusAI/nyxus/commit/bb1981c7c61b2e9cf427eb7c6e257ac68c75f4eb))
* **vetting:** record licensed 2D first-order provenance ([06ad1be](https://github.com/PolusAI/nyxus/commit/06ad1be1c267bdfdf85ae2c07eff342f1fe8ea33))
* **vetting:** record licensed 2D morphology provenance ([3d039d6](https://github.com/PolusAI/nyxus/commit/3d039d617f2f9f5560c874137064207ade2e4413))
* **vetting:** record reconciled IBSI IH phantom config + index base ([99df244](https://github.com/PolusAI/nyxus/commit/99df244c1f49977d631561c339bdb5e05d5979a6))
* **vetting:** record the 2D GLDM audit ([3ee009d](https://github.com/PolusAI/nyxus/commit/3ee009d4bd02203357caee753ce501391a6cb0ab))
* **vetting:** record the 2D GLDZM audit ([f29924d](https://github.com/PolusAI/nyxus/commit/f29924d20ec1edc28f2c2ff64bebcf0630423566))
* **vetting:** record the 2D GLSZM audit ([176476a](https://github.com/PolusAI/nyxus/commit/176476a255bf4292c1b6b69ddfcb118f2e805518))
* **vetting:** record the 2D neighbour audit ([50d0ff8](https://github.com/PolusAI/nyxus/commit/50d0ff8850f09dbc229a6854868307bd4a3eb744))
* **vetting:** record the 2D NGTDM audit ([23c609f](https://github.com/PolusAI/nyxus/commit/23c609f8ef68bdaabda7c4c7558b5dd8ad061403))
* **vetting:** record the 3D GLDM default cell and the degenerate ROI it discards ([12ef315](https://github.com/PolusAI/nyxus/commit/12ef31588674e592dddad19f6b20beb3fd9e0fe8))
* **vetting:** record the 3D GLDM recipes, matrix, benchmarks and audit ([cac4e99](https://github.com/PolusAI/nyxus/commit/cac4e99dff997f24d79888e0c6f4a971a6da3a9b))
* **vetting:** record the 3D GLSZM audit, its recipes and its benchmark ([33e0fbe](https://github.com/PolusAI/nyxus/commit/33e0fbeda42e5c9c8f499d480418fa2bfb8180cc))
* **vetting:** record the 3D NGTDM audit, its recipes and its benchmark ([55d5e90](https://github.com/PolusAI/nyxus/commit/55d5e9002af1855b631d6646a2dc196ba7e2a677))
* **vetting:** record the config scope of the gldm promotions (7 are mode-invariant) ([0780912](https://github.com/PolusAI/nyxus/commit/0780912413b5d03290b33cf2bf27ee838c0cbb65))
* **vetting:** record the config scope of the glrlm promotions ([285bc39](https://github.com/PolusAI/nyxus/commit/285bc39be3e7fc9125514a28094e417f98d65802))
* **vetting:** record the config scope of the glszm promotions ([c4bb8b1](https://github.com/PolusAI/nyxus/commit/c4bb8b1f1dafe9c1e81c0be254c7e7016db5936c))
* **vetting:** record what the 3D GLSZM review round measured ([b7126de](https://github.com/PolusAI/nyxus/commit/b7126def4f9c883a3ef311d4c4927839d9e5f946))
* **vetting:** resolve missing oracles via deep-dive research (Phase 2) ([2fa0515](https://github.com/PolusAI/nyxus/commit/2fa051573417375f533d751bff14482934e9288c))
* **vetting:** resolve the Phase-2 reconciliation decisions (SPEC 6) ([8b45ddd](https://github.com/PolusAI/nyxus/commit/8b45ddd704994b85792166be0282fb905b475003))
* **vetting:** retract unproven 3D NGLDM "ibsi" promotions; document MIRP disagreement ([b924f8e](https://github.com/PolusAI/nyxus/commit/b924f8e488b8bfb08a020ee5754cc148cb18672d))
* **vetting:** scaffold matrix/ and oracles/gen_ conventions (GLCM example) ([61fdc66](https://github.com/PolusAI/nyxus/commit/61fdc668adae748d47990bbd52cc9b229e2f7a35))
* **vetting:** seed config_recipes.md ([b64c82b](https://github.com/PolusAI/nyxus/commit/b64c82b2eb1e9c18392be4e4b525bf940c70cf5d))
* **vetting:** separate unproven provenance from unreproducible provenance ([058cb00](https://github.com/PolusAI/nyxus/commit/058cb00083e3b29b1ca05313f9bcd463bb5004c5))
* **vetting:** update golden_regen doc for the flat rel=1e-8 tolerance ([f84773f](https://github.com/PolusAI/nyxus/commit/f84773fe5ad83143f9e7072d9426753970114c03))


### Code Refactoring

* **3d surface:** describe the eigenvalue ordering rather than the defect it replaced ([34a74c2](https://github.com/PolusAI/nyxus/commit/34a74c26d51bde97cb3bbe8a2fe41a16a799bc57))
* **feature settings:** key the settings registry by std::type_index ([9381158](https://github.com/PolusAI/nyxus/commit/9381158b22d787f5cd033d2d77e97d12b57a3e5b))
* **ooc:** check load_tile()'s status in the out-of-core tile scan, as the other tile scans do ([7e10d0c](https://github.com/PolusAI/nyxus/commit/7e10d0c45a1258b2d2bf73fbccd99263cc223794))
* **ooc:** place the out-of-core tile scan's pixels by its loop's row and column ([70e14f0](https://github.com/PolusAI/nyxus/commit/70e14f064767377e4a8b2094be71f5c9af5a95b2))
* **ooc:** stop the out-of-core tile scan's inner row and column shadowing its loop variables ([21f0126](https://github.com/PolusAI/nyxus/commit/21f0126daa9540fc07582a8827561d38d26d5766))
* **tests:** route fractal fixture through the shared masked-loader helper ([050e672](https://github.com/PolusAI/nyxus/commit/050e67250b5d04b6668aaa79d4337c6247214c49))
* **texture:** square every GLRLM term in double explicitly ([d66a7b4](https://github.com/PolusAI/nyxus/commit/d66a7b496093ea57c435fc9022246690b5edfb06))
* **texture:** state each GLRLM square where it is taken ([9ec5aee](https://github.com/PolusAI/nyxus/commit/9ec5aeeffa11ee7d1dae258aa3c1def7d4ac1570))


### Build System

* **arrow:** require Boost for Arrow instead of Z5 ([43a584f](https://github.com/PolusAI/nyxus/commit/43a584f6ac4cadb963c8fcc02f6197b5aae6724e))


### Continuous Integration

* **release-please:** use manifest config so 0.x breaking = minor, and pin 0.12.0 ([a500bd9](https://github.com/PolusAI/nyxus/commit/a500bd913e94de68db3b6a608f8d4ed66b5f10d5))
