cmake_minimum_required(VERSION 3.20)
project(AxleNyxus)
include(GNUInstallDirs)
include(CheckLanguage)

# this is a workaround for GitHub Action for wheelbuiling
if(DEFINED ENV{NYXUS_DEP_DIR})
	set(CMAKE_PREFIX_PATH $ENV{NYXUS_DEP_DIR})
	link_directories($ENV{NYXUS_DEP_DIR}/${CMAKE_INSTALL_LIBDIR})
endif()

# Build Options
option(USE_Z5 "Support OMEZarr" OFF)
option(USE_DCMTK "Use DCMTK" OFF)
option(USE_ARROW "Use Arrow" OFF)
# macOS: link Arrow/Parquet statically into the Python module and export nothing but its
# init symbol, so the module's Arrow cannot be merged with pyarrow's at run time (see below).
option(USE_STATIC_ARROW "Link Arrow/Parquet statically and keep their symbols private (macOS)" OFF)
option(ALLEXTRAS "Building with all I/O support" OFF)
option(NOEXTRAS "Building with Only Tiff and Pybind11(For Python package)" ON)
option(REQUIRE_ALLEXTRAS "Fail the configure when an ALLEXTRAS part is unavailable" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake-modules")

if(NOEXTRAS)
	set(USE_Z5 OFF)
	set(USE_DCMTK OFF)
	set(USE_ARROW OFF) 
endif()

if(ALLEXTRAS)
	set(USE_Z5 ON)
	set(USE_DCMTK ON)
	set(USE_ARROW ON) 
endif()

set(Z5_REQUESTED ${USE_Z5})
set(ARROW_REQUESTED ${USE_ARROW})
set(DCMTK_REQUESTED ${USE_DCMTK})

option(USEGPU "Use GPU" OFF)
set(CUDA_REQUESTED ${USEGPU})
if (USEGPU)
	check_language(CUDA)
	find_package(CUDAToolkit)
	if (NOT(CMAKE_CUDA_COMPILER) OR NOT(CUDAToolkit_FOUND))
		message(FATAL_ERROR "USEGPU flag was set to ON but no CUDA compiler was found. Set USEGPU to OFF to continue without CUDA support.")
	endif()
endif()

if(USEGPU) 
	if (CUDAToolkit_VERSION_MAJOR STREQUAL "10")
		set(CUDA_ARCH_LIST "50;52;53;60;61;62;70;72;75")
	elseif (CUDAToolkit_VERSION_MAJOR STREQUAL "11")
		if(CUDAToolkit_VERSION_MINOR STREQUAL "0")
			set(CUDA_ARCH_LIST "50;52;53;60;61;62;70;72;75")
		elseif (CUDAToolkit_VERSION_MINOR STREQUAL "1" OR CUDAToolkit_VERSION_MINOR STREQUAL "2")
			set(CUDA_ARCH_LIST "50;52;53;60;61;62;70;72;75;80;86")
		else () # for now, we assume CUDA 11.2+ supports all these archs.
			set(CUDA_ARCH_LIST "50;52;53;60;61;62;70;72;75;80;86")
		endif()
	elseif (CUDAToolkit_VERSION_MAJOR STREQUAL "12")
		set(CUDA_ARCH_LIST "50;52;53;60;61;62;70;72;75;80;86;89;90")
	elseif (CUDAToolkit_VERSION_MAJOR STREQUAL "13")
		set(CUDA_ARCH_LIST "75;80;86;87;88;89;90;100;103;120;121")
	else() # some old CUDA version (<10)
		set(CUDA_ARCH_LIST "50") # 5.0 is the oldest non-deprecated CC as of 2024-09-06
	endif()
endif()

#==== Compiler Options
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(USEGPU)
    enable_language("CUDA")
	SET(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH_LIST})
	set_property(GLOBAL PROPERTY CUDA_ARCHITECTURES "${CUDA_ARCH_LIST}")
	message("Building with compute capability for ${CUDA_ARCH_LIST}.")
    add_definitions(-DUSE_GPU)
	if (CUDAToolkit_VERSION_MAJOR STREQUAL "10")
		set(CMAKE_CUDA_STANDARD 14)
	elseif (CUDAToolkit_VERSION_MAJOR STREQUAL "11" OR CUDAToolkit_VERSION_MAJOR STREQUAL "12")
		set(CMAKE_CUDA_STANDARD 17)
	endif()
	set(CMAKE_CUDA_STANDARD_REQUIRED ON)	
endif()

if(USE_Z5)
	find_package(ZLIB)
	if (NOT ZLIB_FOUND)
		set(USE_Z5 OFF)
		message(WARNING "zlib not found. OMEZarr support will not be available.")
	endif()
	find_package(BLOSC)
	if(NOT BLOSC_FOUND)
		set(USE_Z5 OFF)
		message(WARNING "Blosc not found. OMEZarr support will not be available.")
	endif()

	find_package(nlohmann_json)
	if(NOT nlohmann_json_FOUND)
		set(USE_Z5 OFF)
		message(WARNING "nlohmann_json not found. OMEZarr support will not be available.")
	endif()

	find_file(Z5 "z5/z5.hxx")
	if(NOT Z5)
		set(USE_Z5 OFF)
		message(WARNING "Z5 not found. OMEZarr support will not be available.")
	endif()
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
	set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /permissive- /EHsc /bigobj /Zc:__cplusplus")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O2")

#== GTest 
option(RUN_GTEST "Downloads google unit test API and runs google test scripts to test Nyxus" OFF)
option(RUN_BENCHMARKS "Build Nyxus benchmark executables" OFF)
option(CHECKTIMING "Time each feature group of a 2D CLI run and write a per-group timing CSV (benchmarks/perf)" OFF)

#==== Source files
set(SOURCE
	# headers
	src/nyx/raw_tiff.h
	# sources
	src/nyx/3rdparty/dsyevj3.cpp
	# native OME metadata parsing + unified format detection
	src/nyx/ome/format_detect.cpp
	src/nyx/ome/ome_tiff_meta.cpp
	src/nyx/ome/ome_zarr_meta.cpp
	src/nyx/features/basic_morphology.cpp
	src/nyx/features/caliper_feret.cpp
	src/nyx/features/caliper_martin.cpp
	src/nyx/features/caliper_nassenstein.cpp
	src/nyx/features/chords.cpp
	src/nyx/features/chords_nontriv.cpp
	src/nyx/features/circle.cpp
	src/nyx/features/contour.cpp
	src/nyx/features/convex_hull_nontriv.cpp
	src/nyx/features/edt.cpp
	src/nyx/features/ellipse_fitting.cpp
	src/nyx/features/erosion.cpp
	src/nyx/features/euler_number.cpp
	src/nyx/features/extrema.cpp
	src/nyx/features/focus_score.cpp
	src/nyx/features/fractal_dim.cpp
	src/nyx/features/gabor.cpp
	src/nyx/features/gabor_nontriv.cpp
	src/nyx/features/geo_len_thickness.cpp
	src/nyx/features/glcm.cpp
	src/nyx/features/glcm_nontriv.cpp
	src/nyx/features/gldm.cpp
	src/nyx/features/gldzm.cpp
	src/nyx/features/glrlm.cpp
	src/nyx/features/glszm.cpp
	src/nyx/features/hexagonality_polygonality.cpp
	src/nyx/features/image_matrix.cpp
	src/nyx/features/image_matrix_nontriv.cpp
	src/nyx/features/voxel_cloud_nontriv.cpp
	src/nyx/features/2d_geomoments.cpp
	src/nyx/features/2d_geomoments_basic.cpp
	src/nyx/features/3d_intensity.cpp
	src/nyx/features/3d_gldzm.cpp
	src/nyx/features/3d_glcm.cpp
	src/nyx/features/3d_glcm_nontriv.cpp
	src/nyx/features/3d_gldm.cpp
	src/nyx/features/3d_ngldm.cpp
	src/nyx/features/3d_ngtdm.cpp
	src/nyx/features/3d_glszm.cpp
	src/nyx/features/3d_glrlm.cpp
	src/nyx/features/3d_glrlm_nontriv.cpp
	src/nyx/features/3d_mesh.cpp
	src/nyx/features/3d_surface.cpp
	src/nyx/features/intensity.cpp
	src/nyx/features/intensity_histogram.cpp
	src/nyx/features/neighbors.cpp
	src/nyx/features/ngldm.cpp
	src/nyx/features/ngtdm.cpp
	src/nyx/features/pixel.cpp
	src/nyx/features/power_spectrum.cpp
	src/nyx/features/radial_distribution.cpp
	src/nyx/features/roi_radius.cpp
	src/nyx/features/rotation.cpp
	src/nyx/features/saturation.cpp
	src/nyx/features/sharpness.cpp
	src/nyx/features/specfunc.cpp
	src/nyx/features/texture_feature.cpp
	src/nyx/features/zernike.cpp
	src/nyx/features/zernike_nontriv.cpp
	src/nyx/helpers/diag.cpp
	src/nyx/helpers/helpers.cpp
	src/nyx/helpers/timing.cpp
	src/nyx/io/nifti/laynii_lib.cpp
	src/nyx/io/nifti/nifti2_io.cpp
	src/nyx/io/nifti/znzlib.cpp
	src/nyx/arrow_helpers.cpp
	src/nyx/arrow_output_stream.cpp
	src/nyx/cache.cpp
	src/nyx/cli_anisotropy_options.cpp
	src/nyx/cli_fpimage_options.cpp
	src/nyx/cli_gabor_options.cpp
	src/nyx/cli_glcm_options.cpp
	src/nyx/cli_gpu_options.cpp
	src/nyx/cli_nested_roi_options.cpp
	src/nyx/common_stats.cpp
	src/nyx/dataset.cpp
	src/nyx/dirs_and_files.cpp
	src/nyx/environment.cpp
	src/nyx/environment_basic.cpp
	src/nyx/env_features.cpp
	src/nyx/env_metaparams.cpp
	src/nyx/feature_method.cpp
	src/nyx/feature_mgr.cpp
	src/nyx/feature_mgr_init.cpp
	src/nyx/features_calc_workflow.cpp
	src/nyx/featureset.cpp
	src/nyx/gpucache.cpp
	src/nyx/globals.cpp
	src/nyx/image_loader.cpp
	src/nyx/output_2_apache.cpp
	src/nyx/output_2_buffer.cpp
	src/nyx/output_2_csv.cpp
	src/nyx/output_writers.cpp
	src/nyx/phase1.cpp
	src/nyx/phase2_2d.cpp
	src/nyx/phase2_25d.cpp
	src/nyx/phase2_3d.cpp
	src/nyx/phase3.cpp
	src/nyx/phase3_3d.cpp
	src/nyx/pixel_feed.cpp
	src/nyx/raw_image_loader.cpp
	src/nyx/reduce_trivial_rois.cpp
	src/nyx/roi_blacklist.cpp
	src/nyx/roi_cache.cpp
	src/nyx/roi_cache_basic.cpp
	src/nyx/slideprops.cpp
	src/nyx/strpat.cpp
	src/nyx/workflow_2d_segmented.cpp
	src/nyx/workflow_2d_whole.cpp
	src/nyx/workflow_3d_segmented.cpp
	src/nyx/workflow_3d_whole.cpp
	src/nyx/workflow_pythonapi.cpp
)

# The CLI and the benchmarks compile ${SOURCE} with the same definitions, so they share one
# compiled copy of it. The Python module (WITH_PYTHON_H) and the unit tests
# (NYXUS_GPU_TEST_HOOKS) compile it with other definitions and keep their own.
if(BUILD_CLI OR RUN_BENCHMARKS)
	add_library(nyxus_core OBJECT ${SOURCE})
endif()

# CLI
if(BUILD_CLI)
	add_executable(nyxus src/nyx/main_nyxus.cpp)
endif()

# Python bindings.
if(BUILD_LIB)
	find_package(pybind11 CONFIG REQUIRED)
	pybind11_add_module(backend 
		${SOURCE}
		src/nyx/python/nested_roi_py.cpp
		src/nyx/python/new_bindings_py.cpp
		src/nyx/image_loader1x.cpp
		src/nyx/nested_roi.cpp
	)
endif()

#== Required for OMETiff  
find_package(TIFF REQUIRED)
if (TIFF_FOUND)
	list(APPEND Nyxus_LIBRARIES ${TIFF_LIBRARIES})
	include_directories (${TIFF_INCLUDE_DIR})
endif (TIFF_FOUND)

#== Required for OMEZarr 
if(USE_Z5)
	add_definitions(-DOMEZARR_SUPPORT)
	if(BLOSC_FOUND)
		add_definitions(-DWITH_BLOSC)
		list(APPEND Nyxus_LIBRARIES ${BLOSC_LIBRARIES})
	endif()

	# zstd: the DEFAULT codec of Zarr v3 (OME-Zarr 0.5). z5's ZstdCompressor is gated by
	# WITH_ZSTD; without it, zstd-compressed v3 chunks fail to decode. Optional: if zstd
	# isn't found we still read uncompressed / blosc / zlib v3 stores. Defining WITH_ZSTD
	# makes a z5 header include <zstd.h>, so the header must be found as well as the
	# library -- a build environment can carry libzstd while its headers sit outside the
	# dependency prefix, and defining the macro on the strength of the library alone turns
	# that into a fatal include error.
	find_library(ZSTD_LIBRARY NAMES zstd libzstd)
	find_path(ZSTD_INCLUDE_DIR NAMES zstd.h)
	if(ZSTD_LIBRARY AND ZSTD_INCLUDE_DIR)
		add_definitions(-DWITH_ZSTD)
		list(APPEND Nyxus_LIBRARIES ${ZSTD_LIBRARY})
		include_directories(${ZSTD_INCLUDE_DIR})
		message(STATUS "zstd found (${ZSTD_LIBRARY}) -> Zarr v3 zstd codec enabled")
	else()
		message(STATUS "zstd not fully available (lib='${ZSTD_LIBRARY}' include='${ZSTD_INCLUDE_DIR}') -> Zarr v3 zstd-compressed chunks will be unsupported")
	endif()

	if(nlohmann_json_FOUND)
		include_directories(${nlohmann_json_INCLUDE_DIR})
	endif()
endif()

#== Required for compressed NIfTI (.nii.gz). NIfTI is built into every configuration, so this does
# not depend on the optional formats; OMEZarr above uses the same zlib. The library follows Blosc
# and zstd in the link order because a static Blosc needs it.
find_package(ZLIB)
if(ZLIB_FOUND)
	list(APPEND Nyxus_LIBRARIES ${ZLIB_LIBRARIES})
	include_directories(${ZLIB_INCLUDE_DIRS})
	add_definitions(-DHAVE_ZLIB)	# tells the NIfTI library that zlib is available
	set(NIFTI_GZ ON)
else()
	set(NIFTI_GZ OFF)
	message(WARNING "zlib not found. Compressed NIfTI (.nii.gz) will not be readable.")
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
	find_package(Threads QUIET)
	if (Threads_FOUND)
		if (CMAKE_USE_PTHREADS_INIT)
			SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread")
		endif (CMAKE_USE_PTHREADS_INIT)
		list(APPEND Nyxus_LIBRARIES ${CMAKE_THREAD_LIBS_INIT})
	else ()
		message(STATUS "Unable to find threads. Nyxus must have a threading library i.e. pthreads.")
	endif ()
endif()

if(USE_DCMTK)
	#== Required for DICOM
	find_package(DCMTK)
	if(DCMTK_FOUND)
		find_package(ZLIB)
		if (NOT ZLIB_FOUND)
			set(USE_DCMTK OFF)
			message(WARNING "zlib not found. Dicom support will not be available.")
		endif()
		find_package(fmjpeg2k)
		if(NOT fmjpeg2k_FOUND)
			message(WARNING "fmjpeg2k not found. JPEG2K support will not be available.")
		endif()
	else()
		set(USE_DCMTK OFF)
	endif()
endif()

if(USE_DCMTK)
	if(DCMTK_FOUND)
		include_directories(${DCMTK_INCLUDE_DIRS})
		add_definitions(-DDICOM_SUPPORT)
		foreach(LIB ${DCMTK_LIBRARIES})
			FIND_LIBRARY(FOUND_LIB_${LIB} ${LIB})
			LIST(APPEND Nyxus_LIBRARIES ${FOUND_LIB_${LIB}})
		endforeach(LIB)
	endif()

	if (ZLIB_FOUND)
		list(APPEND Nyxus_LIBRARIES ${ZLIB_LIBRARIES} )
		include_directories (${ZLIB_INCLUDE_DIR})
	endif()

	if(fmjpeg2k_FOUND)
		add_definitions(-DJPEG2K_SUPPORT)
		foreach(LIB ${FMJPEG2K_LIBRARIES})
			FIND_LIBRARY(FOUND_LIB_${LIB} ${LIB})
			LIST(APPEND Nyxus_LIBRARIES ${FOUND_LIB_${LIB}})
		endforeach(LIB)
	endif()
endif()

if(USEGPU)
	set(CUDA_SEPARABLE_COMPILATION TRUE) #-- required by DP --

	include_directories("${CUDAToolkit_INCLUDE_DIRS}")
	set(GPU_SOURCE_FILES
		src/nyx/gpu/cache.cu
		src/nyx/gpu/erosion.cu
		src/nyx/gpu/gabor.cu
		src/nyx/gpu/gpu_helpers.cu
		src/nyx/gpu/geomoments_central.cu
		src/nyx/gpu/geomoments_hu.cu
		src/nyx/gpu/geomoments_main.cu
		src/nyx/gpu/geomoments_norm.cu
		src/nyx/gpu/geomoments_origin.cu
		src/nyx/gpu/geomoments_raw.cu
		src/nyx/gpu/geomoments_weighting.cu
		src/nyx/gpu/glszm.cu
		src/nyx/gpu/gpucache.cu
		src/nyx/gpu/reducers.cu
	)
	add_library(nyxus_gpu ${GPU_SOURCE_FILES})

	if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
		target_compile_options(nyxus_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fPIC>)
	endif()
	list(APPEND Nyxus_LIBRARIES nyxus_gpu)
	list(APPEND Nyxus_LIBRARIES CUDA::cufft)
	list(APPEND Nyxus_LIBRARIES CUDA::cudart)

	if(BUILD_LIB)
		set_target_properties(backend PROPERTIES CUDA_ARCHITECTURES ${CUDA_ARCH_LIST} CUDA_RESOLVE_DEVICE_SYMBOLS ON)
	endif()

	if(BUILD_CLI)
		set_target_properties(nyxus PROPERTIES CUDA_ARCHITECTURES ${CUDA_ARCH_LIST} CUDA_RESOLVE_DEVICE_SYMBOLS ON)
	endif()
endif()

if(USE_ARROW)
	# Look for installed packages the system
	find_package(Arrow)
	if (NOT Arrow_FOUND) 
		message(WARNING "The Arrow library was not found. The build will continue without Arrow support.")
		set(USE_ARROW OFF)
	endif()
	
	find_package(Parquet)
	if (NOT Parquet_FOUND)
		message(WARNING "The Parquet library was not found. The build will continue without Arrow support.")
		set(USE_ARROW OFF)
	endif()

	# Building Arrow support pulls in Boost headers. Try to locate Boost so we can
	# add its include dirs, but do NOT gate Arrow on find_package(Boost) succeeding:
	# some prereq layouts ship Boost as headers-only under the common include prefix
	# (no CMake config / no Boost_INCLUDE_DIR), which is enough to build against.
	find_package(Boost QUIET)
	if(NOT Boost_FOUND)
		message(STATUS "Boost was not found via find_package; relying on Boost headers on the include path for Arrow support.")
	endif()

endif()

if(USE_ARROW)
	add_definitions(-DUSE_ARROW)
	if(Boost_FOUND)
		include_directories(${Boost_INCLUDE_DIRS})
	elseif(DEFINED ENV{NYXUS_DEP_DIR})
		# headers-only Boost shipped under the dependency prefix (no CMake config)
		include_directories("$ENV{NYXUS_DEP_DIR}/include")
	endif()
	# On macOS, dyld merges every exported weak definition across all loaded images, first
	# loaded wins. A shared libarrow exports hundreds of them (function-local statics such as
	# the filesystem factory registry, template code, vtables), so a process that loads this
	# module's libarrow and pyarrow's ends up with both libraries writing into one registry and
	# running each other's Arrow code. Linking Arrow statically and exporting only the module's
	# init symbol (below) keeps this module's Arrow private. Linux and Windows do not merge
	# symbols across libraries this way and keep the shared libraries.
	if(USE_STATIC_ARROW AND APPLE)
		if(NOT (TARGET Arrow::arrow_static AND TARGET Parquet::parquet_static))
			message(FATAL_ERROR "USE_STATIC_ARROW=ON needs the static Arrow and Parquet libraries "
				"(Arrow::arrow_static, Parquet::parquet_static); this Arrow installation has none.")
		endif()
		message(STATUS "Arrow and Parquet are linked statically")
		list(APPEND Nyxus_LIBRARIES Parquet::parquet_static Arrow::arrow_static)
	else()
		if(USE_STATIC_ARROW)
			message(WARNING "USE_STATIC_ARROW applies to macOS only; linking the shared Arrow libraries.")
		endif()
		list(APPEND Nyxus_LIBRARIES arrow_shared)
		list(APPEND Nyxus_LIBRARIES parquet_shared)
	endif()
endif()

if(BUILD_LIB)
	target_compile_definitions(backend PRIVATE WITH_PYTHON_H)
	# VERSION_INFO is defined by setup.py and passed into the C++ code as a define (VERSION_INFO) here.
	target_compile_definitions(backend PRIVATE VERSION_INFO=${VERSION_INFO})
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
	SET(CMAKE_CXX_FLAGS  "${CMAKE_CXX_FLAGS} -fPIC")
	list(APPEND Nyxus_LIBRARIES stdc++fs)
endif()

if(BUILD_LIB)
	target_link_libraries(backend PRIVATE ${Nyxus_LIBRARIES})
endif()

if (APPLE AND BUILD_LIB)
	set_target_properties(backend PROPERTIES LINK_FLAGS "-undefined dynamic_lookup")
	if(USE_ARROW AND USE_STATIC_ARROW)
		# The static Arrow objects are compiled with default visibility; exporting only the
		# module init symbol makes them private to this module, so dyld has nothing to merge.
		target_link_options(backend PRIVATE "LINKER:-exported_symbol,_PyInit_backend")
	endif()
endif()

if(BUILD_CLI OR RUN_BENCHMARKS)
	# PUBLIC: the objects need the libraries' include paths to compile, and every executable
	# built from them needs the libraries to link.
	target_link_libraries(nyxus_core PUBLIC ${Nyxus_LIBRARIES})
	if(CHECKTIMING)
		# PUBLIC: main_nyxus.cpp sees the same timing build as the objects. The benchmarks link the
		# same objects but call the feature code directly, past every stopwatch, so they time nothing.
		target_compile_definitions(nyxus_core PUBLIC CHECKTIMING)
	endif()
endif()
if(CHECKTIMING AND NOT BUILD_CLI)
	message(WARNING "CHECKTIMING times the CLI only; enable BUILD_CLI")
endif()

if(BUILD_CLI)
	target_link_libraries(nyxus PRIVATE nyxus_core)
endif()

if(RUN_BENCHMARKS)
	foreach(bench bench_convex_hull bench_feature_kernels)
		add_executable(${bench} benchmarks/${bench}.cpp)
		target_include_directories(${bench} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
		target_link_libraries(${bench} PRIVATE nyxus_core)
		if(USEGPU)
			set_target_properties(${bench} PROPERTIES CUDA_ARCHITECTURES "${CUDA_ARCH_LIST}" CUDA_RESOLVE_DEVICE_SYMBOLS ON)
		endif()
	endforeach()
	# bench_feature_kernels --build-info reports the configuration being built (per build, so a
	# multi-config generator reports the one in use). The compile settings that decide the code
	# (flags, standard, definitions, include paths, PIC) are in compile_commands.json, and the link
	# settings (linker flags, IPO) in the CMake cache and build.ninja; perfsuite icount hashes them
	# all, since an instruction count depends on them.
	target_compile_definitions(bench_feature_kernels PRIVATE "NYXUS_BENCH_BUILD_TYPE=\"$<CONFIG>\"")
	# per target: the variable only takes effect for targets created after it is set
	set_target_properties(nyxus_core bench_feature_kernels PROPERTIES EXPORT_COMPILE_COMMANDS ON)
endif()

message(STATUS "Nyxus Dependencies Summary")
message(STATUS "================================")
message(STATUS "Support | Requested | Found")
message(STATUS "================================")
message(STATUS "Z5      | ${Z5_REQUESTED} | ${USE_Z5}")
message(STATUS "Arrow   | ${ARROW_REQUESTED} | ${USE_ARROW}")
message(STATUS "Dicom   | ${DCMTK_REQUESTED} | ${USE_DCMTK}")
message(STATUS "CUDA    | ${CUDA_REQUESTED} | ${USEGPU}")
message(STATUS ".nii.gz | ON | ${NIFTI_GZ}")	# zlib is looked for in every configuration

# Release wheels set this, so that none of them can ship without a file format.
if(REQUIRE_ALLEXTRAS)
	set(NYXUS_PARTS_OFF "")
	foreach(part USE_Z5 USE_ARROW USE_DCMTK)
		if(NOT ${part})
			list(APPEND NYXUS_PARTS_OFF ${part})
		endif()
	endforeach()
	if(NYXUS_PARTS_OFF)
		message(FATAL_ERROR "REQUIRE_ALLEXTRAS is set and these parts are off: ${NYXUS_PARTS_OFF}")
	endif()
endif()

## Running Tests
if (RUN_GTEST)
	# Download and unpack googletest at configure time
	configure_file(tests/CMakeLists.txt.gtest googletest-download/CMakeLists.txt)
	execute_process(COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" .
			WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/googletest-download)
	execute_process(COMMAND ${CMAKE_COMMAND} --build .
			WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/googletest-download)

	# Prevent GoogleTest from overriding our compiler/linker options
	# when building with Visual Studio
	set(gtest_force_shared_crt ON CACHE BOOL "" FORCE) 

	# Add googletest directly to our build. This adds
	# the following targets: gtest, gtest_main, gmock
	# and gmock_main
	add_subdirectory(${CMAKE_BINARY_DIR}/googletest-src
			${CMAKE_BINARY_DIR}/googletest-build)

	# The gtest/gmock targets carry header search path
	# dependencies automatically when using CMake 2.8.11 or
	# later. Otherwise we have to add them here ourselves.
	if (CMAKE_VERSION VERSION_LESS 2.8.11)
		include_directories("${gtest_SOURCE_DIR}/include")
	endif ()
	#	enable_testing()
	add_subdirectory(tests)
	message(STATUS "GTEST downloaded and imported")
endif (RUN_GTEST)
