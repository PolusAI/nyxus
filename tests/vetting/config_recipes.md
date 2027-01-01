# Config Recipes

A **config recipe** is the exact Nyxus setting bundle that makes a feature directly comparable to a
chosen reference tool (SPEC 5). Oracle tests reference a recipe by id; this file defines each once.

## glcm.ibsi_identity
- `ibsi=True`, grey levels = distinct levels (identity binning), symmetric matrix, all directions.
- Oracle: `ibsi` reference tables / `mirp` / `pyradiomics`. Used by: `test_2d_glcm_ibsi.h`,
  `test_2d_glcm_pyradiomics.h`, `test_2d_glcm_mirp.h`.
- PyRadiomics reaches this configuration with `binWidth=1` on an integer image (identity binning),
  `symmetricalGLCM=True`, `distances=[1]`, `force2D=True`, `weightingNorm=None`; MIRP with
  `base_discretisation_method="none"`, `glcm_distance=1`, `by_slice=True`. Both report one value per
  feature over the angle set, which is the Nyxus `*_AVE` aggregation.
- Two fixtures are pinned at this recipe and both were run against both tools: the IBSI digital
  phantom (`test_2d_glcm_ibsi.h`, in-mask levels {1,3,4,6}) and a dense 8x8 phantom where every
  level 1..8 and every level pair occurs (`test_2d_glcm_common.h`).

## glcm.ibsi_identity_one_row
- The `glcm.ibsi_identity` settings on `bench_row10_thin`, a ROI one pixel tall (the literal array
  `glcm_2d_one_row_pixels` of `tests/test_2d_glcm_mirp.h`). Oracle: `mirp` 2.6.0, `by_slice=True`,
  `base_discretisation_method="none"`, `glcm_distance=1`, `glcm_spatial_method="2d_average"`.
  Generator: `oracles/gen_glcm_mirp.py`, which reads the row from the header. Used by
  `test_2d_glcm_one_row_ave_mirp`: the 30 `_AVE` features at `rel=1e-9`, the six entropy-based ones
  at `rel=5e-3`.
- **What it separates.** Only the 0-degree angle has pixel pairs. `2d_average` averages the angles
  that have pairs, so the reference is the 0-degree value; an `_AVE` feature that also averages the
  substitute of the three empty angles, at the default substitute 0, reads a quarter of it. The plain
  features are not compared: their 45, 90 and 135 degree columns hold the substitute.

## glcm.analytic_default_asymmetric
- `bench_square5_glcm_example` and its left-right mirror, built in `test_2d_glcm_analytic.h`, at the
  default settings: `ibsi=False`, `GLCM_GREYDEPTH=64` (MATLAB-style binning, `floor(64 x / max + 1)`
  clipped to `1..64` over the ROI's maximum), `symmetric_glcm=false`, offset 1, angles
  `{0, 45, 90, 135}`. Each ordered pair is counted once, so the matrix is asymmetric.
- Oracle: `analytic`, the IBSI definitions evaluated in the test, per angle, on the co-occurrence
  matrix it counts from the fixture itself. PyRadiomics with `symmetricalGLCM=False`, `binWidth=1` on
  the binned levels (a constant shift, which none of these features sees) agrees with that reference
  to 2e-15 on both orientations.
- The graycoprops properties (contrast, correlation, energy, homogeneity: `GLCM_CONTRAST`,
  `GLCM_CORRELATION`, `GLCM_ASM` and `GLCM_ENERGY`, `GLCM_HOM1`, and their `_AVE` twins) are
  evaluated from their published formulas on the same matrix, which `graycomatrix` builds from the
  same grey levels with `'Symmetric'` false. `test_2d_glcm_graycoprops_asymmetric_analytic`,
  `rel=1e-9`.
- Used by `test_2d_glcm_cluster_and_sum_variance_asymmetric_analytic`,
  `test_2d_glcm_jvar_asymmetric_analytic` and `test_2d_glcm_infomeas1_asymmetric_analytic`:
  cluster tendency, shade and prominence, sum variance, joint variance and variance at `rel=1e-9`;
  information correlation 1 at `rel=1.5e-2`, the fast_log10 entropies putting up to 7.0e-3 on it.

## glcm.pyradiomics_symmetric
- `ibsi=False`, fixed bin count, symmetric GLCM averaged over directions, distance 1.
- Oracle: `pyradiomics` (symmetricalGLCM=True, binCount matched). Used by: `test_2d_glcm_pyradiomics.h`.
- Note: Nyxus 3D GLCM ground-truth was asymmetric/1-offset/100-level; the 3D recipe must force
  symmetric + 13-direction to match pyradiomics (see MIGRATION.md 5.8).

## glcm.pyradiomics_gap_levels_bincount20
- `IBSI=false`, `GREYDEPTH=100`, `GLCM_GREYDEPTH=-20` (PyRadiomics binCount 20 over the ROI's own
  range), `GLCM_OFFSET=1`, symmetric matrix. 2D: angles 0/45/90/135; 3D: the 13 directions.
- Fixtures: a 12x12 crop of a CT slice (`glcm_2d_gap_levels_pixels`, `test_2d_glcm_pyradiomics.h`)
  and a 9x9x5 crop of a CT volume (`glcm_3d_gap_levels_voxels`, `test_3d_glcm_pyradiomics.h`), each
  box inside one segmented structure, Hounsfield units shifted so the box minimum is 1, the whole box
  one ROI. At 20 bins their voxels leave interior bins empty and put a few voxels alone in the top
  bin, so the matrix, which holds only the levels present, has rows whose index is not their level.
- Oracle: `pyradiomics` 3.0.1, `binCount=20`, `symmetricalGLCM=True`, `distances=[1]`,
  `weightingNorm=None`, no resampling; 2D as a one-slice volume with `force2D=True`. One value per
  feature over the direction set, the `*_AVE` aggregation; every GLCM feature and its `*_AVE` is
  pinned, twins (`DIS`, `HOM1`, `HOM2`, `ENERGY`, `ENTROPY`, `SUMVARIANCE`, `VARIANCE`, `JVAR`) to
  their PyRadiomics quantity. Generator: `oracles/gen_glcm_gap_levels_pyradiomics.py`. Used by
  `TEST_2D_GLCM_GAP_LEVELS_PYRADIOMICS` and `TEST_3D_GLCM_GAP_LEVELS_PYRADIOMICS`.

## firstorder.pyradiomics_default
- Non-discretised intensity statistics. Oracle: `pyradiomics` firstorder. Used by: `test_2d_firstorder_pyradiomics.h`.

## firstorder2d.matlab_native
- `bench_irregular13x18_intensity`, with default 2D first-order settings. The one slide-relative
  feature uses the same ROI with slide range 0..65535.
- MATLAB R2026a uses the named built-ins directly; derived statistics apply only their defining
  normalization to those results. `prctile(..., Method="inclusive")` interpolates at numpy's
  default `'linear'` ranks i/(n-1), the rule Nyxus takes, and INTERQUARTILE_RANGE is P75 - P25.
  P01 to P99, IQR and QCOD use `rel=1e-9`: both sides
  interpolate between the same two pixels by the same fraction, and a percentile read off a 100-bin
  histogram misses these goldens by 1.6e-3 to 5.0e-2. The n-1 and n forms of the dispersion pairs (COV, STANDARD_DEVIATION and VARIANCE and their
  _BIASED codes), 3.3e-3 or more apart on this ROI, and STANDARD_ERROR, which is built on the
  n-1 standard deviation, also use `rel=1e-9`. All other comparisons use `rel=1e-3`.
- Used by: `test_2d_firstorder_matlab.h`. Generator:
  `oracles/gen_firstorder2d_matlab.m`.

## firstorder2d.percentiles_analytic
- `bench_percentile_hand_samples`: one-row ROIs carrying {4, 10, 1, 3, 2} and {5, 9, 5, 5}, run
  through `PixelIntensityFeatures` under default settings.
- Oracle: `analytic`, the closed form of numpy's default `'linear'` percentile rule, worked by hand:
  the q-quantile of n sorted samples sits at rank (n-1)q, interpolated between its two neighbours.
  P01 to P99, IQR, QCOD and ROBUST_MEAN_ABSOLUTE_DEVIATION are asserted at `abs=1e-12`.
- Used by: `test_2d_firstorder_analytic.h`.

## firstorder2d.covered_range_analytic
- `bench_covered_range_slides`: COVERED_IMAGE_INTENSITY_RANGE of ROIs on slides whose range is set
  by off-mask pixels, under default settings, in RAM and out of core.
- Oracle: `analytic`. The value is the ROI's grey-level range over the slide's, both taken on the
  slide's load-time map, so on a slide whose values lie on that map's grid it is the ratio of the
  two ranges in the slide's own units: 0.5 for the half-unit slide's ROI, 1 for a whole-slide run.
  The quarter-unit slide is off the offset map's grid, and a whole-slide run of it is 1 on either
  map. Asserted at `abs=1e-12`, end to end through the TIFF loader with and without `preserve_hu`
  and through `Nyxus.featurize`, and on hand-set slides through `PixelIntensityFeatures`.
- Used by: `test_2d_firstorder_analytic.h`, `python/test_2d_firstorder_analytic.py`.

## firstorder2d.wide_levels_analytic
- `bench_wide_grey_levels`: ROIs of uint32 grey levels above 65535, and a 16-bit negative case,
  under default settings, in RAM and out of core.
- Oracle: `analytic`. ENERGY is the sum of the squared grey levels and ROOT_MEAN_SQUARED the root of
  their mean, evaluated in double. ENERGY is asserted exactly (the sums are integers below 2^53),
  ROOT_MEAN_SQUARED at `rel=1e-12`.
- Used by: `test_2d_firstorder_analytic.h`, `python/test_2d_firstorder_analytic.py`.

## firstorder2d.bin_edge_analytic
- `bench_bin_edge_levels` at a coarse grey depth of 100, in RAM and out of core, and through the
  Python API in memory and from files in RAM and out of core.
- Oracle: `analytic`. Four levels in four bins give ENTROPY = log2 4 = 2 and UNIFORMITY =
  4 (1/4)^2 = 1/4, asserted at `abs=1e-12`. HISTOGRAM's bins on the same ROIs are asserted by the
  intensity-histogram family's analytic tests.
- Used by: `test_2d_firstorder_analytic.h`, `python/test_2d_firstorder_analytic.py`.

## firstorder2d.cov_analytic
- `bench_cov_estimator_rois`: COV and COV_BIASED under default settings, on the one-row set
  {2, 4, 4, 4, 5, 5, 7, 9} through `PixelIntensityFeatures` in RAM and out of core, as grey levels
  and, scaled by 1000, on the quantized slide of `covered_range_quantized_slide()`.
- Oracle: `analytic`. COV is the sample (n-1) standard deviation over the mean and COV_BIASED the
  population (n) one, in the slide's own units. The closed forms are worked by hand: 2/5 for the n
  form and sqrt(32/7)/5 for the n-1 form as grey levels, 7% apart, and 10/49.5 and
  5 sqrt(32/7)/49.5 on the quantized slide, whose ratios are recomputed from the parts mapped back
  to the slide's own values. Both are asserted at `rel=1e-12`.
- Used by: `test_2d_firstorder_analytic.h`.

## firstorder2d.ibsi_digital_phantom
- The four-slice IBSI digital phantom is treated as one ROI under default 2D first-order settings.
  The assertions compare with the published three-significant-figure IBSI reference values at
  `rel=1e-2`.
- Used by: `test_2d_firstorder_ibsi.h`.

## firstorder2d.robust_stats_analytic
- `bench_robust_window_rois`: MEDIAN_ABSOLUTE_DEVIATION and ROBUST_MEAN under default settings,
  through `PixelIntensityFeatures` in RAM and out of core, as grey levels and, scaled by 1000, on the
  quantized slide of `covered_range_quantized_slide()`.
- Oracle: `analytic`, worked by hand: the mean absolute deviation about the median, and the mean of
  the samples in [P10, P90], ends included. {1, ..., 9, 31, 101} gives 141/11 and 25/3, and 705/11 and
  24.5 + 125/3 on the quantized slide; {1, 2, 3, 4, 10} gives 11/5 and 3. Asserted at `rel=1e-12`.
- Used by: `test_2d_firstorder_analytic.h`.

## firstorder2d.mirp_statistics
- `bench_irregular13x18_intensity`, default settings, against MIRP 2.6.0's intensity-based statistics
  on the original intensities (`by_slice=False`, no resampling or discretisation).
- MEDIAN_ABSOLUTE_DEVIATION is `stat_medad`. ROBUST_MEAN is `stat_mean` of a second run on the samples
  in the first run's [`stat_p10`, `stat_p90`]; the second run's `stat_mad` equals the first's
  `stat_rmad`, so the window is the one MIRP's own robust statistic takes.
- Both sides take numpy's linear percentiles, so the band is `rel=1e-9`.
- Used by: `test_2d_firstorder_mirp.h`. Generator: `oracles/gen_firstorder_mirp.py`.

## firstorder2d.regression_greydepth20
- `bench_irregular13x18_intensity`, with `GREYDEPTH=20`, `IBSI=false`, and `USEGPU=false`.
  Snapshot-only coverage for the production histogram entropy point; the PyRadiomics oracle uses
  a distinct 64-bin recipe.
- Used by: `test_2d_firstorder_regression.h`.

## firstorder3d.pyradiomics_bincount20
- `bench_compat_liver_3d`, label 1, with PyRadiomics 3.0.1 `binCount=20`, no resampling and no
  weighting. Nyxus uses `GREYDEPTH=-20`; the negative value selects the corresponding radiomics
  bin-count mode.
- PyRadiomics computes first-order features from the original intensities. Only `Entropy` and
  `Uniformity` use the discretized histogram, so the bin count affects those two features.
- Used by: `test_3d_firstorder_pyradiomics.h`. Generator:
  `oracles/gen_firstorder3d_pyradiomics.py`.
- The measured band is `rel=1e-9` for all 17 same-definition statistics, the four
  percentile-derived values among them (both sides take numpy's default linear percentiles).
  PyRadiomics `Variance` is the population (N) variance, so it is compared with 3VARIANCE_BIASED;
  3VARIANCE, the sample (N-1) variance, is not compared with PyRadiomics.
  See `audit/firstorder_3d_pyradiomics_vetting_report.md`.

## firstorder3d.matlab_native
- `bench_ut57_3d`, label 57, with default 3D first-order settings. The fixture is put in the domain
  Nyxus reports: the loader offsets a volume holding negative values by its floored minimum and
  truncates to integer grey levels, and the intensity family adds that offset back, so the reference
  is the volume's own float domain with the truncation kept.
- MATLAB R2026a uses the named built-ins directly; derived statistics apply only their defining
  normalization to those results. `prctile(..., Method="inclusive")` interpolates at numpy's
  default `'linear'` ranks i/(n-1), the rule Nyxus takes, and IQR is P75 - P25. The six
  percentiles, IQR and QCOD use `rel=1e-9`: both sides interpolate between the same two voxels by the same fraction, and a
  percentile read off a 100-bin histogram misses these goldens by 1.3e-4 to 1.8e-1. The n-1 and
  n forms of the dispersion pairs (3COV, 3STANDARD_DEVIATION and 3VARIANCE and their _BIASED codes)
  are 1.8e-6 or more apart on these 274432 voxels, inside `rel=1e-3`, so they use `rel=1e-9`, as
  does 3STANDARD_ERROR, which is built on the n-1 standard deviation. All other
  comparisons use `rel=1e-3`, except the zero references (MIN and UNIFORMITY_PIU), whose residual
  is taken on the 2000-wide voxel range.
- Used by: `test_3d_firstorder_matlab.h`. Generator:
  `oracles/gen_firstorder3d_matlab.m`.

## firstorder3d.percentiles_analytic
- `bench_percentile_hand_samples`: the same two sample sets as `firstorder2d.percentiles_analytic`,
  laid out as one-row volumes and run through `D3_VoxelIntensityFeatures` under default settings.
- Oracle: `analytic`, the closed form of numpy's default `'linear'` percentile rule, worked by hand.
  3P01 to 3P99, 3INTERQUARTILE_RANGE, 3QCOD and 3ROBUST_MEAN_ABSOLUTE_DEVIATION are asserted at
  `abs=1e-12`.
- Used by: `test_3d_firstorder_analytic.h`.

## firstorder3d.covered_range_analytic
- `bench_covered_range_slides` laid out as volumes: 3COVERED_IMAGE_INTENSITY_RANGE under default
  settings. The closed form is that of `firstorder2d.covered_range_analytic`. NIfTI volumes run in
  RAM with and without the Hounsfield offset (`preserve_hu`), since a NIfTI file is read whole and
  cannot stream; OME-TIFF Z-stacks run in RAM and out of core. Whole-volume runs read the volume's
  directory with no label directory. Asserted at `abs=1e-12`.
- Used by: `test_3d_firstorder_analytic.h`, `python/test_3d_firstorder_analytic.py`.

## firstorder3d.wide_levels_analytic
- `bench_wide_grey_levels` laid out as volumes: 3ENERGY and 3ROOT_MEAN_SQUARED, with the closed form
  and bands of `firstorder2d.wide_levels_analytic`, in RAM and out of core.
- Used by: `test_3d_firstorder_analytic.h`, `python/test_3d_firstorder_analytic.py`.

## firstorder3d.bin_edge_analytic
- `bench_bin_edge_levels` laid out as volumes: 3ENTROPY and 3UNIFORMITY, with the closed form and
  band of `firstorder2d.bin_edge_analytic`, in RAM and out of core, and through the Python API from
  OME-TIFF files in RAM and out of core.
- Used by: `test_3d_firstorder_analytic.h`, `python/test_3d_firstorder_analytic.py`.

## firstorder3d.cov_analytic
- `bench_cov_estimator_rois` as voxels: 3COV and 3COV_BIASED on the one-row set through
  `D3_VoxelIntensityFeatures` in RAM and out of core, as grey levels and on the quantized slide,
  with the hand-worked values and band of `firstorder2d.cov_analytic`.
- Used by: `test_3d_firstorder_analytic.h`.

## firstorder3d.robust_stats_analytic
- `bench_robust_window_rois` as voxels: 3MEDIAN_ABSOLUTE_DEVIATION and 3ROBUST_MEAN through
  `D3_VoxelIntensityFeatures` in RAM and out of core, with the hand-worked values and band of
  `firstorder2d.robust_stats_analytic`.
- Used by: `test_3d_firstorder_analytic.h`.

## firstorder3d.mirp_statistics
- `bench_ut57_3d`, label 57, default settings, against MIRP 2.6.0 as in `firstorder2d.mirp_statistics`.
  The volume holds whole values only, so Nyxus' reported domain is the file's own.
- The band is `rel=1e-9`: on these 274432 voxels trimming by rank instead of by the percentile values
  is only 2.3e-5 away, and the mean absolute deviation about the mean 3.3e-4.
- Used by: `test_3d_firstorder_mirp.h`. Generator: `oracles/gen_firstorder_mirp.py`.

## firstorder3d.regression_ut_phantom
- `bench_ut57_3d`, label 57, with the same default settings. Snapshot-only coverage for
  3COVERED_IMAGE_INTENSITY_RANGE, which no external tool computes; establishes no oracle vetting.
- Used by: `test_3d_firstorder_regression.h`.

## firstorder3d.ooc_parity
- Out of core against in RAM, no external tool: `bench_cov_estimator_rois` laid out as a one-row volume,
  featurized by `calculate()` on the voxel list and by `osized_calculate()` on the disk-backed voxel
  cloud, as grey levels and on the quantized slide. Compared for `3HYPERSKEWNESS` and
  `3HYPERFLATNESS`, whose fifth and sixth power sums each path takes itself, at `rel=1e-12`. A constant
  ROI reads 0 on both paths.
- Used by: `test_3d_firstorder_invariant.h`.

## firstorder.preserve_hu
- A CT slice in Hounsfield units. The loader carries it on the slope-1 offset map
  (`value - floor(slide min)`) rather than min-max rescaling it, and the intensity family adds the
  offset back, so first-order features are reported in true Hounsfield units. `--preserve-hu` selects
  that map for a REAL-VALUED slide; a slide holding negative values takes it either way, so this
  recipe no longer depends on the flag. Not a new feature — a config; adds absolute-HU corroboration
  to the existing MIN/MAX/MEAN/INTEGRATED_INTENSITY features. Oracle: `pydicom`
  (RescaleSlope/Intercept → HU on a real CT slice). Used by: `test_2d_hu_ct_small_pydicom.py`.

## ih.ibsi_fbn
- Fixed-bin-number discretised intensity histogram (IBSI IH family 3.4) on the IBSI digital
  phantom, GREYDEPTH = <IH_PHANTOM_NBINS>, IBSI=true, all four slices as one ROI. Oracles: `ibsi`
  (published consensus), `mirp` (fixed_bin_number, n_bins matching, `by_slice=False`), `analytic`.
  Used by: `test_2d_intensity_histogram_{ibsi,mirp,analytic}.h`, which share one fixture in
  `test_2d_intensity_histogram_common.h`.
- `IH_*_IDX` are the statistics over 1-based bin indices and vet against MIRP to double precision;
  12 of them also carry an IBSI consensus value. `IH_ROBUST_MEAN_IDX` is the exception - no tool and
  no IBSI feature reports it - so it is `analytic`.
- `IH_*_VAL` are the same statistics carried into the intensity domain, and **four conventions do
  that**; there is no single transform from `_IDX`. Measured in
  `audit/intensity_histogram_2d_analytic_vetting_report.md`:

  | convention | map | features |
  |---|---|---|
  | bin centre, location | `VAL = lo + (IDX-0.5)·binWidth` | MEAN, MEDIAN, MODE, ROBUST_MEAN, P10, P90 |
  | bin centre, scale | `VAL = binWidth·IDX` | MAD, MEDAD, RMAD, IQR |
  | bin centre, squared scale | `VAL = binWidth²·IDX` | VARIANCE |
  | domain-invariant | `VAL = IDX` | SKEWNESS, EXCESS_KURTOSIS, ENTROPY, UNIFORMITY |
  | no map | — | QCoD, COV, MIN, MAX, RANGE |

  The last row is two separate things: MIN/MAX/RANGE are raw voxel values, and QCoD and COV are
  ratios whose denominator carries the ROI minimum. Only the first two rows may be anchored to an
  `_IDX` value, which is what `test_2d_intensity_histogram_ibsi.h` does for three deviation measures.
- **The five percentile-based `_VAL` features vet against MIRP's intensity statistics.** They are
  statistics of the pixels' bin centres, so MIRP reports them (`stat_p10`, `stat_p90`, `stat_iqr`,
  `stat_qcod`, `stat_rmad`) when it is given the image that holds each pixel's bin centre
  (`test_2d_intensity_histogram_percentile_values_mirp`). `gen_intensity_histogram_mirp.py` builds that
  image and requires its P10, P90, IQR and RMAD to be the centre map of the ones MIRP's own binning
  gives. Every other `_VAL` feature is pinned against the closed forms in
  `oracles/gen_intensity_histogram_analytic.py`.
- A percentile, over bin indices or bin centres, is `numpy.percentile`'s default: linear between the
  two sorted values nearest rank `q (n - 1)`.

## ih.mirp_fbn20_square12
- `bench_square12_graded` (`test_main_nyxus.h`) at `GREYDEPTH=20`, `IBSI=true`: 20 bins over the
  ROI's own [min, max], IBSI's fixed bin number `floor(20 (x - min) / (max - min)) + 1`. Oracle:
  `mirp` 2.6.0, `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=20`,
  `by_slice=True`. Generator: `oracles/gen_intensity_histogram_mirp.py`, with the square from
  `oracles/square12_graded.py`. Used by `test_2d_intensity_histogram_bin_edges_mirp` (`_IDX`)
  and `test_2d_intensity_histogram_percentile_values_mirp` (`_VAL`, from the bin-centre image) in
  `test_2d_intensity_histogram_mirp.h`, at `rel=1e-9`.
- 14 of the 144 pixels sit exactly on a bin edge, and the 5 at 181 are the ones a division by the bin
  width sends one bin low. That moves the moments, the deviations, the entropy, the uniformity, the IQR
  and QCoD; the extremes, median, mode, P10, P90 and gradients stay.
- The 10th percentile falls between two bins: rank 14.3 lies between a pixel of bin 2 and one of bin 3,
  so it is 2.3 and the robust window leaves bin 2 out. On the phantom every percentile is a whole bin.

## ih.tail_rows
- Two mirror-image one-row ROIs of 30 pixels at 7 bins from `test_2d_intensity_histogram_common.h`,
  `IBSI=true`: `ih_low_tail_values` (3 pixels in bin 1, 10 in bin 5, 17 in bin 7) and
  `ih_high_tail_values` (17 in bin 1, 10 in bin 3, 3 in bin 7). P10 of the first is 4.6 and P90 of the
  second 3.4, each between two occupied bins, and the 3 outlying pixels fall outside the robust window
  of either.
- A third ROI of 8 pixels at the same 7 bins, `ih_split_quartiles_values` (bins 1, 1, 3, 4, 4, 5, 7, 7):
  both quartiles fall between two occupied bins, 2.5 and 5.5, so it covers the interpolation in the IQR
  and QCoD.
- Oracle `mirp` 2.6.0 for the percentile features, `_IDX` from the intensity histogram at fixed bin
  number and `_VAL` from the intensity statistics of the bin-centre image
  (`test_2d_intensity_histogram_percentile_tails_mirp`, `rel=1e-9`). Generator:
  `oracles/gen_intensity_histogram_mirp.py`, which also checks the C++ arrays still hold those values.
- Oracle `analytic` for `IH_ROBUST_MEAN_IDX` and `_VAL`, which no tool reports: 169/27 and 47/27 bins,
  worked in the comment above `test_2d_intensity_histogram_tails_robust_mean_analytic`, `abs=1e-9`.

## ih.mirp_fbn_gradient_rows
- Three one-row ROIs from `test_2d_intensity_histogram_common.h`: a decreasing histogram
  (`{1,1,1,1,2,2,3}`, 3 bins: counts 4, 2, 1), an increasing one (`{1,2,2,3,3,3,3}`, 3 bins: 1, 2, 4)
  and a flat one (`{1,2}`, 2 bins: 1, 1), `IBSI=true`. Oracle: `mirp` 2.6.0, fixed bin number at the
  same bin count. Generator: `oracles/gen_intensity_histogram_mirp.py`, which also checks the C++
  arrays still hold those values. Used by `test_2d_intensity_histogram_gradients_mirp`, at an
  absolute `1e-12` (two goldens are 0).
- A histogram that never rises has a maximum gradient of 0 or below, and one that never falls a
  minimum gradient of 0 or above; the phantom's histogram does neither.

## ih.analytic_bin_edges
- Closed forms on one-row ROIs from `test_2d_intensity_histogram_common.h`, `IBSI=true`, worked in the
  comments above each golden table in `test_2d_intensity_histogram_analytic.h`, asserted at `abs=1e-9`:
  - `{10, 17, 24}` at 100 bins: 17 sits on the edge between bins 49 and 50 and lands in 50, the bin
    the edge opens (`test_2d_intensity_histogram_bin_edge_analytic`).
  - the same ROI through the load-time map `-1000 + 0.4 x`, the shape of a CT slope and intercept: an
    increasing affine map keeps every pixel's bin, though the mapped edge is not exact in floating
    point (`test_2d_intensity_histogram_bin_edge_mapped_analytic`).
  - 3,179,805 bins over a 32-bit range, with a pixel exactly on an edge where N (v - min) is past
    2^53 (`test_2d_intensity_histogram_bin_edge_many_bins_analytic`).

## moments.skimage_regionprops
- scikit-image `regionprops` moments. Caveats: skimage transposes row/col indices (skimage m[i,j] =
  Nyxus m_{j,i}); weighted moments center on the intensity-weighted centroid; Hu returned raw (not log),
  2D only; normalized moments NaN for order < 2. Used by: `test_2d_moments_skimage.h`.

## moments.weighted_edt
- The distance-weighted moments (`WEIGHTED_*`, `WT_NORM_CTR_MOM_*`, `IMOM_W*`) on a disk of radius 30
  with an off-centre rectangular hole, I(x,y) = 5 + x + 2y (`load_holed_disk_fixture()`,
  `test_2d_moments_common.h`), at `make_2d_geomoment_settings()`. Reference: scikit-image `moments*` of
  the image weighted by I*ln(1 + d), with d from `scipy.ndimage.distance_transform_edt` seeded at
  the contour pixels, the ROI pixels with a 4-neighbour outside the ROI. The hole breaks every
  symmetry, so no value is 0 and the tolerance is relative to each value with no absolute floor.
  Used by: `test_2d_moments_skimage.h`.

## moments.disk_copies
- One r=12 disk, and two copies of it 50 pixels apart under one label, intensity a function of the
  offset from each disk's own centre (`calculate_2d_moments_disk_copies_values()`,
  `test_2d_moments_invariant.h`), at `make_2d_geomoment_settings()`. No oracle: the weighted moments
  weigh a pixel by its distance to the nearest contour pixel of either border, so every pixel of
  the pair carries the weight it carries in one disk, and the zeroth weighted moments of the pair are
  exactly twice those of one disk.

## moments.wholeslide_rotation
- A 9 x 7 whole slide and the same slide turned by 180 degrees, intensity
  `geomoment_fixture_intensity()`, on the box of the whole-slide workflow
  (`test_2d_moments_wholeslide_rotation_invariant()`, `test_2d_moments_invariant.h`), at
  `make_2d_geomoment_settings()` with SINGLEROI on. No oracle: the turn mirrors each coordinate and
  keeps each pixel's distance to the slide's edge, so the zeroth weighted moments and the even-order
  weighted central ones are equal and the odd-order central ones change sign.

## gabor.defaults
- The default `(frequency, angle)` pairs: f0 = {4, 16, 32, 64}, theta = {0, pi/4, pi/2, 3pi/4}
  radians. They are compiled into `GaborFeature::f0_theta_pairs` (`gabor.cpp`) and are what
  `GaborOptions::parse_input` builds from `gabor_freqs = [4, 16, 32, 64]`,
  `gabor_thetas = [0, 45, 90, 135]` degrees, so the CLI, the Python API and a direct
  `GaborFeature::calculate` caller compute the same filters.
- Filter settings: kersize n=16, gamma=0.1, sig2lam=0.8, baseline f0LP=0.1 at theta=pi/2,
  GRAYthr=0.025. Benchmark: `bench_dsb2018_2d`. Oracle: `skimage` **at kernel level**
  (`gabor_kernel`, cropped to the n x n grid and L1-normalized) plus `analytic` for the
  count-ratio score, which skimage has no native equivalent of — see "what the oracle covers"
  below. Used by: `test_2d_gabor_skimage.cc` (`test_2d_gabor_defaults_skimage`).
- **The n x n crop and the zero-padded `full` convolution are part of the recipe, not implementation
  detail.** `gamma=0.1` makes `sigma_y` ten times `sigma_x`, so the analytic kernel is far wider
  than the window at the low frequencies. Measured in
  `audit/gabor_2d_skimage_vetting_report.md` §4.1; generator part D2 re-runs the control and part D1
  reprints the mass table.
- **Frequencies are radians per pixel.** `parse_input` converts the angle list from degrees to
  radians and passes the frequency list through untouched, so `4` reaches `GaborFeature::Gabor` as
  f0 = 4 and sets `lambda = 2*pi/4`. The CLI help describes `--gaborfreqs` as denominators of pi;
  nothing in the tree divides by pi.

## gabor.odd_kernel
- `gabor.defaults` with kersize n=15. The kernel's centre tap is at row and column n//2 = 7, and the
  response image is the full convolution read from that offset.
- Same pairs, filter settings, benchmark and oracle as `gabor.defaults`. Used by:
  `test_2d_gabor_skimage.cc` (`test_2d_gabor_odd_kernel_skimage`).

## What `oracle = skimage` covers for the two gabor recipes
Both recipes carry `oracle=skimage` in `oracle_coverage.csv` because the registry takes one token
per row (SPEC §4), but the claim is narrower than "scikit-image computes this feature", and every
artifact presenting the token repeats the scope — the same rule SPEC §4 sets for `matlab`:
- **kernel** — skimage's, at every (f0, theta) point of both recipes, cross-checked against the
  hand-derived closed form;
- **the score** — Nyxus' own WND-CHARM count ratio, reproduced in the generator. scikit-image has no
  equivalent, so nothing here is a second implementation of the whole feature.
A full-feature oracle for this family would be `wndcharm` (SPEC §4 names it as the highest-value
oracle for the Nyxus-original features); it is not built in this tree, and the gap is recorded in
`not_covered.md`.

## radial.shape2d_native
- The 8x8 `shape2d_morphology_{mask,intensity}` fixture (`test_data.h`) at `make_shape2d_settings()`,
  one 26-pixel concave ROI with an interior hole. `RadialDistributionFeature` reads the ROI's pixels
  and bounding box and nothing any other feature produces. Oracles: none - 8 of the 26 pixels are tied
  for the centre, so CellProfiler's own values move with the label image's padding. Benchmark:
  `bench_shape8_concave_holed`. Used by: `test_2d_radial_{regression,invariant,mechanics}.h`.
- Nyxus takes the smallest (y, x) of the tied pixels. Config matrix: `matrix/radial.md`.

## radial.cellprofiler_8bin
- CellProfiler `MeasureObjectIntensityDistribution`: `center_choice="These objects"`, `bin_count=8`,
  `wants_scaled=True`, Zernikes off. Oracle: `cellprofiler`. Benchmark: `bench_radial_two_fragments`.
  Used by: `test_2d_radial_cellprofiler.h`. Generator: `oracles/gen_radial_cellprofiler.py`.
- Nyxus: no setting; the 8 rings and 8 octants are fixed. `FRAC_AT_D[i]`, `MEAN_FRAC[i]` and
  `RADIAL_CV[i]` are `RadialDistribution_{FracAtD,MeanFrac,RadialCV}_<image>_<i+1>of8`.
- The ROI has to have a single pixel farthest from the background, or CellProfiler's centre is a
  tie-break that moves with the padding, and has to keep off the border of the label image, which
  CellProfiler does not count as an edge and Nyxus does.
- The image is given to CellProfiler as grey level / 1024, which float32 holds exactly. The module
  sums in float32, which leaves 4.4e-8 between the tools; the band is `rel=1e-6`.

## zernike.shape2d_native
- The 8x8 `shape2d_morphology_{mask,intensity}` fixture (`test_data.h`) at `make_shape2d_settings()`.
  `ZernikeFeature` reads the ROI's image matrix and nothing any other feature produces, so the loader
  is the whole prerequisite. Oracle: `analytic`. Benchmark: `bench_shape8_concave_holed`. Used by:
  `test_2d_zernike_{analytic,regression,invariant,mechanics}.h`.
- The geometry is the recipe. `mb_zernike2D` builds its unit disk from the ROI's **bounding box**:
  radius = `min(bbox width, bbox height)` in pixels, centre = the ROI's **intensity centroid**,
  weights = `I / sum(I)`, and the moment carries a `(n+1)/pi` factor. On this ROI that is a 6x7 box,
  radius 6, centroid (3.8416, 4.4389) in 1-based pixel coordinates, and every one of the 42
  bounding-box pixels falls inside the disk -- which is what makes `A(0,0)` exactly `1/pi`.
  `test_2d_zernike_mechanics.h` pins all of it.
- 30 magnitudes, one per `(n, m)` with `n <= 9`, `m >= 0`, `n - m` even, emitted n-ascending then
  m-ascending.
- **Not comparable to CellProfiler `MeasureObjectIntensityDistribution`'s Zernikes**, which centre the
  disk on the object's minimum enclosing circle and normalise by pixel count rather than by total
  intensity. Both were run; the divergence is a convention gap, recorded in
  `tests/vetting/audit/zernike_2d_analytic_vetting_report.md`, not a disagreement about the moments.

## zernike.centred_3x3
- The 3x3 fixture `zernike_2d_centred_intensity`, `[[1,2,1],[2,4,2],[1,2,1]]`, in
  `test_2d_zernike_common.h`, every pixel in the mask, at `make_shape2d_settings()`. Oracle:
  `analytic`. Benchmark: `bench_zernike_3x3_centred`. Used by: `test_2d_zernike_analytic.h`.
- The geometry is `zernike.shape2d_native`'s: a 3x3 box, radius 3. The intensity centroid is
  (2, 2), the middle pixel, so that pixel sits at `r = 0`, where only the `m = 0` radial
  polynomials are non-zero. ROIs with no pixel at the centre are `zernike.shape2d_native`'s.
- The fixture is measured at pixel size 1x1 and, through
  `ZernikeFeature::extract(r, s, 2, 1)` as the anisotropic workflows call it, at 2x1: the radius is
  then `min(3*2, 3*1) = 3` and the middle pixel is still at `r = 0`.
- The in-RAM, whole-slide and out-of-core workflows reach the same `mb_zernike2D` through
  `ZernikeFeature::extract(r, s)` and `calculate()`, and the anisotropic ones through
  `extract(r, s, sx, sy)`, so the two entry points carry the recipe.

## morphology.shape2d_native
- The 8x8 `shape2d_morphology_{mask,intensity}` fixture (`test_data.h`) at
  `make_shape2d_settings()`: `PIXELSIZEUM=2.0`, `GREYDEPTH=128`, `IBSI=false`, single
  ROI, no anisotropy. Oracles: MATLAB R2026a (`regionprops`, `bweuler`), `skimage`
  (`regionprops`), `imea`
  (the two DIN ISO 9276-6 macro transforms), `analytic`. Used by:
  `test_2d_morphology_{matlab,skimage,imea,analytic}.h`.
- The CellProfiler edge-intensity comparison needs oracle-side settings this recipe does not carry
  (intensity rescaling, background padding), so it has its own id below rather than sharing this one.
- Coordinate frames differ per property and the conversion is part of the recipe: MATLAB centroids
  are 1-based pixel centres (subtract 1); its `BoundingBox` corner is at min-0.5 in 1-based coords
  (so the 0-based min index is `BoundingBox(1) - 0.5`); skimage `orientation` is measured from the
  row axis (Nyxus is `90 - degrees(...)`).
- MATLAB and Nyxus both apply the +1/12 pixel finite-size correction to the second central moments,
  so `MAJOR_AXIS_LENGTH` / `MINOR_AXIS_LENGTH` / `ECCENTRICITY` vet against `matlab` and *not*
  against `skimage`, which omits it and differs ~1.4%.
- `COMPACTNESS` is `2*pi` times skimage's first Hu moment of the mask, `regionprops.moments_hu[0]`:
  the pixels' mean squared distance from the centroid divided by the pixel count, with no 1/12 pixel
  term on either side. Asserted at `rel=1e-9`.
- `PERIMETER` is **not** comparable on this fixture (Nyxus chain-code walk 26.935 vs skimage 12.657
  on a 26-pixel object with a hole); it is vetted at `morphology.perimeter_circles` instead.

## morphology.erosion_bitten_square
- The `erosion_bitten_square_mask` fixture (`test_data.h`): an 11x11 square with a disk of radius 4
  bitten out of the middle of its top edge, 92 pixels, one pixel inside a 13x13 frame. The mask is
  also the intensity image (all pixels 1). `make_shape2d_settings()`, single ROI, no anisotropy, and
  only the erosion features computed, so that they build the convex hull themselves.
- Oracle: `skimage` `morphology.erosion` with the 3x3 cross `diamond(1)` on the mask padded with one
  pixel of background, counting every erosion until nothing is left; for the complement, the same
  on `convex_hull_image(offset_coordinates=False)` minus the ROI. Used by:
  `test_2d_morphology_skimage.h`. Generator: `oracles/gen_morphology_skimage.py`, which reads the
  fixture from `test_data.h`.
- The 3x3 square `footprint_rectangle((3, 3))` gives 3 and 2 where the cross gives 4 and 3, so the
  fixture pins the structuring element as well as the count.

## morphology.cellprofiler_edge_intensity
- **Nyxus side, the `EDGE_*` statistics:** `ContourFeature::calculate()` at
  `make_shape2d_settings()` with `SINGLEROI=false`, i.e. the in-RAM segmented contour
  (`buildRegularContour`), on the `shape2d_morphology_{mask,intensity}` fixture. That is **one** of
  the three reachable cells and the only one this recipe vets. `SINGLEROI=true`
  (`buildWholeSlideContour`) builds a different contour and is not covered here; the out-of-core
  `osized_calculate()` (`buildRegularContour_nontriv`) traces the same contour and is held equal to
  the in-RAM cell by an invariant, not vetted here.
- **Nyxus side, `MASS_DISPLACEMENT`:** a different producer — `BasicMorphologyFeatures::calculate()`,
  which computes the distance between the geometric and intensity-weighted centroids and reads no
  contour at all, and which has its own `osized_calculate()`. It is asserted by this same oracle test
  at the same settings, but it does **not** inherit a contour-builder cell: its paths are its own.
- `matrix/morphology.md` records both producers' cells and what is known about each.
- **CellProfiler side:** `MeasureObjectIntensity`, one image and one object set, all module
  settings at their defaults. Oracle: `cellprofiler`. Benchmark: `bench_shape8_concave_holed`.
  Used by: `test_2d_morphology_cellprofiler.h`. Generator: `oracles/gen_morphology_cellprofiler.py`,
  which reads the fixture from `test_data.h` and the pins from the headers rather than holding
  copies, so a fixture edit or a hand-edited golden fails it.
- The edge is `skimage.segmentation.find_boundaries(mode="inner")` (connectivity=1): an object pixel
  is an edge pixel unless all four of its N/S/E/W neighbours share its label. On this ROI that is 18
  of the 26 pixels, summing to 753 against the ROI's 1048 - the same set Nyxus walks, which is what
  makes the comparison exact rather than approximate.
- Feed the image as `raw/255` and multiply the four scale-carrying results back by 255: CellProfiler
  measures on [0,1] and stores the image as float32, which is the whole of the 5.2e-8 residual.
  `MASS_DISPLACEMENT` is a pixel distance and takes no rescaling. Pad the fixture with background so
  that "outside is background" does not depend on either tool's array-border handling.
- `StdIntensityEdge` divides the variance by n, so it is compared with
  `EDGE_STDDEV_INTENSITY_BIASED`. `EDGE_STDDEV_INTENSITY` divides the same 18 pixels' variance by
  n-1 and differs by exactly `sqrt(n/(n-1))` = 1.0289915 at n=18; its row stays `regression`.

## morphology.edge_stddev_estimators
- `bench_edge_two_pixel_contour` under default settings, in memory, and read from files in RAM and
  out of core.
- Invariant: EDGE_STDDEV_INTENSITY_BIASED and EDGE_STDDEV_INTENSITY are the n and n-1 standard
  deviations of the same contour pixels, so `biased^2 * n == sample^2 * (n - 1)`. The two-pixel
  contour is the smallest on which the n-1 form is defined, where it must be non-zero, and there the
  two differ by a factor sqrt(2). The relation is asserted at `rel=1e-12`. No external tool is
  involved.
- Used by: `python/test_2d_morphology_invariant.py`.

## morphology.perimeter_circles
- The `roiDataForPerimeterTest` fixture (`test_data.h`), a single 14309-pixel object, `PIXELSIZEUM=100`,
  `PIXELDISTANCE=5`, `IBSI=false`. Oracle: `skimage` `measure.perimeter` (the 4-neighbourhood
  boundary walk that `regionprops.perimeter` uses). Used by: `test_2d_morphology_skimage.h`.
- On an object this size the chain-code walk and the 4-neighbourhood walk are the same algorithm and
  agree to 3.8e-15. Note `nnz(bwperim(...))` counts perimeter *pixels* (846 here) and MATLAB's
  `regionprops('Perimeter')` returns 952.848 - neither is this quantity.

## contour.closed_forms
- ROIs built from pixel sets by `contour_roi_from_pixels()` (`test_2d_contour_common.h`) and placed
  away from the image origin, at `make_shape2d_settings()`: a 10x10 square, a disk R=20, a 12x12
  square with a centred 4x4 hole, two separate squares 6x6 and 8x8 under one label, a one-pixel-wide
  line of 5 and a single pixel. Oracle: `analytic`. Used by: `test_2d_contour_analytic.h`.
- Each has a closed form for its borders and PERIMETER: one border of 4(n-1) unit steps for the
  square; the disk pixels with a 4-neighbour outside it, each at a squared distance in ((R-1)^2, R^2]
  from the centre; 44 + 12 + 4*sqrt(2) for the ring, the hole's border taking one diagonal step at
  each corner; 4*5 + 4*7 = 48 for the two squares, with no step between them; 2(n-1) for the line,
  whose border goes out and back; 0 for the pixel. Placed off the origin so a contour in any frame
  but the ROI's own absolute pixel coordinates cannot match.

## contour.opencv_borders
- `bench_blob97_filled` at `make_shape2d_settings()`, and the `shape2d_morphology_{mask,intensity}`
  fixture under `morphology.shape2d_native`. Oracle: `opencv`
  `cv2.findContours(mask, RETR_LIST, CHAIN_APPROX_NONE)` on the mask padded by one background pixel.
  Used by: `test_2d_contour_opencv.h`. Generator: `oracles/gen_contour_opencv.py`, which reads both
  fixtures from their headers.
- RETR_LIST returns every border, holes included, as the closed walk Suzuki and Abe's border
  following produces; Nyxus traces the same borders the same way, so the number of borders, the set
  of pixels on them and PERIMETER (each walk's closed length, summed) agree exactly. The reference
  length is accumulated in double from OpenCV's integer points, because `cv2.arcLength` sums in
  float32.

## morphology.radius_disks
- Three filled digital disks, R = 10, 20 and 40, built by `calculate_disk_radius_values()`
  (`test_2d_morphology_common.h`) at `make_shape2d_settings()` (`test_main_nyxus.h`):
  `(x-c)^2 + (y-c)^2 <= R^2` on a frame padded by 3, so 317 / 1257 / 5025 pixels. Oracle: `skimage`
  `segmentation.find_boundaries(connectivity=1, mode='inner')` plus a minimum over the pixels it
  returns. Used by: `test_2d_morphology_skimage.h`. Generator:
  `oracles/gen_morphology_radius_skimage.py`.
- `find_boundaries(connectivity=1, mode='inner')` is the whole of the convention -- the foreground
  pixels 4-adjacent to background, and it is CellProfiler's own edge definition, which is why
  `gen_morphology_{,wholeslide_}cellprofiler.py` already reproduce the `EDGE_*` statistics through it,
  and it is the set of pixels the Nyxus contour walks. On the r=20 disk it returns 112 boundary
  pixels, the count `bench_disk64_diagonal_boundary` records for the same 1257-pixel shape. The distance step carries no
  convention; the generator computes it twice, as an exhaustive minimum and as
  `scipy.ndimage.distance_transform_edt` over the complement of the boundary, and requires the two
  to agree, so no single implementation is taken on trust.
- Disks and not `morphology.shape2d_native` because on 26 pixels, whose distances to the edge are all
  0 or 1, a distance and its square are the same number. Three radii and not one because a single
  disk cannot distinguish a distance from its square either -- it is just a number on one fixture,
  while across a doubling of R a distance grows 2.1x and a square 4.2x.
- The same recipe also carries an `analytic` row for `ROI_RADIUS_MAX`, asserted in
  `test_2d_morphology_analytic.h`, and it is an **exact** closed form rather than a band:
  `MAX == sqrt((R-1)^2 + 1)`, the centre's distance to the boundary pixel at offset `(1, R-1)` -- that
  pixel is inside (`1+(R-1)^2 <= R^2`), is boundary (its neighbour `(1, R)` is not inside) and is
  nearer than the axial `(R, 0)`. Matched to 1e-12 relative. Two oracles for one feature is SPEC 3.1's
  redundancy, and they check different things -- the skimage row that Nyxus agrees with a reference
  implementation of the definition, the analytic row that the value obeys the geometry with no tool
  involved and so could not be fooled by a reference sharing a mistake.
- `ROI_RADIUS_MEAN`, `ROI_RADIUS_MAX` and `ROI_RADIUS_MEDIAN` agree to double precision. MEAN is the
  one that needs every contour pixel to be where it is: a contour shifted by a pixel leaves MAX and
  MEDIAN of a disk where they are, because the pixel attaining them moves with it, and moves MEAN.

## morphology.circle_r15
- The filled circle r=15 built by `calculate_circle_shape_values()` (`test_2d_morphology_common.h`):
  `((x-21)/15)^2 + ((y-21)/15)^2 <= 1` on a 43x43 frame, at `make_shape2d_settings()`. Oracle:
  `analytic`. Used by: `test_2d_morphology_analytic.h` for `DIAMETER_INSCRIBING_CIRCLE` and
  `DIAMETER_CIRCUMSCRIBING_CIRCLE`, and `test_2d_morphology_imea.h` for
  `DIAMETER_MIN_ENCLOSING_CIRCLE`.
- The two diameters are twice the smallest and the largest distance from the centroid to a pixel
  of the ROI's outer borders, the external contour imea reads (circle.cpp, after imea's macro); a
  hole's border is not measured, and a ROI of several fragments is measured to every fragment's
  outer border. The same disk with a centred 3x3 hole, and two r=10 disks 40 apart
  (`calculate_disks_circle_values()`), are asserted beside it. The centroid is the centre by symmetry; the farthest edge
  pixel is the axial `(R, 0)` and the nearest the one at offset `(1, R-1)` derived under
  `morphology.radius_disks`, so the diameters are `2R = 30` and `2 sqrt((R-1)^2 + 1) = 28.0713`,
  exactly. Both depend on the contour and the centroid being in one frame.
- imea is not an oracle for these two: its own `shape_measurements_2d` reports 46.86 and 12.65 on
  this circle, values no circle of radius 15 can have.

## morphology.compactness_closed_forms
- ROIs drawn as rows of text by `calculate_drawn_roi_shape_values()` (`test_2d_morphology_common.h`),
  at `make_shape2d_settings()`. Oracle: `analytic`. Used by: `test_2d_morphology_analytic.h`.
- Rectangles of 1x1, 2x1, 9x9, 40x40, 9x5, 5x9, 40x4 and 13x1 pixels, at (1, 1) and 50000 pixels
  further out: `COMPACTNESS = pi (w^2 + h^2 - 2) / (6 w h)`, since the variance of w consecutive
  integers is `(w^2 - 1)/12`. `rel=1e-12`.
- Digital disks of radius 10, 20 and 40: within `1/R^2` of the continuous disk's 1, and not below
  `1 - pi/(3N)`, a lower bound for any ROI of N pixels.

## morphology.compactness_hu_moment
- A disk of radius 20, a 41x5 bar and a single pixel in a 60x70 image of varying grey levels, under
  default settings: in memory, and read from files in RAM and out of core (`ram_limit=0`).
- Invariant: `COMPACTNESS == 2*pi*HU_M1` at `rel=1e-12`. The two features are computed by separate
  code, on each of the paths. Both are 0 for the single pixel only. No external tool is involved.
- Used by: `python/test_2d_morphology_invariant.py`.

## morphology.fractal_perimeter_borders
- ROIs of several borders built in `test_2d_morphology_invariant.h`, at `make_shape2d_settings()`.
  No oracle: `FRACT_DIM_PERIMETER` walks each border separately and sums the borders per stride, and
  the assertions are relations that summing has to keep. Two separate copies of an r=12 disk have
  exactly the dimension of one copy. A 17x17 square, whose walk every stride cuts at its corners,
  with a separate 3-pixel line no longer than the larger strides, which takes its closed length
  there, has dimension exactly 1.

## morphology.caliper_ellipse
- The filled ellipse a=20, b=10 built by `calculate_ellipse_caliper_values()`
  (`test_2d_morphology_common.h`), at `make_shape2d_settings()` (`test_main_nyxus.h`). Oracle: `imea`
  `shape_measurements_2d(mask, spatial_resolution_xy=1.0, dalpha=10)`. Used by:
  `test_2d_morphology_imea.h`.
- `dalpha=10` matches Nyxus' own caliper sweep (`rot_angle_increment = 10` degrees, `caliper.h`), so
  both sample the same angles, 0 to 170 degrees. Worst residual across the 17 pinned goldens is
  4.76% (`STAT_FERET_DIAM_MIN`: imea measures the raster's pixel extent, Nyxus the hull of pixel
  centres); the assertions use `reltol=0.06` for the definitional hull-vs-raster gap, and 0.05 for
  `DIAMETER_MIN_ENCLOSING_CIRCLE`.
- `ALLCHORDS_MIN` is the exception: `ChordsFeature` turns the ROI in steps of 9 degrees, not 10. The shortest
  chord is one pixel in imea at either step and in Nyxus, and the assertion is exact.
- The `_MODE` statistics are **excluded**: imea's own mode ranges over 19..24 as `dalpha` goes 5 to
  30, further than the Nyxus-imea gap, so no tolerance distinguishes agreement from sampling noise.
  They stay `regression`. The caliper statistics on the coarse 8x8 raster are excluded for the same
  class of reason - there imea's own values differ from Nyxus by 3.9-79.3%.

## morphology.chord_rectangle
- ROI: a solid rectangle 81 wide and 31 tall, `bench_rect81x31_chords`, drawn by
  `calculate_drawn_roi_shape_values()` (`test_2d_morphology_common.h`) at `make_shape2d_settings()`. It
  is under 200 pixels wide at every rotation, so Nyxus reads every column. Oracle: `imea` 0.3.5
  `measure_2d.statistical_length.compute_statistical_lengths(mask, 9)`, whose per-rotation lengths
  are the ones behind `shape_measurements_2d`. Generator: `oracles/gen_morphology_imea.py`.
  Used by: `test_2d_morphology_imea.h`.
- The step of 9 degrees gives the 20 rotations of `ChordsFeature` (0 to 171 degrees). It is passed by
  position, because imea 0.3.5 spells that parameter `daplha`. imea's rotation `a` is Nyxus'
  rotation `90 - a` (mod 180): it turns the mask the other way and measures across Nyxus' axis, its
  chords being runs along rows and Nyxus' along columns.
- imea gets the mask cropped to its bounding box, as its `shape_measurements_2d` crops it. An empty
  margin moves the rotated raster by a fraction of a pixel and some lengths with it.
- The standard deviations of imea's lengths are taken with `n - 1`, as Nyxus takes them.
- Each line of the rectangle's raster is one run at every rotation, so imea's chords, every run, and
  Nyxus' chords, the longest run of a column, are the same set, and the statistics of both `MAXCHORDS`
  and `ALLCHORDS` are compared. `MAXCHORDS_MODE` is not: the rectangle's symmetry pairs its longest chords,
  so it would be the smallest of several ties.
- The tolerances cover how far imea's own value moves with 0 to 35 empty pixels drawn for each side of
  the mask, here and on the outlines of `morphology.chord_oblique` and `morphology.chord_sector`, which the
  generator prints and checks: half a pixel for `MAXCHORDS_MEDIAN`, 1.2% for
  `MAXCHORDS_STDDEV`, 0.7% for the other means and standard deviations and nothing for
  `ALLCHORDS_MEDIAN` or a minimum where one is compared. Hence
  `abs=0.5` for `MAXCHORDS_MEDIAN`, an exact `ALLCHORDS_MEDIAN` and minimum and, rounded up, `rel=2e-2` for
  `MAXCHORDS_STDDEV` and `rel=1e-2` for the others. Dividing by `n` instead of `n - 1` puts `MAXCHORDS_STDDEV` 2.5% off, outside
  its band; over the 1416 chords of `ALLCHORDS_STDDEV` the two differ by 0.04%, which its band does not
  tell apart. `ALLCHORDS_MODE`, 31, does not move and is exact: it is far more frequent than the next
  length.
- The two maxima are held to the range of imea's own values, 85 to 86 over the same draws, and not to
  a band about the 86 of the cropped mask: 86 +/- 1 would let 87 pass, which imea never gives. The
  generator fails if the draws give another range. The registry's `abs=1` is the farther side.

## morphology.chord_oblique
- ROI: a disk of radius 20 joined with an oblique ellipse of semi-axes 80 and 10, 3005 pixels,
  `bench_ellipse80x10_disk20_oblique`. Everything else is as in `morphology.chord_rectangle`, plus
  `compute_statistical_lengths(mask, 10)`, the step of the calipers, for the Feret angle: imea's Feret diameter is the vertical
  extent, Nyxus' the horizontal, so its rotation `a` is Nyxus' `90 - a` too. Used by:
  `test_2d_morphology_imea.h`.
- It vets the angles. It has no mirror symmetry about the image axes and one longest direction, so a
  sweep turned the wrong way, or measured along the other axis, reports another angle. The angles do
  not move with the margin and are exact.
- The two maxima are held to the range of imea's own values, 138 to 141 over the same draws, and not to
  a band about the 139 of the cropped mask: 139 +/- 2 would let 137 pass, which imea never gives. The
  generator fails if the draws give another range. The registry's `abs=2` is the farther side.
- `MAXCHORDS_MODE` is not compared: it is the disk's width, which is also the shortest of the longest
  chords, so a minimum would pass for it. Nor is `MAXCHORDS_MIN`: imea reads 40 or 41 as the raster moves and
  Nyxus 41, a pixel of rounding, and the other two outlines hold it exactly. `MAXCHORDS_STDDEV` is not compared either:
  imea's own value moves by 1.99% with the raster, which would leave almost nothing of its 2% band. In the 173 x 173 frame the outline is drawn in, imea's longest chord is 141 instead of 139.
- A curved outline's raster can cross a line in several runs, so the `ALLCHORDS` median, mean, mode and
  standard deviation are not compared: imea's mean chord is 25.1 counting every run and 27.7 taking the
  longest run of each line, and Nyxus' is 27.7.

## morphology.chord_sector
- ROI: a double sector of radius 40.4 joined with a disk of radius 20 and an ellipse of semi-axes 64 and 6
  along its axis, 3505 pixels, `bench_sector40_chord_mode`. Everything else is as in
  `morphology.chord_rectangle`. Used by: `test_2d_morphology_imea.h`.
- It vets `MAXCHORDS_MODE`, the double sector's 81 pixels. imea has that length at 5 of its 20 rotations
  and no other twice; wherever the margin moves the raster it stays 81 and unique, which the
  generator checks, so it is exact. The shortest, the median and the longest of imea's longest chords are
  47, 70.5 and 105, all 10 pixels or more from the mode over the same draws, so none of them passes for it.
- `MAXCHORDS_MIN` is compared here as well as on the rectangle, and `MAXCHORDS_MIN_ANG` here only: 47 at 144
  degrees, at one rotation wherever the margin moves the raster, which the generator checks, so both are exact.

## morphology.chord_wide_raster
- `bench_rect130x400_wide_raster` drawn at (2, 2) by `calculate_drawn_roi_shape_values()` at
  `make_shape2d_settings()`. Oracles: none. Used by: `test_2d_morphology_regression.h`.
- A raster 200 or more pixels wide has every `floor(width/100)`-th column read. The bar's is up to about 420
  wide, so its values depend on that step, and the test fails when the step changes. `rel=1e-6` is less than one
  chord a pixel longer makes to `ALLCHORDS_MEAN`.
- The rows are snapshots and claim no correctness. The step is set per rotation, so a wide rotation weighs less
  in `ALLCHORDS_*`, and whether it stays is undecided. imea's values on the bar are printed by
  `oracles/gen_morphology_imea.py`, under `wide raster`; no pin is compared with them.
- `MAXCHORDS_MIN` and `MAXCHORDS_MIN_ANG` have no row here: `morphology.caliper_chord_closed_forms` holds them on
  the same bar.

## morphology.chord_wholeslide
- A whole slide 130 wide and 400 tall, the frame of `bench_rect130x400_wide_raster`, featurised with
  `single_roi=True` at the default `ram_limit`. Oracles: none. Used by:
  `tests/python/test_2d_morphology_regression.py`.
- The rows are snapshots of all 16 chord outputs and claim no correctness. Two open questions are in them: the
  column step of `morphology.chord_wide_raster`, and the whole-slide bounding box, 131 x 401 for this
  frame (#493), which moves the pixel the chords are rotated about. `ALLCHORDS_MEAN` is 180.79382 where the same
  rectangle as a segmented ROI has 180.79503.
- A whole slide over the RAM limit is refused, so there is no out-of-core counterpart.

## morphology.chord_wide_raster_forced_ooc
- `bench_square200_gradient` featurised through the Python API at `ram_limit=0`, which forces the oversized
  branch for any ROI, against the same pair in memory. Oracles: none. Used by:
  `tests/python/test_2d_ooc_invariant.py`.
- Its raster is 200 or more pixels wide at every rotation, so both paths have to read the same columns. All 16
  chord outputs carry `status=invariant` rows.

## morphology.one_pixel_roi_forced_ooc
- `bench_square30_pixel_dark3` featurised through the Python API at `ram_limit=0`, which forces the
  oversized branch for any ROI, so `ChordsFeature::osized_calculate()` runs on the three ROIs in turn
  with one feature instance, against the same pair in memory. Oracles: none. Used by:
  `tests/python/test_2d_ooc_invariant.py`.
- `MAXCHORDS_MAX`, `MAXCHORDS_MEAN`, `ALLCHORDS_MAX` and `ALLCHORDS_MEAN` carry `status=invariant` rows:
  they equal the in-RAM values on every ROI, and are 1 on the one-pixel ROI and 0 on the ROI of
  intensity 0, so a value left over from the ROI before it fails.
- The same test compares the maximum and the mean of the Martin and Nassenstein diameters, which the
  registry does not list at this recipe.

## morphology.caliper_chord_closed_forms
- ROIs drawn as rows of text by `calculate_drawn_roi_shape_values()` (`test_2d_morphology_common.h`),
  at `make_shape2d_settings()`. Oracle: `analytic`. Used by: `test_2d_morphology_analytic.h`.
- `DIAMETER_MIN_ENCLOSING_CIRCLE`: the documentation page's notched ROI, whose smallest circle passes
  through four hull pixels, diameter `sqrt(66970)/19 = 13.6203`, drawn at (1, 1) and again 50000
  pixels from the image origin; a one-pixel-wide line of 21 pixels,
  20; a digital disk of radius 15, 30. The fit adds 1e-4 to each radius, hence `abs=2.5e-4`. A ROI
  of three one-pixel-wide arms to (+600, 0), (-400, +400) and (-500, -500) from one pixel, whose
  tips form an acute triangle, has the tips' circumcircle as its smallest circle; the fit, in double
  precision, gives its diameter plus 2e-4 to 1e-7. In optimised builds the same holds for the arms
  five times as long, a contour of about 15,000 pixels.
- Feret, Martin and Nassenstein MIN/MAX/MEAN/MEDIAN/STDDEV: a 9x9 square, whose hull of pixel centres
  has side a = 8. Turned by theta, the Feret diameter is `a(|cos| + |sin|)` and the Martin and
  Nassenstein diameters are `a / max(|cos|, |sin|)`, over theta = 0, 10, ..., 170. A sample at 180
  would move every mean (Feret 10.160 -> 10.046), so the statistics pin the sweep. The square is
  drawn at (2, 2) and again 50000 pixels out. `rel=1e-6`, the single-precision rotated vertices.
- Feret, Martin and Nassenstein MIN at a right angle: a 9x5 rectangle, hull 8 x 4, whose minima are
  the short side 4 exactly (`MIN_FERET_ANGLE` 90), at (2, 2) and 50000 pixels out.
- Chords: a 3x5 rectangle, whose raster columns are runs of 3 unrotated and of 5 turned by 90
  degrees, so `MAXCHORDS_MIN` is 3 at angle 0; a standing bar 130 wide and 400 tall
  (`bench_rect130x400_wide_raster`), whose shortest
  maximum chord is 130 at 90 degrees (a tilt of 9 degrees lengthens it to 131.6) and whose `MAXCHORDS_MAX`
  lies between its 400 at angle 0 and its diagonal, 420.3 (a sanity bound that tells the maximum from
  the minimum; the `abs=1` of `MAXCHORDS_MAX` is the disks' band); digital disks of radius 10 and 20, whose longest chord
  is `2R` or `2R + 1` at every rotation and whose rotated raster holds every pixel within `R - 1` of
  the centre. The rotated raster itself is checked against its definition, nearest-neighbour point
  sampling, on a square with one-pixel holes at all 20 rotations.

## morphology.fractal_blob512
- The 512x512 mask `tests/data/fractal_blob512_seg.ome.tif`, loaded by
  `calculate_fractal_blob512_feature_values()` (`test_2d_morphology_common.h`) as a single ROI.
  Oracle: `fraclac` (ImageJ FracLac box counting). Used by: `test_2d_morphology_fraclac.h`,
  `tests/python/test_2d_morphology_fraclac.py`.
- Generators: `oracles/fraclac/shiftgrid_boxcount.ijm` (the headless ImageJ macro) and
  `oracles/fraclac/ref_boxcount.py`. `FRACT_DIM_BOXCOUNT` is same-method (1% tolerance);
  `FRACT_DIM_PERIMETER` is cross-method — Nyxus uses a divider walk against FracLac's edge box
  count — so it carries a stated ~3% band, per SPEC 7's "known method divergence" row.

## gldm.ibsi_phantom_2d
- The four IBSI digital-phantom slices (`ibsi_phantom_z1..z4`, `test_data.h`), each featurised on
  its own with `IBSI=true` and `GREYDEPTH=128`, and the per-feature values averaged over the four.
  Oracles: `pyradiomics` (which defines GLDM) and `ibsi` (published consensus). Used by:
  `test_2d_gldm_pyradiomics.h`, `test_2d_gldm_ibsi.h`.
- PyRadiomics reaches this configuration with `binWidth=1` (identity binning on the integer
  phantom, so neither tool discretises), `gldm_a=0`, `distances=[1]` and `force2D` — the alpha=0,
  d=1 coarseness Nyxus computes in IBSI mode. Generator: `oracles/gen_gldm_pyradiomics.py`.
- IBSI publishes these quantities under the **NGLDM** name. A GLDM dependence count is `1 +` the
  number of 8-neighbours sharing the centre's grey level, which is IBSI's `j = k + 1` at alpha=0,
  d=1, so the families line up one for one (`GLDM_SDE` against low-dependence emphasis, `GLDM_LDE`
  against high-dependence emphasis, and so on). The measurement establishing the identity —
  Nyxus GLDM bit-identical to the mirp-vetted `ngldm_2d_mirp_ref_vals` on 13 of 14 — is in
  `audit/gldm_2d_pyradiomics_vetting_report.md`.
- The two oracles are complementary rather than redundant. The IBSI consensus values are quoted to
  three significant figures, so that file asserts at `rel=1e-2` (measured worst case 0.45%, on
  `GLDM_GLN`: 10.2 published against 10.2464 computed). PyRadiomics reproduces Nyxus to **1.6e-16**
  on 13 of the 14, so the PyRadiomics file asserts at `rel=1e-9`: IBSI fixes the definition,
  PyRadiomics fixes the digits. `GLDM_DE` is the exception at `rel=2.5e-3` — `calc_DE()` takes its
  logarithm through the shared float `fast_log10()` approximation, worth a measured 1.3e-3.
- **Outside this recipe:** the production default (`IBSI=false`, MATLAB grey binning at
  `coarse_gray_depth`). There Nyxus re-bins the ROI while PyRadiomics bins at `binWidth=1`, so the
  two build their dependence matrices over different level assignments and disagree by up to 108%
  (`GLDM_SDLGLE`). That config is drift-pinned only, in `test_2d_gldm_regression.h` and
  `tests/python/test_2d_gldm_mechanics.py`.

## gldzm.ibsi_phantom_2d
- The four IBSI digital-phantom slices (`ibsi_phantom_z1..z4`, `test_data.h`), each featurised on
  its own with `IBSI=true` and `GREYDEPTH=128`. Each slice is its own ROI with its own scalar; their
  mean is what the IBSI "2D, averaged" aggregation publishes. Oracles: `ibsi` (published consensus),
  `mirp` and `analytic`. Used by: `test_2d_gldzm_ibsi.h`, `test_2d_gldzm_mirp.h`,
  `test_2d_gldzm_analytic.h`.
- mirp reaches this configuration with `by_slice=True` and `base_discretisation_method="none"` (the
  phantom is already discrete 1..6). GLDZM needs no distance or coarseness parameter — the zone
  distance is a property of the ROI mask, not a setting. Generator: `oracles/gen_gldzm_mirp.py`.
- **Both the per-slice values and their mean are pinned.** A mean is blind to errors in two slices
  that cancel, and on this family that is exactly what happened: the zone-connectivity defect moved
  slice 1 and left slices 2–4 exact.
- `ibsi` and `mirp` are complementary rather than redundant. The IBSI consensus values are quoted to
  three significant figures, so that file asserts at `rel=1e-2` (measured worst case 0.35%, on
  `GLDZM_LDE`: 1.21 published against 1.2142857 computed). mirp reproduces Nyxus to a worst
  **absolute** residual of 1.3e-15 (worst relative 7.0e-16), so the mirp file asserts at SPEC §7's
  exact tier, an absolute 1e-9 band: IBSI fixes the definition, mirp fixes the digits.
- `GLDZM_GLM` and `GLDZM_ZDM` have no IBSI GLDZM counterpart and no mirp column. Oracle: `analytic`,
  their closed form over the matrix, in `test_2d_gldzm_analytic.h` at `abs=1e-9`, slice by slice.
  Generator: `oracles/gen_texture_means_analytic.py`.
  `GLDZM_SDLGLE` and `GLDZM_ZDV` are in the recipe but covered by mirp only — the IBSI file never
  held a published value for either.

## gldzm.mirp_fbn20_negdepth
- `bench_square12_graded` (`test_main_nyxus.h`) at `IBSI=false`, `GREYDEPTH=-20`: the ROI binned into
  20 PyRadiomics-style bins over the ROI's own [min, max], IBSI's fixed bin number
  `floor(20 (x - min) / (max - min)) + 1`. Oracle: `mirp` 2.6.0 with
  `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=20` -- each tool
  discretises for itself, so the binning is part of what is compared, not an input to it. Generator:
  `oracles/gen_gldzm_mirp.py`, with the square from `oracles/square12_graded.py` (`--check`
  re-verifies every pin).
- mirp runs `by_slice=True`. Used by `test_2d_gldzm_negative_greydepth_mirp` in `test_2d_gldzm_mirp.h`,
  at `rel=1e-9` (measured worst residual 6.2e-16).
- **The fixture is what makes the edge visible.** 14 of the square's 144 pixels sit exactly on a bin
  edge at 20 bins (`20 (x - min)` a multiple of the range): 5 at 127, 4 at 154, 5 at 181. The 5 at
  181 are the ones a division by the bin width sends one bin low; PyRadiomics' `histogram`/`digitize`
  and MIRP put all 14 in the bin above their edge.
- **All sixteen features are pinned, but the square is no test of the border distance.** It fills its
  bounding box, so that distance is the distance to the box's edge. `gldzm.mirp_disk15_holed` is the
  recipe for an ROI that does not.

## gldzm.mirp_disk15_holed
- `bench_disk15_holed` (`test_2d_gldzm_common.h`) at `IBSI=true`: a disk with a hole, already discrete at
  levels 1..5, so neither tool bins it. Oracle: `mirp` 2.6.0 with `by_slice=True` and
  `base_discretisation_method="none"`. Generator: `oracles/gen_gldzm_mirp.py`, which reads the disk from the
  test header (`--check` re-verifies every pin).
- Used by `test_2d_gldzm_disk15_holed_mirp` in `test_2d_gldzm_mirp.h`, at `rel=1e-9` (measured worst
  residual 8.4e-16), on all 16 features MIRP has.
- **It vets the distance to the ROI border**, the city-block distance to the nearest pixel outside the
  ROI, where that pixel is a step of the disk's edge or the hole. Two wrong distances fail it: one that
  gives a pixel touching the outside distance 2 moves the ten features that read a distance, and one that
  looks only along the pixel's row and column moves nine of them, all but `GLDZM_ZDE`.

## gldzm.loose_box
- `bench_disk15_holed` at `IBSI=true`, featurized in its tight bounding box and in a box with a background row and
  column past the ROI's last ones, as whole-slide mode's box has.
- Used by `test_2d_gldzm_loose_box_invariant` in `test_2d_gldzm_invariant.h`: all 18 features of
  `GLDZMFeature::featureset` are equal bit for bit. An invariant, no oracle.

## ngldm.ibsi_phantom_2d
- The four IBSI digital-phantom slices (`ibsi_phantom_z1..z4`, `test_data.h`), each featurised on
  its own with `IBSI=true` and `GREYDEPTH=128`, and the per-feature values averaged over the four.
  Oracles: `ibsi` (published consensus), `mirp` and `analytic`. Used by: `test_2d_ngldm_ibsi.h`,
  `test_2d_ngldm_mirp.h`, `test_2d_ngldm_analytic.h`.
- mirp reaches this configuration with `by_slice=True`, `base_discretisation_method="none"` (the
  phantom is already discrete 1..6), `ngldm_distance=1` and `ngldm_difference_level=0` — the
  alpha=0, d=1 coarseness the IBSI NGLDM definition uses. Generator:
  `oracles/gen_ngldm_mirp.py`.
- `ibsi` and `mirp` are complementary rather than redundant. The IBSI consensus values are quoted to
  three significant figures, so that file asserts at `rel=1e-2` (measured worst case 0.45%, on
  `NGLDM_GLNU`: 10.2 published against 10.2464 computed). mirp reproduces Nyxus to **2.9e-16**, so
  the mirp file asserts at `rel=1e-9`: IBSI fixes the definition, mirp fixes the digits.
- `NGLDM_GLM` and `NGLDM_DCM` have no IBSI NGLDM counterpart and no mirp column. Oracle: `analytic`,
  their closed form over the matrix, in `test_2d_ngldm_analytic.h` at `abs=1e-9`, slice by slice.
  Generator: `oracles/gen_texture_means_analytic.py`.

## ngldm.mirp_fbn20_negdepth
- `bench_square12_graded` (`test_main_nyxus.h`) at `IBSI=false`, `GREYDEPTH=-20`: the ROI binned into
  20 PyRadiomics-style bins over the ROI's own [min, max], IBSI's fixed bin number
  `floor(20 (x - min) / (max - min)) + 1`. Oracle: `mirp` 2.6.0 with
  `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=20` -- each tool
  discretises for itself, so the binning is part of what is compared, not an input to it. Generator:
  `oracles/gen_ngldm_mirp.py`, with the square from `oracles/square12_graded.py` (`--check`
  re-verifies every pin).
- mirp runs `by_slice=True`, distance 1, difference level 0. Used by
  `test_2d_ngldm_negative_greydepth_mirp` in `test_2d_ngldm_mirp.h`, at `rel=1e-9` and `rel=1e-6` for
  `NGLDM_DCENT` (measured worst residual 2.1e-16). `NGLDM_DCP` is left out as at the phantom recipe.
- 14 of the square's 144 pixels sit exactly on a bin edge at 20 bins, and the 5 at 181 are the ones a
  division by the bin width sends one bin low. `test_2d_ngldm_zero_greydepth_equals_ibsi_mechanics`
  holds the same fixture to its other sign: at `GREYDEPTH=0` the family reads the raw levels, as IBSI does.

## glszm.ibsi_phantom_2d
- The four IBSI digital-phantom slices (`ibsi_phantom_z1..z4`, `test_data.h`, benchmark
  `ibsi_digital_phantom`), each featurised on its own with `IBSI=true` and `GREYDEPTH=128`, and the
  per-feature values averaged over the four. Oracles: `ibsi` (published consensus) and `mirp`.
  Used by: `test_2d_glszm_ibsi.h`, `test_2d_glszm_mirp.h`. Config matrix: `matrix/glszm.md`.
- mirp reaches this configuration with `by_slice=True` and `base_discretisation_method="none"` (the
  phantom is already discrete 1..6). Generator: `oracles/gen_glszm_mirp.py`.
- Both the four-slice mean and each slice on its own are asserted. The mean is the quantity IBSI
  publishes, but it cannot vet the four values behind it: two slice errors that cancel leave it
  unmoved and a defect confined to one slice reaches it quartered.
- The two oracles are complementary rather than redundant. The IBSI consensus values are quoted to
  three significant figures, so that file asserts at `rel=1e-2` (measured worst case 0.42%, on
  `GLSZM_LAHGLE`: 113 published against 112.5214 computed). mirp agrees with Nyxus to within
  **2.0e-16** relative on fifteen of the sixteen features, a worst **absolute** residual of 7.1e-15,
  so the mirp file asserts those at SPEC §7's exact tier -- an absolute 1e-9 band: IBSI fixes the
  definition, mirp fixes the digits.
- `GLSZM_ZE` is the sixteenth and asserts at `rel=4e-3`. Nyxus computes zone entropy through
  `Nyxus::fast_log10`, a float-precision quadratic approximation of the logarithm, where mirp uses a
  double `log2`; the measured residual is 2.5e-3 per slice and 2.0e-3 on the mean. The band states
  that approximation and nothing else.
- **Outside this recipe:** Nyxus' default mode (`IBSI=false`) weights the grey-level-dependent
  features by raw intensity instead of by the grey-level index, which no reference reproduces --
  `GLSZM_HGLZE` is 16.44 here and 1884.98 there on the same fixture. Those values are drift-pinned
  only, in `test_2d_glszm_regression.h`, and no oracle row claims them.

## glszm.analytic_two_large_zones
- `bench_glszm_2d_two_large_zones` — a 256x512 rectangle built in
  `test_2d_glszm_large_zone_size_emphasis_analytic()`, the top half at intensity 1 and the bottom
  half at 2 — at `IBSI=true` and `GREYDEPTH=0`, so the two levels are read as they are. Oracle:
  `analytic`. Used by `test_2d_glszm_analytic.h`, for `GLSZM_SAE` and `GLSZM_LAE` only. Config
  matrix: `matrix/glszm.md`.
- **What it is for.** Each half is one zone of `L = 65,536` pixels, so the matrix has two cells, both
  in column `L`, and `SAE = 1/L^2`, `LAE = L^2` exactly. `L^2 = 2^32` wraps to 0 in 32 bits, read
  signed or unsigned, so the values are right only if the square of the zone size is taken in
  double.
- The band is `rel=1e-12` rather than SPEC 7's absolute exact tier, because `LAE` is 4.3e9 and an
  absolute 1e-9 is below its last bit.

## glszm.pyradiomics_connectivity_2d
- Four small literal ROIs in `test_2d_glszm_pyradiomics.h`, each featurised with `IBSI=true` and
  `GREYDEPTH=0`. Oracle: `pyradiomics` 3.0.1 at `binWidth=1`, `force2D=True`; every fixture's
  smallest ROI intensity is 1, so PyRadiomics' grey levels are the intensities. Generator:
  `oracles/gen_glszm_pyradiomics.py`, which re-verifies every pin in the header. Config matrix:
  `matrix/glszm.md`.
- **What it is for.** The IBSI phantom has no zone that turns back up or to the left, so it cannot
  tell 8-connectivity from a walk that steps only east, south-east, south and south-west. Three
  fixtures can: `glszm_2d_docs_2x3` (a zone reached by stepping west), `glszm_2d_pyrad_5x5` (the
  PyRadiomics documentation example, 11 zones) and `glszm_2d_hook_6x6` (a zone that turns north-east
  and climbs north). The generator fails unless each has fewer 8-connected zones than forward-walk
  zones. `glszm_2d_apart_3x7` is the negative case: same-level pixels two steps apart, and two
  level-4 columns joined only through a column outside the mask, must stay separate zones.
- Fifteen features at SPEC 7's exact tier (absolute 1e-9), `GLSZM_ZE` at `rel=4e-3` for
  `Nyxus::fast_log10`, as in `glszm.ibsi_phantom_2d`.

## glrlm.ibsi_ng128
- The four IBSI digital-phantom slices (`ibsi_phantom_z1..z4`, `test_data.h`), each featurised on
  its own with `IBSI=true` and `GREYDEPTH=128`, the four in-slice directions averaged, then the four
  slices averaged - the IBSI "2D, averaged" aggregation. Settings bundle:
  `make_2d_glrlm_ibsi_settings()` in `test_2d_glrlm_common.h`. Oracles: `pyradiomics` (20 rows) and
  `ibsi` (12 rows). Used by: `test_2d_glrlm_pyradiomics.h`, `test_2d_glrlm_ibsi.h`,
  `test_2d_glrlm_mirp.h`.
- PyRadiomics reaches this configuration with `binWidth=1` (identity binning on the integer
  phantom, so neither tool discretises), `distances=[1]`, `force2D=True`, `force2Ddimension=0`,
  `weightingNorm=None`, `label=1`. It reports one value per feature over the four in-slice
  directions, which is the Nyxus `*_AVE` aggregation; a base feature keeps the four directions in
  `fvals[0..3]` and is checked as their mean. Generator: `oracles/gen_glrlm_pyradiomics.py`.
- MIRP 2.6.0 reaches it with `by_slice=True` and `base_discretisation_method="none"`. Generator:
  `oracles/gen_glrlm_mirp.py`. It is recorded rather than asserted against: the two tools agree with
  each other, so a second pinned table would be redundancy and not coverage. What it buys is the
  reading of `GLRLM_RE` below - one tool disagreeing with Nyxus could be that tool's convention;
  two agreeing with each other and not with Nyxus is Nyxus' own logarithm.
- The two oracles are complementary. The IBSI consensus values are quoted to three significant
  figures, so `test_2d_glrlm_ibsi.h` asserts at `rel=1e-2`; PyRadiomics reproduces Nyxus to 2.3e-16
  on 15 of the 16, so `test_2d_glrlm_pyradiomics.h` asserts at `rel=1e-9`. IBSI fixes the
  definition, PyRadiomics fixes the digits. Measurements in
  `audit/glrlm_2d_pyradiomics_vetting_report.md` and `audit/glrlm_2d_ibsi_vetting_report.md`.
- `GLRLM_RE` is the exception, at `rel=5e-3`: Nyxus takes run entropy through the shared float
  `Nyxus::fast_log10` approximation where both tools use a double logarithm, worth a measured
  1.1e-3 (2.167200381 against 2.169550798). The band states that approximation and nothing else.
- **Outside this recipe:** the production default (`IBSI=false`, MATLAB grey binning at
  `coarse_gray_depth`), which no reference tool reproduces. Drift-pinned only, in
  `test_2d_glrlm_regression.h`; no oracle row claims it.

## glrlm.analytic_two_long_runs
- `bench_glrlm_2d_two_long_runs` — one row of `2L` pixels, `L = 65,536`, built in
  `test_2d_glrlm_long_run_emphasis_analytic()`, the left half at intensity 1 and the right half at 2 —
  at `make_2d_glrlm_ibsi_settings()` (`IBSI=true`), which keeps the two levels as they are. Oracle:
  `analytic`. Used by `test_2d_glrlm_analytic.h`, for `GLRLM_SRE`, `GLRLM_LRE` and the four
  run-length-and-grey-level emphases in all four directions, and their `_AVE` twins.
- **What it is for.** At 0 degrees the row is two runs of length `L`, one at each level. `L^2 =
  2^32` wraps to 0 in 32 bits, read signed or unsigned, so the values are right only if the
  run-length terms are taken in double. At 45, 90 and 135 degrees every pixel is a run of length
  1, so each `_AVE` has a closed form too, and carries the 0-degree value into the mean.
- The band is `rel=1e-12`, because `LRE` is 4.3e9 and an absolute 1e-9 is below its last bit.

## glrlm.analytic_high_grey_pair
- `bench_glrlm_2d_high_grey_pair` — two adjacent pixels at intensities 1 and `G = 70,000`, built in
  `test_2d_glrlm_high_grey_level_emphasis_analytic()` — at `make_2d_glrlm_ibsi_settings()`
  (`IBSI=true`), which keeps the two levels as they are. Oracle: `analytic`. Used by
  `test_2d_glrlm_analytic.h`, for the six grey-level emphases, in all four directions.
- **What it is for.** Every direction sees two runs of length 1. `G^2 = 4.9e9` is past `UINT_MAX`, so
  the values are right only if the grey level is squared in double.
- The band is `rel=1e-12`, because `HGLRE` is 2.45e9 and an absolute 1e-9 is below its last bit.

## neighbor.scene2d_radius1
- Benchmark `bench_scene7_5roi_enclosed`; config matrix `matrix/neighbor.md`. Assertions at SPEC 7's
  exact tier, an absolute 1e-9 band.
- The `neighborhood2d_scene_labels` fixture (`test_data.h`): five labelled ROIs in one scene, built
  into a `roiData` map with basic-morphology and contour features computed first, then
  `NeighborsFeature::manual_reduce`. `PIXELDISTANCE=1`, `PIXELSIZEUM=1`, `IBSI=false`.
  Oracles: `cellprofiler` and `analytic`. Used by: `test_2d_neighbor_cellprofiler.h`,
  `test_2d_neighbor_analytic.h`.
- **Per ROI, never aggregated.** Each of the five ROIs carries its own value for every feature and
  every one is asserted; there is no scene-level mean to hide behind.
- CellProfiler reaches this configuration with `MeasureObjectNeighbors`, `distance_method=Adjacent`,
  `neighbors_are_objects=True`, on the same label image padded by 3 px so no ROI touches the border
  (CP treats border objects specially). It reproduces Nyxus **exactly** -- residual 0 -- on
  `NUM_NEIGHBORS` and `CLOSEST_NEIGHBOR1_DIST`. Generator: `oracles/gen_neighbor_cellprofiler.py`.
- The `analytic` oracle recomputes the six centroid closed forms in numpy: direction angle
  `degrees(atan2(dy, dx))` mapped into `[0, 360)`, closest/second-closest by centroid distance with
  ties keeping ascending-label push order, `CLOSEST_NEIGHBOR2_*` = 0 when fewer than two neighbours
  lie within the radius, SAMPLE (n-1) standard deviation, and mode as the most frequent
  `round(angle)` bucket with the lowest bucket winning a tie. Agreement 1.4e-14 absolute
  (1.2e-16 relative). Generator: `oracles/gen_neighbor_analytic.py`.
- **Pixel distance is the family's only knob**, and only 1 is measured. `PIXELSIZEUM` is
  set because the shared fixture's morphology and contour passes want it; the neighbour quantities
  are computed from raw pixel coordinates and do not read them. See `matrix/neighbor.md`.
- **Not circular:** the closed forms are evaluated on the neighbour *graph*, and that graph is what
  CellProfiler vets independently. The analytic oracle supplies the arithmetic, CP supplies the
  graph.
- **Two features CP cannot vet, for definitional reasons rather than disagreement.** CP's
  `AngleBetweenNeighbors` is the angle SUBTENDED at an object by two neighbours, not Nyxus' absolute
  direction angle; CP's `SecondClosestDistance` ranges over ANY object, whereas Nyxus reports the
  second-closest neighbour *within the search radius*. Different quantities, so they go to the
  analytic oracle.
- **`PERCENT_TOUCHING` is CP-vetted at this recipe's distance of 1.** Nyxus counts distinct contour
  pixels 8-adjacent to a neighbour's contour over the number of contour pixels; CP counts outline
  pixels a `disk(distance+0.5)`-dilated neighbour overlaps over the perimeter. At distance 1 that disk
  is the 3x3 neighbourhood, the same count, and CP reproduces all five ROIs exactly. At a larger
  distance the two definitions part. Also drift-pinned in `test_2d_neighbor_regression.h`, with its
  construction bounds in `test_2d_neighbor_invariant.h`.

## ngtdm.ibsi_phantom_2d
- The four IBSI digital-phantom slices (`ibsi_phantom_z1..z4`, `test_data.h`), each featurised on
  its own with `IBSI=true` and `GREYDEPTH=128`, and the per-feature values averaged over the four.
  Oracles: `ibsi` (published consensus) and `mirp`, with a `pyradiomics` run corroborating. Used by:
  `test_2d_ngtdm_ibsi.h`, `test_2d_ngtdm_mirp.h`.
- mirp reaches this configuration with `by_slice=True` and `base_discretisation_method="none"` (the
  phantom is already discrete 1..6). PyRadiomics reaches it with `binWidth=1` -- identity binning on
  an integer image -- plus `force2D=True`. Generator: `oracles/gen_ngtdm_mirp.py`. Config matrix:
  `matrix/ngtdm.md`.
- Both the four-slice mean and each slice on its own are asserted. The mean is the quantity IBSI
  publishes, but it cannot vet the four values behind it: two slice errors that cancel leave it
  unmoved and a defect confined to one slice reaches it quartered.
- **No distance parameter, on any side.** NGTDM's neighbourhood is the d=1 8-neighbourhood the IBSI
  definition fixes, and `ngtdm.cpp` never reads `PIXELDISTANCE`. A pixel distance set in an NGTDM
  test looks meaningful and changes nothing, so this recipe does not set one.
- All three references agree: mirp and PyRadiomics to **1.6e-16** of each other, Nyxus to
  **3.6e-15 absolute / 3.2e-16 relative** of both, and the published consensus to within its own
  3-significant-figure rounding (worst 0.41%, on `NGTDM_COARSENESS`). The mirp file therefore asserts
  at SPEC §7's exact tier -- an absolute `1e-9` band -- and the IBSI file at `rel=1e-2`: IBSI fixes
  the definition, mirp fixes the digits.
- **`NGTDMFeature::n_levels` is a static and is not part of this recipe.** In IBSI mode `ngtdm.cpp`
  forces the grey-binning info to 0, so the static is ignored entirely. That immunity is what
  `test_2d_ngtdm_mechanics.h` checks; being a mechanics test it establishes no vetting and no
  registry row cites it.

## ngtdm.default_fbn100
- The same four IBSI digital-phantom slices, through `NGTDMFeature` in Nyxus' **default** mode:
  `IBSI=false`, `GREYDEPTH=128` and `NGTDMFeature::n_levels=100`. The static wins over `GREYDEPTH`
  when the two differ (`ngtdm.cpp:45-50`), so the fixed bin number this recipe is named for is 100,
  assigned by MATLAB binning because the count is positive (`texture_feature.h:101-103`). **No
  oracle** -- pinned Nyxus output as drift guards in `test_2d_ngtdm_regression.h` at `rel=1e-3`.
  Config matrix: `matrix/ngtdm.md`.
- A different config point from `ngtdm.ibsi_phantom_2d` on the same fixture, not a second assertion
  on it. Default mode bins the intensities to a fixed grey count instead of using the phantom's own
  levels, and nothing reproduces that: `NGTDM_CONTRAST` is 0.925 under the IBSI recipe and 4256.76
  here. It is the mode a caller gets without asking for IBSI compliance, which is why it is pinned at
  all.
- The bin count is part of the recipe and is passed explicitly rather than assigned to the static and
  left: at the default `n_levels=0` the same fixture gives `NGTDM_CONTRAST` 8889.93, more than twice
  these pins.


## ngtdm.mirp_edges
- The ROIs of `bench_ngtdm2d_edge_rois` in `test_2d_ngtdm_common.h`: `shape_isolated`, `constant`,
  `single_active_level` and `equal_weighted_levels`. Nyxus runs each in IBSI mode and with
  `IBSI=false, GREYDEPTH=0`, at the ROI's own intensities and raised by 9 -- four runs against one pin.
  Oracle: `mirp` 2.6.0, `by_slice=True`, `base_discretisation_method="none"` at the ROI's own levels
  (pinned); generator `tests/vetting/oracles/gen_ngtdm_mirp.py`, which also runs each ROI raised by 9
  at `fixed_bin_number` with one bin per level and requires the same five values. Used by the five
  `*_edges_mirp` assertions in `test_2d_ngtdm_mirp.h`, at `abs=1e-9`; measured residual 2.2e-16.
- **What it is for.** The edges of the IBSI definitions: `N_g,p` counts only the levels with
  `p_i > 0` (`shape_isolated` holds a level whose only pixel has no neighbour), coarseness `10^6` where
  `sum p_i s_i` is 0, contrast and busyness 0 where `N_g,p = 1`, strength 0 where `sum s_i = 0`, and
  busyness 0 where its denominator is 0 with `N_g,p = 2` (a case IBSI gives no value for; mirp and
  PyRadiomics return 0). With no binning Nyxus numbers the levels from 1 at the ROI's lowest, so
  raising every intensity by 9 changes no value.

## ngtdm.pyradiomics_edges
- The ROIs of `bench_ngtdm2d_edge_rois` with no pixel lacking a neighbour: `shape` (`shape_isolated`
  without its isolated pixel), `constant` and `equal_weighted_levels`, at the Nyxus settings and offsets
  of `ngtdm.mirp_edges`. Oracle: PyRadiomics 3.0.1, `RadiomicsNGTDM` with `binWidth=1`,
  `distances=[1]`, `force2D=True`, at the ROI's own levels and raised by 9; generator
  `tests/vetting/oracles/gen_ngtdm_pyradiomics.py`, which requires the two to agree and fails on a ROI
  holding a pixel with no neighbour. Used by the five `*_edges_pyradiomics` assertions in
  `test_2d_ngtdm_pyradiomics.h`, at `abs=1e-9`; measured residual 2.2e-16.

## glcm3d.pyradiomics_bincount20
- The compat phantom (`compat_int/compat_int_mri.nii` + `compat_seg/compat_seg_liver.nii`) at
  `GREYDEPTH=100`, `IBSI=false`, `GLCM_GREYDEPTH=-20` (negative activates radiomics binCount-based
  binning, i.e. binCount 20), `GLCM_OFFSET=1`, `GLCM_SPARSEINTENS=true`. Oracle: `pyradiomics`
  (`binCount: 20`, `interpolator: sitkBSpline`, `weightingNorm:` empty, `imageType: Original`).
  Used by: `test_3d_glcm_pyradiomics.h`.
- PyRadiomics reports **one value per feature over its whole direction set**, which is the Nyxus
  `*_AVE` aggregation over the 13 3D angles — not a per-angle value. Both the per-angle base feature
  (via `calc_ave`) and the stored `*_AVE` feature are compared against that same golden.
- Six `*_AVE` features are vetted through an identity rather than a golden of their own, because
  PyRadiomics does not report them under their own name: `DIS≡DIFAVE`, `ENERGY≡ASM`,
  `ENTROPY≡JE`, `HOM1≡ID`, `SUMVARIANCE≡CLUTEND`, `VARIANCE≡JVAR`. The identities are asserted at
  1e-6, and the twin carries the oracle claim.

## glcm3d.analytic_default_asymmetric
- `bench_box5x5x3_glcm_asymmetric` and its x-mirror, built in `test_3d_glcm_common.h`, at the
  default binning of `glcm.analytic_default_asymmetric` (`GLCM_GREYDEPTH=64`, MATLAB-style), offset 1,
  all 13 directions, each checked on its own.
- Oracle: `analytic`, the IBSI definitions evaluated in the test on the matrix it counts from the
  fixture. PyRadiomics with `symmetricalGLCM=False` over its 13 directions agrees with the reference's
  13-direction mean to 3e-15 for cluster tendency, shade, prominence and `Imc1`. Used by
  `test_3d_glcm_cluster_and_sum_variance_asymmetric_analytic`,
  `test_3d_glcm_jvar_asymmetric_analytic` and `test_3d_glcm_infomeas1_asymmetric_analytic` at
  `rel=1e-9`, and information correlation 1 at `rel=2e-2` (fast_log10 puts up to 1.4e-2 on it).

## glcm3d.regression_ut_phantom
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at
  `GREYDEPTH=100`, `IBSI=false`, `GLCM_GREYDEPTH=-100` (binCount 100), `GLCM_OFFSET=1`,
  `GLCM_SPARSEINTENS=true`, averaged over the 13 3D angles. **No oracle** — these are Nyxus' own
  values, pinned as drift guards in `test_3d_glcm_regression.h` and regenerated by
  `test_3d_glcm_dump_regression()`.
- PyRadiomics-style binning counts every voxel pair in both orders, so the matrices are symmetric.
- A different binCount from `glcm3d.pyradiomics_bincount20`, so the two benchmarks are not
  comparable to each other by construction.

## glcm3d.regression_asym_box_grey64
- The 5 x 5 x 3 box of `glcm3d.analytic_default_asymmetric` (`test_3d_glcm_common.h`) at the default
  binning, `GLCM_GREYDEPTH=+64` (MATLAB-style, 64 levels), offset 1, all 13 directions. Each ordered
  pair is counted once, so the matrices are asymmetric. The two marginals differ in every direction
  but (0,0,1), whose slice pairs hold the same values;
  `test_3d_glcm_asymmetric_fixture_grey64_mechanics` holds the box to that. **No oracle** - Nyxus'
  own values, pinned as drift guards in `glcm_3d_regression_grey64_ref_vals`
  (`test_3d_glcm_regression.h`, the `*_grey64_regression` cases) and regenerated by
  `test_3d_glcm_grey64_dump_regression()`.
- Every voxel of the box is in the ROI. `glcm3d.analytic_matlab_background` holds the rule for
  background voxels inside a bounding box.

## glcm3d.pyradiomics_volmin_bincount8
- `bench_volmin_3d` (`phantoms/volmin_inten.nii` + `phantoms/volmin_mask.nii`, label 1) and its
  control `bench_volmin_ctrl_3d` (`phantoms/volmin_ctrl_inten.nii`, same mask), through the Python API
  at `coarse_gray_depth=-8`: PyRadiomics-style binning, IBSI's fixed bin number
  `floor(8 (x - min) / (max - min)) + 1` over the ROI's own range. In RAM, and out of core at
  `ram_limit=0` on an OME-TIFF Z-stack holding the same stored intensities. Oracle: `pyradiomics`
  3.0.1 (`binCount: 8`, `label: 1`, `resampledPixelSpacing:` empty, `weightingNorm:` empty,
  `force2D: False`) on the ROI's own intensities. Generator: `oracles/gen_glcm3d_pyradiomics.py`. Used
  by `tests/python/test_3d_glcm_pyradiomics.py::test_3d_glcm_volmin_pyradiomics`.
- **What the fixture separates.** Its ROI holds the volume's lowest intensity, so Nyxus stores those
  voxels as 0, the value the background cells of the ROI's bounding box hold; under this binning they
  are the ROI's bin 1. A family that bins a stored 0 to level 0 reads them as background, or shifts
  every level by one, and misses the table on `bench_volmin_3d` while it still holds on the control,
  whose ROI is stored without a 0. PyRadiomics gives the two the same values, which the generator
  checks on every run.
- PyRadiomics reports one value over its 13 directions, the `*_AVE` aggregation; 18 `*_AVE` features
  are pinned at `rel=1e-9`. The five logarithmic ones (`DIFENTRO`, `INFOMEAS1`, `INFOMEAS2`, `JE`,
  `SUMENTROPY`) carry `fast_log10` and are left out.

## glcm3d.analytic_matlab_background
- `bench_ellipsoid6x40x40_boxbg_3d`, built in `tests/python/test_3d_glcm_analytic.py`, through the
  Python API at the default coarse grey depth, 64: MATLAB-style binning, `floor(64 x / max) + 1`
  capped at 64 over the ROI's maximum. In RAM, and out of core at `ram_limit=0`. Oracle:
  `analytic`, the co-occurrence definition evaluated in numpy inside the test — for each of the 13
  offsets at distance 1 the ordered pairs of ROI voxels counted by their MATLAB levels, then `ASM`
  (`sum p^2`) and `CONTRAST` (`sum (i - j)^2 p`) of each normalised matrix, averaged over the 13. Both
  are invariant under transposition, and MATLAB-style binning keeps the matrix asymmetric on both
  sides. Used by `test_3d_glcm_matlab_background_analytic`: `3GLCM_ASM_AVE` and `3GLCM_CONTRAST_AVE`
  at `rel=1e-9`.
- **What it separates.** MATLAB-style binning sends intensity 0 to level 1, the level the ROI's darkest
  voxels take too, so a binned value cannot say which cells of the bounding box are the ROI's. 3D
  GLCM takes the ROI from its voxel cloud: background cells hold level 0 and pair with nothing. A
  family that reads the background as level 1 counts every ROI-background pair and misses the
  reference on the ellipsoid. `test_3d_glcm_matlab_box_analytic`, on a ROI that fills its bounding
  box, is the negative case that holds either way.
- `test_3d_glcm_matlab_level_on_edge_analytic` runs the ellipsoid with intensities 1 to 196 in place of
  1 to 200. Intensity 147 is then on a level edge, `64 * 147 / 196 = 48`, and is level 49; a level
  computed from the rounded ratio `64 / 196` is 48 and misses the reference.

## glcm3d.mirp_ibsi_3d_average
- `bench_plane9x8_thin`, the literal array `glcm_3d_one_plane_voxels` of `tests/test_3d_glcm_mirp.h`,
  run one plane deep, and three planes deep as the control (the plane, the plane with every level
  moved one up, 6 wrapping to 1, and the plane again), through `run_3d_feature_on_volume()`. Nyxus
  `IBSI=true`, which bins nothing, so the grey levels are the image's own and the matrix is symmetric;
  `GLCM_OFFSET=1`. Oracle: `mirp` 2.6.0, `by_slice=False`, `base_discretisation_method="none"`,
  `glcm_distance=1`, `glcm_spatial_method="3d_average"`, the mask being the non-zero voxels.
  Generator: `oracles/gen_glcm3d_mirp.py`, which reads the array from the header. Used by
  `test_3d_glcm_one_plane_ave_mirp` and `test_3d_glcm_three_plane_ave_mirp`: the 30 `_AVE` codes at
  `rel=1e-9`, the six entropy-based ones at `rel=5e-3` (the fast log2 of the texture entropies).
- **What it separates.** `3d_average` computes every feature per direction and averages the
  directions that have voxel pairs. On one plane the nine directions that leave it have none, so an
  `_AVE` code that also averages their substitute values, at the default substitute 0, reads 4/13 of
  the reference. The three-plane control has pairs in all 13 directions and holds either way. Its
  middle plane is level-shifted because on three identical planes the z direction pairs only equal
  levels, and MIRP then leaves that direction out of inverse variance, where the definition,
  PyRadiomics and Nyxus give it 0. The plain codes are not compared: they hold one value per direction
  and no mean.

## glcm3d.ooc_parity
- Out of core against in memory, no external tool: `run_3d_glcm_both_paths()` in
  `tests/test_3d_glcm_common.h` runs `calculate()` on the voxel cube and `osized_calculate()` on the
  disk-backed voxel cloud of the same ROI, and every value of every direction is compared exactly.
  Two fixtures: the 9 x 9 x 5 CT crop of `glcm.pyradiomics_gap_levels_bincount20` at
  `GLCM_GREYDEPTH=-20`, and `bench_plane9x8_thin` at `IBSI=true`. Used by
  `test_3d_glcm_ooc_gap_levels_invariant` and `test_3d_glcm_ooc_one_plane_invariant`, every 3D GLCM
  code.
- **What it separates.** The out-of-core path builds the 13 matrices over a streamed window of planes
  and its own grey-level list (`vol.levels`, `ooc_row_lut`) before sharing `finalize_angle()` with the
  in-memory path. On the crop the binned levels leave interior bins empty, so a row index and its
  level differ; on the plane nine directions have no pairs. A level list that kept a 0, came out
  unsorted, or a direction count that drifted would show here and nowhere else.

## morphology3d.mirp_ibsi
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at its native
  1×1×1 spacing, through `D3_SurfaceFeature` with `IBSI=true`, `GREYDEPTH=128`, `PIXELSIZEUM=100`.
  Oracle: `mirp` 2.6.0 (`by_slice=False`, `base_feature_families="morphology"`,
  `base_discretisation_method="none"`). Used by: `test_3d_morphology_mirp.h`.
- Morphology is computed from the mask geometry, so no grey-level binning applies on either side —
  `GREYDEPTH` is set only because the shared fixture sets it, and MIRP is told `none` explicitly.
- Covers the five PCA axis features (`morph_pca_*`), `3VOXEL_VOLUME` (`morph_vol_approx`), the
  three mesh features, `3AREA` (`morph_area_mesh`), `3MESH_VOLUME` (`morph_volume`) and
  `3VOLUME_CONVEXHULL` (`morph_volume / morph_vol_dens_conv_hull`), and the five ratios over area
  (mesh) and volume (mesh), `3AREA_2_VOLUME` (`morph_av`), `3COMPACTNESS1` (`morph_comp_1`),
  `3COMPACTNESS2` (`morph_comp_2`), `3SPHERICAL_DISPROPORTION` (`morph_sph_dispr`) and
  `3SPHERICITY` (`morph_sphericity`).
- The mesh features are the same quantities on both sides — each builds the marching-cubes surface of
  the mask at the 0.5 isolevel, takes its area, integrates it and hulls its vertices, and IBSI
  defines the ratios over area (mesh) and volume (mesh) — so they are pinned at `rel=1e-6`, which is
  MIRP's float32 storage of the mesh and nothing else (measured 2.7e-08 on `3VOLUME_CONVEXHULL` up to
  2.4e-07 on `3COMPACTNESS2`; `3AREA` 46739.0225 against `morph_area_mesh` 46739.01953125).
- Not covered, because Nyxus implements no feature for them: the density family (`morph_*_dens_*`),
  `morph_diam`, `morph_integ_int`, `morph_moran_i`, `morph_geary_c`.

## morphology3d.pyradiomics_anisotropic
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at voxel
  spacing (1.3, 0.8, 2.5) in x, y, z, through `D3_SurfaceFeature` with the same settings as
  `morphology3d.mirp_ibsi`; Nyxus is given the spacing as `--aniso*`. Oracle: `pyradiomics` 3.0.1
  `shape.RadiomicsShape(image, mask, label=57)` with SimpleITK 2.3.1, the same spacing set on both
  images, origin 0 and identity direction. Used by: `test_3d_morphology_pyradiomics.h`. Generated and
  re-verified by `tests/vetting/oracles/gen_morphology3d_pyradiomics.py`.
- Covers what the spacing must reach: `3AREA` (`SurfaceArea`), `3MESH_VOLUME` (`MeshVolume`),
  `3AREA_2_VOLUME` (`SurfaceVolumeRatio`), `3SPHERICITY` (`Sphericity`), the three axis lengths
  (`Major/Minor/LeastAxisLength`) and their ratios `3ELONGATION`, `3FLATNESS`. The spacing is unequal on
  every axis, so an axis length or ratio that took one axis's spacing from another misses its pin;
  `3MESH_VOLUME` depends on the product sx*sy*sz alone, while `3AREA` scales each facet's edges by
  the spacing along x, y and z, so it also catches two axes' spacings swapped.
- The axis lengths are 4*sqrt of the covariance eigenvalues of the physical voxel coordinates.
  pyradiomics normalizes that covariance by the voxel count N, Nyxus (as MIRP) by N-1, so the test
  compares Nyxus with the pyradiomics pins times sqrt(N/(N-1)), N = 274432. That is Nyxus'
  normalization, not a tolerance; the ratios cancel it. All nine at `rel=1e-9`.
- `3COMPACTNESS1`, `3COMPACTNESS2` and `3SPHERICAL_DISPROPORTION` are not covered here: pyradiomics
  3.0.1 has them only as deprecated features. `morphology3d.mirp_ibsi` and
  `morphology3d.analytic_lattice_solids` cover them.

## morphology3d.matlab_regionprops3
- The same segmented phantom and Nyxus settings as `morphology3d.mirp_ibsi`. MATLAB Image Processing
  Toolbox reads `ut_mask57.nii`, selects label 57, and calls
  `regionprops3(mask == 57, 'Volume', 'ConvexVolume')` at native 1×1×1 spacing.
- `Volume` verifies `3VOXEL_VOLUME`; `ConvexVolume` verifies `3VOLUME_CONVEXHULL`. Pinned with
  MATLAB R2026a. `regionprops3` carries no mesh volume, so it cannot judge `3MESH_VOLUME`; that
  feature is covered by `morphology3d.mirp_ibsi` and `morphology3d.analytic_lattice_solids`.
- `ConvexVolume` is the number of voxels in `regionprops3`'s `ConvexImage`, the hull rasterised back
  onto the lattice, where Nyxus integrates the hull of the mesh vertices: a different convention for
  the same body, measured 0.174% apart (497824 against 496958.33).
- Used by: `test_3d_morphology_matlab.h`. Generator:
  `oracles/gen_morphology3d_matlab.m`. Bands: 0% (exact) for voxel volume, shared with the MIRP row,
  since both count the same 274432 voxels; 0.5% for the hull on a measured 0.174%.

## morphology3d.covmatrix_numpy
- Ten fixed voxel coordinates (`morphology_3d_covmatrix_cloud`, `test_3d_morphology_mechanics.h`),
  no image and no feature: the sample covariance matrix and its eigenvalues, i.e. the arithmetic the
  PCA shape features are built on. Reference: `numpy` 2.4.6 (`cov(..., ddof=1)`, `linalg.eigvalsh`) —
  **not an oracle**: `numpy` is not a SPEC §4 oracle token and a mechanics assertion establishes no
  vetting. Used by: `test_3d_morphology_mechanics.h`.
  Generator: `oracles/gen_morphology3d_covmatrix_numpy.py`.
- `Nyxus::calc_covariance` normalises by n-1, which is what both numpy `ddof=1` and MATLAB `cov`
  compute, so the two sides are the same quantity; measured agreement is exact and the pins are
  asserted at rel=1e-9.
- These goldens were MATLAB `cov`/`eig` output quoted to five significant figures. They establish no
  vetting for any registry row (mechanics, SPEC 2); the features that consume them are vetted under
  `morphology3d.mirp_ibsi`.

## morphology3d.analytic_lattice_solids
- Voxel clouds built in `test_3d_morphology_analytic.h`, run through `D3_SurfaceFeature::calculate`
  the way the phantom fixtures are (`calculate_3d_morphology_on_cloud`): a single voxel and seven
  solid boxes for both volume features; four boxes, three octahedra and two rhombic prisms for the
  hull; the single voxel and six more boxes on three voxel grids, 1×1×1, 1.3×0.8×2.5 and 0.5×2×1, for
  `3AREA` and the five ratios; five boxes on two grids and a ragged ROI for `3VOXEL_VOLUME`; seven
  boxes on the three grids for the axis lengths, `3ELONGATION` and `3FLATNESS` in whole-volume mode;
  a one-slice slab; and a box with zero intensities. No image is read and no external tool runs.
  Oracle: `analytic`. Used by: `test_3d_morphology_analytic.h`. Every golden is exact and pinned at
  `rel=1e-12`, and `3VOXEL_VOLUME`, an integer count times the spacing, at exact equality.
- A lone voxel's 0.5-isolevel surface is the octahedron with vertices half a lattice step out, so its
  volume is exactly 1/6. A solid w × h × d box comes out bevelled, and its volume is an exact function
  of w, h and d: whd − (w+h+d−3)/2 − 5/6. Both are convex, so each is also its own hull.
- The bevelled box's area is a sum over its faces, edge bevels and corner facets: with spacing
  (sx, sy, sz), 2[(h−1)(d−1)·sy·sz + (w−1)(d−1)·sx·sz + (w−1)(h−1)·sx·sy]
  + 2[(w−1)·sx·√(sy²+sz²) + (h−1)·sy·√(sx²+sz²) + (d−1)·sz·√(sx²+sy²)]
  + √(sx²sy² + sy²sz² + sx²sz²); on unit voxels 2(wh+hd+wd) − 2(w+h+d−3)(2−√2) − (6−√3). The lone
  voxel's octahedron is the 1×1×1 box, of area √3 on unit voxels. Each ratio is checked against
  IBSI's definition over that area and the box's mesh volume times sx·sy·sz. The grids are unequal on
  every axis, so a spacing applied to the wrong axis misses the area, and a voxel-counting volume in
  a ratio misses that ratio.
- The box formulas are also what `D3_SurfaceFeature`'s whole-volume (`SINGLEROI`) branch computes in
  place of meshing every voxel, for the area, both volumes and the ratios. Each box test runs twice,
  once per `SINGLEROI` setting, against the same closed form, so the shortcut is held to the values
  the general path produces.
- `3VOXEL_VOLUME` is IBSI's volume (voxel counting), the voxel count times sx·sy·sz, held to exact
  equality on both `SINGLEROI` settings.
- The voxel centres of a solid box are a full lattice, so their sample covariance is diagonal:
  N/(N−1)·s²(L²−1)/12 along an axis of L voxels of spacing s. The whole-volume branch's axis lengths
  (4·√ of its eigenvalues), `3ELONGATION` and `3FLATNESS` are held to that closed form and to the
  general path's values for the same box, at `rel=1e-12`; a one-voxel-thick box gives a zero least
  axis on both. A single voxel has no sample covariance and is held to the general path's value.
- `3VOLUME_CONVEXHULL` is the volume of the convex hull of the mesh vertices, each an in-ROI voxel
  moved half a step towards an out-of-ROI neighbour. The octahedron |x|+|y|+|z| ≤ R therefore gives
  4/3·(R + ½)³, and the rhombic prism |x|+|y| ≤ R, |z| ≤ H a prism of rhombus radius R + ½ and height
  2H capped by two frusta of height ½ narrowing to radius R. They sit hundreds of voxels from the
  origin. scipy's qhull over the same vertices reproduces every golden to 5e-16.
- A one-slice ROI still has a surface with thickness, so its hull is the bevelled slab. The mask alone
  decides the surface: a box with all voxels at 0, or two faces at 0, gives the uniform box's values.
- Out of scope: ROIs whose surface has ambiguous faces (two diagonal corners inside, the 120 table
  entries that depart from the classic triangulation). None of these solids, and no surface cell of the
  phantom, has one, so no value assertion reaches them; their closure is
  checked in `test_3d_morphology_mechanics.h`.

## morphology3d.quick_hull_scipy
- Lattice ellipsoids built in `test_3d_morphology_mechanics.h` (`morphology_3d_quick_hull_ellipsoids`),
  each hulled at six placements from the origin out to 2e4 by `quick_hull` directly, with the `eps`
  `D3_SurfaceFeature::convex_hull_volume` uses; plus a plane and a line whose affine basis must stop
  short.
  No image and no feature. Reference: `scipy` 1.10.1 `spatial.ConvexHull` (qhull) — **not an
  oracle**: `scipy` is not a SPEC §4 oracle token and a mechanics assertion establishes no vetting.
  Used by: `test_3d_morphology_mechanics.h`. Generator: `oracles/gen_morphology3d_quick_hull_scipy.py`.
- A hull of lattice points has a volume that is a multiple of 1/6; each pin is that multiple, and the
  generator confirms qhull lands on it. The assertions also require every facet to have non-zero area
  and no point to lie more than `eps` outside any facet.

## morphology3d.regression_ut_phantom
- The same phantom and settings, **no oracle** — pinned Nyxus output as drift guards in
  `test_3d_morphology_regression.h`.
- `3AREA`, its five ratios, `3VOXEL_VOLUME` and `3VOLUME_CONVEXHULL` are pinned here as snapshots
  beside their oracle rows; a snapshot and an oracle row are distinct claims under SPEC 3.
## glrlm3d.pyradiomics_bincount20
- The compat phantom (`compat_int/compat_int_mri.nii` + `compat_seg/compat_seg_liver.nii`, label 1)
  at `GREYDEPTH=100`, `IBSI=false`, `GLRLM_GREYDEPTH=-20` (negative activates radiomics
  binCount-based binning, i.e. binCount 20). Oracle: `pyradiomics` (`binCount: 20`,
  `interpolator: sitkBSpline`, `weightingNorm:` empty, `imageType: Original`). Used by:
  `test_3d_glrlm_pyradiomics.h`, `tests/python/test_nyxus.py::test_3d_glrlm_compatibility`.
- PyRadiomics reports **one value per feature over its whole direction set**, which is the Nyxus
  `*_AVE` aggregation over the 13 3D angles — not a per-angle value. Both the per-angle base feature
  (via `calc_ave`) and the stored `*_AVE` feature are compared against that same golden.
- All 16 features of the family have a PyRadiomics counterpart, so none is vetted by identity.
  Nyxus reproduces 15 of them to double precision; `3GLRLM_RE`, the family's only sum over
  logarithms, lands 3.9e-4 away through `fast_log10` and is held to `rel=5e-3`.

## glrlm3d.regression_ut_phantom
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at
  `GREYDEPTH=100`, `IBSI=false`, `GLRLM_GREYDEPTH=-20` (binCount 20), averaged over the 13 3D
  angles. **No oracle** — these are Nyxus' own values, pinned as drift guards in
  `test_3d_glrlm_regression.h` and regenerated by `test_3d_glrlm_dump_regression()`.
- Same grey binning as `glrlm3d.pyradiomics_bincount20`, on a different fixture. The positive
  `GLRLM_GREYDEPTH` profile of the same phantom is `glrlm3d.regression_ut_phantom_grey64` below.

## glrlm3d.regression_ut_phantom_grey64
- The same segmented phantom and Nyxus settings as `glrlm3d.regression_ut_phantom` except
  `GLRLM_GREYDEPTH=+64` — positive, so `bin_roi_3d` (`3d_ooc_volume.h`) bins through
  `matlab_grey_binning`'s fixed 64-level count rather than a bin count derived from the ROI's own
  min/max. **No oracle** — Nyxus' own values, pinned as drift guards in
  `test_3d_glrlm_regression.h` and regenerated by `test_3d_glrlm_dump_regression()`.
- Covers all 32 features: the 13 angled values of each base feature and the mean its `*_AVE` twin
  stores. Pinning only the means would be a guard nothing could trip from one direction, since two
  per-angle errors of opposite sign leave the mean where it was.
- It is the one benchmark in the family at a positive grey depth. `3GLRLM_RP` divides by the ROI's
  voxel count, so it stays inside [0,1] here: the 13 angles top out at 0.8922 and `3GLRLM_RP_AVE`
  is 0.8423. `TEST_3D_GLRLM_BOUNDED_FEATURES_INVARIANT` holds the bound at `GLRLM_GREYDEPTH=+64`
  among its depths.
- Takes over the pins the family's retired coverage sweep held at this recipe. Its values are not
  comparable to `glrlm3d.regression_ut_phantom` — the two bin the same voxels differently by
  construction.

## glrlm3d.ooc_parity
- Out of core against in RAM, no external tool: `Nyxus3D(["*3D_GLRLM*"])` featurizes
  `bench_ooc_volume8x90x90` once at `ram_limit=1000`, through `calculate()` on the voxel cube, and
  once at `ram_limit=1` (MB), below the ROI's footprint, through `osized_calculate()`. Everything else
  is at its default, so `coarse_gray_depth` is 64. Every column of the family is compared, thirteen per
  angled feature, one for each direction, and one per `*_AVE` mean. The bound is within 1e-6 of the
  larger of the two values, or of 1 when both are smaller. Used by `test_3d_glrlm_ooc_matches_in_ram_invariant` in `tests/python/test_3d_ooc_invariant.py`.
- **What it separates.** Out of core the in-plane runs are read plane by plane and the runs that cross
  planes are carried over a window of two planes, so a run cut or counted twice at a plane boundary
  shows here. The mask fills the volume, so the recipe says nothing about background inside the ROI's
  bounding box; `test_ooc_3d_partial_mask_matches_in_ram_mechanics` covers that.

## gldm3d.ooc_parity
- Out of core against in RAM, no external tool: `Nyxus3D(["*3D_GLDM*"])` featurizes
  `bench_ooc_volume8x90x90` once at `ram_limit=1000`, through `calculate()`, and once at
  `ram_limit=1` (MB), below the ROI's footprint, through `osized_calculate()`. Everything else is at
  its default. Every column of the family is compared, within 1e-6 of the larger of the two values,
  or of 1 when both are smaller. Used by `test_3d_gldm_ooc_matches_in_ram_invariant` in
  `tests/python/test_3d_ooc_invariant.py`.

## gldzm3d.ooc_parity
- Out of core against in RAM, no external tool: `Nyxus3D(["*3D_GLDZM*"])` featurizes
  `bench_ooc_volume8x90x90` once at `ram_limit=1000`, through `calculate()`, and once at
  `ram_limit=1` (MB), below the ROI's footprint, through `osized_calculate()`. Everything else is at
  its default. Every column of the family is compared, within 1e-6 of the larger of the two values,
  or of 1 when both are smaller. Used by `test_3d_gldzm_ooc_matches_in_ram_invariant` in
  `tests/python/test_3d_ooc_invariant.py`.

## glszm3d.ooc_parity
- Out of core against in RAM, no external tool: `Nyxus3D(["*3D_GLSZM*"])` featurizes
  `bench_ooc_volume8x90x90` once at `ram_limit=1000`, through `calculate()`, and once at
  `ram_limit=1` (MB), below the ROI's footprint, through `osized_calculate()`. Everything else is at
  its default. Every column of the family is compared, within 1e-6 of the larger of the two values,
  or of 1 when both are smaller. Used by `test_3d_glszm_ooc_matches_in_ram_invariant` in
  `tests/python/test_3d_ooc_invariant.py`.

## ngldm3d.ooc_parity
- Out of core against in RAM, no external tool: `Nyxus3D(["*3D_NGLDM*"])` featurizes
  `bench_ooc_volume8x90x90` once at `ram_limit=1000`, through `calculate()`, and once at
  `ram_limit=1` (MB), below the ROI's footprint, through `osized_calculate()`. Everything else is at
  its default. Every column of the family is compared, within 1e-6 of the larger of the two values,
  or of 1 when both are smaller. Used by `test_3d_ngldm_ooc_matches_in_ram_invariant` in
  `tests/python/test_3d_ooc_invariant.py`.

## ngtdm3d.ooc_parity
- Out of core against in RAM, no external tool: `Nyxus3D(["*3D_NGTDM*"])` featurizes
  `bench_ooc_volume8x90x90` once at `ram_limit=1000`, through `calculate()`, and once at
  `ram_limit=1` (MB), below the ROI's footprint, through `osized_calculate()`. Everything else is at
  its default. Every column of the family is compared, within 1e-6 of the larger of the two values,
  or of 1 when both are smaller. Used by `test_3d_ngtdm_ooc_matches_in_ram_invariant` in
  `tests/python/test_3d_ooc_invariant.py`.

## glrlm3d.analytic_two_long_runs
- `bench_glrlm_3d_two_long_runs` — a `2L x 1 x 1` line of voxels, `L = 65,536`, built in
  `test_3d_glrlm_long_run_emphasis_analytic()`, the first half at intensity 1 and the second at 2 —
  at `GREYDEPTH=64`, `IBSI=false` and `GLRLM_GREYDEPTH=0`, so the two levels are read as they are.
  Oracle: `analytic`. Used by `test_3d_glrlm_analytic.h`, for `3GLRLM_SRE`, `3GLRLM_LRE` and the four
  run-length-and-grey-level emphases in all 13 directions, and their `_AVE` twins. Direction slot 12
  (`{dz=0, dy=0, dx=1}`) runs along the line.
- **What it is for.** Along the line the volume is two runs of length `L`, one at each level. `L^2 =
  2^32` wraps to 0 in 32 bits, read signed or unsigned, so the values are right only if the
  run-length terms are taken in double. The other 12 directions leave the line, so every voxel is
  a run of length 1, and each `_AVE` has a closed form that carries the along-the-line value.
- The band is `rel=1e-12`, because `LRE` is 4.3e9 and an absolute 1e-9 is below its last bit.

## glrlm3d.analytic_high_grey_pair
- `bench_glrlm_3d_high_grey_pair` — two adjacent voxels at intensities 1 and `G = 70,000`, built in
  `test_3d_glrlm_high_grey_level_emphasis_analytic()` — at the same settings as
  `glrlm3d.analytic_two_long_runs`. Oracle: `analytic`. Used by `test_3d_glrlm_analytic.h`, for the
  six grey-level emphases, in all 13 directions.
- **What it is for.** Every direction sees two runs of length 1. `G^2 = 4.9e9` is past `UINT_MAX`, so
  the values are right only if the grey level is squared in double. `3GLRLM_HGLRE` converts the level to double
  before squaring it in every version of the code, so for it the fixture pins the value without telling
  a 32-bit square from a double one.
- The band is `rel=1e-12`, because `HGLRE` is 2.45e9 and an absolute 1e-9 is below its last bit.

## glrlm3d.pyradiomics_volmin_bincount8
- `bench_volmin_3d` (`phantoms/volmin_inten.nii` + `phantoms/volmin_mask.nii`, label 1) and its
  control `bench_volmin_ctrl_3d` (`phantoms/volmin_ctrl_inten.nii`, same mask), through the Python API
  at `coarse_gray_depth=-8`: PyRadiomics-style binning, IBSI's fixed bin number
  `floor(8 (x - min) / (max - min)) + 1` over the ROI's own range. In RAM, and out of core at
  `ram_limit=0` on an OME-TIFF Z-stack holding the same stored intensities. Oracle: `pyradiomics`
  3.0.1 (`binCount: 8`, `label: 1`, `resampledPixelSpacing:` empty, `weightingNorm:` empty,
  `force2D: False`) on the ROI's own intensities. Generator: `oracles/gen_glrlm3d_pyradiomics.py`.
  Used by `tests/python/test_3d_glrlm_pyradiomics.py::test_3d_glrlm_volmin_pyradiomics`.
- **What the fixture separates.** Its ROI holds the volume's lowest intensity, so Nyxus stores those
  voxels as 0, the value the background cells of the ROI's bounding box hold; under this binning they
  are the ROI's bin 1. A family that bins a stored 0 to level 0 reads them as background, or shifts
  every level by one, and misses the table on `bench_volmin_3d` while it still holds on the control,
  whose ROI is stored without a 0. PyRadiomics gives the two the same values, which the generator
  checks on every run.
- PyRadiomics reports one value over its 13 directions, the `*_AVE` aggregation; 15 `*_AVE` features
  are pinned at `rel=1e-9`. `3GLRLM_RE_AVE`, the family's only sum over logarithms, carries
  `fast_log10` and is left out.

## ngldm3d.regression_ut_phantom
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at
  `GREYDEPTH=64`, `IBSI=false`. **No oracle** — pinned Nyxus output as drift guards in
  `test_3d_ngldm_regression.h`, regenerated by `test_3d_ngldm_dump_regression()`.
- **Only `3NGLDM_DCP` is snapshotted here**, not the family's nineteen: it is the one no reference can
  judge. The other 18 are `vetted`, 16 against MIRP and the two means against their closed form, at
  `ngldm3d.mirp_samelevels` and `ngldm3d.mirp_ibsi_rawlevels` below, on this same fixture and config,
  so a snapshot of them here would pin the same Nyxus run to a second literal and add no path
  or config coverage. The band is `rel=1e-9`, tighter than the oracles', because a snapshot of this
  build's own output need not survive another platform's float. See
  `audit/ngldm_3d_mirp_vetting_report.md`.

## ngldm3d.mirp_fbn64
- The same phantom through MIRP 2.6.0: `by_slice=False`,
  `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=64`, distance 1,
  difference level (alpha) 0 — the IBSI NGLDM coarseness. Generator: `oracles/gen_ngldm3d_mirp.py`.
- **Not config-matched, and referenced rather than asserted against.** MIRP spreads the ROI over
  levels 1-64; Nyxus bins it over `[0, ROI max]` of a volume shifted to a zero minimum and lands on
  levels 21-64. The comparison therefore measures the level ladder. `3NGLDM_GLM` and `3NGLDM_DCM`
  have no MIRP counterpart at all.

## ngldm3d.mirp_samelevels
- The same phantom and tool with `base_discretisation_method="none"`, MIRP handed the grey levels
  Nyxus' `GREYDEPTH=64` binning produces (`by_slice=False`, distance 1, alpha 0 as above). Both sides
  then compute the NGLDM over identical levels. Generator: `oracles/gen_ngldm3d_mirp.py`, which
  reproduces the Nyxus binning in `nyxus_grey_levels()`.
- **Config-matched, and where the family's oracle rows sit.** 16 features are `vetted` here in
  `test_3d_ngldm_mirp.h` at `rel=1e-3` (SPEC 7 same-definition tier; worst measured residual
  8.7e-16). Scope, per SPEC 4: the levels are reproduced from Nyxus' binning rather than measured out
  of Nyxus, so these assertions establish the NGLD matrix and the feature formulas over a given
  discretisation, not the discretisation itself. `3NGLDM_DCP` is excluded as a non-discriminating
  agreement.
- MIRP does not compute `3NGLDM_GLM` and `3NGLDM_DCM`. Their oracle here is `analytic`: the closed form
  over the same matrix, in `test_3d_ngldm_analytic.h` at `abs=1e-9`, with the same scope. Generator:
  `oracles/gen_texture_means_analytic.py`.

## ngldm3d.mirp_ibsi_rawlevels
- The same phantom and tool at the family's **second config point**: Nyxus `IBSI=true`, which reaches
  `to_grayscale` as `disable_binning` and so does not bin at all — the raw loader-shifted intensity is
  the grey level, 2001 distinct of them on this fixture. MIRP runs
  `base_discretisation_method="none"` over the same raw values (`by_slice=False`, distance 1,
  alpha 0). Generator: `oracles/gen_ngldm3d_mirp.py`.
- **Config-matched by construction and asserted.** 16 features are `vetted` here in
  `test_3d_ngldm_mirp.h` at `rel=1e-3` (worst measured residual 7.54e-15). Unlike
  `ngldm3d.mirp_samelevels` there is no binning step reproduced in numpy for MIRP, because there is
  no binning — so these rows carry no narrowed scope.
- **A weak discriminator, measured:** 83.46% of ROI voxels have no matching neighbour at raw
  resolution and the maximum dependence reached is 17 of a possible 26. Asserted regardless, because
  SPEC §5.1 maps a VALID cell to an oracle assertion and this point exercises the neighbourhood and
  the ROI masking on a 2001-wide ladder rather than a 44-wide one. `3NGLDM_DCP` is excluded here for
  the same reason as at the other recipes: MIRP returns `ngl_dc_perc` = 1.0 at this config too.
- `3NGLDM_GLM` and `3NGLDM_DCM` are `vetted` here against their closed form, in
  `test_3d_ngldm_analytic.h` at `abs=1e-9`, by the same generator as at `ngldm3d.mirp_samelevels`.

## ngldm3d.mirp_fbn20_negdepth
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at `IBSI=false`,
  `GREYDEPTH=-20`: the ROI binned into
  20 PyRadiomics-style bins over the ROI's own [min, max], IBSI's fixed bin number
  `floor(20 (x - min) / (max - min)) + 1`. Oracle: `mirp` 2.6.0 with
  `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=20` -- each tool
  discretises for itself, so the binning is part of what is compared, not an input to it. Generator:
  `oracles/gen_ngldm3d_mirp.py` (`--check` re-verifies every pin).
- MIRP runs `by_slice=False`, distance 1, alpha 0, on the integer levels Nyxus loads the float phantom
  as (`nyxus_raw_levels()`: the loader's shift, not a binning step). Used by
  `test_3d_ngldm_negative_greydepth_mirp` in `test_3d_ngldm_mirp.h`, at `rel=1e-9` and `rel=1e-6` for
  `3NGLDM_DCENT` (measured worst residual 5.1e-16).
- **The config point where the binning itself is compared.** `ngldm3d.mirp_samelevels` hands MIRP the
  levels Nyxus bins to and so judges nothing of the binning; here MIRP bins for itself.
  `test_3d_ngldm_zero_greydepth_equals_ibsi_mechanics` holds the family to the other sign: at
  `GREYDEPTH=0` it reads the raw levels, as `ngldm3d.mirp_ibsi_rawlevels` does.

## ngldm3d.mirp_volmin_fbn8
- `bench_volmin_3d` (`phantoms/volmin_inten.nii` + `phantoms/volmin_mask.nii`, label 1) and its
  control `bench_volmin_ctrl_3d` (`phantoms/volmin_ctrl_inten.nii`, same mask), through the Python API
  at `coarse_gray_depth=-8`: IBSI's fixed bin number `floor(8 (x - min) / (max - min)) + 1` over the
  ROI's own range. In RAM, and out of core at `ram_limit=0` on an OME-TIFF Z-stack holding the same
  stored intensities. Oracle: `mirp` 2.6.0 with `by_slice=False`, distance 1, alpha 0,
  `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=8`, on the ROI's own
  intensities (`volmin_phantom.build()`) — each tool discretises for itself. Generator:
  `oracles/gen_ngldm3d_mirp.py` (`--check` re-verifies every pin). Used by
  `tests/python/test_3d_ngldm_mirp.py::test_3d_ngldm_volmin_mirp`, at `rel=1e-9`.
- **What the fixture separates.** Its ROI holds the volume's lowest intensity, so Nyxus stores those
  voxels as 0, the value the background cells of the ROI's bounding box hold; under this binning they
  are the ROI's bin 1 (`ngldm_roi_grey_level`). A family that bins a stored 0 to level 0 and then
  lifts every level by one, or drops those voxels, misses the table on `bench_volmin_3d` while it
  still holds on the control, whose ROI is stored without a 0. MIRP gives the two the same values,
  which the generator checks on every run.
- 16 features are pinned; `3NGLDM_DCP` is left out as at the family's other MIRP recipes.

## ngldm3d.mirp_volmin_level_zero_depth8
- `bench_volmin_3d` through the Python API at `coarse_gray_depth=8`, in RAM and out of core as at
  `ngldm3d.mirp_volmin_fbn8`. Nyxus stores the ROI's intensities as 0-400, and NGLDM's own positive
  scheme, `floor(8 x / ROI max)`, puts 55 of its 560 voxels, those at 0 and 25, at grey level 0. Oracle:
  `mirp` 2.6.0 with `base_discretisation_method="none"`, `by_slice=False`, distance 1, alpha 0, on the
  levels Nyxus bins to and on the ROI without its level-0 voxels. Generator:
  `oracles/gen_ngldm3d_mirp.py` (`--check` re-verifies every pin).
- **Three features**, `3NGLDM_LGLCE`, `3NGLDM_LDLGLE` and `3NGLDM_HDLGLE`, the ones that divide by the
  squared grey level and so are means over the voxels of nonzero level; `ngldm.mirp_level_zero_depth4`
  has why MIRP's ROI is the one without the others.
- `3NGLDM_GLM` and `3NGLDM_DCM`, means over every ROI voxel, are asserted here against their closed form
  in `tests/python/test_3d_ngldm_analytic.py`, at `abs=1e-9`. Generator:
  `oracles/gen_texture_means_analytic.py`.
- Used by `test_3d_ngldm_level_zero_depth8_mirp` in `tests/python/test_3d_ngldm_mirp.py`, at `rel=1e-9`.
  **Scope (SPEC 4):** the matrix and the formulas given the levels, not the binning.

## ngldm3d.mirp_volmin_level_zero_raw
- As `ngldm3d.mirp_volmin_level_zero_depth8`, at `coarse_gray_depth=0`: the raw levels, where the 31 ROI
  voxels at the volume's lowest intensity are stored as 0 and so have grey level 0.
- Used by `test_3d_ngldm_level_zero_raw_mirp` in `tests/python/test_3d_ngldm_mirp.py`, at `rel=1e-9`.

## gldzm3d.mirp_compat_phantom
- The GLDZM compatibility phantom (`compat_int/compat_int_gldzm_3d.nii` +
  `compat_seg/compat_seg_gldzm_3d.nii`, label 57) at `IBSI=true`, which switches the family's
  binning off, so the phantom's voxel values 1..8 are the grey levels. Oracle: `mirp` 2.6.0
  (`by_slice=False`, `base_discretisation_method="none"`). Generator: `oracles/gen_gldzm3d_mirp.py`.
  Used by `test_3d_gldzm_mirp.h` and `test_3d_gldzm_analytic.h`.
- **Neither side discretises, so the two grey-level scales cannot disagree.** That is the whole
  reason this recipe exists rather than one on `bench_ut57_3d`: a `fixed_bin_number` comparison on a
  CT-like fixture measures the discretisation gap and not the GLDZM (`gldzm3d.mirp_fbn64` below).
- The phantom is constructed so that each of the family's three definition choices is separated -
  the ROI mask, 26-connectivity and the city-block distance transform. `benchmarks.md` and
  `audit/gldzm_3d_mirp_vetting_report.md` carry the construction and the negative controls.
- MIRP emits no `dzm_gl_mean` / `dzm_zd_mean` column and IBSI defines neither, so the oracle for
  `3GLDZM_GLM` and `3GLDZM_ZDM` here is `analytic`: their closed form over the same matrix, in
  `test_3d_gldzm_analytic.h` at `abs=1e-9`. Generator: `oracles/gen_texture_means_analytic.py`.

## gldzm3d.mirp_compat_phantom_radiomics
- The same GLDZM compatibility phantom as the recipe above, at the family's **radiomics** binning
  point: `GREYDEPTH=-8`, `IBSI=false`. Oracle: `mirp` 2.6.0 (`by_slice=False`,
  `base_discretisation_method="none"`). Generator: `oracles/gen_gldzm3d_mirp.py`. Used by
  `test_3d_gldzm_mirp.h` and `test_3d_gldzm_analytic.h`.
- **At this bin count the scheme is the identity on the fixture's levels.** IBSI's fixed bin number
  (`TextureFeature::fixed_bin_number`) maps 1..8 over a bin width of 7/8 back onto 1..8, the top level clipping
  into the last bin, so the point computes the GLDZM of the same grey levels the no-binning recipe
  does and MIRP's goldens for it apply unchanged.
- **Asserted feature by feature against the tool at these settings**, not inferred from the
  no-binning recipe: a config cell earns its rows from a comparison run at that cell (SPEC 5.2). The
  identity itself is held by `test_3d_gldzm_radiomics_binning_is_identity_here_mechanics`, which is
  the reason the goldens transfer rather than the coverage that they do.
- **It does not generalise to a bin count that actually re-bins.** There the scheme is a Nyxus
  convention with the same lower-bin-edge question the MATLAB one has, and the fixture to measure it
  does not exist yet. `matrix/gldzm3d.md` records the limit.
- `3GLDZM_GLM` and `3GLDZM_ZDM` are asserted at this cell too against their closed form, in
  `test_3d_gldzm_analytic.h`: MIRP emits no counterpart column for either.

## gldzm3d.regression_ut_phantom
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at
  `GREYDEPTH=64`, `IBSI=false`. **No oracle** - pinned Nyxus output as drift guards in
  `test_3d_gldzm_regression.h`, at full `%.17g` precision and `rel=1e-9`.
- This is the family's default mode, and it cannot be compared with MIRP: the two tools do not
  discretise this ROI alike. See `gldzm3d.mirp_fbn64` below. The vetting the family does have is at
  `gldzm3d.mirp_compat_phantom` above.

## gldzm3d.mirp_fbn64
- The same phantom through MIRP 2.6.0: `by_slice=False`,
  `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=64`. Generator
  `oracles/gen_gldzm3d_mirp.py`.
- **Referenced but not asserted against, and it cannot be.** The two sides land on different grey
  levels - MIRP spreads the ROI over 1-64, Nyxus' `GREYDEPTH=64` binning lands it on 22-64, 43 of
  them distinct - so the residual measures the binning rather than the GLDZM. The shape of the
  residual says so: the grey-level-weighted features are the ones far from 1 and `GLNU`, which
  weights nothing by grey level, is 0.94x. `matrix/gldzm3d.md` records the cell INVALID.

## gldzm3d.mirp_samelevels
- The same phantom with MIRP handed the grey levels Nyxus bins to and told
  `base_discretisation_method="none"`, so both compute the GLDZM over identical levels. Generator
  `oracles/gen_gldzm3d_mirp.py`.
- **Referenced but not asserted against.** It takes a MIRP invocation the Nyxus command line has no
  counterpart for, so it is a measurement rather than a configuration a user can reach. What it
  establishes is that the agreement at `gldzm3d.mirp_compat_phantom` is not an artifact of that
  phantom's size: on a 274,432-voxel ROI the worst residual is rel=1.0e-14.

## gldzm3d.mirp_fbn20_negdepth
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at `IBSI=false`,
  `GREYDEPTH=-20`: the ROI binned into
  20 PyRadiomics-style bins over the ROI's own [min, max], IBSI's fixed bin number
  `floor(20 (x - min) / (max - min)) + 1`. Oracle: `mirp` 2.6.0 with
  `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=20` -- each tool
  discretises for itself, so the binning is part of what is compared, not an input to it. Generator:
  `oracles/gen_gldzm3d_mirp.py` (`--check` re-verifies every pin).
- MIRP runs `by_slice=False` on the integer levels Nyxus loads the float phantom as. Used by
  `test_3d_gldzm_negative_greydepth_mirp` in `test_3d_gldzm_mirp.h`, at `rel=1e-9` and `rel=1e-6` for
  `3GLDZM_ZDE` (measured worst residual 2.4e-16, 4.1e-15 on `ZDE`).
- **The radiomics scheme where it re-bins.** `gldzm3d.mirp_compat_phantom_radiomics` runs the same
  scheme at a bin count that is the identity on its fixture; here 2001 levels fold into 20.

## gldzm3d.mirp_volmin_fbn8
- `bench_volmin_3d` (`phantoms/volmin_inten.nii` + `phantoms/volmin_mask.nii`, label 1) and its
  control `bench_volmin_ctrl_3d` (`phantoms/volmin_ctrl_inten.nii`, same mask), through the Python API
  at `coarse_gray_depth=-8`: IBSI's fixed bin number `floor(8 (x - min) / (max - min)) + 1` over the
  ROI's own range. In RAM, and out of core at `ram_limit=0` on an OME-TIFF Z-stack holding the same
  stored intensities. Oracle: `mirp` 2.6.0 with `by_slice=False`,
  `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=8`, on the ROI's own
  intensities (`volmin_phantom.build()`) — each tool discretises for itself. Generator:
  `oracles/gen_gldzm3d_mirp.py` (`--check` re-verifies every pin). Used by
  `tests/python/test_3d_gldzm_mirp.py::test_3d_gldzm_volmin_mirp`, all sixteen MIRP-mapped features at
  `rel=1e-9`.
- **What the fixture separates.** Its ROI holds the volume's lowest intensity, so Nyxus stores those
  voxels as 0, the value the background cells of the ROI's bounding box hold; under this binning they
  are the ROI's bin 1, and no level is lifted. A family that bins a stored 0 to level 0 and then lifts
  every level by one, or drops those voxels, misses the table on `bench_volmin_3d` while it still
  holds on the control, whose ROI is stored without a 0. MIRP gives the two the same values, which the
  generator checks on every run.

## ngtdm3d.pyradiomics_binwidth1
- The 4x4x3 NGTDM phantom (`compat_int/compat_int_ngtdm_3d.nii` +
  `compat_seg/compat_seg_ngtdm_3d.nii`, label 57) at `GREYDEPTH=100`, `IBSI=false`,
  `NGTDM_GREYDEPTH=0` (no binning, so the raw levels survive) and `NGTDM_RADIUS=1`. Oracle:
  `pyradiomics` (`binWidth: 1`, `distances: [1]`, no resampling, `imageType: Original`). Generator:
  `oracles/gen_ngtdm3d_pyradiomics.py`. Used by `test_3d_ngtdm_pyradiomics.h` and
  `tests/python/test_nyxus.py::test_3d_ngtdm_compatibility`.
- **The two grey-level scales coincide here rather than being made to.** The phantom's intensities
  are the discrete values 0..5. PyRadiomics' `binWidth=1` maps a value to
  `floor(x/1) - floor(min/1) + 1`, i.e. 1..6; Nyxus does not bin at `NGTDM_GREYDEPTH=0` but shifts
  every level by one because the minimum is zero. Both sides therefore index the same six levels,
  which is what makes a `rel=1e-9` band honest on a cross-tool comparison.
- **PyRadiomics' public extractor cannot load this phantom.** Its mask is label 57 in all 48 voxels
  with no background, and `imageoperations.getMask()` raises "No labels found in this mask" whenever
  the mask has a single unique value. The generator constructs `RadiomicsNGTDM` directly, which is
  the same feature code, and cross-checks it against an independent numpy NGTDM.
- The five features are contractions of one `(i, n_i, p_i, s_i)` table, so the recipe also backs the
  per-level assertion in `test_3d_ngtdm_matrix_pyradiomics`, not only the five scalars.

## ngtdm3d.pyradiomics_binwidth1_r2
- `ngtdm3d.pyradiomics_binwidth1` with `NGTDM_RADIUS=2` — the same phantom, the same binning, the
  neighbourhood widened from 3×3×3 to 5×5×5. Oracle: `pyradiomics` at `distances: [1, 2]`, same
  generator. Used by the five `*_r2_pyradiomics` assertions and `test_3d_ngtdm_matrix_r2_pyradiomics`
  in `test_3d_ngtdm_pyradiomics.h`.
- **`distances` is a list of shells, not a radius.** `distances=[2]` is the 98 offsets at Chebyshev
  distance exactly 2 and excludes the 26 at distance 1; Nyxus scans the solid cube `-2..2`. So the
  match is `[1, 2]`, and `distances_semantics_check()` in the generator measures both readings
  against an independent numpy neighbourhood on every run rather than resting on the documentation.
- **What it is for.** The radius is the one axis of this family a default run gets wrong when it is
  left unset, so a second config point is what separates a family that honours `NGTDM_RADIUS` from
  one that ignores it: coarseness rises by half, busyness and complexity each fall by about a third.
  It is also what lets `test_3d_ngtdm_default_radius_mechanics` pin the default at exactly 1 instead
  of bounding it below.
- The radius is the only setting that moves between this recipe and
  `ngtdm3d.pyradiomics_binwidth1`. The levels and their `n_i` are unchanged — every voxel of this
  phantom has a neighbour at either radius — so the whole difference lands in `s_i`.

## ngtdm3d.pyradiomics_binwidth1_ball
- The NGTDM ball phantom (`compat_int/compat_int_ngtdm_3d_ball.nii` +
  `compat_seg/compat_seg_ngtdm_3d_ball.nii`, label 57) at the settings of
  `ngtdm3d.pyradiomics_binwidth1`: `GREYDEPTH=100`, `IBSI=false`, `NGTDM_GREYDEPTH=0`,
  `NGTDM_RADIUS=1`. Oracle: `pyradiomics` (`binWidth: 1`, `distances: [1]`), same generator. Used by
  the five `*_ball_pyradiomics` assertions and `test_3d_ngtdm_matrix_ball_pyradiomics` in
  `test_3d_ngtdm_pyradiomics.h`.
- **What it is for.** Label 57 is a digital ball of radius 3: 123 voxels in a 7×7×7 bounding box, so
  64% of the box is background. The compatibility phantom is its own bounding box, so it cannot tell
  a neighbourhood confined to the ROI from one that reaches into the rest of the box; this one can,
  by a factor of eight in busyness. 18 of the ROI's voxels are at intensity 0, the value the binned
  cube also gives background, so it equally rejects a family that tells ROI from background by value.
- The ball's levels are 0..5, so binWidth=1 and Nyxus' numbering from 1 at the ROI's lowest agree on 1..6 exactly as on
  the compatibility phantom. Every ROI voxel has a neighbour, so the one convention the two tools
  part on — PyRadiomics keeps a voxel without neighbours as a row with `s_i = 0`; Nyxus, like MIRP,
  follows IBSI and leaves it out of every count — does not arise. Any ROI holding even one such voxel
  parts from PyRadiomics on all five features; that case is `ngtdm3d.mirp_fbn_mixed`.
- PyRadiomics' public extractor loads this phantom (its mask has background), and the generator
  checks it against `RadiomicsNGTDM` and the numpy NGTDM before pinning. `make_ball_phantom()` in
  the generator defines the volume and every run checks the committed files against it.
- The same seg file holds label 58, two voxels with no neighbour, for
  `test_3d_ngtdm_isolated_voxels_mechanics`; it carries no oracle claim. Label 59 is the next recipe's.
- The out-of-core path is held to the same oracle by
  `tests/python/test_3d_ngtdm_pyradiomics.py` on a 24×60×60 ellipsoid (37,792 voxels in an
  86,400-voxel box), at `ram_limit` 1000 MB and 1 MB and at `NGTDM_RADIUS` 1 and 2 (PyRadiomics
  `distances=[1]` and `[1, 2]`). Radius 1 is the default, so radius 2 is the case that shows the
  out-of-core path reads the radius it is given.

## ngtdm3d.mirp_fbn_mixed
- Label 59 of the NGTDM ball phantom (`compat_int/compat_int_ngtdm_3d_ball.nii` +
  `compat_seg/compat_seg_ngtdm_3d_ball.nii`) at the Nyxus settings of `ngtdm3d.pyradiomics_binwidth1`:
  `GREYDEPTH=100`, `IBSI=false`, `NGTDM_GREYDEPTH=0`, `NGTDM_RADIUS=1`. Oracle: `mirp` 2.6.0,
  `by_slice=False`, distance 1, `base_discretisation_method="fixed_bin_number"` with 4 bins;
  generator `tests/vetting/oracles/gen_ngtdm3d_mirp.py`. Used by the five `*_mixed_mirp` assertions and
  `test_3d_ngtdm_matrix_mixed_mirp` in `test_3d_ngtdm_mirp.h`.
- **What it is for.** A ROI that holds voxels with a ROI neighbour and one without: a chain of three
  at levels 3, 0, 3, and a lone voxel at level 2 that no other voxel of the ROI reaches. Nyxus
  follows IBSI, as MIRP does: the lone voxel is in no row and counts towards none of `n_i`, `N_v,p`
  or `N_g,p`. Its level is carried by no chain voxel, so its row is empty and `N_g,p`, the number of
  non-empty rows, is 2 against the ROI's 3 levels; Contrast divides by `N_g,p (N_g,p − 1)`.
- **Why MIRP.** PyRadiomics keeps the lone voxel as a row with `s_i = 0` and gives different values
  on all five features (Coarseness 0.2667 against MIRP's 0.2). MIRP drops it, and reports NaN on a
  ROI none of whose voxels has a neighbour, which is what Nyxus' soft-NaN value stands for.
- **The bin count reproduces the raw levels.** Over integer levels min..max, `fixed_bin_number` with
  `max − min + 1` bins maps `x` to `x − min + 1`: here 0..3 to 1..4, the levels Nyxus' numbering
  from 1 at the ROI's lowest produces. The generator asserts the identity per ROI, reruns MIRP with no
  discretisation on the lifted levels, and checks both against an independent numpy NGTDM.
- The out-of-core path is held to the same oracle by `tests/python/test_3d_ngtdm_mirp.py`: the
  ellipsoid of the recipe above plus one corner voxel outside its reach at level 12 (13 bins), at
  `ram_limit` 1000 MB and 1 MB. Under IBSI the corner voxel changes nothing, and the MIRP values equal
  the ellipsoid's PyRadiomics ones to 1e-15.

## ngtdm3d.mirp_edges
- The volumes of `bench_ngtdm3d_edge_rois`, built in memory by `make_ngtdm_3d_edge_roi()` in
  `test_3d_ngtdm_common.h`: `shape`, `constant`, `single_active_level` and `equal_weighted_levels`. Nyxus
  runs each at `GREYDEPTH=100`, `NGTDM_GREYDEPTH=0`, `NGTDM_RADIUS=1`, with `IBSI=false` and with
  `IBSI=true`, at the volume's own intensities and raised by 9, through `calculate()` and through
  `osized_calculate()` -- eight runs against one pin. Oracle: `mirp` 2.6.0, `by_slice=False`, distance
  1, `base_discretisation_method="none"` at the volume's own levels (pinned); generator
  `tests/vetting/oracles/gen_ngtdm3d_mirp.py`, which also runs each volume raised by 9 at
  `fixed_bin_number` with one bin per level and requires the same five values. Used by the five
  `*_edges_mirp` assertions in `test_3d_ngtdm_mirp.h`, at `abs=1e-9`; measured residual 0.
- **What it is for.** The edges of the IBSI definitions: coarseness `10^6` where `sum p_i s_i` is 0,
  contrast and busyness 0 where `N_g,p = 1`, strength 0 where `sum s_i = 0`, and busyness 0 where its
  denominator is 0 with `N_g,p = 2` (a case IBSI gives no value for; MIRP and PyRadiomics return 0).
  With no binning, in IBSI mode as well, Nyxus numbers the levels from 1 at the ROI's lowest, as IBSI's
  discretisations do, so raising every intensity by 9 changes no value.
- `single_active_level` holds a voxel with no neighbour, which is why this recipe and not the
  PyRadiomics one covers it.

## ngtdm3d.pyradiomics_edges
- The volumes of `bench_ngtdm3d_edge_rois` with no voxel lacking a neighbour: `shape`, `constant` and
  `equal_weighted_levels`, at the Nyxus settings, offsets and paths of `ngtdm3d.mirp_edges`. Oracle:
  PyRadiomics 3.0.1, `RadiomicsNGTDM` with `binWidth=1` and `distances=[1]`, at the volume's own
  levels and raised by 9; generator `tests/vetting/oracles/gen_ngtdm3d_pyradiomics.py`, which requires
  the two to agree and fails on a volume holding a voxel with no neighbour. Used by the five
  `*_edges_pyradiomics` assertions in `test_3d_ngtdm_pyradiomics.h`, at `abs=1e-9`; measured residual 0.
- PyRadiomics' `binWidth=1` numbers its bins from 1 at the ROI's lowest intensity, the numbering Nyxus
  uses with no binning, so the one pin holds at both offsets and in both modes.

## ngtdm3d.regression_ut_phantom
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at
  `GREYDEPTH=64`, `IBSI=false`, `NGTDM_GREYDEPTH=64`, `NGTDM_RADIUS=1`. **No oracle** — pinned Nyxus
  output as drift guards in `test_3d_ngtdm_regression.h`, regenerated by
  `test_3d_ngtdm_dump_regression()`.
- `NGTDM_GREYDEPTH=64` is MATLAB-style binning: the ROI's voxels take levels 1..64 and the rest of the
  bounding box level 0. The family reads ROI membership off the voxel cloud rather than off a level,
  so the background takes no part, as a centre or as a neighbour. MATLAB-style binning has no
  PyRadiomics counterpart, which is why this fixture carries no oracle claim.
- Both recipes state `NGTDM_RADIUS` explicitly rather than leaning on the default. At 0 the
  neighbourhood is empty and every feature is NaN, so a recipe that leaves the radius to whatever a
  settings vector happens to hold is not a recipe — which is what the unwired version of
  `test_3d_ngtdm_regression.h` did, and why its five assertions would have compared against NaN on
  their first run.

## glszm3d.pyradiomics_bincount20
- The compat phantom (`compat_int/compat_int_mri.nii` + `compat_seg/compat_seg_liver.nii`, label 1)
  at `GREYDEPTH=100`, `IBSI=false` and `GLSZM_GREYDEPTH=-20` (negative selects PyRadiomics-style
  binning, magnitude = bin count). Oracle: `pyradiomics` (`binCount: 20`, `interpolator:
  sitkBSpline`, no resampling, `weightingNorm:` empty, `imageType: Original`). Generator:
  `oracles/gen_glszm3d_pyradiomics.py`. Used by `test_3d_glszm_pyradiomics.h` and
  `tests/python/test_nyxus.py::test_3d_glszm_compatibility`.
- **`GREYDEPTH` is inert for this family and is stated only for consistency.** `D3_GLSZM_feature`
  reads `GLSZM_GREYDEPTH` and `IBSI`, nothing else, so the Python API's default `GREYDEPTH` reaches
  the same values the C++ assertions get at 100. Both are recorded rather than one, because a reader
  comparing this recipe against `glcm3d.*` would otherwise wonder which of the two decides the
  levels.
- **The two binning schemes coincide by construction, not by luck.** PyRadiomics' `binCount` lays
  `binCount` uniform edges over the ROI's own min..max and digitises to 1..N;
  `TextureFeature::fixed_bin_number` computes `floor(binCount (x - min) / (max - min)) + 1` and clamps the top bin,
  which is the same partition. Both sides then gather zones over the full 26-voxel neighbourhood.
  That is what makes `rel=1e-9` honest on a cross-tool comparison: fifteen of the sixteen features
  agree to the last bit.
- **`3GLSZM_ZE` alone asserts at `rel=1e-3`.** It is the family's only sum over logarithms, and
  `calc_sums_of_P()` takes it through `fast_log10(...)/LOG10_2` where PyRadiomics uses `numpy.log2`.
  The measured residual is 1.9e-4 (6.4252043186232015 against 6.426417026786065). That is the same
  documented fast path 2D GLCM and 2D GLDM band for, not a defect of this family.
- The sixteen features are contractions of one `P(i, j)` size-zone matrix, so the recipe also backs
  the cell-by-cell assertion in `test_3d_glszm_matrix_pyradiomics`, not only the sixteen scalars.
  **PyRadiomics' `P_glszm` is not indexed by zone size.** `_calculateCoefficients()` deletes every
  column no zone occupies and keeps the surviving sizes in `jvector`; on this phantom that turns 634
  columns into 46 whose sizes run 1..16, 18..29, 31, 32, 34, 36, 44, ..., 634. Nyxus keeps the matrix
  dense at its full width, so a comparison that reads the size off the column index relabels almost
  every large zone. The generator's cross-table check is what catches that.
- **The matrix assertion reads the production table, not a copy of it.** `test_3d_glszm_matrix_pyradiomics`
  takes `P`, `I` and the four dimensions off the `D3_GLSZM_feature` the sixteen scalar assertions
  ran, so a defect in the row mapping, in `Ng`/`Ns`, in the allocation or in the fill loop is visible
  to it. It rebuilt the table beside `calculate()` until this pass, which left exactly those four
  places unasserted.
- **Two questions this recipe cannot answer**, because its fixture cannot: after `binCount` binning
  its grey levels are contiguous `1..20`, which makes a matrix with a row for every level the same as
  one with a row per occupied level, and its matrix has 186 populated cells, which nobody checks by
  hand. They belong to `glszm3d.pyradiomics_ibsi_gapped` and to the connectivity fixture
  `bench_cube4x4x3_zcross`.

## glszm3d.pyradiomics_ibsi_gapped
- `bench_cube3_gapped_levels` — a 3x3x3 literal in `test_3d_glszm_common.h` carrying grey levels 1, 3
  and 5 — at `IBSI=true` and `GLSZM_GREYDEPTH=64`, which `calculate()` overwrites with 0. Oracle:
  `pyradiomics` (`binWidth: 1`, no resampling, `weightingNorm:` empty, `force2D: False`), constructed
  on the array directly. Generator: `oracles/gen_glszm3d_pyradiomics.py`. Used by
  `test_3d_glszm_pyradiomics.h` and `test_3d_glszm_mechanics.h`.
- **The fixture shows that an absent level keeps its empty row.** With no binning `calculate()` lists
  every level `1..max` in `I`, a zone's row being the position of its level there and `Ng` the size of
  `I`; a list of the occupied levels alone would give the same matrix on contiguous levels. With 2 and
  4 absent it would not, and the two sides agree — PyRadiomics reports `Ng = 5` for three occupied
  levels, leaving rows 2 and 4 empty, and so does Nyxus.
- **`binWidth: 1` is the config match, not `binCount`.** Nyxus reads the volume's own values at
  `GLSZM_GREYDEPTH=0`; a bin width of 1 over integer levels leaves them where they are, so both sides
  index the same rows. A `binCount` here would renumber the three occupied levels into a contiguous
  range and destroy the property the fixture exists for.
- **`3GLSZM_ZE` asserts at `rel=2e-3` here rather than `rel=1e-3`.** Same `fast_log10` path, measured
  residual 1.1e-3 (1.7904872894287109 against 1.7924812503605767). Zone entropy sums `-p*log2(p)`
  over the matrix, so on six zones each term carries the approximation's error at full weight, while
  on the phantom's 860 zones it is spread over 186 terms and partly cancels.
- `test_3d_glszm_ibsi_equals_no_binning_mechanics` measures that this recipe and
  `glszm3d.regression_ut_phantom_nobinning` produce bit-identical values AND matrices on this
  fixture, which is why `matrix/glszm3d.md` carries one cell for the two.

## glszm3d.pyradiomics_volmin_bincount8
- `bench_volmin_3d` (`phantoms/volmin_inten.nii` + `phantoms/volmin_mask.nii`, label 1) and its
  control `bench_volmin_ctrl_3d` (`phantoms/volmin_ctrl_inten.nii`, same mask), through the Python API
  at `coarse_gray_depth=-8`: PyRadiomics-style binning, IBSI's fixed bin number
  `floor(8 (x - min) / (max - min)) + 1` over the ROI's own range. In RAM, and out of core at
  `ram_limit=0` on an OME-TIFF Z-stack holding the same stored intensities. Oracle: `pyradiomics`
  3.0.1 (`binCount: 8`, `label: 1`, `resampledPixelSpacing:` empty, `weightingNorm:` empty,
  `force2D: False`) on the ROI's own intensities. Generator: `oracles/gen_glszm3d_pyradiomics.py`.
  Used by `tests/python/test_3d_glszm_pyradiomics.py::test_3d_glszm_volmin_pyradiomics`.
- **What the fixture separates.** Its ROI holds the volume's lowest intensity, so Nyxus stores those
  voxels as 0, the value the background cells of the ROI's bounding box hold; under this binning they
  are the ROI's bin 1. A family that bins a stored 0 to level 0 reads them as background, or shifts
  every level by one, and misses the table on `bench_volmin_3d` while it still holds on the control,
  whose ROI is stored without a 0. PyRadiomics gives the two the same values, which the generator
  checks on every run.
- 15 features are pinned at `rel=1e-9`; `3GLSZM_ZE`, the family's only sum over logarithms, carries
  `fast_log10` and is left out.

## glszm3d.regression_ut_phantom
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at
  `GREYDEPTH=64`, `IBSI=false` and `GLSZM_GREYDEPTH=64` (positive selects MATLAB-style binning into
  that many levels). **No oracle** — pinned Nyxus output as drift guards in
  `test_3d_glszm_regression.h`, regenerated by `test_3d_glszm_dump_regression()`.
- **`3GLSZM_ZE` is banded at `rel=1e-6` here, not at the exact tier.** A snapshot of the program's own
  arithmetic reproduces to the last bit on the platform that produced it, and these pins were taken on
  one. `fast_log10()` evaluates `fexp + a*signif*signif + b*signif` in `float`, which clang contracts
  into fused multiply-adds on arm64 and MSVC does not on x86-64, so the family's only logarithm lands
  in a different last bits there. Measured on this same phantom, `3GLRLM_RE` moves by **1.06e-9**
  between macOS-arm64 and Windows while every non-logarithm feature moves by ~1e-16 — which is why
  `test_3d_glrlm_regression.h` carries the identical carve-out, at the same `1e6`.
- Under `GLSZM_GREYDEPTH=64` the background is level 0 and starts no zone, and every ROI voxel, level 1
  included, starts zones of its own level. 64 MATLAB-style levels over `[0, max]` are a different quantity from the 20 PyRadiomics-style bins over
  the ROI's range of `glszm3d.pyradiomics_bincount20`, which is why this fixture carries no oracle
  claim.
- Every recipe here states `GLSZM_GREYDEPTH` explicitly rather than leaning on the value a settings
  vector starts at. Zero is the no-binning setting, which `--coarseGrayDepth=0` or
  `3glszm/greydepth=0` selects, and it does produce numbers, but it is a third configuration again:
  at that setting every one of the sixteen pins above is off by between 1.6x and 1.5e6x. It has a
  recipe of its own below.

## glszm3d.regression_ut_phantom_nobinning
- The same segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at
  `IBSI=false` and `GLSZM_GREYDEPTH=0` — no binning at all, the raw levels. **No oracle** — pinned
  Nyxus output in `test_3d_glszm_regression.h`, regenerated by `test_3d_glszm_dump_regression()`.
- **This is the no-binning configuration**, which `--coarseGrayDepth=0` or `3glszm/greydepth=0`
  selects. A run that names neither bins at the coarse grey depth, 64, where
  `test_3d_glszm_default_greydepth_mechanics` asserts the features are finite; the sixteen pins here
  are the numbers the raw levels produce, which finiteness alone was not saying.
- **No oracle is available at this point on this fixture.** PyRadiomics discretises before it counts
  zones and has no "read the raw levels" mode over a 2001-level phantom; the same *setting* does have
  an oracle on a fixture small enough to carry one, which is `glszm3d.pyradiomics_ibsi_gapped`.
- The matrix here is as wide as the phantom's largest raw level (`Ng` = 3024 against `binCount`'s 20),
  which is why the sixteen features share one gtest case: one phantom read answers all of them.

## glszm3d.analytic_two_large_zones
- `bench_glszm_3d_two_large_zones` — a 64x64x32 volume built in
  `test_3d_glszm_large_zone_size_emphasis_analytic()`, slices 0-15 at intensity 1 and 16-31 at 2 — at
  `GREYDEPTH=64`, `IBSI=false` and `GLSZM_GREYDEPTH=0`, so the two levels are read as they are.
  Oracle: `analytic`. Used by `test_3d_glszm_analytic.h`, for `3GLSZM_SAE` and `3GLSZM_LAE` only.
- **What it is for.** Each half is one 26-connected zone of `L = 65,536` voxels, so the matrix has
  two cells, both in column `L`, and `SAE = 1/L^2`, `LAE = L^2` exactly. `L^2 = 2^32` wraps to 0 in
  32 bits, read signed or unsigned, so the values are right only if the square of the zone size is
  taken in double. A zone of 46,341 voxels already needs that, and a whole-organ ROI reaches it routinely; the family's
  PyRadiomics fixtures stop at a largest zone of 634 voxels.
- The band is `rel=1e-12` rather than SPEC 7's absolute exact tier, because `LAE` is 4.3e9 and an
  absolute 1e-9 is below its last bit.

## gldm3d.pyradiomics_bincount20
- The compat phantom (`compat_int/compat_int_mri.nii` + `compat_seg/compat_seg_liver.nii`, label 1) at
  `GREYDEPTH=100`, `IBSI=false`, `GLDM_GREYDEPTH=-20` (negative activates radiomics binCount-based
  binning, i.e. binCount 20). Oracle: `pyradiomics` (`binCount: 20`, `interpolator: sitkBSpline`,
  `resampledPixelSpacing:` empty, `weightingNorm:` empty, `imageType: Original`). Used by:
  `test_3d_gldm_pyradiomics.h`, `test_nyxus.py::test_3d_gldm_compatibility`. Generator:
  `oracles/gen_gldm3d_pyradiomics.py`.
- `GREYDEPTH=100` is inert here and recorded only because the settings vector carries it:
  `D3_GLDM_feature::calculate()` reads `GLDM_GREYDEPTH` and `IBSI` and nothing else.
- **There is no angle axis.** Unlike GLCM and GLRLM this family sums over the whole 26-voxel
  neighbourhood at once, so PyRadiomics' public value is the quantity Nyxus stores and there is no
  per-direction table to intercept and no `calc_ave` aggregation in play.
- The two sides are comparable without a convention allowance: PyRadiomics' defaults `distances=[1]`
  and `gldm_a=0` are what Nyxus' fixed 26-offset `shifts[]` table and its `pi == neig_pi` test
  implement, and both count the centre voxel toward its own dependence, so `j` means the same thing in
  the same column on both sides. That is why SPEC 7's exact tier applies, at `abs=1e-9`.
- `3GLDM_DE` is banded separately at `abs=4e-3` for `fast_log10()`; see the registry note and
  `audit/gldm_3d_pyradiomics_vetting_report.md`.

## gldm3d.pyradiomics_volmin_bincount8
- `bench_volmin_3d` (`phantoms/volmin_inten.nii` + `phantoms/volmin_mask.nii`, label 1) and its
  control `bench_volmin_ctrl_3d` (`phantoms/volmin_ctrl_inten.nii`, same mask), through the Python API
  at `coarse_gray_depth=-8`: PyRadiomics-style binning, IBSI's fixed bin number
  `floor(8 (x - min) / (max - min)) + 1` over the ROI's own range. In RAM, and out of core at
  `ram_limit=0` on an OME-TIFF Z-stack holding the same stored intensities. Oracle: `pyradiomics`
  3.0.1 (`binCount: 8`, `label: 1`, `resampledPixelSpacing:` empty, `weightingNorm:` empty,
  `force2D: False`) on the ROI's own intensities. Generator: `oracles/gen_gldm3d_pyradiomics.py`.
  Used by `tests/python/test_3d_gldm_pyradiomics.py::test_3d_gldm_volmin_pyradiomics`.
- **What the fixture separates.** Its ROI holds the volume's lowest intensity, so Nyxus stores those
  voxels as 0, the value the background cells of the ROI's bounding box hold; under this binning they
  are the ROI's bin 1. A family that bins a stored 0 to level 0 reads them as background, or shifts
  every level by one, and misses the table on `bench_volmin_3d` while it still holds on the control,
  whose ROI is stored without a 0. PyRadiomics gives the two the same values, which the generator
  checks on every run.
- 13 features are pinned at `rel=1e-9`; `3GLDM_DE`, the family's only sum over logarithms, carries
  `fast_log10` and is left out.

## gldm3d.pyradiomics_binwidth1_ball
- Label 57 of `bench_compat_ngtdm_3d_ball` with no binning, through the Python API at
  `coarse_gray_depth=0` and again in IBSI mode. In RAM, and out of core at `ram_limit=0`, both on an
  OME-TIFF Z-stack of the phantom's intensities. Oracle: `pyradiomics` 3.0.1 (`binWidth: 1`,
  `resampledPixelSpacing:` empty, `weightingNorm:` empty, `force2D: False`). Generator:
  `oracles/gen_gldm3d_pyradiomics.py`. Used by
  `tests/python/test_3d_gldm_pyradiomics.py::test_3d_gldm_zerolevel_ball_pyradiomics`, and by
  `TEST_3D_GLDM_BALLMATRIX_PYRADIOMICS`, which holds the dependence matrix to PyRadiomics' 33 cells.
- **The levels are the same on both sides.** The ROI holds the intensities 0..5. With no binning a
  grey level is the intensity, and in a ROI that holds intensity 0 every level is one more than the
  intensity (`Nyxus::roi_level_lift`), so they are 1..6. PyRadiomics at `binWidth=1` numbers a ROI's
  levels from 1 at its lowest intensity, 1..6 too. The two agree whenever the ROI's lowest intensity
  is 0 or 1; above that Nyxus keeps the raw intensities.
- **What the fixture separates.** 18 of the 123 ROI voxels are at 0, and 64% of the bounding box is
  background. A family that reads a ROI voxel of intensity 0 as background counts 105 voxels and
  misses the table. The control, the same ROI with every intensity raised by one, holds the same
  table; raising the levels of a ROI without intensity 0 misses it there.
- 13 features are pinned at `rel=1e-9`; `3GLDM_DE` at `abs=4e-3` for `fast_log10()`.

## gldm3d.regression_ut_phantom
- The segmented phantom (`phantoms/ut_inten.nii` + `phantoms/ut_mask57.nii`, label 57) at
  `GREYDEPTH=64`, `IBSI=false`, `GLDM_GREYDEPTH=64`. **No oracle** - Nyxus' own values, pinned as
  drift guards in `test_3d_gldm_regression.h` and regenerated by `test_3d_gldm_dump_regression()`.
- `GLDM_GREYDEPTH`'s **sign** is what separates this recipe from the PyRadiomics one: positive selects
  MATLAB-style level-count binning, negative selects PyRadiomics-style bin counting, and 0 selects the
  IBSI no-binning path. So the two recipes are different quantities on different phantoms, not two
  opinions about one number. The value 64 is what the retired 3D coverage sweep's
  `make_3d_coverage_settings()` hand-set for this family, kept here so the pins stay comparable with
  the numbers that sweep produced.
- **`3GLDM_DE` is banded at `rel=1e-6` here, not at the exact tier**, and the same carve-out applies
  to `gldm3d.regression_ut_phantom_nobinning` below. A snapshot of the program's own arithmetic
  reproduces to the last bit on the platform that produced it, and these pins were taken on one.
  `calc_DE()` is the family's single `fast_log10()` site, and that helper evaluates
  `fexp + a*signif*signif + b*signif` in `float`, which clang contracts into fused multiply-adds on
  arm64 and MSVC does not on x86-64. Measured: on macOS-arm64 both snapshot configurations failed at
  `rel=1e-9` while all thirteen non-logarithm features of both tables passed there, which is the
  split `test_3d_glrlm_regression.h` and `test_3d_glszm_regression.h` already carry for `3GLRLM_RE`
  and `3GLSZM_ZE`, at the same `1e6`.
- The `GLDM_GREYDEPTH=0` cell is the no-binning configuration rather than a variant of this one, so it
  is pinned separately at `gldm3d.regression_ut_phantom_nobinning` below.

## gldm3d.regression_ut_phantom_nobinning
- The same phantom, label and `GREYDEPTH=64` as the recipe above, with `GLDM_GREYDEPTH=0` and
  `IBSI=false`. **No oracle** - Nyxus' own values, pinned in `test_3d_gldm_regression.h` and
  regenerated by `test_3d_gldm_dump_nobinning_regression()`.
- This is the **no-binning production point**: `--coarseGrayDepth=0` or `3gldm/greydepth=0` selects
  it, and `IBSI=true` reaches the same code path by forcing `greyInfo = 0`. A run that names neither
  bins at the coarse grey depth, 64, which is the recipe above.
- It is a different quantity from the recipe above, not a rounding of it: on the same ROI
  `3GLDM_HGLE` is 4275550.79 against 1957.19 and `3GLDM_SDE` 0.86996 against 0.15361, so the `64`
  pins guard nothing here. `GREYDEPTH` is inert for this family and is held at 64 only so the two
  recipes differ in the one setting under test.
- **No oracle claim on this phantom**: whether PyRadiomics can be made to skip discretisation on a
  non-integer intensity volume is an open question, so this is a drift guard. On integer intensities
  from 0 or 1 the no-binning cell is vetted, at `gldm3d.pyradiomics_binwidth1_ball` above.
  `matrix/gldm3d.md` carries what would move the cell to VALID on this phantom.

## imq.laplacian_ksize1_zeropad
- Benchmark `bench_imq_quality_roi`; config matrix `matrix/imq.md`. Assertions at SPEC 7's exact
  tier, an absolute 1e-9 band.
- The `im_quality_intensity` / `im_quality_mask` fixture (`test_data.h`) loaded through
  `load_masked_test_roi_data`, giving one 8x12 ROI image matrix. `FocusScoreFeature::calculate()`
  reads one `NyxSetting`, the soft-NaN, and only for a ROI too thin for any tile, which this fixture
  is not, so the recipe has no settings to name beyond the fixture: the kernel is the
  `ksize=1` Laplacian `{{0,1,0},{1,-4,1},{0,1,0}}` compiled into `focus_score.cpp`, out-of-range
  taps are dropped (zero padding), and the tile scale is the `scale=2` default of
  `get_local_focus_score()`. Oracle: `opencv`. Used by: `test_imq_opencv.h`.
- OpenCV reaches it with `cv2.Laplacian(roi, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_CONSTANT)`
  followed by `ndarray.var()` (population variance, `ddof=0`) - the Pech-Pacheco et al. (2000)
  variance-of-the-Laplacian focus measure. Generator: `oracles/gen_imq_opencv.py`, which asserts the
  two filtered images are equal cell for cell before comparing any scalar, so the convolution is
  proved rather than inferred from a matching variance.
- Measured: `FOCUS_SCORE` 7.1e-15 absolute (2.0e-16 relative), `LOCAL_FOCUS_SCORE` 7.1e-15 absolute
  (2.5e-16 relative). The filtered images are equal cell for cell; the residual is the variance
  summation order alone. Report: `audit/imq_opencv_vetting_report.md`.
- `LOCAL_FOCUS_SCORE` is the mean over the 2x2 grid of 4x6 tiles `get_local_focus_score()` cuts
  the fixture into at `scale=2`. The grid is Nyxus' definition, reproduced in the generator; which
  tiles take part is asserted tile by tile in `test_imq_analytic.h`. See `matrix/imq.md`.
- The `ksize>1` kernel `{{2,0,2},{0,-8,0},{2,0,2}}` is `cv2.Laplacian`'s ksize=3 aperture exactly.
  `calculate()` never selects it, so it is vetted as a stencil rather than as a score: both stencils
  are pinned from cv2's unit-spike response in `test_imq_opencv.h`, and the generator also asserts
  the ksize=3 filtered fixture equal to cv2's cell for cell.
- **Outside this recipe:** the out-of-core path. It shares the scoring code with `calculate()` and is
  held bit-equal to it by `test_imq_invariant.h`, an invariant rather than an oracle assertion.

## imq.local_focus_single_spike
- No benchmark; config matrix `matrix/imq.md`. Exact assertions, an absolute band of 0.
- Synthetic ROIs built in `test_imq_analytic.h`: 8x12, 9x12, 8x13 and 9x13 rectangles, full mask,
  0 everywhere except single spikes of height 6. At the `scale=2` default of
  `get_local_focus_score()` every one of them is a 2x2 grid of 4x6 tiles, and the odd sides add a
  row or column that belongs to no tile. Oracle: `analytic`. Used by: `test_imq_analytic.h`.
- The closed form: a spike of height `v` at least one pixel inside its tile has a ksize=1 Laplacian
  of `-4v` at the spike and `+v` at its four neighbours, mean exactly 0, so the tile scores
  `20v^2/P` (`P` = 24 pixels) and an all-zero tile scores 0. `LOCAL_FOCUS_SCORE` is then
  `20*36/24/4 = 7.5` for one spiked tile and 30 for four. Integer arithmetic throughout, exact in
  double.
- The even sides are the ones that separate a full tiling from one whose loop stops after the
  first tile. What the leftover row and column contribute, and what an ROI too thin for any tile
  returns, are Nyxus conventions rather than closed forms: they are pinned as mechanics in
  `test_imq_mechanics.h`, outside this recipe.

## imq.saturation_observed_extremum
- Benchmark `bench_imq_quality_roi`; config matrix `matrix/imq.md`. Assertions at SPEC 7's exact
  tier, an absolute 1e-9 band.
- Three ROIs: the 8x12 one of `imq.laplacian_ksize1_zeropad`, a constant 4x4, and a 4x4 bounding box
  with 5 of its 16 pixels in the mask (`bench_imq_matrix_cell_rois`). `SaturationFeature::calculate()` reads no `NyxSetting` either. Both tools use the same
  convention - the fraction of pixels equal to the image's OWN observed extremum, not a fixed
  bit-depth threshold, over the pixels of the ROI - so the metric is scale-invariant and CellProfiler's `[0,1]` float images and
  Nyxus' integer `PixIntens` give the same fraction. Oracle: `cellprofiler`. Used by:
  `test_imq_cellprofiler.h`.
- CellProfiler 4.2.8 reaches it with `MeasureImageQuality.calculate_saturation()` on a single
  grayscale image, with its own mask on the narrow-mask cell and none on the others, reporting `Image_ImageQuality_PercentMinimal` and `_PercentMaximal`;
  the generator divides by 100. Generator: `oracles/gen_imq_cellprofiler.py`.
- Measured: both tools count the same 18 and 16 of 96 pixels. `MIN_SATURATION` agrees bit for bit
  (18/96 = 0.1875 is exact in binary). `MAX_SATURATION` differs by one ulp, 2.8e-17 absolute
  (1.7e-16 relative), because CellProfiler reports a percentage: `100.0*16/96` divided by `100.0` is
  one ulp above the `16/96` Nyxus computes. The pin carries CellProfiler's digits. Report:
  `audit/imq_cellprofiler_vetting_report.md`.
- Each extreme is counted on its own, so both fractions are 1 on the constant ROI. Under the narrow
  mask one of the 5 masked pixels is the smallest and one the largest, 1/5 each.
- **Outside this recipe:** the out-of-core path, which is `imq.saturation_ooc_parity`.

## imq.saturation_ooc_parity
- Out of core against in RAM, no external tool: `SaturationFeature::osized_calculate()` on the ROI's
  disk-backed pixels against `calculate()` on the same pixels in memory, both fractions compared exactly.
  Neither reads a `NyxSetting`. Used by: `test_imq_invariant.h`, `tests/python/test_imq_ooc_invariant.py`.
- `test_imq_saturation_out_of_core_invariant` runs four ROIs through one feature instance: the 8x12
  im_quality image, a constant 6x6, a 48x40 of pseudo-random grey levels under an inscribed ellipse, and a
  5x1 row. `test_imq_out_of_core_invariant` runs a textured, a constant and a thin ROI through
  `ImageQuality.featurize_directory` at `ram_limit=0` and at 64 MB, with a fourth, elliptic ROI.
- The constant ROI follows a textured one, so a path that skips it and leaves the previous ROI's values
  fails.

## imq.spectrum_sharpness_ooc_parity
- Out of core against in RAM, no external tool: `PowerSpectrumFeature::osized_calculate()` and
  `SharpnessFeature::osized_calculate()` on the ROI's disk-backed pixels against `calculate()` on the same
  pixels in memory, both values compared exactly. Neither reads a `NyxSetting`. Used by:
  `test_imq_invariant.h`, `tests/python/test_imq_ooc_invariant.py`.
- `test_imq_power_spectrum_sharpness_out_of_core_invariant` runs five ROIs through one instance of each
  feature: a 70x45 of pseudo-random grey levels, a 48x40 of them under an inscribed ellipse, a constant
  40x40, the 96x80 disk and a 5x1 row. `test_imq_out_of_core_invariant` runs a textured, a constant, a thin
  and an elliptic ROI through `ImageQuality.featurize_directory` at `ram_limit=0` and at 64 MB.
- The constant and the 5x1 ROIs score 0 and follow textured ones, so a path that leaves the previous ROI's
  value fails. The elliptic mask does not fill its box, so a path that loses the mask moves the slope.

## imq.power_spectrum_cellprofiler
- Eleven ROIs, one per cell of the algorithm, each loaded through `load_masked_test_roi_data`; all
  but three with a full mask, so the ROI image matrix is the whole array. Assertions at an absolute 1e-6 band for a
  computed slope and SPEC 7's exact tier (absolute 1e-9) where the slope is 0. Benchmarks
  `bench_imq_quality_roi` and `bench_imq_matrix_cell_rois`; config matrix `matrix/imq.md`.
  `PowerSpectrumFeature::calculate()` reads no `NyxSetting`. Oracle: `cellprofiler`. Used by:
  `test_imq_cellprofiler.h`.
- The cells: the 8x12 `im_quality` fixture (short side under 24 px, no radius to fit); a 24x24
  modular ramp (one radius, radius 2); 70x45 and 64x45 ROIs of pseudo-random 16-bit grey levels (radii
  2 to 4, positive slope); a 96x80 disk of 255 on 10 (radii 2 to 9, negative slope); a constant
  40x40; a 40x40 whose median absolute deviation from the mean is 0, which CellProfiler reads as a
  16-bit image; a 40x40 checkerboard, with no
  power on the fitted radii; and two boxes of the same pseudo-random grey levels under a mask that
  does not fill them, a 48x40 under an inscribed ellipse and a 64x64 under a diagonal band that
  covers 28% of it, whose outside pixels both tools set to the mean of the pixels inside before the
  transform; and the band again over `1000 + 50 (x - y)`, whose mean is exact, which CellProfiler
  reads as a 16-bit image. The transform runs at the
  ROI's own size: Bluestein's algorithm for a side that is not a power of 2, as on both sides of the
  70x45 and the disk, and radix-2 for one that is, as on the 64 px side of the 64x45.
- CellProfiler 4.2.8 reaches it with `MeasureImageQuality.calculate_power_spectrum()` on a single
  grayscale image, with no mask except on the ellipse and the two band cells, reporting
  `Image_ImageQuality_PowerLogLogSlope`; that calls
  centrosome 1.2.3 `radial_power_spectrum.rps`. Generator: `oracles/gen_imq_cellprofiler.py`, which
  rebuilds the ten arrays outside `test_data.h`, and the two masks, from the same integer
  formulas.
- Measured: the four cells that give 0 agree exactly. On the seven fitted ROIs CellProfiler's run
  differs from Nyxus by 2.0e-7 (70x45), 7.8e-8 (64x45), 7.4e-8 (disk), 3.2e-7 (ellipse), 7.5e-8
  (band), 4.9e-8 (exact-mean band) and 1.2e-7 (zero median deviation): `cellprofiler_core.image.Image` stores
  every image as float32, so CellProfiler transforms a single-precision image. centrosome's `rps`
  and CellProfiler's fit run on the float64 arrays agree with Nyxus to 3e-14, and the generator
  checks that this double-precision value lies within the 1e-6 band of CellProfiler's own.
- **Outside this recipe:** whole-image mode, whose image matrix carries a row and a column past the
  image (#493). They are not pixels of the ROI, so they take the image's mean, which CellProfiler,
  scoring the image itself, never sees.

## imq.sharpness_pydom
- Seven ROIs, all but one with a full mask, loaded through `load_masked_test_roi_data`. Assertions at
  SPEC 7's exact tier, an absolute 1e-9 band. Benchmarks `bench_imq_quality_roi` and
  `bench_imq_matrix_cell_rois`; config matrix `matrix/imq.md`. `SharpnessFeature::calculate()` reads no
  `NyxSetting`. Oracle: `pydom`. Used by: `test_imq_pydom.h`.
- The settings are pydom's defaults, compiled into `sharpness.cpp`: width 2 (the median differences
  are two pixels apart and summed over a window of four), sharpness threshold 2, edge threshold 0.0001.
- The cells: the 8x12 `im_quality` fixture; a 70x45 of pseudo-random 16-bit grey levels; a 96x80 disk of
  255 on 10; a constant 40x40; a 48x40 pseudo-random box under an inscribed ellipse, whose outside is 0
  in the image matrix and in the array pydom is given; a 30x24 16-bit image whose faint steps lie on both
  sides of the edge threshold; and a 30x24 paraboloid `(x^2 + y^2) / 8`, many of whose ratios of sums
  are exactly the threshold.
- pydom reaches it with `DOM.get_sharpness(image)`. Generator: `oracles/gen_imq_pydom.py`.
- **The paraboloid's pin is pydom with exact sums.** As shipped it divides the median-filtered image by
  255 before summing, and rounding drops some ratios of exactly 2 below the threshold: 0.1483 instead of
  0.1544. The generator hands `sharpness_measure()` the same image in grey levels, where the sums are
  integers. The two runs are the same number on the other six cells. Report:
  `audit/imq_pydom_vetting_report.md`.
- **Outside this recipe:** out of core, which `imq.spectrum_sharpness_ooc_parity` holds to the in-RAM
  value, and whole-image mode,
  whose image matrix carries a row and a column of 0 past the image (#493).

## morphology.disk64_segmented_inram
- `bench_disk64_diagonal_boundary` featurised through the Python API at the default `ram_limit`
  (64 MB here), `single_roi=False` — i.e. `ContourFeature::calculate()` at `SINGLEROI=false`, the
  in-RAM segmented contour, and `BasicMorphologyFeatures::calculate()` for `MASS_DISPLACEMENT`.
  Oracles: none — this recipe backs snapshots and the reference side of a path-equality invariant.
  Used by: `tests/python/test_2d_morphology_regression.py`, `test_2d_ooc_invariant.py`.
- It exists as its own id because the three cells below differ only in run mode, and a single
  fixture-named recipe could not say which of them a row was measured at.

## morphology.two_rois_forced_ooc
- `bench_two_rois128` through `Nyxus(...)` with every 2D feature group, in RAM at `ram_limit=64` and at
  `ram_limit=0`, which forces the oversized branch for both ROIs. The rows of the two runs are matched
  by label and compared within 1e-6 of the larger of the two values, or of 1 when both are smaller.
  Oracles: none. Used by `test_2d_ooc_2d_two_rois_no_state_leak_invariant` in `tests/python/test_2d_ooc_invariant.py`.
- The rows are the six ellipse-fit features. The case also compares `EROSIONS_2_VANISH*` and
  `ZERNIKE2D`. The out-of-core loop reuses one feature instance across ROIs, and the second ROI is of
  constant intensity, so a value kept from the first one shows on the second.

## morphology.disk64_forced_ooc
- The same fixture at `ram_limit=0`, which forces the oversized branch for any ROI, so
  `ContourFeature::osized_calculate()` (`buildRegularContour_nontriv`) and
  `BasicMorphologyFeatures::osized_calculate()` run instead. Oracles: none. Used by:
  `tests/python/test_2d_ooc_invariant.py`.
- `MASS_DISPLACEMENT`, the five `EDGE_*` statistics, `PERIMETER`, `DIAMETER_EQUAL_PERIMETER` and
  `ROI_RADIUS_MEAN`/`MAX`/`MEDIAN` are measured **equal** to `morphology.disk64_segmented_inram`
  and carry `status=invariant` rows: `buildRegularContour_nontriv` traces the same borders as the
  in-RAM builder, in image coordinates, and both paths measure them with the same
  `measure_contour()`. See `matrix/morphology.md` and `not_covered.md` §G.

## morphology.disk64_wholeslide
- The same fixture at `single_roi=True`, so the ROI is the whole frame:
  `ContourFeature::calculate()` takes the `SINGLEROI` branch into `buildWholeSlideContour()`.
  Oracles: `cellprofiler`, for `MASS_DISPLACEMENT` only — see the next recipe. Used by:
  `tests/python/test_2d_morphology_regression.py`.
- `buildWholeSlideContour()` does not trace a boundary: it pushes the four AABB corners, each
  carrying `aux_max`. Every edge statistic is therefore degenerate by construction and no external
  tool reproduces it, so the five `EDGE_*` plus `PERIMETER` and `DIAMETER_EQUAL_PERIMETER` are
  VALID-BUT-PRODUCTION-ONLY snapshots at this cell.

## morphology.cellprofiler_wholeslide_massdisp
- CellProfiler `MeasureObjectIntensity` on `bench_disk64_diagonal_boundary` with a label image of
  **all ones** — one object covering the full 64×64 frame, which is what `single_roi=True` makes
  Nyxus featurise. All module settings at their defaults. Oracle: `cellprofiler`. Used by:
  `tests/python/test_2d_morphology_regression.py`. Generator:
  `oracles/gen_morphology_wholeslide_cellprofiler.py`.
- It vets **`MASS_DISPLACEMENT` and nothing else**, measured: 3.345311793150965 against Nyxus'
  3.3453118163885427, `rel=7e-9`. That feature is computed from the geometric and
  intensity-weighted centroids and reads no contour, so it is the same quantity in both tools
  whether the object is a disk or a full frame.
- The `EDGE_*` statistics are **not** comparable at this recipe, and the generator asserts the
  reason rather than leaving it as prose: an all-ones label image has an empty
  `find_boundaries(mode="inner")` set, so CellProfiler returns exactly 0 for each of them while
  Nyxus reports statistics of four synthesised corner pixels. A tool that emits a number under a
  matching name is not thereby an oracle for it.

## glcm.pyradiomics_roi_zeros_bincount8
- `roi_zeros_as_data=true`, `IBSI=false`, `GLCM_GREYDEPTH=-8`, `GLCM_OFFSET=1`, on
  `bench_square8_inroi_zeros_holed` (`test_main_nyxus.h`). The setting makes the family read ROI
  membership from the mask, so the 8 pixels of intensity 0 inside it are grey levels, and bins every
  ROI pixel into 8 PyRadiomics-style bins over the ROI's own [min, max], which includes 0; the 3 holes
  of nonzero intensity stay outside. Oracle: `pyradiomics` 3.0.1 with `binCount=8`,
  `symmetricalGLCM=True`, `distances=[1]`, `force2D=True`, `weightingNorm=None`, no resampling.
  PyRadiomics averages its 4 directions; Nyxus' `*_AVE` aggregate is what is compared, and each of
  Nyxus' names for one PyRadiomics quantity is pinned to the same value.
- Used by `test_2d_glcm_roi_zeros_pyradiomics` in `test_2d_glcm_pyradiomics.h`, at `rel=1e-9` and at
  the family's logarithm band `rel=5e-3` for the entropy and information-measure features. Generator:
  `oracles/gen_texture_roi_zeros_pyradiomics.py` (re-verifies every pin).

## glrlm.pyradiomics_roi_zeros_bincount8
- `roi_zeros_as_data=true`, `IBSI=false`, `GREYDEPTH=-8`, on `bench_square8_inroi_zeros_holed`, ROI
  membership from the mask as in `glcm.pyradiomics_roi_zeros_bincount8`. Oracle: `pyradiomics` 3.0.1
  with `binCount=8`, `distances=[1]`, `force2D=True`, `weightingNorm=None`; Nyxus' `*_AVE` aggregate
  against PyRadiomics' mean over its 4 directions. The run percentage divides by the 61 pixels of the
  mask, zeros included.
- Used by `test_2d_glrlm_roi_zeros_pyradiomics` in `test_2d_glrlm_pyradiomics.h`, at `rel=1e-9` and
  `rel=5e-3` for `GLRLM_RE_AVE`. Generator: `oracles/gen_texture_roi_zeros_pyradiomics.py`.

## glszm.pyradiomics_roi_zeros_bincount8
- `roi_zeros_as_data=true`, `IBSI=false`, `GREYDEPTH=-8`, on `bench_square8_inroi_zeros_holed`, ROI
  membership from the mask as in `glcm.pyradiomics_roi_zeros_bincount8`. Oracle: `pyradiomics` 3.0.1
  with `binCount=8`, `force2D=True`; zones are 8-connected in both tools.
- Used by `test_2d_glszm_roi_zeros_pyradiomics` in `test_2d_glszm_pyradiomics.h`, at `rel=1e-9` and
  `rel=4e-3` for `GLSZM_ZE`. Generator: `oracles/gen_texture_roi_zeros_pyradiomics.py`.

## gldm.pyradiomics_roi_zeros_bincount8
- `roi_zeros_as_data=true`, `IBSI=false`, `GREYDEPTH=-8`, on `bench_square8_inroi_zeros_holed`, ROI
  membership from the mask as in `glcm.pyradiomics_roi_zeros_bincount8`: a pixel of intensity 0 is a
  dependence centre and a neighbour like any other. Oracle: `pyradiomics` 3.0.1 with `binCount=8`,
  `gldm_a=0`, `distances=[1]`, `force2D=True`.
- Used by `test_2d_gldm_roi_zeros_pyradiomics` in `test_2d_gldm_pyradiomics.h`, at `rel=1e-9` and
  `rel=2.5e-3` for `GLDM_DE`. Generator: `oracles/gen_texture_roi_zeros_pyradiomics.py`.

## ngtdm.pyradiomics_roi_zeros_bincount8
- `roi_zeros_as_data=true`, `IBSI=false`, `GREYDEPTH=-8`, on `bench_square8_inroi_zeros_holed`, ROI
  membership from the mask as in `glcm.pyradiomics_roi_zeros_bincount8`: a pixel of intensity 0 is a
  centre and enters its neighbours' averages. Oracle: `pyradiomics` 3.0.1 with `binCount=8`,
  `distances=[1]`, `force2D=True`.
- Used by `test_2d_ngtdm_roi_zeros_pyradiomics` in `test_2d_ngtdm_pyradiomics.h`, at `rel=1e-9`.
  Generator: `oracles/gen_texture_roi_zeros_pyradiomics.py`.

## ngldm.mirp_roi_zeros_fbn8
- `roi_zeros_as_data=true`, `IBSI=false`, `GREYDEPTH=-8`, on `bench_square8_inroi_zeros_holed`.
  NGLDM reads ROI membership from the mask; without the setting it also leaves a ROI pixel of
  intensity 0 out, as centre and as neighbour. The setting keeps that pixel and puts it into bin 1 of
  the 8 PyRadiomics-style bins over the ROI's own [min, max]. Oracle: `mirp` 2.6.0 with `base_discretisation_method="fixed_bin_number"`,
  `base_discretisation_n_bins=8`, `by_slice=True`, distance 1, difference level 0.
- Used by `test_2d_ngldm_roi_zeros_mirp` in `test_2d_ngldm_mirp.h`, at `rel=1e-9` and `rel=1e-6` for
  `NGLDM_DCENT` as at `ngldm.mirp_fbn20_negdepth`. Generator: `oracles/gen_texture_roi_zeros_mirp.py`.

## ngldm.mirp_level_zero_depth4
- `IBSI=false`, `GREYDEPTH=4`, default ROI membership, on `bench_square8_inroi_zeros_holed`. NGLDM's own
  positive scheme, `floor(4 x / ROI max)`, puts the 11 ROI pixels of intensity 1 at grey level 0; the
  pixels of intensity 0 are background. Oracle: `mirp` 2.6.0 with `base_discretisation_method="none"`,
  `by_slice=True`, distance 1, difference level 0, on the levels Nyxus bins to and on the ROI without its
  level-0 pixels. Generator: `oracles/gen_ngldm_mirp.py` (`--check` re-verifies every pin).
- **Three features**, `NGLDM_LGLCE`, `NGLDM_LDLGLE` and `NGLDM_HDLGLE`. They divide by the squared grey
  level, so they are means over the pixels of nonzero level. MIRP refuses a level below 1, so the ROI
  without those pixels is the one it can be asked about, and it is the same quantity: a neighbour counts
  only at an equal level, so no other pixel's dependence count reads them. The other features count the
  level-0 pixels, and this run does not judge them.
- `NGLDM_GLM` and `NGLDM_DCM`, means over every ROI pixel, are asserted here against their closed form in
  `test_2d_ngldm_analytic.h`, at `abs=1e-9`. Generator: `oracles/gen_texture_means_analytic.py`.
- Used by `test_2d_ngldm_level_zero_mirp` in `test_2d_ngldm_mirp.h`, at `rel=1e-9`. **Scope (SPEC 4):**
  the matrix and the formulas given the levels, not the binning.

## ngldm.mirp_roi_zeros_level_zero_depth8
- `roi_zeros_as_data=true`, `IBSI=false`, `GREYDEPTH=8`, on `bench_square8_inroi_zeros_holed`: the 8 ROI
  pixels of intensity 0 are ROI pixels of grey level 0, and no other intensity is. Oracle, features,
  scope and generator as at `ngldm.mirp_level_zero_depth4`.
- Used by `test_2d_ngldm_roi_zeros_level_zero_mirp` in `test_2d_ngldm_mirp.h`, at `rel=1e-9`.

## gldzm.mirp_roi_zeros_fbn8
- `roi_zeros_as_data=true`, `IBSI=false`, `GREYDEPTH=-8`, on `bench_square8_inroi_zeros`, the variant
  without holes, ROI membership from the mask as in `glcm.pyradiomics_roi_zeros_bincount8`. Oracle:
  `mirp` 2.6.0 with `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=8`,
  `by_slice=True`.
- The pixels of intensity 0 are inside the ROI here, so they shorten no distance.
- Used by `test_2d_gldzm_roi_zeros_mirp` in `test_2d_gldzm_mirp.h`, at `rel=1e-9`. Generator:
  `oracles/gen_texture_roi_zeros_mirp.py`.

## gldzm.mirp_roi_zeros_holed_fbn8
- `gldzm.mirp_roi_zeros_fbn8` on `bench_square8_inroi_zeros_holed`: the 3 holes are outside the ROI, so
  the zones beside them are at distance 1, while the pixels of intensity 0 still shorten no distance.
  Same settings, oracle configuration and generator.
- Used by `test_2d_gldzm_roi_zeros_holed_mirp` in `test_2d_gldzm_mirp.h`, at `rel=1e-9`, on all 16
  features MIRP has. Measuring the distance along the pixel's row and column alone fails the ten that read it.

## glrlm.pyradiomics_constant_roi
- `IBSI=false`, `GREYDEPTH=-8`, on `bench_constant_roi_2d`, a ROI whose pixels all have intensity 7. Its range has
  zero width, which PyRadiomics-style binning puts in grey level 1. Oracle: `pyradiomics` 3.0.1 with
  `binWidth=1`, `distances=[1]`, `force2D=True`, `weightingNorm=None`, which gives level 1 too. A `binCount` does not
  compare: `numpy.histogram` widens a zero range to [6.5, 7.5] and the intensity lands in its middle bin.
- Used by `test_2d_glrlm_constant_roi_pyradiomics` in `test_2d_glrlm_pyradiomics.h`, the 16 `_AVE` features, in RAM
  and out of core, at `abs=1e-9`, relative to a pin above 1, and `abs=4e-3` for `GLRLM_RE_AVE`, whose
  logarithm is `fast_log10()`. Generator: `oracles/gen_texture_constant_roi_pyradiomics.py`.

## glszm.pyradiomics_constant_roi
- `IBSI=false`, `GREYDEPTH=-8`, on `bench_constant_roi_2d`, a ROI whose pixels all have intensity 7. Its range has
  zero width, which PyRadiomics-style binning puts in grey level 1. Oracle: `pyradiomics` 3.0.1 with
  `binWidth=1`, `distances=[1]`, `force2D=True`, which gives level 1 too. A `binCount` does not
  compare: `numpy.histogram` widens a zero range to [6.5, 7.5] and the intensity lands in its middle bin.
- Used by `test_2d_glszm_constant_roi_pyradiomics` in `test_2d_glszm_pyradiomics.h`, all 16 features, in RAM
  and out of core, at `abs=1e-9`, relative to a pin above 1, and `abs=4e-3` for `GLSZM_ZE`, whose
  logarithm is `fast_log10()`. Generator: `oracles/gen_texture_constant_roi_pyradiomics.py`.

## gldm.pyradiomics_constant_roi
- `IBSI=false`, `GREYDEPTH=-8`, on `bench_constant_roi_2d`, a ROI whose pixels all have intensity 7. Its range has
  zero width, which PyRadiomics-style binning puts in grey level 1. Oracle: `pyradiomics` 3.0.1 with
  `binWidth=1`, `distances=[1]`, `force2D=True`, `gldm_a=0`, which gives level 1 too. A `binCount` does not
  compare: `numpy.histogram` widens a zero range to [6.5, 7.5] and the intensity lands in its middle bin.
- Used by `test_2d_gldm_constant_roi_pyradiomics` in `test_2d_gldm_pyradiomics.h`, all 14 features, in RAM
  and out of core, at `abs=1e-9`, relative to a pin above 1, and `abs=4e-3` for `GLDM_DE`, whose
  logarithm is `fast_log10()`. Generator: `oracles/gen_texture_constant_roi_pyradiomics.py`.

## gldzm.mirp_constant_roi
- `IBSI=false`, `GREYDEPTH=0`, on `bench_constant_roi_2d`, a ROI whose pixels all have intensity 7, so the
  grey level is 7. Oracle: `mirp` 2.6.0 with `base_discretisation_method="none"`,
  `by_slice=True`.
- Used by `test_2d_gldzm_constant_roi_mirp` in `test_2d_gldzm_mirp.h`, the 16 features MIRP has, in RAM and out of
  core, at `abs=1e-9`, relative to a pin above 1. Generator:
  `oracles/gen_texture_constant_roi_mirp.py`.

## ngldm.mirp_constant_roi
- `IBSI=false`, `GREYDEPTH=0`, on `bench_constant_roi_2d`, a ROI whose pixels all have intensity 7, so the
  grey level is 7. Oracle: `mirp` 2.6.0 with `base_discretisation_method="none"`,
  `by_slice=True`, NGLDM distance 1 and difference level 0.
- Used by `test_2d_ngldm_constant_roi_mirp` in `test_2d_ngldm_mirp.h`, the 17 features MIRP has, in RAM and out of
  core, at `abs=1e-9`, relative to a pin above 1. Generator:
  `oracles/gen_texture_constant_roi_mirp.py`.

## glrlm3d.pyradiomics_constant_roi
- `IBSI=false`, `GLRLM_GREYDEPTH=-8`, on `bench_constant_roi_3d`, a ROI whose voxels all have intensity 7. Its range has
  zero width, which PyRadiomics-style binning puts in grey level 1. Oracle: `pyradiomics` 3.0.1 with
  `binWidth=1`, `distances=[1]`, `weightingNorm=None`, which gives level 1 too. A `binCount` does not
  compare: `numpy.histogram` widens a zero range to [6.5, 7.5] and the intensity lands in its middle bin.
- Used by `test_3d_glrlm_constant_roi_pyradiomics` in `test_3d_glrlm_pyradiomics.h`, the 16 `_AVE` features, in RAM
  and out of core, at `abs=1e-9`, relative to a pin above 1, and `abs=4e-3` for `3GLRLM_RE_AVE`, whose
  logarithm is `fast_log10()`. Generator: `oracles/gen_texture_constant_roi_pyradiomics.py`.

## glszm3d.pyradiomics_constant_roi
- `IBSI=false`, `GLSZM_GREYDEPTH=-8`, on `bench_constant_roi_3d`, a ROI whose voxels all have intensity 7. Its range has
  zero width, which PyRadiomics-style binning puts in grey level 1. Oracle: `pyradiomics` 3.0.1 with
  `binWidth=1`, `distances=[1]`, which gives level 1 too. A `binCount` does not
  compare: `numpy.histogram` widens a zero range to [6.5, 7.5] and the intensity lands in its middle bin.
- Used by `test_3d_glszm_constant_roi_pyradiomics` in `test_3d_glszm_pyradiomics.h`, all 16 features, in RAM
  and out of core, at `abs=1e-9`, relative to a pin above 1, and `abs=4e-3` for `3GLSZM_ZE`, whose
  logarithm is `fast_log10()`. Generator: `oracles/gen_texture_constant_roi_pyradiomics.py`.

## gldm3d.pyradiomics_constant_roi
- `IBSI=false`, `GLDM_GREYDEPTH=-8`, on `bench_constant_roi_3d`, a ROI whose voxels all have intensity 7. Its range has
  zero width, which PyRadiomics-style binning puts in grey level 1. Oracle: `pyradiomics` 3.0.1 with
  `binWidth=1`, `distances=[1]`, `gldm_a=0`, which gives level 1 too. A `binCount` does not
  compare: `numpy.histogram` widens a zero range to [6.5, 7.5] and the intensity lands in its middle bin.
- Used by `test_3d_gldm_constant_roi_pyradiomics` in `test_3d_gldm_pyradiomics.h`, all 14 features, in RAM
  and out of core, at `abs=1e-9`, relative to a pin above 1, and `abs=4e-3` for `3GLDM_DE`, whose
  logarithm is `fast_log10()`. Generator: `oracles/gen_texture_constant_roi_pyradiomics.py`.

## gldzm3d.mirp_constant_roi
- `IBSI=false`, `GREYDEPTH=0`, on `bench_constant_roi_3d`, a ROI whose voxels all have intensity 7, so the
  grey level is 7. Oracle: `mirp` 2.6.0 with `base_discretisation_method="none"`,
  `by_slice=False`.
- Used by `test_3d_gldzm_constant_roi_mirp` in `test_3d_gldzm_mirp.h`, the 16 features MIRP has, in RAM and out of
  core, at `abs=1e-9`, relative to a pin above 1. Generator:
  `oracles/gen_texture_constant_roi_mirp.py`.

## ngldm3d.mirp_constant_roi
- `IBSI=false`, `GREYDEPTH=0`, on `bench_constant_roi_3d`, a ROI whose voxels all have intensity 7, so the
  grey level is 7. Oracle: `mirp` 2.6.0 with `base_discretisation_method="none"`,
  `by_slice=False`, NGLDM distance 1 and difference level 0.
- Used by `test_3d_ngldm_constant_roi_mirp` in `test_3d_ngldm_mirp.h`, the 16 features `ngldm3d.mirp_samelevels` vets, in RAM and out of
  core, at `abs=1e-9`, relative to a pin above 1. Generator:
  `oracles/gen_texture_constant_roi_mirp.py`.
