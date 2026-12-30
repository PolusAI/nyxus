# 3D first-order config matrix

The 3D first-order family has one effective configuration axis: the custom histogram bin count
read by entropy and uniformity. Percentiles are numpy's default linear sample percentiles of the
ROI voxel vector, on which the remaining statistics operate too. Fixture and loader domain are part of each
recipe because absolute-intensity features depend on them.

| Config point | Nyxus settings | Oracle mapping | Verdict |
|---|---|---|---|
| `firstorder3d.matlab_native` | `bench_ut57_3d`, label 57, default settings and float-NIfTI loader domain | MATLAB R2026a native built-ins; derived values use only defining arithmetic over built-ins | **VALID** for 30 features at `rel=1e-3`, or `rel=1e-9` for the percentile group, where `prctile(..., Method="inclusive")` takes numpy's linear ranks as Nyxus does, and for the n-1 and n dispersion pairs and the standard error, held to their own estimator |
| `firstorder3d.pyradiomics_bincount20` | `bench_compat_liver_3d`, label 1, `GREYDEPTH=-20` | PyRadiomics 3.0.1, `binCount=20`, no resampling or weighting | **VALID** for 17 features at the measured bands in the PyRadiomics report; `Variance` is `3VARIANCE_BIASED` |
| `firstorder3d.regression_ut_phantom` | `bench_ut57_3d`, label 57, default settings | No equivalent native external feature | **VALID-PRODUCTION-ONLY** for `3COVERED_IMAGE_INTENSITY_RANGE` |
| `firstorder3d.mirp_statistics` | `bench_ut57_3d`, label 57, default settings | MIRP 2.6.0 intensity-based statistics: `stat_medad`, and `stat_mean` over MIRP's own [P10, P90] window | **VALID** for `3MEDIAN_ABSOLUTE_DEVIATION` and `3ROBUST_MEAN` at `rel=1e-9` |
| `firstorder3d.robust_stats_analytic` | `bench_robust_window_rois` as voxels, in RAM and out of core, as grey levels and on the quantized slide | closed form, worked by hand | **VALID** for `3MEDIAN_ABSOLUTE_DEVIATION` and `3ROBUST_MEAN` at `rel=1e-12` |
| `firstorder3d.percentiles_analytic` | `bench_percentile_hand_samples`, defaults | closed form of numpy's linear percentile rule, worked by hand | **VALID** for 9 percentile-derived features at `abs=1e-12` |
| `firstorder3d.covered_range_analytic` | `bench_covered_range_slides` as volumes: NIfTI in RAM with and without `preserve_hu`, OME-TIFF in RAM and out of core | closed form: ROI range over the whole volume's, both on the volume's load-time map | **VALID** for `3COVERED_IMAGE_INTENSITY_RANGE` at `abs=1e-12` |
| `firstorder3d.wide_levels_analytic` | `bench_wide_grey_levels` as volumes, in RAM and out of core | closed form: sum of squares in double | **VALID** for `3ENERGY` exactly and `3ROOT_MEAN_SQUARED` at `rel=1e-12` |
| `firstorder3d.bin_edge_analytic` | `bench_bin_edge_levels` as volumes, `GREYDEPTH=100`, in RAM and out of core | closed form: four levels in four bins, one of them exactly on an inner edge | **VALID** for `3ENTROPY` and `3UNIFORMITY` at `abs=1e-12` |
| `firstorder3d.cov_analytic` | `bench_cov_estimator_rois` as voxels, in RAM and out of core, as grey levels and on the quantized slide | closed form, worked by hand: the n-1 and n standard deviations over the mean | **VALID** for `3COV` and `3COV_BIASED` at `rel=1e-12` |
| `firstorder3d.ooc_parity` | `bench_cov_estimator_rois` as voxels, out of core against in RAM, as grey levels and on the quantized slide | none: a relation between two Nyxus paths | **HOLDS** for `3HYPERSKEWNESS` and `3HYPERFLATNESS` at `rel=1e-12`; claims no oracle |

## Feature disposition

- MATLAB-only: `3COV`, `3COV_BIASED`, `3EXCESS_KURTOSIS`, `3HYPERFLATNESS`, `3HYPERSKEWNESS`,
  `3INTEGRATED_INTENSITY`, `3MODE`, `3P01`, `3P25`, `3P75`, `3P99`, `3QCOD`,
  `3STANDARD_DEVIATION`, `3STANDARD_DEVIATION_BIASED`, `3STANDARD_ERROR`,
  `3UNIFORMITY_PIU`, `3VARIANCE`. The n-1 and n dispersion pairs are held at `rel=1e-9`, below the
  1.8e-6 between them on the MATLAB fixture.
- PyRadiomics-only: `3ENERGY`, `3ENTROPY`, `3ROBUST_MEAN_ABSOLUTE_DEVIATION`, `3UNIFORMITY`.
- MIRP: `3MEDIAN_ABSOLUTE_DEVIATION`, `3ROBUST_MEAN`.
- MATLAB and PyRadiomics: `3INTERQUARTILE_RANGE`, `3KURTOSIS`, `3MAX`, `3MEAN`,
  `3MEAN_ABSOLUTE_DEVIATION`, `3MEDIAN`, `3MIN`, `3P10`, `3P90`, `3RANGE`,
  `3ROOT_MEAN_SQUARED`, `3SKEWNESS`, `3VARIANCE_BIASED` (PyRadiomics `Variance` divides by N).
- Analytic, beside the oracles above: `3P01`, `3P10`, `3P25`, `3P75`, `3P90`, `3P99`,
  `3INTERQUARTILE_RANGE`, `3QCOD` and `3ROBUST_MEAN_ABSOLUTE_DEVIATION` in
  `test_3d_firstorder_analytic.h`; `3ENERGY` and `3ROOT_MEAN_SQUARED` above 65535, and `3COV` and
  `3COV_BIASED`, in `test_3d_firstorder_analytic.{h,py}`; `3ENTROPY` and `3UNIFORMITY` on a level on
  a bin edge in `test_3d_firstorder_analytic.{h,py}`; `3MEDIAN_ABSOLUTE_DEVIATION` and
  `3ROBUST_MEAN` in `test_3d_firstorder_analytic.h`.
- Analytic only: `3COVERED_IMAGE_INTENSITY_RANGE`, which no external tool computes; also pinned on
  the ut phantom by the regression point.
- Regression-only: none.

There are no invalid production settings in this eleven-point matrix. The regression point is a
drift guard on the ut phantom; it is not an oracle claim.
