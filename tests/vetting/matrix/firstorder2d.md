# 2D first-order config matrix

The 2D first-order family has one effective setting axis: histogram bin count, read by entropy and
uniformity. Percentiles are numpy's default linear sample percentiles of the ROI pixel vector, on
which the remaining statistics operate too. Slide range is part of the MATLAB recipe because
`COVERED_IMAGE_INTENSITY_RANGE` reads it.

| Config point | Nyxus settings | Oracle mapping | Verdict |
|---|---|---|---|
| `firstorder2d.matlab_native` | `bench_irregular13x18_intensity`, defaults; slide range 0..65535 for the slide-relative assertion | MATLAB R2026a native built-ins; derived values use only defining arithmetic over built-ins | **VALID** for 32 features at `rel=1e-3`, or `rel=1e-9` for the percentile group, where `prctile(..., Method="inclusive")` takes numpy's linear ranks as Nyxus does, and for the n-1 and n dispersion pairs and the standard error, held to their own estimator |
| `firstorder.pyradiomics_default` | `bench_irregular13x18_intensity`, `GREYDEPTH=64`, `IBSI=false` | PyRadiomics 3.0.1, `binCount=64`, 2D, spacing 1, label 1 | **VALID** for 17 features at the measured bands in the PyRadiomics report; `Variance` is `VARIANCE_BIASED` |
| `firstorder2d.ibsi_digital_phantom` | four-slice IBSI phantom as one ROI, default settings | published IBSI reference values | **VALID** for 14 live assertions at `rel=1e-2` |
| `firstorder2d.percentiles_analytic` | `bench_percentile_hand_samples`, defaults | closed form of numpy's linear percentile rule, worked by hand | **VALID** for 9 percentile-derived features at `abs=1e-12` |
| `firstorder2d.covered_range_analytic` | `bench_covered_range_slides`, defaults, with and without `preserve_hu`, in RAM, out of core and in memory | closed form: ROI range over the whole slide's, both on the slide's load-time map | **VALID** for `COVERED_IMAGE_INTENSITY_RANGE` at `abs=1e-12` |
| `firstorder2d.wide_levels_analytic` | `bench_wide_grey_levels`, defaults, in RAM, out of core and in memory | closed form: sum of squares in double | **VALID** for `ENERGY` exactly and `ROOT_MEAN_SQUARED` at `rel=1e-12` |
| `firstorder2d.bin_edge_analytic` | `bench_bin_edge_levels`, `GREYDEPTH=100`, in RAM, out of core and in memory | closed form: four levels in four bins, one of them exactly on an inner edge | **VALID** for `ENTROPY` and `UNIFORMITY` at `abs=1e-12` |
| `firstorder2d.cov_analytic` | `bench_cov_estimator_rois`, defaults, in RAM and out of core, as grey levels and on the quantized slide | closed form, worked by hand: the n-1 and n standard deviations over the mean | **VALID** for `COV` and `COV_BIASED` at `rel=1e-12` |
| `firstorder2d.mirp_statistics` | `bench_irregular13x18_intensity`, defaults | MIRP 2.6.0 intensity-based statistics: `stat_medad`, and `stat_mean` over MIRP's own [P10, P90] window | **VALID** for `MEDIAN_ABSOLUTE_DEVIATION` and `ROBUST_MEAN` at `rel=1e-9` |
| `firstorder2d.robust_stats_analytic` | `bench_robust_window_rois`, defaults, in RAM and out of core, as grey levels and on the quantized slide | closed form, worked by hand | **VALID** for `MEDIAN_ABSOLUTE_DEVIATION` and `ROBUST_MEAN` at `rel=1e-12` |
| `firstorder2d.regression_greydepth20` | `bench_irregular13x18_intensity`, `GREYDEPTH=20`, `IBSI=false` | no oracle at this production histogram point | **VALID-PRODUCTION-ONLY** for `ENTROPY`; its 64-bin point is vetted by PyRadiomics |

## Feature disposition

- MATLAB: 32 features in `test_2d_firstorder_matlab.h`.
- PyRadiomics: 17 features.
- MIRP: `MEDIAN_ABSOLUTE_DEVIATION` and `ROBUST_MEAN` in `test_2d_firstorder_mirp.h`.
- IBSI: 14 live assertions on the published digital phantom.
- Analytic: `P01`, `P10`, `P25`, `P75`, `P90`, `P99`, `INTERQUARTILE_RANGE`, `QCOD` and
  `ROBUST_MEAN_ABSOLUTE_DEVIATION` in `test_2d_firstorder_analytic.h`; `COVERED_IMAGE_INTENSITY_RANGE`,
  `ENERGY` and `ROOT_MEAN_SQUARED`, `ENTROPY` and `UNIFORMITY` on a level on a bin edge, `COV`
  and `COV_BIASED`, and `MEDIAN_ABSOLUTE_DEVIATION` and `ROBUST_MEAN`, in
  `test_2d_firstorder_analytic.{h,py}`.
- Regression-only: none.

There are no invalid production settings in this eleven-point matrix. The regression recipe
records a configuration gap and establishes no oracle vetting.
