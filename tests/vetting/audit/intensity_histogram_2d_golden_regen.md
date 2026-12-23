# Regenerating the 2D intensity-histogram goldens

Every number pinned in `tests/test_2d_intensity_histogram_mirp.h` and in the phantom table of
`tests/test_2d_intensity_histogram_analytic.h` comes out of a checked-in generator; nothing there is
transcribed by hand. `test_2d_intensity_histogram_ibsi.h` and the small hand-derived fixtures are
the exceptions and are covered at the end. Run everything offline - CI never invokes a reference
tool.

## 1. Stand the tools up

Conda is enough; no Docker.

```bash
conda create -n nyxus_mirp   -c conda-forge python=3.11 mirp numpy
conda create -n nyxus_oracle -c conda-forge python=3.9  pyradiomics simpleitk numpy
```

The analytic generator needs numpy only, so any of these envs runs it. Record what the solver
resolved, next to the goldens:

```bash
conda run -n nyxus_mirp python -c "from importlib import metadata; print(metadata.version('mirp'))"   # 2.6.0
```

## 2. The fixture

The IBSI digital phantom, read out of `tests/test_data.h` by
`tests/vetting/oracles/ibsi_phantom.py`. There is no separate copy to prepare and none to keep in
sync: the C++ tests read the same arrays through `test_2d_intensity_histogram_common.h`.

All four slices form **one** ROI here - 74 of the 80 pixels are in mask - because the intensity
histogram is built over the whole masked voxel set rather than per slice. That is the one place this
family's fixture differs from the GLCM/GLRLM ones, which aggregate per slice.

```bash
python tests/vetting/oracles/ibsi_phantom.py
# z1: 5x6, 20 masked voxels, in-mask levels [1, 4, 6]   ...
```

## 3. Run the generators

```bash
cd tests/vetting/oracles                     # the generators import ibsi_phantom from here
conda run -n nyxus_mirp   python gen_intensity_histogram_mirp.py
conda run -n nyxus_oracle python gen_intensity_histogram_analytic.py
```

Each prints a paste-ready table body plus a provenance header line. Replace the body of
`intensity_histogram_2d_mirp_ref_vals` / `intensity_histogram_2d_analytic_phantom_ref_vals` with it,
keep the header line, rebuild `runAllTests`, run
`--gtest_filter=*INTENSITY_HISTOGRAM*`.

## 4. The configuration each generator is run at

Recipe `ih.ibsi_fbn` on the Nyxus side: `ibsi=true`, `GREYDEPTH=6`, i.e. fixed bin number with 6
bins. IBSI mode is not optional - with `ibsi=false` the whole `IH_*` family is stripped from the
output.

| | MIRP | analytic |
|---|---|---|
| discretisation | `base_discretisation_method="fixed_bin_number"`, `n_bins=6` | `floor(6·(v-lo)/(hi-lo)) + 1`, clipped to [1,6] |
| aggregation | `by_slice=False` (one ROI over all four slices) | one flat voxel list over all four slices |
| domain | bin indices and bin counts; intensity statistics of the bin-centre image for the percentile-based `_VAL` | bin centres, raw intensities |

## 5. Mapping tool names to Nyxus features

MIRP suffixes every column with the discretisation (`ih_mean_fbn_n6`), and one call emits the
GLCM/GLRLM/GLSZM/NGTDM families alongside. The mapping lives in `MIRP_TO_NYXUS` in the generator,
which filters on that suffix so a bin-count change cannot silently read the wrong column:

| Nyxus | MIRP |
|---|---|
| `IH_MEAN_IDX` / `IH_VARIANCE_IDX` | `ih_mean` / `ih_var` |
| `IH_SKEWNESS_IDX` / `IH_EXCESS_KURTOSIS_IDX` | `ih_skew` / `ih_kurt` |
| `IH_MEDIAN_IDX` / `IH_MODE_IDX` | `ih_median` / `ih_mode` |
| `IH_MINIMUM_IDX` / `IH_MAXIMUM_IDX` / `IH_RANGE_IDX` | `ih_min` / `ih_max` / `ih_range` |
| `IH_P10_IDX` / `IH_P90_IDX` / `IH_INTERQUANTILE_RANGE_IDX` | `ih_p10` / `ih_p90` / `ih_iqr` |
| `IH_MEAN_ABSOLUTE_DEVIATION_IDX` | `ih_mad` |
| `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX` | `ih_rmad` |
| `IH_MEDIAN_ABSOLUTE_DEVIATION_IDX` | `ih_medad` |
| `IH_COEFFICIENT_OF_VARIATION_IDX` | `ih_cov` |
| `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX` | `ih_qcod` |
| `IH_ENTROPY_IDX` / `IH_UNIFORMITY_IDX` | `ih_entropy` / `ih_uniformity` |
| `IH_MAX_GRADIENT` / `IH_MAX_GRADIENT_IDX` | `ih_max_grad` / `ih_max_grad_g` |
| `IH_MIN_GRADIENT` / `IH_MIN_GRADIENT_IDX` | `ih_min_grad` / `ih_min_grad_g` |
| `IH_P10_VAL` / `IH_P90_VAL` / `IH_INTERQUANTILE_RANGE_VAL` | `stat_p10` / `stat_p90` / `stat_iqr` of the bin-centre image |
| `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL` / `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL` | `stat_qcod` / `stat_rmad` of the bin-centre image |
| `IH_ROBUST_MEAN_IDX`, the rest of the `_VAL` family | *(no counterpart - analytic)* |

## 6. Convention differences to expect

- **`_VAL` is not one transform of `_IDX`.** Four conventions coexist; the table is in
  `intensity_histogram_2d_analytic_vetting_report.md`. Do not "simplify" the analytic generator by
  deriving `_VAL` from `_IDX` - five features have no such map, and writing one would make the
  oracle circular.
- **Percentiles are linear between ranks.** Both halves take `numpy.percentile`'s default method, `_IDX`
  over the bin indices and `_VAL` over the bin centres, as MIRP does. IBSI does not fix the
  interpolation; another method gives other values once a percentile falls between two bins.
- **Index base.** Every `IH_*_IDX` feature is reported 1-based, which is what IBSI quotes and what
  MIRP returns, so no offset is applied anywhere in the generators.
- **Gradients.** `IH_MAX_GRADIENT` / `IH_MIN_GRADIENT` are magnitudes over the bin-count curve and
  carry no domain, so they sit in the MIRP table despite having no `_IDX`/`_VAL` pair.

## 7. The goldens no generator produces

- **`test_2d_intensity_histogram_ibsi.h`** - published IBSI consensus (reference manual, "dig
  phantom", intensity-histogram family), not a tool run, so there is nothing to regenerate. To
  re-verify, run MIRP on the phantom at the configuration in section 4 and compare;
  `intensity_histogram_2d_ibsi_vetting_report.md` is the record of doing exactly that.
- **The 17-px tail-trimming fixture**, `intensityHistogramRobustData` in
  `test_2d_intensity_histogram_common.h` - chosen so the robust window strictly trims both tail bins,
  which the phantom does not do at the low end. Its goldens are in
  `test_2d_intensity_histogram_analytic.h`, derived from the bin counts in the comment above
  them. If you change the fixture, redo that derivation; do not read the new values off a Nyxus run.
  The robust means of the two mirror-image `ih.tail_rows` ROIs are derived the same way.
- **The 5-px `HISTOGRAM` goldens** in `test_2d_intensity_histogram_analytic.h` - raw per-bin counts `[2,1,2]` for
  `{1,1,3,5,7}` at 3 bins, derived in the comment above the test from the binning contract in
  `src/nyx/features/histogram.h`.
