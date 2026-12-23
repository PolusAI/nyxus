# Audit: 2D intensity histogram vs a fresh MIRP run

**Verdict: all 23 quantities of the discretised (`_IDX`) family reproduce to double precision**, worst
1.3e-15 on the IBSI phantom and 1.6e-13 on a second fixture with values on bin edges and a percentile
between two bins. The five percentile-based `_VAL` features reproduce MIRP's intensity statistics of the
bin-centre image, worst 3.6e-16. Nothing in this family is asserted at a loosened band.

Covers `tests/test_2d_intensity_histogram_mirp.h` (goldens + assertions),
`tests/test_2d_intensity_histogram_common.h` (fixture) and
`tests/vetting/oracles/gen_intensity_histogram_mirp.py` (generator).

## Method

- **Tool**: mirp **2.6.0** in a conda env (`conda create -n nyxus_mirp -c conda-forge python=3.11
  mirp numpy`). MIRP is the IBSI reference implementation, so it is the second opinion on the
  published consensus rather than a PyRadiomics-shaped restatement of it.
- **Config**: `base_discretisation_method="fixed_bin_number"`, `base_discretisation_n_bins=6`,
  `by_slice=False`. Nyxus side: recipe `ih.ibsi_fbn` (`ibsi=true`, `GREYDEPTH=6`).
- **Fixture**: the IBSI phantom from `tests/test_data.h` via `ibsi_phantom.py` - all four slices as
  one ROI, 74 of the 80 pixels in mask, which is the voxel set the histogram is built over.
- **Command**: `python tests/vetting/oracles/gen_intensity_histogram_mirp.py`.
- **Gotcha**: MIRP logs at INFO onto stdout, interleaving progress lines with the golden table it
  prints. The generator calls `logging.disable(logging.INFO)`; setting a level on the root logger is
  not enough, because MIRP configures its own logger during the run.
- **Gotcha**: MIRP suffixes every column with the discretisation it was computed at
  (`ih_mean_fbn_n6`), and one run emits the GLCM/GLRLM/GLSZM/NGTDM families too. The generator
  filters on the suffix and maps by name, so a bin-count change cannot silently read the wrong
  column.

## Result table

| feature | Nyxus | fresh run | rel | verdict |
|---|---|---|---:|---|
| `IH_COEFFICIENT_OF_VARIATION_IDX` | 0.8121978584917314 | 0.8121978584917314 | 0.0e+00 | vetted |
| `IH_ENTROPY_IDX` | 1.2656115555865246 | 1.2656115555865246 | 0.0e+00 | vetted |
| `IH_EXCESS_KURTOSIS_IDX` | -0.3546204806878346 | -0.35462048068783414 | 1.3e-15 | vetted |
| `IH_INTERQUANTILE_RANGE_IDX` | 3 | 3 | 0.0e+00 | vetted |
| `IH_MAXIMUM_IDX` | 6 | 6 | 0.0e+00 | vetted |
| `IH_MAX_GRADIENT` | 8 | 8 | 0.0e+00 | vetted |
| `IH_MAX_GRADIENT_IDX` | 3 | 3 | 0.0e+00 | vetted |
| `IH_MEAN_ABSOLUTE_DEVIATION_IDX` | 1.5522279035792552 | 1.552227903579255 | 1.4e-16 | vetted |
| `IH_MEAN_IDX` | 2.1486486486486487 | 2.1486486486486487 | 0.0e+00 | vetted |
| `IH_MEDIAN_ABSOLUTE_DEVIATION_IDX` | 1.1486486486486487 | 1.1486486486486487 | 0.0e+00 | vetted |
| `IH_MEDIAN_IDX` | 1 | 1 | 0.0e+00 | vetted |
| `IH_MINIMUM_IDX` | 1 | 1 | 0.0e+00 | vetted |
| `IH_MIN_GRADIENT` | -50 | -50 | 0.0e+00 | vetted |
| `IH_MIN_GRADIENT_IDX` | 1 | 1 | 0.0e+00 | vetted |
| `IH_MODE_IDX` | 1 | 1 | 0.0e+00 | vetted |
| `IH_P10_IDX` | 1 | 1 | 0.0e+00 | vetted |
| `IH_P90_IDX` | 4 | 4 | 0.0e+00 | vetted |
| `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX` | 0.6 | 0.6 | 0.0e+00 | vetted |
| `IH_RANGE_IDX` | 5 | 5 | 0.0e+00 | vetted |
| `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX` | 1.1138338159946537 | 1.113833815994654 | 2.0e-16 | vetted |
| `IH_SKEWNESS_IDX` | 1.083820722557456 | 1.0838207225574563 | 2.0e-16 | vetted |
| `IH_UNIFORMITY_IDX` | 0.5124178232286339 | 0.5124178232286339 | 0.0e+00 | vetted |
| `IH_VARIANCE_IDX` | 3.045471146822498 | 3.045471146822498 | 0.0e+00 | vetted |

The Nyxus column is a run of the shipped library on the same 74 voxels (Python API, `ibsi=True`,
`coarse_gray_depth=6`), which reproduces the gtest fixture's histogram exactly.

## What this changes about the family's labelling

31 of these rows previously read `oracle=analytic` or `oracle=ibsi` with `source=audit` - a verdict
reached offline, with no generator in the tree behind it. All 23 `_IDX` quantities turn out to have
a real tool counterpart, so the rows now name `mirp` and point at goldens that a checked-in script
regenerates. **Nothing is demoted**; the values were right, the provenance was not.

## The one feature MIRP does not cover

`IH_ROBUST_MEAN_IDX` - the mean over the [P10,P90]-trimmed histogram - has no MIRP column and no
IBSI counterpart. The test's coverage invariant, which requires every `_IDX` feature the build
exposes to be pinned in the golden table, exempts it by name with that reason; it is vetted
analytically instead, in `intensity_histogram_2d_analytic_vetting_report.md`. That invariant is the point of the loop: without it a feature added to the
family later would be vetted by nothing while this test still passed over the table it happened to
have.

## A fixture with values on bin edges

The phantom's six levels at 6 bins never put a value on an inner bin edge, so it cannot tell IBSI's
fixed bin number, `floor(N (x - min) / (max - min))`, from a division by the rounded bin width. A
second recipe, `ih.mirp_fbn20_square12`, runs the same comparison on `bench_square12_graded` at 20
bins, where 14 of the 144 pixels sit exactly on an edge and the 5 at 181 are the ones the division
sends one bin low. Asserted by `test_2d_intensity_histogram_bin_edges_mirp`; same tool, same
generator.

| feature | Nyxus, fixed bin number | Nyxus, division by the bin width | mirp 2.6.0 | rel |
|---|---|---|---|---:|
| `IH_COEFFICIENT_OF_VARIATION_IDX` | 0.5647997157228809 | 0.5637617760139869 | 0.5647997157228808 | 2.0e-16 |
| `IH_ENTROPY_IDX` | 4.2549907959578306 | 4.2460726534915514 | 4.2549907959578306 | 0.0e+00 |
| `IH_EXCESS_KURTOSIS_IDX` | -1.2809058131059701 | -1.2608727242466893 | -1.2809058131059701 | 0.0e+00 |
| `IH_INTERQUANTILE_RANGE_IDX` | 11 | 10 | 11 | 0.0e+00 |
| `IH_MAXIMUM_IDX` | 20 | 20 | 20 | 0.0e+00 |
| `IH_MAX_GRADIENT` | 4 | 4 | 4 | 0.0e+00 |
| `IH_MAX_GRADIENT_IDX` | 20 | 20 | 20 | 0.0e+00 |
| `IH_MEAN_ABSOLUTE_DEVIATION_IDX` | 5.1542245370370363 | 5.1199845679012341 | 5.1542245370370372 | 1.7e-16 |
| `IH_MEAN_IDX` | 10.395833333333332 | 10.361111111111111 | 10.395833333333334 | 1.7e-16 |
| `IH_MEDIAN_ABSOLUTE_DEVIATION_IDX` | 5.145833333333333 | 5.1111111111111116 | 5.145833333333333 | 0.0e+00 |
| `IH_MEDIAN_IDX` | 11 | 11 | 11 | 0.0e+00 |
| `IH_MINIMUM_IDX` | 1 | 1 | 1 | 0.0e+00 |
| `IH_MIN_GRADIENT` | -3.5 | -3.5 | -3.5 | 0.0e+00 |
| `IH_MIN_GRADIENT_IDX` | 18 | 18 | 18 | 0.0e+00 |
| `IH_MODE_IDX` | 17 | 17 | 17 | 0.0e+00 |
| `IH_P90_IDX` | 18 | 18 | 18 | 0.0e+00 |
| `IH_P10_IDX` | 2.3000000000000007 | 2.3000000000000007 | 2.3000000000000007 | 0.0e+00 |
| `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX` | 0.5238095238095238 | 0.5 | 0.5238095238095238 | 0.0e+00 |
| `IH_RANGE_IDX` | 19 | 19 | 19 | 0.0e+00 |
| `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX` | 4.2486668127693772 | 4.2077580539118999 | 4.2486668127693772 | 0.0e+00 |
| `IH_SKEWNESS_IDX` | 0.0056536902318085 | 0.0099153517350618 | 0.0056536902318076 | 1.6e-13 |
| `IH_UNIFORMITY_IDX` | 0.0543016975308641 | 0.0547839506172839 | 0.0543016975308642 | 1.8e-15 |
| `IH_VARIANCE_IDX` | 34.475260416666664 | 34.119598765432102 | 34.475260416666664 | 0.0e+00 |

The skewness residual is the largest because the value is small and is a difference of nearly equal
third moments.

The 10th percentile falls between two bins on this fixture: rank 0.1 · 143 = 14.3 lies between a pixel
of bin 2 and one of bin 3. A percentile reported as a whole bin, 2, would keep bin 2 in the robust
window and give a robust MAD of 4.5128.

## The percentile-based `_VAL` features

`P10_VAL`, `P90_VAL`, `IQR_VAL`, `QCoD_VAL` and `RMAD_VAL` are statistics of the pixels' bin centres,
`lo + (i-0.5)·b`. MIRP's intensity statistics (`stat_p10`, `stat_p90`, `stat_iqr`, `stat_qcod`,
`stat_rmad`) report them when MIRP is given the image that holds each pixel's bin centre. The generator
builds that image with IBSI's fixed bin number and raises unless its P10, P90, IQR and RMAD are the
centre map of the ones MIRP's intensity histogram reports from the original image. On `square12` a
division by the bin width leaves P10 and P90 as they are and is caught by the other two. Asserted by `test_2d_intensity_histogram_percentile_values_mirp`.

| fixture | feature | Nyxus | mirp 2.6.0 | rel |
|---|---|---|---|---:|
| phantom | `IH_INTERQUANTILE_RANGE_VAL` | 2.5 | 2.5 | 0.0e+00 |
| phantom | `IH_P10_VAL` | 1.4166666666666667 | 1.4166666666666667 | 0.0e+00 |
| phantom | `IH_P90_VAL` | 3.916666666666667 | 3.916666666666667 | 0.0e+00 |
| phantom | `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL` | 0.46874999999999994 | 0.46874999999999994 | 0.0e+00 |
| phantom | `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL` | 0.92819484666221153 | 0.92819484666221119 | 3.6e-16 |
| square12 | `IH_INTERQUANTILE_RANGE_VAL` | 59.399999999999991 | 59.399999999999991 | 0.0e+00 |
| square12 | `IH_P10_VAL` | 109.72 | 109.72 | 0.0e+00 |
| square12 | `IH_P90_VAL` | 194.5 | 194.5 | 0.0e+00 |
| square12 | `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL` | 0.19285714285714284 | 0.19285714285714284 | 0.0e+00 |
| square12 | `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL` | 22.942800788954635 | 22.942800788954639 | 1.5e-16 |

## A percentile between two occupied bins, at either end

Recipe `ih.tail_rows`: two mirror-image ROIs of 30 pixels at 7 bins, with bin counts (3, 0, 0, 0, 10, 0,
17) and (17, 0, 10, 0, 0, 0, 3), and a ROI of 8 pixels at the same 7 bins with counts (2, 0, 1, 2, 1, 0,
2), whose quartiles are 2.5 and 5.5. Asserted by `test_2d_intensity_histogram_percentile_tails_mirp`.

| fixture | feature | Nyxus | mirp 2.6.0 | rel |
|---|---|---|---|---:|
| low tail | `IH_INTERQUANTILE_RANGE_IDX` | 2 | 2 | 0.0e+00 |
| low tail | `IH_INTERQUANTILE_RANGE_VAL` | 2 | 2 | 0.0e+00 |
| low tail | `IH_P10_IDX` | 4.6000000000000014 | 4.6000000000000014 | 0.0e+00 |
| low tail | `IH_P10_VAL` | 14.100000000000001 | 14.100000000000001 | 0.0e+00 |
| low tail | `IH_P90_IDX` | 7 | 7 | 0.0e+00 |
| low tail | `IH_P90_VAL` | 16.5 | 16.5 | 0.0e+00 |
| low tail | `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX` | 0.16666666666666666 | 0.16666666666666666 | 0.0e+00 |
| low tail | `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL` | 0.064516129032258063 | 0.064516129032258063 | 0.0e+00 |
| low tail | `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX` | 0.93278463648834009 | 0.93278463648834009 | 0.0e+00 |
| low tail | `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL` | 0.93278463648834009 | 0.93278463648834009 | 0.0e+00 |
| high tail | `IH_INTERQUANTILE_RANGE_IDX` | 2 | 2 | 0.0e+00 |
| high tail | `IH_INTERQUANTILE_RANGE_VAL` | 2 | 2 | 0.0e+00 |
| high tail | `IH_P10_IDX` | 1 | 1 | 0.0e+00 |
| high tail | `IH_P10_VAL` | 10.5 | 10.5 | 0.0e+00 |
| high tail | `IH_P90_IDX` | 3.4000000000000057 | 3.4000000000000057 | 0.0e+00 |
| high tail | `IH_P90_VAL` | 12.900000000000006 | 12.900000000000006 | 0.0e+00 |
| high tail | `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX` | 0.5 | 0.5 | 0.0e+00 |
| high tail | `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL` | 0.086956521739130432 | 0.086956521739130432 | 0.0e+00 |
| high tail | `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX` | 0.93278463648834009 | 0.93278463648834009 | 0.0e+00 |
| high tail | `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL` | 0.93278463648834009 | 0.93278463648834009 | 0.0e+00 |
| split quartiles | `IH_INTERQUANTILE_RANGE_IDX` | 3 | 3 | 0.0e+00 |
| split quartiles | `IH_INTERQUANTILE_RANGE_VAL` | 3 | 3 | 0.0e+00 |
| split quartiles | `IH_P10_IDX` | 1 | 1 | 0.0e+00 |
| split quartiles | `IH_P10_VAL` | 10.5 | 10.5 | 0.0e+00 |
| split quartiles | `IH_P90_IDX` | 7 | 7 | 0.0e+00 |
| split quartiles | `IH_P90_VAL` | 16.5 | 16.5 | 0.0e+00 |
| split quartiles | `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX` | 0.375 | 0.375 | 0.0e+00 |
| split quartiles | `IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL` | 0.1111111111111111 | 0.1111111111111111 | 0.0e+00 |
| split quartiles | `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX` | 1.75 | 1.75 | 0.0e+00 |
| split quartiles | `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL` | 1.75 | 1.75 | 0.0e+00 |

The second ROI's P10 and P90 are the first's P90 and P10 mirrored (`8 - x`), and the robust MAD is the
same: the 3 outlying pixels fall outside the window at either end. The third ROI is the one whose quartiles
fall between two occupied bins: quartiles rounded to the lower or to the nearest rank would give an
`IH_INTERQUANTILE_RANGE_IDX` of 4 or 2.

A ROI of two pixels has both percentiles strictly between them, so its robust window is empty. MIRP
returns NaN for the robust MAD there and Nyxus the `--noval` substitute
(`test_2d_intensity_histogram_two_pixel_robust_window_mechanics`).

## Histograms that never rise or never fall

The phantom's histogram rises and falls, so its gradient extremes start from neither end of the
range. Recipe `ih.mirp_fbn_gradient_rows` pins the four gradient features on one-row ROIs whose
histograms fall (counts 4, 2, 1), rise (1, 2, 4) and stay flat (1, 1); asserted by
`test_2d_intensity_histogram_gradients_mirp` at an absolute 1e-12.

| histogram | `IH_MAX_GRADIENT` | `_IDX` | `IH_MIN_GRADIENT` | `_IDX` |
|---|---:|---:|---:|---:|
| falling | -1 | 3 | -2 | 1 |
| rising | 2 | 3 | 1 | 1 |
| flat | 0 | 1 | 0 | 1 |

Nyxus and MIRP agree exactly on all twelve.

## What this report does and does not establish

The in-tree goldens were emitted by the generator named above, so "golden == fresh run" only shows
the pin is reproducible. The vetting claim rests on the **Nyxus vs tool** columns: two independent
implementations of the same published definitions, at the same configuration, on the same pixels.
