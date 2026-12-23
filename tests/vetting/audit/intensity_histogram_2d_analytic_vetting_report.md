# Audit: the 2D intensity-histogram `_VAL` family against closed forms

**Verdict: 19 quantities are vetted against their closed form, 7.5e-15 off at worst.** The four
percentile features of the family (`P10_VAL`, `P90_VAL`, `IQR_VAL`, `QCoD_VAL`) are vetted against MIRP
instead, see `intensity_histogram_2d_mirp_vetting_report.md`.

Covers the phantom table in `tests/test_2d_intensity_histogram_analytic.h` and
`tests/vetting/oracles/gen_intensity_histogram_analytic.py`.

## Why the oracle is `analytic` and not a tool

MIRP and PyRadiomics both stop at the discretised histogram - bin indices and bin counts - which is
the Nyxus `_IDX` family, vetted against MIRP in
`intensity_histogram_2d_mirp_vetting_report.md`. Neither reports the same statistics carried back
into the intensity domain as histogram features, so SPEC 4's `analytic` oracle applies: closed forms
written from the published definitions, evaluated by a checked-in generator so the goldens are
reproducible rather than merely asserted.

The generator imports numpy and nothing else (`conda run -n nyxus_oracle python
gen_intensity_histogram_analytic.py`), and it recomputes the discretisation from the phantom pixels
rather than reading anything out of Nyxus.

## How `_VAL` relates to `_IDX`

Measured at recipe `ih.ibsi_fbn` on the phantom. **Four conventions coexist:**

| convention | map from `_IDX` | features | worst deviation |
|---|---|---|---:|
| bin-centre, location | `VAL = lo + (IDX-0.5)·b` | MEAN, MEDIAN, MODE, ROBUST_MEAN, P10, P90 | 2.2e-16 |
| bin-centre, scale | `VAL = b·IDX` | MAD, MEDAD, RMAD, IQR | 1.2e-16 |
| bin-centre, squared scale | `VAL = b²·IDX` | VARIANCE | 2.1e-16 |
| domain-invariant | `VAL = IDX` | SKEWNESS, EXCESS_KURTOSIS, ENTROPY, UNIFORMITY | 1.3e-15 |
| **no map exists** | — | QCoD, COV, MIN, MAX, RANGE | — |

`b` is `IH_BIN_SIZE` and `lo` the ROI minimum. So the bin-centre group *is* affine in the underlying
distribution - the centre map `c = lo + (i-0.5)·b` is affine in `i` - but each statistic carries it
with its own degree of homogeneity, which is why one blanket rule cannot cover MEAN, MAD and
VARIANCE at once.

The five features with no map are two separate cases:

- **MINIMUM, MAXIMUM, RANGE** are the untouched voxel values. `IH_MAXIMUM_VAL` is 6, the largest
  intensity in the mask; the affine image of `IH_MAXIMUM_IDX = 6` would be 5.583.
- **COV and QCoD** are ratios whose denominator carries the ROI minimum. `COV_VAL` is
  `sqrt(VARIANCE_VAL)/MEAN_VAL`, so the `b` does not cancel to anything expressible in
  `COEFFICIENT_OF_VARIATION_IDX`: `b·COV_IDX` is 0.6768 against the reported 0.6126.

## Result table

| feature | Nyxus | closed form | rel |
|---|---|---|---:|
| `IH_BIN_SIZE` | 0.8333333333333334 | 0.8333333333333334 | 0.0e+00 |
| `IH_COEFFICIENT_OF_VARIATION_VAL` | 0.6126160317845603 | 0.6126160317845603 | 0.0e+00 |
| `IH_ENTROPY_VAL` | 1.2656115555865246 | 1.2656115555865246 | 0.0e+00 |
| `IH_EXCESS_KURTOSIS_VAL` | -0.354620480687835 | -0.35462048068783236 | 7.5e-15 |
| `IH_MAXIMUM_VAL` | 6 | 6 | 0.0e+00 |
| `IH_MEAN_ABSOLUTE_DEVIATION_VAL` | 1.2935232529827128 | 1.2935232529827125 | 1.7e-16 |
| `IH_MEAN_VAL` | 2.3738738738738743 | 2.373873873873874 | 1.9e-16 |
| `IH_MEDIAN_ABSOLUTE_DEVIATION_VAL` | 0.9572072072072073 | 0.9572072072072073 | 0.0e+00 |
| `IH_MEDIAN_VAL` | 1.4166666666666667 | 1.4166666666666667 | 0.0e+00 |
| `IH_MINIMUM_VAL` | 1 | 1 | 0.0e+00 |
| `IH_MODE_VAL` | 1.4166666666666667 | 1.4166666666666667 | 0.0e+00 |
| `IH_NUM_BINS` | 6 | 6 | 0.0e+00 |
| `IH_RANGE_VAL` | 5 | 5 | 0.0e+00 |
| `IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL` | 0.9281948466622115 | 0.9281948466622112 | 3.6e-16 |
| `IH_ROBUST_MEAN_IDX` | 1.7462686567164178 | 1.7462686567164178 | 0.0e+00 |
| `IH_ROBUST_MEAN_VAL` | 2.0385572139303485 | 2.038557213930348 | 2.2e-16 |
| `IH_SKEWNESS_VAL` | 1.0838207225574554 | 1.0838207225574572 | 1.6e-15 |
| `IH_UNIFORMITY_VAL` | 0.5124178232286339 | 0.5124178232286339 | 0.0e+00 |
| `IH_VARIANCE_VAL` | 2.1149105186267354 | 2.114910518626735 | 2.1e-16 |

`SKEWNESS`, `EXCESS_KURTOSIS`, `ENTROPY` and `UNIFORMITY` are the four the generator does not
recompute independently of their `_IDX` partners - they are invariant under the centre map or depend
only on the bin counts - so MIRP vets both halves and the closed forms here only confirm the
invariance holds numerically.

## `IH_ROBUST_MEAN_IDX`

No tool and no IBSI feature reports it, so the closed form is its only oracle: the mean of the 1-based
bin indices between the 10th and the 90th percentile of the bin indices. Two independent checks hold
beside the phantom golden:

- the family's own centre map, `lo + (IDX-0.5)·b`, gives `IH_ROBUST_MEAN_VAL` to 2.2e-16;
- on small ROIs whose windows leave a tail bin out (the 17-px fixture, 44/15, and recipe `ih.tail_rows`,
  169/27 and 47/27) it equals the fraction derived from the bin counts in the comments above the
  assertions.

## What this report does and does not establish

The goldens come from the generator, so "golden == fresh run" only shows the pin is reproducible.
The vetting claim rests on the closed forms being written from the published definitions rather than
read out of `intensity_histogram.cpp`.
