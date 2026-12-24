# 3D first-order MATLAB R2026a vetting report

This report supersedes the GNU Octave audit merged in PR 449. That work correctly made the 3D
first-order family runnable and retained useful PyRadiomics evidence, but its Octave generator also
manually reconstructed several feature definitions. Those reconstructed values are not MATLAB
built-in oracle evidence under the strict convention used here.

## Current accounting

| | Count |
|---|---:|
| Nyxus 3D first-order features | 37 |
| Vetted by at least one oracle | 34 |
| Regression-only | 3 |
| MATLAB R2026a assertions | 30 |
| PyRadiomics 3.0.1 assertions | 17 |
| Features covered by both tools | 13 |

The authoritative feature × config × oracle records are in `tests/vetting/oracle_coverage.csv`.
The MATLAB pins and their owning assertion are in `tests/test_3d_firstorder_matlab.h`.

## MATLAB provenance

| | |
|---|---|
| Generator | `tests/vetting/oracles/gen_firstorder3d_matlab.m` |
| Tool | MATLAB R2026a for the definitions; values re-derived on GNU Octave 11.3.0 + statistics; the percentile rows MATLAB R2026a `prctile(..., Method="inclusive")` |
| Fixture | `tests/data/nifti/phantoms/ut_inten.nii` and `ut_mask57.nii`, label 57 |
| Recipe | `firstorder3d.matlab_native` |
| Test | `TEST_NYXUS.TEST_3D_FIRSTORDER_MATLAB` |

The generator reads the fixture and the C++ golden table from the checkout it runs in, applies the
documented reported-domain setup, evaluates the feature values, checks feature names in both
directions, prints MATLAB and C++ values side by side, and fails when a value exceeds its declared
tolerance. MATLAB is an offline golden generator; CI consumes only the checked-in full-precision
values.

The pins were re-derived when Nyxus began reporting first-order values in the volume's own
intensity domain rather than in the loader's grey levels. The fixture's volume minimum is
`-1024`, so the loader offsets by that and the intensity family adds it back: every location
statistic in the table moved by exactly `-1024`, every dispersion statistic is unchanged, and
`3COV`, `3QCOD`, `3UNIFORMITY_PIU` and `3ROOT_MEAN_SQUARED` were recomputed from their moved
parts. The re-derivation ran on GNU Octave 11.3.0 with the statistics package, over the same
built-ins the MATLAB generator names, and reproduced all 29 previous MATLAB values to 13
significant digits on the old domain first as a control.

Twenty-one features use a matching MATLAB function directly: `sum`, `kurtosis`, `max`, `mean`,
`mad`, `median`, `min`, `mode`, `prctile(..., Method="inclusive")`, `range`, `rms`, `skewness`,
`std`, or `var`. Nine use only the feature's defining arithmetic over those built-ins:

- `3COV`: `std / mean`
- `3COV_BIASED`: `std(x,1) / mean`
- `3INTERQUARTILE_RANGE`: `P75 - P25`
- `3STANDARD_ERROR`: `std / sqrt(n)`
- `3EXCESS_KURTOSIS`: `kurtosis - 3`
- `3QCOD`: `(P75 - P25) / (P75 + P25)`
- `3UNIFORMITY_PIU`: the PIU expression over `min` and `max`
- `3HYPERSKEWNESS` and `3HYPERFLATNESS`: standardized fifth and sixth central moments

No Nyxus percentile, robust-window, entropy, or uniformity implementation is reproduced
inside the MATLAB generator.

## Tolerances

| Group | Tolerance | Reason |
|---|---:|---|
| Same-definition native statistics | `rel=1e-3` | SPEC §7 tier for the same statistic on the same integer voxel vector |
| Percentiles, `3INTERQUARTILE_RANGE` and `3QCOD` | `rel=1e-9` | MATLAB `prctile(..., Method="inclusive")` and Nyxus take the same numpy-linear ranks; agreement to rounding |
| Dispersion pairs (`3COV`, `3STANDARD_DEVIATION`, `3VARIANCE` and their `_BIASED` codes) and `3STANDARD_ERROR` | `rel=1e-9` | the n-1 and n forms are 1.8e-6 to 3.6e-6 apart on these 274432 voxels, inside `rel=1e-3`; both sides take the same double arithmetic, so the tight band holds each to its own estimator. `3STANDARD_ERROR` is built on the n-1 standard deviation |
| Zero reference (`3MIN`, `3UNIFORMITY_PIU`) | `1e-3` of the voxel range | a zero reference has no relative error to take |

Both sides take sample percentiles of the same voxel vector at numpy's default `'linear'` ranks
i/(n-1), the method PyRadiomics and MIRP use: Nyxus takes them exactly, and MATLAB
`prctile(..., Method="inclusive")` is the same rule. Both sides interpolate between the same two
voxels by the same fraction, so the group is compared relatively, like every other nonzero
reference.

| Feature | Golden (`prctile` inclusive) | Nyxus |
|---|---:|---|
| `3P01` | 13 | exact |
| `3P10` | 164 | exact |
| `3P25` | 445 | exact |
| `3P75` | 1463.25 | exact |
| `3P90` | 1784 | exact |
| `3P99` | 1978 | exact |
| `3INTERQUARTILE_RANGE` | 1018.25 | exact |
| `3QCOD` | 0.53360408751473865 | exact |

The band rejects a percentile read off a 100-bin histogram, which misses these goldens by 1.3e-4
to 1.8e-1.

## Deliberate oracle boundary

Four features absent from the MATLAB table retain native PyRadiomics coverage from PR 449:
`3ENERGY`, `3ENTROPY`, `3ROBUST_MEAN_ABSOLUTE_DEVIATION`, and `3UNIFORMITY`.
`3ROBUST_MEAN_ABSOLUTE_DEVIATION` and the percentile group are also asserted against their
hand-worked closed form in `test_3d_firstorder_analytic.h`.

Three features have no MATLAB counterpart and are vetted elsewhere:

| Feature | Why not MATLAB | Oracle |
|---|---|---|
| `3COVERED_IMAGE_INTENSITY_RANGE` | Nyxus-specific slide/ROI ratio | closed form, `test_3d_firstorder_analytic.h`; also pinned as a regression on this fixture |
| `3MEDIAN_ABSOLUTE_DEVIATION` | `mad(x,1)` takes the median absolute deviation; Nyxus averages deviations about the median | MIRP, `firstorder_mirp_vetting_report.md` |
| `3ROBUST_MEAN` | `trimmean` trims by rank; Nyxus selects values through the P10/P90 thresholds | MIRP, `firstorder_mirp_vetting_report.md` |

## What was removed from the Octave path

The PR 449 Octave generator formed a P10/P90 subset and evaluated robust statistics over it, and it
constructed equal-width bins before applying the entropy and uniformity equations. It also emitted
Nyxus's mean-deviation-about-the-median formula beside Octave's different native `mad(x,1)` result.
Those calculations can be useful independent implementations, but they are not direct MATLAB or
Octave feature calls. The Python wrapper, reconstructed claims, and stale 35-feature audit are
therefore removed rather than relabeled as native MATLAB evidence.
