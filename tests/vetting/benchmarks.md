# Benchmark registry

The fixtures assertions run on, one entry each: what it is, why it exists, and what uses it
(SPEC §6.3). A `benchmark` id in `oracle_coverage.csv` must be defined here — a row naming a
fixture nobody can look up records no more than a row naming none.

Ids follow §6.3: `bench_<shape><size>_<property>` for inline fixtures, and the canonical name for
standard phantoms.

Seeded with the fixtures the 3D NGLDM rows point at, plus the two other phantoms already carrying
their own recipes, so the file is a registry rather than a single entry. Rows whose `benchmark`
column is still empty are the backlog; each family fills its own as it is revisited. The "used by"
lists are what this tree shows today — the recipe ids are the stable half.

---

## `bench_irregular13x18_intensity` — the canonical 2D first-order ROI

| | |
|---|---|
| Fixture | `pixelIntensityFeaturesTestData` in `tests/test_data.h` |
| ROI | 154 foreground pixels in a 13x18 bounding box |
| Intensity domain | integer values 11079..64090; sum 5015224 |
| Why it exists | an irregular, nonuniform ROI that exercises extrema, moments, percentiles and slide-relative range without image-loader transformations |

Recipes: `firstorder2d.matlab_native`, `firstorder.pyradiomics_default`,
`firstorder2d.mirp_statistics`, and `firstorder2d.regression_greydepth20`.
Tests: `test_2d_firstorder_{matlab,mirp,pyradiomics,regression}.h`.

---

## `bench_ut57_3d` — the segmented `ut_` phantom

| | |
|---|---|
| Files | `tests/data/nifti/phantoms/ut_inten.nii` + `tests/data/nifti/phantoms/ut_mask57.nii` |
| ROI | label **57** |
| Shape | 100×100×100 voxels at 1×1×1 spacing; the ROI is **274 432** voxels, ~27% of the volume |
| Values | float32 holding whole values only, `[-1024, 2000]`, so Nyxus loads it at one grey level per unit (a float NIfTI with fractional values would be quantized instead). The values are the floor of the phantom's original fractional ones, which is what every value pinned on it was computed from |
| Why it exists | a solid single-label 3D ROI, large enough that a 13-direction texture matrix is well populated in every direction and small enough to featurise inside a unit test |

Recipes: `firstorder3d.matlab_native`, `firstorder3d.mirp_statistics`, `firstorder3d.regression_ut_phantom`,
`ngldm3d.regression_ut_phantom`, `ngldm3d.mirp_fbn64`, `gldzm3d.regression_ut_phantom`,
`gldzm3d.mirp_fbn64`, `ngtdm3d.regression_ut_phantom`, `glszm3d.regression_ut_phantom`,
`gldm3d.regression_ut_phantom`, `gldm3d.regression_ut_phantom_nobinning`.
Tests reaching it today: `test_3d_ngldm_regression.h`, `test_3d_coverage_common.h`,
`test_3d_{glcm,gldm,gldzm,glszm,ngtdm}_regression.h`, `test_3d_firstorder_{matlab,mirp,regression}.h`,
`test_3d_morphology_matlab.h`, and the
`get_3d_segmented_phantom()` helper the 3D `_pyradiomics` files define (several of those assert on
`bench_compat_liver_3d` instead — the helper being present is not the same as the assertion using
it).

**Not interchangeable with `bench_compat_liver_3d`.** The two differ in ROI size and in the bin
counts their recipes use, so a golden pinned on one says nothing about the other. An earlier 3D GLCM
provenance comment named the wrong one of these two, which is the mistake this entry exists to
prevent.

---

## `bench_compat_liver_3d` — the COMPAT phantom, liver label

| | |
|---|---|
| Files | `tests/data/nifti/compat_int/compat_int_mri.nii` + `tests/data/nifti/compat_seg/compat_seg_liver.nii` |
| ROI | label **1** |
| Why it exists | an MRI-like intensity distribution over an anatomical segmentation — the fixture the PyRadiomics comparisons are run on, whose grey-level spread suits `binCount` binning |

Recipes: `glszm3d.pyradiomics_bincount20`.

Tests reaching it today: `test_3d_glcm_pyradiomics.h`, `test_3d_firstorder_pyradiomics.h`,
`test_3d_glszm_pyradiomics.h`, `test_3d_glszm_mechanics.h`, `test_3d_gldm_pyradiomics.h`,
`tests/python/test_nyxus.py::test_3d_glszm_compatibility`,
`tests/python/test_nyxus.py::test_3d_gldm_compatibility`.

**It is not the fixture for the family's connectivity or its IBSI branch.** Its size-zone matrix has
186 populated cells, which nobody checks by hand, and its grey levels after `binCount` binning are
contiguous 1..20, which makes the IBSI row index and the one beside it the same number. Those two
questions are asked on `bench_cube4x4x3_zcross` and `bench_cube3_gapped_levels` below.

**Its liver segmentation has background, so PyRadiomics' public extractor loads it.** Worth stating
because that is not automatic: `imageoperations.getMask()` raises "No labels found in this mask"
whenever a mask has a single unique value, and a 3D fixture whose label covers every voxel has to be
reached by constructing the feature class directly. This one does not.

**The ROI is 4 800 voxels in a 30x87x4 bounding box** at 0.677x0.677x4.8 mm spacing, and its
intensities span 212..653. Its largest single-grey-level connected component is 634 voxels, which is
why the 3D GLSZM size-zone matrix is 20x634 and mostly empty.

The 3D GLDM assertions reach past the fourteen scalars to the **dependence matrix** on this ROI: 163
non-empty cells over `Ng=20` grey levels and `Nd=15` dependences, with `Nz = Np = 4800` because
PyRadiomics allows incomplete zones and so gives every ROI voxel exactly one dependence zone. Those
numbers are properties of this benchmark, not of the family, and any other family intercepting a
matrix here should reproduce the same 4800.

Recipes: `glcm3d.pyradiomics_bincount20`, `firstorder3d.pyradiomics_bincount20`,
`gldm3d.pyradiomics_bincount20`.

---

## `bench_compat_ngtdm_3d` — the 4x4x3 NGTDM phantom

| | |
|---|---|
| Files | `tests/data/nifti/compat_int/compat_int_ngtdm_3d.nii` + `tests/data/nifti/compat_seg/compat_seg_ngtdm_3d.nii` |
| ROI | label **57**, which is every voxel |
| Shape | 4x4x3 at 1x1x1 spacing: one populated 4x4 slice of the discrete levels 1..5 between two all-zero slices, 48 voxels in total |
| Why it exists | six grey levels over 48 voxels, small enough that the whole NGTDM is 18 numbers a reader can check by hand, and constructed so that PyRadiomics' `binWidth=1` discretisation and Nyxus' numbering from 1 at the ROI's lowest land on the same level set |

Recipes: `ngtdm3d.pyradiomics_binwidth1`, `ngtdm3d.pyradiomics_binwidth1_r2`. The two differ only
in `NGTDM_RADIUS` (1 and 2). The fixture supports no third: at radius 3 a Chebyshev neighbourhood
already spans the whole 4×4×3 volume from every voxel, so radius 3 and radius 4 compute one matrix.

Tests reaching it today: `test_3d_ngtdm_pyradiomics.h`, `test_3d_ngtdm_mechanics.h`,
`tests/python/test_nyxus.py::test_3d_ngtdm_compatibility`.

**Its mask has no background, and that has a consequence.** All 48 voxels carry label 57, so
PyRadiomics' `imageoperations.getMask()` rejects it outright — `numpy.unique` on the mask has one
entry and it raises "No labels found in this mask (i.e. nothing is segmented)!". Any oracle run
against this fixture has to construct the feature class directly rather than go through
`RadiomicsFeatureExtractor`; `oracles/gen_ngtdm3d_pyradiomics.py` does.

The all-zero slices are ROI voxels, not padding. They become grey level 1 on both sides and are two
thirds of the volume, which is why `n_1 = 32` dominates the matrix.

---

## `bench_compat_ngtdm_3d_ball` — the NGTDM ball phantom

| | |
|---|---|
| Files | `tests/data/nifti/compat_int/compat_int_ngtdm_3d_ball.nii` + `tests/data/nifti/compat_seg/compat_seg_ngtdm_3d_ball.nii` |
| ROI | label **57**, a digital ball of radius 3: 123 voxels in a 7×7×7 bounding box; label **58**, two voxels at opposite corners of the volume; label **59**, a chain of three voxels at (z,y,x) = (0,0,5..7), levels 3, 0, 3, and a lone voxel at (8,0,0), level 2 |
| Shape | 9×9×9 at 1×1×1 spacing; intensities `(3x + 5y + 7z + xyz) mod 6` over the whole volume, so the ROI holds the levels 0..5 and 18 of its voxels are at 0 |
| Why it exists | a ROI that does not fill its bounding box — 64% of the ball's box is background — with ROI voxels at the same value the binned cube gives background. `bench_compat_ngtdm_3d` is its own bounding box and cannot reach either case. Labels 58 and 59 hold voxels with no ROI neighbour: all of them, and one beside three that have one |

Recipes: `ngtdm3d.pyradiomics_binwidth1_ball` (label 57); `ngtdm3d.mirp_fbn_mixed` (label 59), held
to MIRP because PyRadiomics keeps a voxel with no neighbour and Nyxus, like MIRP, follows IBSI and
leaves it out. The lone voxel's level is carried by no chain voxel, so its NGTDM row is empty and
`N_g,p` (2) is smaller than the ROI's number of levels (3). Label 58 has no voxel with a neighbour and
carries no oracle claim; `test_3d_ngtdm_isolated_voxels_mechanics` uses it for the empty-matrix path,
where MIRP's NaN agrees with Nyxus' soft-NaN value. `make_ball_phantom()` in
`oracles/gen_ngtdm3d_pyradiomics.py` defines all three, and every generator run checks the committed
files against it.

Tests reaching it today: `test_3d_ngtdm_pyradiomics.h`, `test_3d_ngtdm_mechanics.h`,
`test_3d_ngtdm_mirp.h`.

---

## `bench_compat_gldzm_3d` — the 16x16x16 GLDZM phantom

| | |
|---|---|
| Files | `tests/data/nifti/compat_int/compat_int_gldzm_3d.nii` + `tests/data/nifti/compat_seg/compat_seg_gldzm_3d.nii` |
| ROI | label **57**, 1512 voxels inside a two-voxel background margin |
| Shape | 16x16x16 at 1x1x1 spacing; a 12x12x12 cube of 2x2x2 bricks with a 6x6x6 corner cut out of it, grey levels 1..8 |
| Why it exists | its voxel values ARE the grey levels, so a MIRP run at `base_discretisation_method="none"` and a Nyxus run at `IBSI=true` compare the GLDZM and not the discretisation the two tools disagree about on a CT-like fixture |

Recipes: `gldzm3d.mirp_compat_phantom`. Tests reaching it today: `test_3d_gldzm_mirp.h`.

**Built by `oracles/gen_gldzm3d_mirp.py`, not by hand.** `--write-phantom` writes the pair; every
other run of that generator rebuilds the same volumes in memory and fails if the checked-in files
have drifted from the rule. A brick's grey level is `1 + 4*(bz%2) + 2*(by%2) + (bx%2)` over its
brick coordinates, except the brick at `(3,3,3)`, which carries 1 instead of the 8 that rule gives
it.

**Three choices, each separating one thing the family can get wrong.** The background margin makes
the ROI mask, rather than a binned intensity, the only thing that says which voxels are the ROI's.
The corner cut makes the ROI non-convex, so near the cut the shortest way out is diagonal and a
distance measured along the axes overstates it — enough to move `3GLDZM_LDE` by 15%. The `(3,3,3)`
implant touches eight level-1 bricks at a corner and nowhere else, so it is one zone with them at
26-connectivity and a zone of its own at 6- or 18-connectivity, which moves all sixteen features.
`audit/gldzm_3d_mirp_vetting_report.md` carries the negative control for each.

**The zone count is derivable without any tool**: 189 bricks less the seven the implant absorbs is
182 zones, so `3GLDZM_ZP` is 182/1512.

---

## `ibsi_digital_phantom` — the IBSI reference phantom, 4 slices

| | |
|---|---|
| Data | `ibsi_phantom_z1..z4_{intensity,mask}` in `tests/test_data.h` |
| Shape | four 2D slices; grey levels are already discrete 1..6, so no binning is applied |
| Why it exists | the fixture the published IBSI consensus values are defined on, so it is the only benchmark on which an `ibsi` assertion means anything |

Recipes: `firstorder2d.ibsi_digital_phantom`, `glcm.ibsi_identity`, `ih.ibsi_fbn`,
`gldm.ibsi_phantom_2d`, `gldzm.ibsi_phantom_2d`,
`glszm.ibsi_phantom_2d`, `ngldm.ibsi_phantom_2d`, `ngtdm.ibsi_phantom_2d`, `ngtdm.default_fbn100`.

Tests reaching it today: `test_2d_{firstorder,glcm,gldm,gldzm,glszm,ngldm,ngtdm}_ibsi.h`,
`test_2d_gldm_pyradiomics.h`, `test_2d_{gldzm,glszm,ngldm,ngtdm}_mirp.h`,
`test_2d_{glcm,gldzm,glrlm,glszm,ngtdm}_regression.h`, `test_2d_glrlm_common.h`,
`test_2d_{gldm,gldzm,glszm,intensity_histogram}_common.h`.

Aggregation matters here: the IBSI 2D-averaged values are the mean over the four slices featurised
one at a time, which is what the per-family fixtures do.

**One recipe on this fixture is not an IBSI one.** `ngtdm.default_fbn100` runs the same four slices
through Nyxus' default mode, where the intensities are re-binned to a fixed grey count instead of
using the phantom's own 1..6. The fixture is shared; the quantity is not, and no `ibsi` assertion can
be made at that recipe.

**Both aggregations are worth pinning, not just the published one.** A four-slice mean is blind to
errors in two slices that cancel: perturbing `GLDM_LDE_z1` by +0.001 and `GLDM_LDE_z3` by -0.001
leaves the mean unmoved to its last digit. Where a tool exposes the per-slice values — PyRadiomics
does, the published IBSI consensus does not — the per-slice table is the stronger assertion and the
mean is the compatibility one. `test_2d_gldm_pyradiomics.h` pins both, 14 means and 56 slice
values; `test_2d_gldzm_mirp.h` and `test_2d_glszm_mirp.h` each pin 16 means and 64 slice values
against mirp, which also exposes per-slice output, and `test_2d_ngtdm_mirp.h` pins 5 means and 20
slice values the same way.

---

## `bench_cube4x4x3_zcross` — a 4x4x3 cube whose zones cross the slices

| | |
|---|---|
| Data | `glszm_3d_zcross_volume` in `tests/test_3d_glszm_common.h`, run through `run_3d_glszm_on_volume()` |
| ROI | every non-zero voxel — 17 of the 48, over grey levels 1..4 |
| Shape | three populated 4x4 slices; nine 26-connected zones of sizes 1..3 |
| Why it exists | the family's connectivity check, on a volume whose every zone can be counted by eye — which the phantom's 186-cell matrix cannot be |

Recipes: none of its own — it is asserted under `glszm3d.pyradiomics_ibsi_gapped`'s sibling case
`TEST_3D_GLSZM_SMALLMATRIX_PYRADIOMICS`, at the family's no-binning setting.

Tests reaching it today: `test_3d_glszm_pyradiomics.h`.

**Every one of its nine zones is there to separate one neighbourhood from another**, which is the
property that makes it a fixture rather than a small input: a vertical run (dz=±1, dy=dx=0), an
in-slice diagonal, a z-edge join, a z-corner join no 18-neighbourhood makes, and two same-level
voxels two slices apart that must stay two zones. Counting under the readings this could be confused
with gives 9 zones at 26-connectivity, 10 at 18-, 13 at 6-, and 13 for a purely 2D 8-neighbour pass.

**Its predecessor had one populated slice between two empty ones**, so every `dz != 0` neighbour of
every voxel was background: 26-, 18- and 2D 8-connectivity all produced the same nine zones there,
and only 6-connectivity differed. The fixture was measuring in-slice connectivity under a 3D name.

---

## `bench_cube3_gapped_levels` — a 3x3x3 cube with grey levels 1, 3 and 5

| | |
|---|---|
| Data | `glszm_3d_gapped_volume` in `tests/test_3d_glszm_common.h`, run through `run_3d_glszm_on_volume()` |
| ROI | every non-zero voxel — 9 of the 27 |
| Shape | three populated 3x3 slices; six 26-connected zones, sizes 1..3, over three occupied grey levels |
| Why it exists | the only fixture on which the `IBSI=true` branch of `D3_GLSZM_feature::calculate()` is distinguishable from the code beside it |

Recipes: `glszm3d.pyradiomics_ibsi_gapped`.

Tests reaching it today: `test_3d_glszm_pyradiomics.h`, `test_3d_glszm_mechanics.h`.

**The gap is the whole point.** `calculate()` indexes a zone's row as `zone.first - 1` when IBSI is
on and as the position of that level in `I` when it is off, and reports `Ng` as `max(I)` against
`I.size()`. On any fixture whose occupied levels run contiguously from 1 those are the same numbers.
Here they are not, and both sides still agree: PyRadiomics reports `Ng = 5` for three occupied
levels, leaving rows 2 and 4 empty, and so does Nyxus.

**It also carries the family's connectivity questions in miniature** — a vertical pair, a level-3
zone assembled from two z-corner steps, and three level-5 voxels that are pairwise non-adjacent
(`dx = 2` in-slice, `dz = 2` across slices) and must stay three zones.

---

## `bench_cube2_constant` — a 2x2x2 cube of one intensity

| | |
|---|---|
| Data | `glszm_3d_constant_volume` in `tests/test_3d_glszm_common.h`, run through `run_3d_glszm_on_volume()` |
| ROI | all 8 voxels, every one of them intensity 7 |
| Shape | one grey level, one 26-connected zone of size 8, a size-zone matrix with a single populated cell |
| Why it exists | the smallest ROI that reaches `calculate()`'s `aux_min == aux_max` intercept, which is the one input on which this family answers nothing |

Recipes: `glszm3d.regression_constant_roi`.

Tests reaching it today: `test_3d_glszm_regression.h`.

**It is a fixture for a divergence, not for a value.** A constant-intensity ROI is fully populated
and has sixteen finite features over it — on this cube `SAE = 1/64`, `LAE = 64`, `ZE = 0`, `GLV = 0`,
`ZP = 1/8` — and Nyxus returns the soft-NaN sentinel for all sixteen instead. The assertions pin the
sentinel, so they will fail the day the intercept is narrowed, which is the point:
`tests/vetting/matrix/glszm3d.md` dispositions the cell `VALID-prod-only` rather than `INVALID`, and
records that what it pins is a known defect.

**Its intensity is 7 and its sentinel is `-98765`, both deliberately.** A zone landing on the wrong
row is a visibly wrong level at 7, and a sentinel of `-98765` cannot be satisfied by the zero-filled
buffer `initialize_fvals()` hands `calculate()` — a default `0.0` sentinel would let a feature that
was never written pass.

**Not interchangeable with the family's other small cubes.** `bench_cube4x4x3_zcross` and
`bench_cube3_gapped_levels` both carry several grey levels, so neither reaches the intercept at all.

---

## `bench_glszm_3d_two_large_zones` — two 3D zones whose squared size is 2^32

| | |
|---|---|
| Data | built inline in `test_3d_glszm_large_zone_size_emphasis_analytic()` (`tests/test_3d_glszm_analytic.h`) |
| ROI | all 131,072 voxels of a 64×64×32 volume, slices 0-15 at intensity 1 and slices 16-31 at 2 |
| Shape | two 26-connected zones of `L = 65,536` voxels, so the size-zone matrix has two cells, both in column `L` |
| Why it exists | `L^2 = 2^32` wraps to exactly 0 in 32 bits, read signed or unsigned, so `3GLSZM_SAE = 1/L^2` and `3GLSZM_LAE = L^2` are right only if the square of the zone size is taken in double |

Recipes: `glszm3d.analytic_two_large_zones`.

Tests reaching it today: `test_3d_glszm_analytic.h`.

**One of six 32-bit range fixtures.** Each of the six below is built so that a squared term of a
size-zone or run-length emphasis lies past the 32-bit range while every feature it feeds keeps a
closed form. A zone or run of `L >= 46,341` puts `L^2` past `INT_MAX`, but up to `L = 65,535` a
compiler that reads the overflowed product as unsigned still gets `L^2` exactly, so the zone and
run fixtures use `L = 65,536`, whose square `2^32` wraps to 0 in 32 bits however the product is
read. A grey level `G >= 65,536` puts `G^2` past `UINT_MAX`. All are read with no binning (2D at `IBSI=true`, 3D at a
family grey depth of 0), so the levels written are the levels used. Each carries two levels, because
a ROI of one intensity is intercepted before any matrix is built. Each has its own recipe, named on
its `Recipes:` line, and its own `analytic` rows in the registry.

---

## `bench_glszm_2d_two_large_zones` — two 2D zones whose squared size is 2^32

| | |
|---|---|
| Data | `make_glszm_2d_two_large_zones()` in `tests/test_2d_glszm_analytic.h` |
| ROI | a 256×512 rectangle, the top half at intensity 1 and the bottom half at 2 |
| Shape | two zones of `L = 65,536` pixels |
| Why it exists | `GLSZM_SAE = 1/L^2` and `GLSZM_LAE = L^2`, with `L^2 = 2^32`, which wraps to 0 in 32 bits |

Recipes: `glszm.analytic_two_large_zones`.

Tests reaching it today: `test_2d_glszm_analytic.h`.

---

## `bench_glrlm_2d_two_long_runs` — two 2D runs of 65,536 pixels

| | |
|---|---|
| Data | built inline in `test_2d_glrlm_long_run_emphasis_analytic()` (`tests/test_2d_glrlm_analytic.h`) |
| ROI | one row of 131,072 pixels, the left half at intensity 1 and the right half at 2 |
| Shape | at 0 degrees, two runs of `L = 65,536`, one per level |
| Why it exists | the six run-length emphases in all 4 directions and their `_AVE`, with `L^2 = 2^32`, which wraps to 0 in 32 bits |

Recipes: `glrlm.analytic_two_long_runs`.

Tests reaching it today: `test_2d_glrlm_analytic.h`.

---

## `bench_glrlm_2d_high_grey_pair` — two 2D pixels at 1 and 70,000

| | |
|---|---|
| Data | built inline in `test_2d_glrlm_high_grey_level_emphasis_analytic()` (`tests/test_2d_glrlm_analytic.h`) |
| ROI | two adjacent pixels at intensities 1 and `G = 70,000` |
| Shape | two runs of length 1 in every direction |
| Why it exists | the six grey-level emphases in all 4 directions, with `G^2` past `UINT_MAX` |

Recipes: `glrlm.analytic_high_grey_pair`.

Tests reaching it today: `test_2d_glrlm_analytic.h`.

---

## `bench_percentile_hand_samples` — two one-row sample sets worked by hand

| | |
|---|---|
| Data | built inline by `firstorder_2d_analytic_values()` (`tests/test_2d_firstorder_analytic.h`) and `firstorder_3d_analytic_values()` (`tests/test_3d_firstorder_analytic.h`) |
| ROI | one row of five pixels/voxels carrying {4, 10, 1, 3, 2}, and one of four carrying {5, 9, 5, 5}, unsorted |
| Shape | n = 5, rank h = 4q, sorted {1, 2, 3, 4, 10}; n = 4, rank h = 3q, sorted {5, 5, 5, 9} |
| Why it exists | the percentiles, IQR, QCOD and robust mean absolute deviation by numpy's linear rule, small enough to work every value by hand |

Recipes: `firstorder2d.percentiles_analytic`, `firstorder3d.percentiles_analytic`.

Tests reaching it today: `test_2d_firstorder_analytic.h`, `test_3d_firstorder_analytic.h`.

**Each set discriminates a different way of getting a percentile wrong.** In the first, the
upper percentiles interpolate across the wide gap from 4 to 10 (P90 = 7.6, P99 = 9.76), where a
value read off a binned histogram lands in the right bin but not on the interpolated rank, and a
rank taken as n q instead of (n-1) q lands elsewhere; P01 and P10 share the lower rank 0, so a pass
that resolves the ranks out of order is caught too. In the second, repeated values sit in one
histogram entry: every rank up to 2 lands on a 5, P75 = 6 interpolates from the third 5 to the 9,
and the robust window [P10, P90] = [5, 7.8] holds only the 5s.

---

## `bench_ih_tail_rows` — one-row ROIs whose percentiles fall between occupied bins

| | |
|---|---|
| Data | `ih_low_tail_values`, `ih_high_tail_values` and `ih_split_quartiles_values` in `tests/test_2d_intensity_histogram_common.h`; `oracles/gen_intensity_histogram_mirp.py` holds the same values and checks them against the header |
| ROI | one row of 30 pixels: 3 at 10, 10 at 14 and 17 at 17; and its mirror image, 17 at 10, 10 at 12 and 3 at 17; and one row of 8 pixels: 10, 10, 12, 13, 13, 14, 17, 17 |
| Shape | range 7 at 7 bins, bin width 1; occupied bins 1, 5, 7, then 1, 3, 7, then 1, 3, 4, 5, 7 |
| Why it exists | an interpolated percentile that falls between two occupied bins, P10 = 4.6 in the first and P90 = 3.4 in the second, with the 3 outlying pixels outside the robust window; in the third both quartiles do, 2.5 and 5.5 |

Recipes: `ih.tail_rows`.

Tests reaching it today: `test_2d_intensity_histogram_mirp.h`, `test_2d_intensity_histogram_analytic.h`.

---

## `bench_covered_range_slides` — fractional slides whose range off-mask pixels set

| | |
|---|---|
| Data | written at test time by `tests/python/test_2d_firstorder_analytic.py` (40x40 float32 TIFF) and `tests/python/test_3d_firstorder_analytic.py` (6x20x20 float32 NIfTI and OME-TIFF); hand-set slides `covered_range_offset_slide()` and `covered_range_quantized_slide()` (`tests/test_2d_firstorder_common.h`) |
| ROI | the half-unit slide: off-mask 50, one pixel at -0.5 and one at 99.5, a 30x30 (4x14x14) ROI over 24.5 .. 74.5 in steps of 0.5; the quarter-unit slide: 50.25 everywhere, -0.75 and 99.75 at two corners; an in-memory uint32 array with off-mask 10 and 210 around a ROI over 60 .. 160 |
| Shape | covered range 0.5 for the ROIs, 1 for whole-slide and whole-volume runs |
| Why it exists | COVERED_IMAGE_INTENSITY_RANGE divided by every pixel's range, not the mask's, and with both ranges on the slide's own load-time map |

Recipes: `firstorder2d.covered_range_analytic`, `firstorder3d.covered_range_analytic`.

Tests reaching it today: `test_2d_firstorder_analytic.h`, `test_3d_firstorder_analytic.h`,
`python/test_2d_firstorder_analytic.py`, `python/test_3d_firstorder_analytic.py`.

**Each slide discriminates one way of taking the slide range wrong.** The off-mask pixels below and
above the ROI make a range read from the mask alone the ROI's own, which reads 1 instead of 0.5.
The half-unit slide's values lie on the grid of both load-time maps a real-valued slide takes (the
quantized map's steps, 0.005 over the mask's range and 0.01 over the whole slide's, and the offset
map's whole units under `preserve_hu`), so the ratio is the same 0.5 on both. The quantized map of a
segmented run spans the mask alone, so the off-mask ends lie past its clamps. The quarter-unit slide is off the offset map's grid: rounding stores its ends 101
levels apart against a span of 100.5 in its own units, so a slide range taken in those units reads
1.004975 for a whole-slide run.

---

## `bench_cov_estimator_rois` — ROIs where the n and n-1 dispersions differ visibly

| | |
|---|---|
| Data | built inline by `test_2d_firstorder_cov_biased_analytic()` and `test_3d_firstorder_cov_biased_analytic()` (`tests/test_2d_firstorder_analytic.h`, `tests/test_3d_firstorder_analytic.h`) |
| ROI | a one-row ROI carrying {2, 4, 4, 4, 5, 5, 7, 9} as grey levels, and the same set scaled by 1000 on the quantized slide of `covered_range_quantized_slide()` |
| Shape | the n-1 and n coefficients of variation 7% apart |
| Why it exists | COV_BIASED and 3COV_BIASED on every path that computes them -- the grey-level pass in RAM and out of core, and the source-domain pass of a quantized slide -- with an n-1 slip far outside the band |

Recipes: `firstorder2d.cov_analytic`, `firstorder3d.cov_analytic`.

Tests reaching it today: `test_2d_firstorder_analytic.h`, `test_3d_firstorder_analytic.h`.

---

## `bench_robust_window_rois` — ROIs that separate the robust mean's window rules

| | |
|---|---|
| Data | built inline by `test_2d_firstorder_robust_stats_analytic()` and `test_3d_firstorder_robust_stats_analytic()` (`tests/test_2d_firstorder_analytic.h`, `tests/test_3d_firstorder_analytic.h`) |
| ROI | one-row ROIs carrying {1, ..., 9, 31, 101} and {1, 2, 3, 4, 10}, unsorted, as grey levels, and the first set scaled by 1000 on the quantized slide of `covered_range_quantized_slide()` |
| Shape | P10 and P90 fall on samples (2 and 31) in the first set and between samples (1.4 and 7.6) in the second |
| Why it exists | ROBUST_MEAN and MEDIAN_ABSOLUTE_DEVIATION on every path that computes them. The first set's mean is 25/3 with the window's ends and 6 without; trimming a tenth of the second set's five samples at each end by rank would drop none and give 4, not 3. The median of the deviations is 3 and 1 where their mean is 141/11 and 11/5 |

Recipes: `firstorder2d.robust_stats_analytic`, `firstorder3d.robust_stats_analytic`.

Tests reaching it today: `test_2d_firstorder_analytic.h`, `test_3d_firstorder_analytic.h`.

---

## `bench_edge_two_pixel_contour` — the smallest contour for the edge standard deviations

| | |
|---|---|
| Data | built inline by `test_2d_morphology_edge_stddev_two_pixel_contour_invariant` (`tests/python/test_2d_morphology_invariant.py`): a 5x6 uint32 image and label, also written as TIFF |
| ROI | two pixels of grey levels 10 and 20 at (2, 2) and (3, 2), background 0 |
| Shape | a two-pixel contour, the smallest on which the n-1 standard deviation is defined; the n and n-1 forms differ by a factor sqrt(2) |
| Why it exists | EDGE_STDDEV_INTENSITY_BIASED against EDGE_STDDEV_INTENSITY on the contour traced in RAM and on the one traced out of core |

Recipes: `morphology.edge_stddev_estimators`.

Tests reaching it today: `python/test_2d_morphology_invariant.py`.

---

## `bench_wide_grey_levels` — grey levels whose squares exceed 32 bits

| | |
|---|---|
| Data | built inline by `assert_2d_energy_exact()` and `assert_3d_energy_exact()` (`tests/test_2d_firstorder_analytic.h`, `tests/test_3d_firstorder_analytic.h`), and written at test time by the two `test_*_firstorder_analytic.py` files |
| ROI | a one-row ROI carrying {100000, 70000, 65536, 3, 3000000}; uint32 ROIs reaching 100000 in steps of 37; the 16-bit negative cases {65535, 40000, 3, 1} and ROIs reaching 65535 |
| Shape | sums of squares up to about 9.0e12, integers below 2^53 |
| Why it exists | ENERGY and ROOT_MEAN_SQUARED in RAM and out of core, 2D and 3D, at grey levels whose squares a 32-bit product wraps |

Recipes: `firstorder2d.wide_levels_analytic`, `firstorder3d.wide_levels_analytic`.

Tests reaching it today: `test_2d_firstorder_analytic.h`, `test_3d_firstorder_analytic.h`,
`python/test_2d_firstorder_analytic.py`, `python/test_3d_firstorder_analytic.py`.

---

## `bench_bin_edge_levels` — a ROI level exactly on an inner bin edge

| | |
|---|---|
| Data | built inline by `assert_2d_firstorder_four_bins()`, `assert_3d_firstorder_four_bins()` and `test_2d_intensity_histogram_bin_counts_edge_analytic()` (`tests/test_2d_firstorder_analytic.h`, `tests/test_3d_firstorder_analytic.h`, `tests/test_2d_intensity_histogram_analytic.h`), and at test time by the two `test_*_firstorder_analytic.py` files and `test_2d_intensity_histogram_analytic.py` |
| ROI | four levels {10, 38, 39, 110}; the negative case {10, 38, 39, 113} |
| Shape | at 100 bins the first ROI spans 100 units, one per bin, so 39 lies exactly on the edge that opens bin 29 and 38 is alone in bin 28; over 103 units no level but the ends lies on an edge |
| Why it exists | ENTROPY, UNIFORMITY and HISTOGRAM, 2D and 3D, in RAM and out of core, on a level that a division before the multiplication sends one bin low |

Recipes: `firstorder2d.bin_edge_analytic`, `firstorder3d.bin_edge_analytic`.

Tests reaching it today: `test_2d_firstorder_analytic.h`, `test_3d_firstorder_analytic.h`,
`test_2d_intensity_histogram_analytic.h`, `python/test_2d_firstorder_analytic.py`,
`python/test_3d_firstorder_analytic.py`, `python/test_2d_intensity_histogram_analytic.py`.

---

## `bench_glrlm_3d_two_long_runs` — two 3D runs of 65,536 voxels

| | |
|---|---|
| Data | built inline in `test_3d_glrlm_long_run_emphasis_analytic()` (`tests/test_3d_glrlm_analytic.h`) |
| ROI | a 131,072×1×1 line, the first half at intensity 1 and the second at 2 |
| Shape | along x, direction slot 12, two runs of `L = 65,536`, one per level |
| Why it exists | the six run-length emphases in all 13 directions and their `_AVE`, with `L^2 = 2^32`, which wraps to 0 in 32 bits |

Recipes: `glrlm3d.analytic_two_long_runs`.

Tests reaching it today: `test_3d_glrlm_analytic.h`.

---

## `bench_ooc_volume8x90x90` — a volume past a 1 MB memory limit

| | |
|---|---|
| Data | `_make_volume_pair()` in `tests/python/test_3d_ooc_invariant.py`, written as an OME-TIFF pair per test |
| ROI | one label filling the volume, 64,800 voxels |
| Shape | 8×90×90 (z, y, x), intensity `1 + x + 256 y + 10000 z` |
| Why it exists | its in-memory footprint passes `ram_limit=1`, so one volume runs in RAM and out of core, and its intensity varies along all three axes |

Recipes: `glrlm3d.ooc_parity`. No oracle row uses it.

---

## `bench_glrlm_3d_high_grey_pair` — two 3D voxels at 1 and 70,000

| | |
|---|---|
| Data | built inline in `test_3d_glrlm_high_grey_level_emphasis_analytic()` (`tests/test_3d_glrlm_analytic.h`) |
| ROI | two adjacent voxels at intensities 1 and `G = 70,000` |
| Shape | two runs of length 1 in every one of the 13 directions |
| Why it exists | the six grey-level emphases in all 13 directions, with `G^2` past `UINT_MAX`; `3GLRLM_HGLRE` converts the level to double before squaring it in every version of the code, so for it the fixture pins the value without telling a 32-bit square from a double one |

Recipes: `glrlm3d.analytic_high_grey_pair`.

Tests reaching it today: `test_3d_glrlm_analytic.h`.

---

## `bench_constant_roi_3d` — a nonempty ROI of one intensity

| | |
|---|---|
| Data | built inline in `test_3d_gldm_constant_roi_regression()` (`tests/test_3d_gldm_regression.h`) |
| ROI | one label filling the whole cube |
| Shape | 4×4×3 voxels, every voxel intensity **7**, so `aux_min == aux_max` |
| Why it exists | the degenerate ROI a texture family has to have an answer for. It is the smallest fixture on which `aux_min == aux_max` holds while the ROI is *not* blank, which is the case Nyxus and PyRadiomics answer differently |

Recipes: `gldm3d.regression_constant_roi`.

Tests reaching it today: `test_3d_gldm_regression.h`.

**Reachable in production, and the fixture is deliberately tiny.** Any segmentation over a flat
region produces this shape, and 4×4×3 is small enough that PyRadiomics' whole dependence matrix on
the same voxels fits in the recipe entry — `[8, 20, 16, 4]` over one grey level — so the divergence
is stated in numbers rather than in prose. The intensity value itself carries nothing: any single
value reaches the same guard.

**Not interchangeable with `bench_cube2_constant`.** That cube is 2x2x2, so every voxel has the same
26-neighbourhood count and PyRadiomics' dependence matrix over it is a single cell. This one spreads
the same eight-voxel idea over four dependence values, which is what lets the negative control below
check the dependence axis rather than one number.

---

## `bench_volmin_3d` — a 3D ROI holding the volume's lowest intensity

| | |
|---|---|
| Files | `tests/data/nifti/phantoms/volmin_inten.nii` + `tests/data/nifti/phantoms/volmin_mask.nii` |
| ROI | label **1**, an ellipsoid of 560 voxels in an 8x12x12 bounding box of 1152 cells, so the box has background in its corners |
| Shape | 8x14x14 int16 voxels at 1x1x1 spacing. ROI voxels at `-1024 + 25 ((3x + 5y + 7z + xyz) mod 17)`, 17 levels over [-1024, -624], 31 of them at -1024; every other voxel at `-600 + ((x + 2y + 3z) mod 50)` |
| Why it exists | its ROI carries the volume's lowest intensity, -1024, and nothing else does. Nyxus stores a volume offset by its lowest intensity, so those ROI voxels are stored as 0, the value the background cells of the bounding box hold. A 3D texture family has to bin them like any other ROI voxel and leave the background out |

Recipes: `glcm3d.pyradiomics_volmin_bincount8`, `glrlm3d.pyradiomics_volmin_bincount8`,
`gldm3d.pyradiomics_volmin_bincount8`, `glszm3d.pyradiomics_volmin_bincount8`,
`gldzm3d.mirp_volmin_fbn8`, `ngldm3d.mirp_volmin_fbn8`, `ngldm3d.mirp_volmin_level_zero_depth8`,
`ngldm3d.mirp_volmin_level_zero_raw`.

Tests reaching it today: `tests/python/test_3d_{glcm,glrlm,gldm,glszm}_pyradiomics.py` and
`tests/python/test_3d_{gldzm,ngldm}_mirp.py`, each in RAM and out of core (the out-of-core side writes
the same stored intensities as an OME-TIFF Z-stack and streams it at `ram_limit=0`, because the NIfTI
loader delivers a volume in one read).

**Built by `oracles/volmin_phantom.py`, not by hand.** `--write` writes the three files; a plain run,
and every one of the six generators above, fails if the checked-in files differ from what
`volmin_phantom.build()` produces. The generators load the module from there and read the ROI's own
intensities, so PyRadiomics and MIRP judge the binning rather than inherit it.

**At 8 bins the bin width is 50**, so every other ROI level sits exactly on a bin edge, and the ROI
populates all eight bins: -1024 and -999 are bin 1, and the top bin holds -674, -649 and the ROI
maximum -624, which the last bin's closed upper edge takes in.

**Read beside its control.** The pins hold on both; a family that bins a stored 0 to level 0, or
shifts every level by one, misses them here and still meets them on `bench_volmin_ctrl_3d`.

---

## `bench_volmin_ctrl_3d` — the same ROI, its volume's minimum moved outside the box

| | |
|---|---|
| Files | `tests/data/nifti/phantoms/volmin_ctrl_inten.nii` + `tests/data/nifti/phantoms/volmin_mask.nii` |
| ROI | label **1**, the same 560 voxels at the same intensities as `bench_volmin_3d` |
| Shape | `bench_volmin_3d` with one voxel outside the ROI's bounding box, (z, y, x) = (0, 0, 0), at -2000 |
| Why it exists | the volume's lowest intensity is then not the ROI's, so no ROI voxel is stored as 0 while the ROI's intensities, and with them every oracle value, stay as they are |

Recipes: the six `bench_volmin_3d` lists. Tests reaching it today: the same six files, each
parametrized over both phantoms.

**The oracle values are the same on both phantoms, bit for bit**, and each generator checks that on
every run, so one table pins both. That is what makes the pair a control: a difference between the
two Nyxus runs is a difference in how a stored 0 is binned, and nothing else.

---

## `bench_ellipsoid6x40x40_boxbg_3d` — an ellipsoid ROI with background in its box

| | |
|---|---|
| Data | built inline in `tests/python/test_3d_glcm_analytic.py` (`_ellipsoid()`, `_volume()`), written as an OME-TIFF pair |
| ROI | 2256 voxels of an ellipsoid in a 6x40x40 volume, inside a 6x26x26 bounding box of 4056 cells |
| Shape | intensities `1 + (7x + 13y + 29z) mod 200` on the ROI, 0 elsewhere; none of the ROI's is 0 |
| Why it exists | MATLAB-style binning sends intensity 0 to level 1, the level the ROI's darkest voxels take too, so on a ROI that leaves background in its bounding box only the voxel cloud says which cells are the ROI's. 3D GLCM at the default coarse grey depth is asserted against the co-occurrence definition on it |

Recipes: `glcm3d.analytic_matlab_background`.

Tests reaching it today: `tests/python/test_3d_glcm_analytic.py::test_3d_glcm_matlab_background_analytic`.
Its negative case, `test_3d_glcm_matlab_box_analytic`, runs a 4x38x38 box ROI that fills its
bounding box and so holds whether or not the background is counted.

---

## `bench_dsb2018_2d` — four DSB2018 nuclei ROIs

| | |
|---|---|
| Data | `dsb_data` in `tests/test_dsb2018_data.h`, loaded by `load_test_roi_data()` in `test_main_nyxus.h` |
| ROI | the whole image is the ROI in each case — no mask, no background inside the bounding box |
| Shape | four 8-bit crops, 10×9, 16×14, 11×17 and 13×15 pixels; nuclei from the 2018 Data Science Bowl set |
| Why it exists | real-image intensity texture at a size a unit test can carry as a literal, on four ROIs with different aspect ratios and different amounts of zero border — which is what makes it a spread rather than one shape |

Recipes: `gabor.cpp_static_defaults`, `gabor.python_raw_defaults`.

Tests reaching it today: `test_2d_gabor_skimage.cc`, `test_2d_gabor_mechanics.h`.

**These ROIs are small relative to a Gabor kernel, and that is load-bearing rather than incidental.**
At `gamma = 0.1` the analytic filter runs to hundreds of pixels a side while these ROIs are 9–17
pixels, so Nyxus' 16×16 crop decides most of the value. A benchmark swap here does not preserve the
goldens' meaning — see `audit/gabor_2d_skimage_vetting_report.md` §4.1.

---

## `bench_square12_graded` — a 12x12 ROI whose levels land on bin edges

| | |
|---|---|
| Data | `Nyxus::make_2d_square12_graded_phantom()` in `tests/test_main_nyxus.h` |
| ROI | the 12x12 interior of a 14x14 frame, at levels `100 + 3 ((7x + 11y + xy) mod 37)` |
| Shape | 36 distinct levels over 100-208; at 20 PyRadiomics-style bins (range 108, bin width 5.4) the interior bin edges fall at 127, 154 and 181, and 14 of the 144 pixels sit exactly on one: 5 at 127, 4 at 154, 5 at 181 |
| Why it exists | the smallest fixture that separates IBSI's fixed bin number, `floor(n (x - min) / (max - min)) + 1`, from a formula that divides by the bin width, `floor((x - min) / ((max - min) / n)) + 1`: the 5 pixels at 181 are the ones that division sends one bin low, while it gets 127 and 154 right. The IBSI phantom has six levels, which 20 bins leave where they are, and the segmented 3D phantom (`bench_ut57_3d`) has 2736 ROI voxels on a bin edge at 20 bins but an exact bin width of 100, so neither can show this |

Recipes: `ngldm.mirp_fbn20_negdepth`, `gldzm.mirp_fbn20_negdepth`, `ih.mirp_fbn20_square12`.

Tests reaching it today: `test_2d_ngldm_mirp.h`, `test_2d_ngldm_mechanics.h`, `test_2d_gldzm_mirp.h`,
`test_2d_intensity_histogram_mirp.h`.

It lives in `test_main_nyxus.h` because three families read it (SPEC 6.3.1).
`oracles/square12_graded.py` builds the same array for MIRP, and `oracles/gen_ngldm_mirp.py`,
`oracles/gen_gldzm_mirp.py` and `oracles/gen_intensity_histogram_mirp.py` all load it from there; each
of them compares the formula in the header with its own on every run, `--check` included. It fills its bounding box, so a GLDZM zone's border distance on
it is the distance to the frame; `bench_disk15_holed` is the fixture for that distance.

---

## `bench_disk15_holed` -- a disk with a hole, for the distance to the ROI border

| | |
|---|---|
| Data | `gldzm_2d_disk15_holed_levels` in `tests/test_2d_gldzm_common.h`, loaded by `load_gldzm_2d_disk15_holed_roi()` |
| ROI | a disk of radius 7 in a 15x15 box, 160 pixels, at levels 1..5 in 3x3 patches; one pixel, row 5 and column 9, is left out of the mask |
| Shape | 25 zones, at distances 1, 2 and 4. For 20 pixels the nearest pixel outside the ROI is on neither their row nor their column |
| Why it exists | an ROI that fills its bounding box has the same border distance under any definition. Here a distance that counts one step too many beside the outside, and one that looks along the row and the column alone, both change zones' distances |

Recipes: `gldzm.mirp_disk15_holed`, `gldzm.loose_box`.

Tests reaching it today: `test_2d_gldzm_mirp.h`, `test_2d_gldzm_invariant.h`.

`oracles/gen_gldzm_mirp.py` reads the table from the header.

---
## `bench_scene7_5roi_enclosed` — five labelled ROIs in one 7×7 scene

| | |
|---|---|
| Data | `neighborhood2d_scene_labels` in `tests/test_data.h`, built into a `roiData` map by `calculate_neighbor_feature_values()` in `tests/test_2d_neighbor_common.h` |
| ROI | five of them — labels 1–5, 27 pixels total, all in one scene |
| Shape | a 7×7 footprint spanning x 2–8, y 2–8: label 1 is the 3×3 centre block, labels 2–5 are 2×2 and 2×3 blocks placed left, above, right and below it |
| Why it exists | the neighbour graph is a property of a *scene*, not of a single ROI, so this is the smallest fixture on which every neighbour quantity is non-degenerate — one ROI with four neighbours and four with exactly one each |

Recipes: `neighbor.scene2d_radius1`.

Tests reaching it today: `test_2d_neighbor_{cellprofiler,analytic,regression,invariant}.h`,
`tests/python/test_2d_neighbor_invariant.py`.

**Label 1 being fully enclosed is the load-bearing property, not a layout accident.** It is the only
ROI whose every contour pixel is 8-adjacent to some neighbour, which is what makes
`PERCENT_TOUCHING = 100` a closed form rather than a snapshot, and it is the only ROI with two
in-radius neighbours — so it is also the only one where `CLOSEST_NEIGHBOR2_*` is anything but a
structural zero. Shrinking the scene or moving one block off label 1 costs both assertions.

---

## `bench_shape8_concave_holed` — one concave 26-pixel ROI with an interior hole

| | |
|---|---|
| Data | `shape2d_morphology_mask` + `shape2d_morphology_intensity` in `tests/test_data.h`, loaded by `load_masked_test_roi_data()` at `make_shape2d_settings()`; built for this family by `build_radial_2d_roi()` in `tests/test_2d_radial_common.h`, and for Zernike by `build_zernike_2d_roi()` in `tests/test_2d_zernike_common.h` |
| ROI | one of them — label 1, **26 pixels**, total intensity **1048**, per-pixel intensity 12–68 |
| Shape | an 8×8 grid; the ROI spans x 0–5, y 0–6 as a concave blob with a single one-pixel interior hole at (3,3) |
| Why it exists | a compact 2D shape that is neither convex nor simply connected, so contour tracing has to return two contours and every shape descriptor computed from them is non-degenerate |

Recipes: `radial.shape2d_native`, `morphology.shape2d_native`,
`morphology.cellprofiler_edge_intensity`, `zernike.shape2d_native`.

Tests reaching it today: `test_2d_radial_{regression,invariant,mechanics}.h` (through
`test_2d_radial_common.h`), `test_2d_morphology_common.h` and the morphology files that include it,
`test_2d_zernike_{analytic,regression,invariant,mechanics}.h` (through `test_2d_zernike_common.h`).

**The interior hole is the load-bearing property.** It gives the ROI two borders, the outer one and the
hole's, which every contour consumer has to take apart rather than read as one walk. The ROI is **not**
one the radial family can be compared with CellProfiler on: its distance-to-edge maximum is attained by
8 of its 26 pixels, so CellProfiler's own centre moves with the label image's padding, and three of the
8 radial bins are empty. `bench_radial_two_fragments` is the fixture for that.

---

## `bench_radius_disks` — three filled disks, R = 10, 20 and 40

| | |
|---|---|
| Data | built by `calculate_disk_radius_values(R)` in `tests/test_2d_morphology_common.h`: mask `(x-c)² + (y-c)² <= R²`, `c = R + 3`, on a frame padded by 3 on every side |
| ROI | one per disk — **317**, **1257** and **5025** pixels; **56**, **112** and **224** of them boundary pixels under the 4-neighbour inner boundary |
| Shape | filled digital disks, intensity 1 everywhere (the radius features read the mask alone) |
| Why it exists | the `ROI_RADIUS_*` values are distances, and one disk cannot tell a distance from its square |

Recipes: `morphology.radius_disks`.

Tests reaching it today: `test_2d_morphology_skimage.h`
(`TEST_2D_MORPHOLOGY_ROI_RADIUS_DISKS_SKIMAGE`) and `test_2d_morphology_analytic.h`
(`TEST_2D_MORPHOLOGY_ROI_RADIUS_DISK_CLOSED_FORM_ANALYTIC`). Both call the same
`calculate_disk_radius_values()` helper and both claim this benchmark in the registry.

**Three radii, not one.** On a single disk a distance and its square are each just a number —
9.055 against 82 at R = 10 — and no assertion on one fixture separates them. Across a doubling of R a
distance grows 2.10x and 2.05x while a square grows 4.41x and 4.20x, so the growth separates the two
units before the values do. The scale also makes the closed form exact and checkable:
`ROI_RADIUS_MAX = √((R−1)²+1)`, the centre's distance to the boundary pixel at offset `(1, R−1)`.

**The r=20 disk is the same shape as `bench_disk64_diagonal_boundary`**, and its 112 boundary pixels
are the count that fixture's row already records. It is rebuilt here rather than shared because that
one is written to a TIFF pair by the pytest suite and this one is a C++ in-memory ROI, and because
one radius would not be this benchmark.

## `bench_imq_quality_roi` — one 8×12 image-quality ROI

| | |
|---|---|
| Data | `im_quality_intensity` + `im_quality_mask` in `tests/test_data.h`, loaded by `calc_imq_feature()` in `tests/test_imq_common.h`; `imq_quality_image_intensity()` there is the same 8×12 image with one pixel per position, for the features that count the ROI's pixels |
| ROI | one — the mask is all 1s, so the ROI image matrix is the whole bounding box |
| Shape | 8 wide × 12 tall, 96 pixels, grey values {0, 1, 4, 6} |
| Why it exists | the only fixture the IMQ family runs on; it is small enough to featurise inline and carries the vertical stripe structure the Laplacian responds to |

Recipes: `imq.laplacian_ksize1_zeropad`, `imq.saturation_observed_extremum`,
`imq.power_spectrum_cellprofiler`, `imq.sharpness_pydom`.

Tests reaching it today: `test_imq_{opencv,cellprofiler,pydom,invariant}.h`.

**The 0s are a fixture typo that three features now depend on.** Rows y=7..9 of the intensity
literal repeat the *coordinates* of rows 1..3 for x=3..8, so those 18 positions are never assigned
and stay background 0. That makes 0 the ROI's observed minimum, which is what `MIN_SATURATION`
counts (18/96), and it puts a hard edge in the middle of the image that both focus scores respond
to. Fixing the typo would move four goldens, so it is recorded here rather than repaired.

**At 8 wide it has no power-spectrum radius to fit.** The radii fitted are 2 to
`floor(min(h,w)/8) - 1`, none here, so `POWER_SPECTRUM_SLOPE` is 0 in Nyxus and in CellProfiler
alike. The ROIs that reach the fit live in `bench_imq_matrix_cell_rois` below.

## `bench_imq_matrix_cell_rois` — probe ROIs for the cells outside the 8×12 fixture

| | |
|---|---|
| Data | built in `tests/test_imq_cellprofiler.h` (`imq_constant_roi_intensity`, `imq_narrow_mask_intensity` + `imq_narrow_mask_mask`, `imq_one_radius_24x24_intensity`, `imq_zero_mad_40x40_intensity`, `imq_checkerboard_40x40_intensity`, `imq_exact_mean_64x64_intensity`, `imq_band_mask_64x64_mask`), `tests/test_imq_pydom.h` (`imq_faint_steps_30x24_intensity`, `imq_paraboloid_30x24_intensity`) and `tests/test_imq_common.h`, for the ones both use (`imq_lcg16_intensity` for the pseudo-random ROIs, `imq_disk_96x80_intensity`, `imq_constant_40x40_intensity`, `imq_ellipse_mask_48x40_mask`), fed through `calc_imq_feature_on()` |
| ROIs | fourteen — for the saturations a constant 4×4 and a 4×4 whose mask covers 5 of the 16 pixels in its bounding box; for the power spectrum a 24×24 modular ramp `1 + (7x + 13y) mod 64`, 70×45 and 64×45 of pseudo-random 16-bit values, a 96×80 disk of 255 on 10, a constant 40×40, a 40×40 whose median absolute deviation is 0, a 40×40 checkerboard, a 48×40 box of pseudo-random values under an inscribed ellipse mask, a 64×64 one under a diagonal band mask, and that band over a ramp whose mean is exact; for the sharpness the 70×45, the disk, the constant 40×40 and the ellipse again, a 30×24 whose faint steps lie on both sides of the edge threshold, and a 30×24 paraboloid |
| Why it exists | `bench_imq_quality_roi` cannot reach these cells at all: its mask fills its bounding box, its extrema differ, and it is 8 px wide. Each ROI here reaches one cell of `matrix/imq.md` |

Recipes: `imq.saturation_observed_extremum`, `imq.power_spectrum_cellprofiler`, `imq.sharpness_pydom`.

Tests reaching it today: `test_imq_cellprofiler.h`, `test_imq_pydom.h`.

**They are built rather than added to `test_data.h`.** Each is a closed-form pattern a reader can
evaluate by hand — the saturation pins are counts of 16 or 5 pixels, and the other ROIs are one-line
integer formulas — so a literal pixel table would be less checkable than the loop that
generates it, not more. `oracles/gen_imq_cellprofiler.py` and `oracles/gen_imq_pydom.py` rebuild them
from the same formulas.

**The power-spectrum ROIs are sized by the radii they leave.** The fit runs over radii 2 to
`floor(min(h,w)/8) - 1`: a 24×24 leaves one radius and so no slope, 70×45 and 64×45 leave three
and 96×80 eight. The 70×45 and the disk have no power-of-2 side, so the transform runs at sizes a
power-of-2 FFT cannot take without padding; the 64×45 has one, so it takes the radix-2 path on
that side and Bluestein's on the other.

---

## `bench_disk64_diagonal_boundary` — one 64×64 disk, for the contour production cells

| | |
|---|---|
| Data | built in `tests/python/test_2d_ooc_invariant.py` and `test_2d_morphology_regression.py`: mask `(y-32)² + (x-32)² <= 400`, intensity `(1 + x + 7y)` inside it, written as a TIFF pair per test |
| ROI | one — **1257 pixels**, intensity 117–397, total 323049; **112** of them are edge pixels under the 4-neighbour inner boundary |
| Shape | a filled disk of radius 20 centred in a 64×64 frame |
| Why it exists | its boundary is genuinely **diagonal**, which is what the other out-of-core fixtures are not |

Recipes: none — this fixture backs `regression` and `invariant` assertions only, never an oracle row.

Tests reaching it today: `test_2d_ooc_invariant.py`
(`test_2d_ooc_2d_contour_intensity_matches_in_ram_on_diagonal_boundary_invariant`),
`test_2d_morphology_regression.py`.

**The diagonal boundary is the load-bearing property.** Around a full-image rectangle every contour
step is an axis-aligned unit step, so the contour pixel *count* and the sum of Euclidean step lengths
are the same number, and a rectangle cannot tell the two definitions apart. On this disk they
separate: `PERIMETER` is 131.88225099390849 on both paths, against the **112** edge pixels in the row
above, so an out-of-core `PERIMETER` that counted contour pixels fails the invariant. The disk also
lies away from the image origin, with its bounding box at (12, 12), so `ROI_RADIUS_MEAN` and
`ROI_RADIUS_MEDIAN` tell a contour in image coordinates from one left relative to the bounding box.
`matrix/morphology.md` records the out-of-core cells as `INVARIANT`.

**It is built rather than added to `test_data.h`** because it is a one-line closed form a reader can
evaluate by hand, and because a 4096-pixel literal table would be far less checkable than the two
lines that generate it.

---

## `bench_two_rois128` — a gradient ROI beside a constant one

| | |
|---|---|
| Data | `_make_pair_2d_two_rois()` in `tests/python/test_2d_ooc_invariant.py`, written as a TIFF pair per test |
| ROI | two, each 64 wide and 128 tall: label 1, the left half, at `1 + x + 256 y`; label 2, the right half, at 42 everywhere |
| Shape | a 128×128 image the two ROIs fill |
| Why it exists | a degenerate ROI right after an ordinary one, in one image, which is what shows a feature instance keeping the first ROI's values |

Recipes: `morphology.two_rois_forced_ooc`. No oracle row uses it.

---

## `bench_blob97_filled` — one filled 9066-pixel blob spanning a 97×97 frame

| | |
|---|---|
| Data | `bench_blob97_filled_rows` in `tests/test_2d_contour_common.h`, 97 text rows (`1` = ROI), placed at (113, 41) by `contour_mask_pixels()` |
| ROI | one — **9066 pixels**, one 8-connected component, no holes; **495** of them are edge pixels under the 4-neighbour inner boundary |
| Shape | a random filled blob whose ragged boundary meets the frame on all four sides, with notches up to 13 pixels deep |
| Why it exists | 79 of its 495 edge pixels have three or more edge pixels among their 8 neighbours, which is where reconstructing a border's order from an unordered set of edge pixels goes wrong; a border follower has to keep all 495 |

Recipes: `contour.opencv_borders`.

Tests reaching it today: `test_2d_contour_invariant.h`
(`test_2d_contour_blob97_boundary_rule_invariant`) and `test_2d_contour_opencv.h`
(`test_2d_contour_blob97_opencv`).

**It is a literal table rather than a closed form** because nothing about it is regular: it is the
mask the defect was first measured on, kept as found.

---

## `bench_square5_glcm_example` — the 5 x 5 GLCM example image of the PyRadiomics documentation

| | |
|---|---|
| Fixture | `glcm_2d_asym_image` in `tests/test_2d_glcm_analytic.h`, inside a one-pixel background frame, and its left-right mirror |
| ROI | the whole 5 x 5 square, intensities 1..5 |
| Why it exists | at the default MATLAB-style binning every angle's co-occurrence matrix is asymmetric, so the features that read the two marginals separately are told apart from a definition that mixes them; the mirror turns the 0-degree matrix into its transpose |

Recipes: `glcm.analytic_default_asymmetric`. Tests: `test_2d_glcm_analytic.h`. The same image is the
worked example of the 2D GLCM documentation page.

---

## `bench_box5x5x3_glcm_asymmetric` — three transformed copies of `bench_square5_glcm_example`

| | |
|---|---|
| Fixture | built in `tests/test_3d_glcm_analytic.h`: slice 0 the 5 x 5 example image, slice 1 its left-right mirror, slice 2 its transpose; and the x-mirror of the whole box |
| ROI | every voxel of the 5 x 5 x 3 box |
| Why it exists | asymmetric matrices in all 13 directions at the default binning; the x-mirror pairs direction (1, dy, dz) with the transpose of (1, -dy, -dz) |

Recipes: `glcm3d.analytic_default_asymmetric`. Tests: `test_3d_glcm_analytic.h`.

---

## `bench_plane9x8_thin` — a 3D ROI one plane deep

| | |
|---|---|
| Fixture | `glcm_3d_one_plane_voxels` in `tests/test_3d_glcm_mirp.h`, 9 x 8, grey levels 1..6, a three-voxel notch at two opposite corners; run one plane deep, and as the control three planes deep: the plane, the plane with every level moved one up (6 wrapping to 1), and the plane again |
| ROI | the 66 non-zero voxels |
| Why it exists | the four in-plane directions have voxel pairs and the nine that leave the plane have none, which is what a structure cut to one slice by the scan's field of view looks like to a 3D texture family; in the control all 13 directions have pairs, and none pairs only equal levels |

Recipes: `glcm3d.mirp_ibsi_3d_average`, and `glcm3d.ooc_parity` for in-memory against out-of-core.
Tests: `test_3d_glcm_mirp.h`, `test_3d_glcm_invariant.h`.

---

## `bench_row10_thin` — a 2D ROI one pixel tall

| | |
|---|---|
| Fixture | `glcm_2d_one_row_pixels` in `tests/test_2d_glcm_mirp.h`, ten pixels, grey levels 1..6 |
| ROI | the whole row |
| Why it exists | only the 0-degree angle has pixel pairs; 45, 90 and 135 degrees have none |

Recipes: `glcm.ibsi_identity_one_row`. Tests: `test_2d_glcm_mirp.h` (`test_2d_glcm_one_row_ave_mirp`).

---

## `bench_ngtdm2d_edge_rois` — six small 2D ROIs at the edges of the NGTDM definitions

| | |
|---|---|
| Data | `ngtdm_2d_edge_roi_*` in `tests/test_2d_ngtdm_common.h`, each drawn as rows of characters (`.` outside the ROI, a digit the intensity) |
| ROI | `shape_isolated` (23 pixels, levels 1..5 plus one pixel of level 6 with no neighbour), `shape` (the same without that pixel), `constant` (an L of 7 pixels at 7), `single_active_level` (a 2x2 block of 1s and an isolated 2), `equal_weighted_levels` (four 1s and two 2s, so `1 p_1 = 2 p_2`), `no_neighbours` (four isolated 1s) |
| Shape | none fills its bounding box and none is symmetric; levels start at 1 and the tests also raise them by 9 |
| Why it exists | the IBSI phantom reaches none of the definitions' degenerate cases: a level with `p_i = 0` (contrast's `N_g,p`), `sum p_i s_i = 0` (coarseness `10^6`), `N_g,p = 1` (contrast and busyness 0), `sum s_i = 0` (strength 0), a busyness denominator of 0 with two levels, and an empty matrix. Its levels also start at 1, so it cannot show that the levels are numbered from the ROI's lowest |

Recipes: `ngtdm.mirp_edges` (`shape_isolated`, `constant`, `single_active_level`,
`equal_weighted_levels`), `ngtdm.pyradiomics_edges` (`shape`, `constant`, `equal_weighted_levels`). `no_neighbours` carries no oracle claim; `test_2d_ngtdm_empty_matrix_mechanics`
uses it for the empty-matrix path, where MIRP's NaN agrees with Nyxus' soft-NaN value.

Tests reaching it today: `test_2d_ngtdm_mirp.h`, `test_2d_ngtdm_pyradiomics.h`, `test_2d_ngtdm_mechanics.h`.
`oracles/ngtdm_edge_rois.py` reads the arrays out of the header for the generators.

---

## `bench_ngtdm3d_edge_rois` — four small volumes at the edges of the NGTDM definitions

| | |
|---|---|
| Data | `ngtdm_3d_edge_roi_*` in `tests/test_3d_ngtdm_common.h`, each a list of planes drawn as rows of characters; `make_ngtdm_3d_edge_roi()` builds the ROI in memory, voxel cloud and disk-backed cloud included |
| ROI | `shape` (24 voxels over three planes, levels 1..4, every voxel neighboured), `constant` (6 voxels at 5 over two planes), `single_active_level` (a 2x2 block of 1s and an isolated 2), `equal_weighted_levels` (four 1s and two 2s) |
| Shape | none fills its bounding box and none is symmetric; levels start at 1 and the tests also raise them by 9 |
| Why it exists | the 3D twin of `bench_ngtdm2d_edge_rois`, and small enough to run through `osized_calculate()` without a featurisation: the degenerate cases of the definitions, and the numbering of the levels from the ROI's lowest, in RAM and out of core |

Recipes: `ngtdm3d.mirp_edges` (all four), `ngtdm3d.pyradiomics_edges` (`shape`, `constant`,
`equal_weighted_levels`).

Tests reaching it today: `test_3d_ngtdm_mirp.h`, `test_3d_ngtdm_pyradiomics.h`, `test_3d_ngtdm_mechanics.h`.
`oracles/ngtdm_edge_rois.py` reads the arrays out of the header for the generators.

## `bench_square8_inroi_zeros` — a ROI with pixels of intensity 0 inside its mask

| | |
|---|---|
| Data | `Nyxus::make_2d_square8_inroi_zeros_phantom()` in `tests/test_main_nyxus.h`; `holed` selects the variant |
| ROI | the 8x8 interior of a 10x10 frame at levels 0..7 (`square8_inroi_zeros_levels`); the holed variant leaves the 3 pixels of `square8_inroi_zeros_holes`, all of nonzero intensity, out of the mask (61 ROI pixels) |
| Shape | 8 of the ROI's pixels have intensity 0, spread over its interior and border; every level 0..7 occurs, so 8 bins over [0, 7] give each level its own bin |
| Why it exists | the smallest fixture on which reading ROI membership from the intensity and from the mask give different ROIs: by default the 2D texture families read the 8 zeros as background, and with `roi_zeros_as_data` as ROI pixels, as PyRadiomics and MIRP do. The holes are pixels the mask leaves out although their intensity is not 0, so a family that reads membership from the intensity cannot tell them from ROI pixels either |

Recipes: `glcm.pyradiomics_roi_zeros_bincount8`, `glrlm.pyradiomics_roi_zeros_bincount8`,
`glszm.pyradiomics_roi_zeros_bincount8`, `gldm.pyradiomics_roi_zeros_bincount8`,
`ngtdm.pyradiomics_roi_zeros_bincount8`, `ngldm.mirp_roi_zeros_fbn8` (holed),
`ngldm.mirp_level_zero_depth4` (holed), `ngldm.mirp_roi_zeros_level_zero_depth8` (holed),
`gldzm.mirp_roi_zeros_holed_fbn8` (holed); `gldzm.mirp_roi_zeros_fbn8` (without holes).

Tests reaching it today: the `test_2d_<family>_roi_zeros_<oracle>` cases of those families' oracle
files, the two `test_2d_ngldm_*level_zero_mirp` cases, and `test_2d_roi_zeros_as_data_mechanics.h`.
`oracles/square8_inroi_zeros.py` reads the two tables out of the header for the generators.

## `bench_square8_inroi_zeros_holed` — the same ROI with three holes

`bench_square8_inroi_zeros` with `holed=true`: the 3 pixels of `square8_inroi_zeros_holes`, all of
nonzero intensity, are left out of the mask, so the ROI has 61 pixels, 8 of them of intensity 0. See
`bench_square8_inroi_zeros` above for its recipes and tests; every family reads this variant, and GLDZM
the one without holes too.

---

## `bench_zernike_3x3_centred` — a 3x3 ROI whose intensity centroid is its middle pixel

| | |
|---|---|
| Data | `zernike_2d_centred_intensity` and `zernike_2d_3x3_mask` in `tests/test_2d_zernike_common.h`, loaded by `load_masked_test_roi_data()` at `make_shape2d_settings()` through `build_zernike_2d_3x3_roi()` and `build_zernike_2d_3x3_roi_anisotropic()` |
| ROI | a full 3x3 box: `[[1,2,1],[2,4,2],[1,2,1]]` (total 16) |
| Shape | intensity centroid (2, 2), the middle pixel |
| Why it exists | the middle pixel lies at `r = 0` on the unit disk, where only the `m = 0` radial polynomials are non-zero, and holds a quarter of the intensity: leaving it out gives `A(0,0)` = `0.75/pi` instead of `1/pi` and `A(2,0)` = 0.5040 instead of `7/(3 pi)` = 0.7427 |

Recipes: `zernike.centred_3x3`.

Tests reaching it today: `test_2d_zernike_analytic.h` (through `test_2d_zernike_common.h`).

---

## `bench_radial_two_fragments` — a 234-pixel ROI with a hole, a deep notch and a second fragment

| | |
|---|---|
| Data | `radial_2d_cp_mask` and `radial_2d_cp_intensity` in `tests/test_2d_radial_common.h`, loaded by `load_masked_test_roi_data()` at `make_shape2d_settings()` through `build_radial_2d_cp_roi()` |
| ROI | one label in a 26x20 grid, background on every side: a fragment of 212 pixels and one of 22, per-pixel intensity 1-977 |
| Shape | the large fragment has a slit cut in from the right, which paths from the centre go around, and a 10-pixel hole |
| Why it exists | exactly one pixel, (12, 10), is farthest from the background, so CellProfiler's centre is not a tie-break, and all 8 radial bins hold pixels |

Recipes: `radial.cellprofiler_8bin`.

Tests reaching it today: `test_2d_radial_{cellprofiler,invariant,mechanics}.h` (through
`test_2d_radial_common.h`).

---

## `bench_ellipse20x10_calipers` — a filled ellipse of semi-axes 20 and 10

| | |
|---|---|
| Data | built by `calculate_ellipse_caliper_values()` in `tests/test_2d_morphology_common.h`, centred at (26, 16), at `make_shape2d_settings()` |
| ROI | the pixels with `((x - 26) / 20)^2 + ((y - 16) / 10)^2 <= 1` |
| Why it exists | a clean convex outline, large enough that the calipers of the pixel centres' hull and of the raster differ by a few percent only |

Recipes: `morphology.caliper_ellipse`.

Tests reaching it today: `test_2d_morphology_imea.h`.

---

## `bench_rect81x31_chords` — a solid rectangle 81 wide and 31 tall

| | |
|---|---|
| Data | 31 rows of 81 `X`, written out in the test and drawn at (4, 4) by `calculate_drawn_roi_shape_values()` (`tests/test_2d_morphology_common.h`) at `make_shape2d_settings()` |
| ROI | 2511 pixels |
| Why it exists | every line across it, at any rotation, is one run of pixels, so counting every run and counting the longest run of each line give the same chords |

Recipes: `morphology.chord_rectangle`.

Tests reaching it today: `test_2d_morphology_imea.h`.

---

## `bench_rect130x400_wide_raster` — a solid standing bar 130 wide and 400 tall

| | |
|---|---|
| Data | 400 rows of 130 `X`, written out in the test and drawn at (2, 2) by `calculate_drawn_roi_shape_values()` (`tests/test_2d_morphology_common.h`) at `make_shape2d_settings()`; as a whole slide, an image of that size with intensities 1 to 52000 in row order |
| ROI | 52000 pixels |
| Why it exists | its rotated raster is up to about 420 pixels wide, and `ChordsFeature` reads only every few columns of a raster 200 or more wide, so its chord values move with the column step |

Recipes: `morphology.chord_wide_raster`, `morphology.chord_wholeslide`,
`morphology.caliper_chord_closed_forms`.

Tests reaching it today: `test_2d_morphology_regression.h`, `test_2d_morphology_regression.py`, and
`test_2d_morphology_analytic.h`, which draws the same bar for its closed forms.

---

## `bench_square200_gradient` — a 200 × 200 image that is one ROI

| | |
|---|---|
| Data | `_make_pair_2d(size=200)` in `tests/python/test_2d_ooc_invariant.py`, written as a TIFF pair: intensity `1 + x + 256y` |
| ROI | the whole image, 40000 pixels |
| Why it exists | its rotated raster is 200 or more pixels wide at every rotation, where `ChordsFeature` reads only every few columns |

Recipes: `morphology.chord_wide_raster_forced_ooc`.

Tests reaching it today: `test_2d_ooc_invariant.py`.

---

## `bench_ellipse80x10_disk20_oblique` — a disk joined with an oblique ellipse

| | |
|---|---|
| Data | `disk_ellipse_roi_rows()` in `tests/test_2d_morphology_common.h`, drawn by `calculate_drawn_roi_shape_values()` at `make_shape2d_settings()` |
| ROI | 3005 pixels, 103 × 123: a disk of radius 20 and an ellipse of semi-axes 80 and 10 with the same centre |
| Why it exists | it has no mirror symmetry about the image axes and one longest direction, so the angle of its longest chord and of its largest Feret diameter each belong to one rotation |

Recipes: `morphology.chord_oblique`.

Tests reaching it today: `test_2d_morphology_imea.h`.

---

## `bench_sector40_chord_mode` — a double sector joined with a disk and a thin ellipse

| | |
|---|---|
| Data | `double_sector_roi_rows()` in `tests/test_2d_morphology_common.h`, drawn by `calculate_drawn_roi_shape_values()` at `make_shape2d_settings()` |
| ROI | 3505 pixels, 83 × 99: a double sector of radius 40.4 within 45 degrees of an oblique axis, a disk of radius 20 and an ellipse of semi-axes 64 and 6 along the axis, all with the same centre |
| Why it exists | the double sector gives several rotations the same longest chord and one rotation the shortest, the disk keeps the other short ones above that and the ellipse gives longer ones, so the mode of the longest chords is far from their minimum, median and maximum |

Recipes: `morphology.chord_sector`.

Tests reaching it today: `test_2d_morphology_imea.h`.

---

## `bench_square30_pixel_dark3` — a square, one pixel and a square of intensity 0 in one image

| | |
|---|---|
| Data | built in `test_2d_ooc_2d_one_pixel_roi_after_ordinary_roi_matches_in_ram_invariant` (`tests/python/test_2d_ooc_invariant.py`): a 64 × 64 image of intensities 1 to 4096 in row order, written as a TIFF pair |
| ROI | three: label 1 a 30 × 30 square, label 2 one pixel, label 3 a 3 × 3 square whose pixels are set to intensity 0 |
| Why it exists | out of core one feature instance serves every ROI, and the second and third ROI have a chord of one pixel and no chord at all, so a value left over from the ROI before shows |

Recipes: `morphology.one_pixel_roi_forced_ooc`.

Tests reaching it today: `test_2d_ooc_invariant.py`.
