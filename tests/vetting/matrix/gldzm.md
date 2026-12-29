# GLDZM config matrix

Axes = the settings `GLDZMFeature::calculate()` actually reads; verdicts are measured, not assigned
(SPEC §5.1). The list is short, and shorter than it looks: `calculate()` passes exactly two settings
down to `prepare_GLDZM_matrix_kit()` — `STNGS_NGREYS` and `STNGS_IBSI` — and the
two are coupled, because `prepare_GLDZM_matrix_kit()` overwrites `greyInfo` with `0` when
`ibsi=true`.

`GREYDEPTH` carries the binning scheme in its sign (`texture_feature.h:101-103`): `0` = no binning
(IBSI), `> 0` = MATLAB binning at that level count, `< 0` = radiomics binning at `abs()` bins. The
static `GLDZMFeature::n_levels`, when non-zero, overrides `GREYDEPTH` for this family alone; no test
sets it, so it is not an axis here.

**Two things that look like knobs and are not.** Zone connectivity is fixed at 8-connected in
`prepare_GLDZM_matrix_kit()`, which is what IBSI defines and what GLSZM uses for the same notion of
a zone — it is not settable, so it is not a matrix axis, and the only way to test it is to pick a
fixture where 4- and 8-connected labelling disagree (see below). Zone *distance* likewise has no
parameter: it is the city-block distance from a pixel to the nearest pixel outside the ROI
(`calc_dist2border()`), a property of the mask rather than a setting. GLDZM therefore has no distance,
angle or alpha axis at all, unlike GLCM, GLRLM or NGLDM.

`calculate()` also reads `STNGS_ROI_ZEROS_AS_DATA`, the `roi_zeros_as_data` setting: off, ROI
membership is the intensity, so a ROI pixel of intensity 0 is background under every binning, as in CellProfiler;
on, it is the mask, so that pixel is a grey level, as in PyRadiomics and MIRP. The cells of the bounding box
outside the mask are left out either way, so it changes nothing on a ROI with no pixel of intensity 0. The rows that name it are its points; every other row is measured with it off.

| ibsi | binning | levels | verdict | recipe / oracle |
|---|---|---|---|---|
| True | none (identity on an already-discrete fixture) | phantom's own 1..6 | VALID | `gldzm.ibsi_phantom_2d` — mirp + ibsi |
| True | none | the disk's own 1..5 | VALID, all 16 | `gldzm.mirp_disk15_holed` — mirp on `bench_disk15_holed`, an ROI that does not fill its bounding box |
| True | none | phantom's own 1..6 | VALID, 2 features | `GLDZM_GLM`, `GLDZM_ZDM` at `gldzm.ibsi_phantom_2d` — analytic, the closed form over the same matrix → `test_2d_gldzm_analytic.h`. Not asserted at the other recipes |
| False | MATLAB (`GREYDEPTH > 0`) | any | NOT MEASURED | see below |
| False, `roi_zeros_as_data` on | radiomics (`GREYDEPTH = -8`) | 8 bins | VALID, all 16 | `gldzm.mirp_roi_zeros_fbn8` — mirp on `bench_square8_inroi_zeros`; `gldzm.mirp_roi_zeros_holed_fbn8` — the same ROI with holes |
| True, or `GREYDEPTH = 0`, with `roi_zeros_as_data` | none | any | INVALID | refused: raw levels keep a ROI pixel of intensity 0 at level 0, the level of the background -- `test_2d_roi_zeros_as_data_refusal_mechanics` |
| False | radiomics (`GREYDEPTH < 0`) | 20 bins | VALID, all 16 | `gldzm.mirp_fbn20_negdepth` — mirp on `bench_square12_graded` |
| False | none (`GREYDEPTH = 0`) | one level, a constant ROI | VALID, all 16 | `gldzm.mirp_constant_roi` — mirp on `bench_constant_roi_2d`, in RAM and out of core. By default a pixel of intensity 0 in it is background, so the values are those of the ROI without it (`test_2d_constant_roi_zeros_mechanics`) |
| any | any | no pixel of nonzero intensity, `roi_zeros_as_data` off | INVALID | every pixel is background, so there is no matrix; every feature is the `--noval` substitute (`test_2d_constant_roi_zeros_mechanics`) |

## Why the IBSI point is one row and not one per level count

`IBSI=true` makes `GREYDEPTH` inert — `prepare_GLDZM_matrix_kit()` sets `greyInfo = 0` regardless of
what was passed — so the `ibsi=true` half of the cross-product collapses to a single point. The
fixture is the four IBSI phantom slices, whose grey levels are already discrete 1..6, so "no
binning" is also an identity operation on them: Nyxus and mirp assign the same levels by
construction rather than by agreement.

## Measured agreement at the VALID point

mirp 2.6.0 at `by_slice=True`, `base_discretisation_method="none"`, against Nyxus in IBSI mode, over
16 features × (4 slices + 1 four-slice mean) = 80 comparisons: worst **absolute** residual 1.3e-15
(`GLDZM_ZDE`, slice 2), worst **relative** residual 7.0e-16 (`GLDZM_ZDE`, slices 3 and 4). That is
float summation order and nothing else, which is why `test_2d_gldzm_mirp.h` asserts at SPEC §7's
exact tier (absolute 1e-9) rather than at the `rel=1e-3` same-definition row. The same four-slice
means are pinned against the published IBSI consensus at `rel=1e-2` in `test_2d_gldzm_ibsi.h` —
three significant figures is the precision those are published to, worst residual 0.35% on
`GLDZM_LDE`.

**The cell is measured per slice, not only on the mean.** A four-slice mean cannot see errors in two
slices that cancel, and this family's connectivity defect had exactly that shape on a neighbouring
fixture. Both quantities are pinned.

## Why the oracle for `GLDZM_GLM` and `GLDZM_ZDM` is analytic

Neither is an IBSI GLDZM feature, so the published consensus has no entry, and mirp exposes no column
for a grey-level mean or a zone-distance mean. Each is the mean over the zones of a matrix mirp does
judge, a ratio of two integers, so `test_2d_gldzm_analytic.h` pins that ratio per slice at `abs=1e-9`.
`oracles/gen_texture_means_analytic.py` builds the zones from the IBSI definition and reproduces all 64
of mirp's per-slice values from them; see `audit/texture_means_analytic_vetting_report.md`.

## The connectivity check is a fixture, not a cell

8-connectivity is not selectable, so no row of this matrix exercises it as a config point. Two
fixtures do, at different resolutions. The IBSI figure-3.17 worked example
(`ibsi_fig3_17a_gldzm_sample_image_*` in `test_data.h`, asserted by
`TEST_NYXUS.TEST_2D_GLDZM_MATRIX_CORRECTNESS_IBSI`) localises it: on that 4×4 ROI grey level 2 forms
one 8-connected zone and two 4-connected ones, so a single matrix cell separates the two labellings.
The phantom slices show it at feature level, on all 18 features at once, by 1.3% to 60%.

**Neither fixture was the problem; the tolerance was.** Both were already in the tree when the
defect shipped. `test_2d_gldzm_ibsi.h` asserted the four-slice means against published values at
±50%, and the largest error among those entries was 30% (`GLDZM_LDLGLE`), so the band swallowed all
fourteen. The two features that were further out — `GLDZM_ZDV` at 60% and `GLDZM_SDLGLE` at 5.3% —
were not being compared to IBSI at all: their table entries were 17-digit snapshots of Nyxus' own
pre-fix output, so they agreed with the defect by construction. Adding config points would not have
caught either half. SPEC §7's rule is what applies: a tolerance loose enough to pass a known-bad
value is a bug in the test, and per SPEC §6.3.1 a table named `_ibsi` may not hold snapshots.

## The border distance is a fixture too

It is no setting, so no row of this matrix varies it, and most fixtures cannot judge it. On an ROI that
fills its bounding box, like `bench_square12_graded`, it is the distance to the box's edge under any
definition; on the phantom slices, whose ROIs do have pixels outside the mask, no zone's distance
depends on which definition is used. `bench_disk15_holed` and `bench_square8_inroi_zeros_holed` do judge
it: on both, a distance that is one too large beside the outside, or that looks along the pixel's row and
column alone, moves features off MIRP.
`TEST_2D_GLDZM_BORDER_DISTANCE_EQUALS_EXHAUSTIVE_SEARCH_INVARIANT` compares the distance of every pixel
with an exhaustive search.

## Not measured

The production path (`IBSI=false`) is reachable for 2D GLDZM and is a genuinely different level
assignment, in two variants: MATLAB binning at `coarse_gray_depth` and radiomics binning at
`GREYDEPTH < 0`.

**MATLAB binning** has no assertion in the tree and was not measured. It is recorded here as an open
point rather than omitted, so the next revisit knows it was never triaged. Note this is a weaker
position than GLDM's, which at least drift-pins its MATLAB-binned production point.

**Radiomics binning** is vetted on all 16 features MIRP has, at `gldzm.mirp_fbn20_negdepth` with the
default background and at the two `roi_zeros_as_data` recipes above.
