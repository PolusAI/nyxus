# GLDM config matrix

Axes = the settings `GLDMFeature::calculate()` actually reads; verdicts are measured, not assigned
(SPEC §5.1). GLDM has fewer knobs than GLCM: there is no angle set, no offset and no alpha/distance
parameter. The dependence of a pixel is fixed at "self plus the 8-neighbours sharing its grey level
exactly", i.e. IBSI's alpha=0, d=1, so the only axes are the IBSI flag and the grey-binning scheme,
and the two are coupled — `calculate()` forces `greyInfo = 0` when `IBSI=true`.

`GREYDEPTH` carries the binning scheme in its sign (`texture_feature.h:101-103`): `0` = no binning
(IBSI), `> 0` = MATLAB binning at that level count, `< 0` = radiomics binning at `abs()` bins.

`calculate()` also reads `STNGS_ROI_ZEROS_AS_DATA`, the `roi_zeros_as_data` setting: off, ROI
membership is the intensity, so a ROI pixel of intensity 0 is background under every binning, as in CellProfiler;
on, it is the mask, so that pixel is a grey level, as in PyRadiomics and MIRP. The cells of the bounding box
outside the mask are left out either way, so it changes nothing on a ROI with no pixel of intensity 0. The rows that name it are its points; every other row is measured with it off.

| ibsi | binning | levels | verdict | recipe / oracle |
|---|---|---|---|---|
| True | none (identity on an already-discrete fixture) | phantom's own 1..6 | VALID | `gldm.ibsi_phantom_2d` — pyradiomics + ibsi |
| False | MATLAB | any (64 and 128 both exercised) | VALID-prod-only | no tool reproduces the re-binning — `test_2d_gldm_regression.h` (cat2500, 128) |
| False, `roi_zeros_as_data` off | radiomics (`GREYDEPTH < 0`) | any | NOT MEASURED | see below |
| False, `roi_zeros_as_data` on | radiomics (`GREYDEPTH = -8`) | 8 bins | VALID, all 14 (`GLDM_DE` at `rel=2.5e-3`) | `gldm.pyradiomics_roi_zeros_bincount8` — pyradiomics on `bench_square8_inroi_zeros_holed` |
| True, or `GREYDEPTH = 0`, with `roi_zeros_as_data` | none | any | INVALID | refused: raw levels keep a ROI pixel of intensity 0 at level 0, the level of the background -- `test_2d_roi_zeros_as_data_refusal_mechanics` |
| False | radiomics (`GREYDEPTH = -8`) | one level, a constant ROI | VALID, all 14 (`GLDM_DE` at `abs=4e-3`) | `gldm.pyradiomics_constant_roi` — pyradiomics on `bench_constant_roi_2d`, in RAM and out of core. By default a pixel of intensity 0 in it is background, so the values are those of the ROI without it (`test_2d_constant_roi_zeros_mechanics`) |
| any | any | no pixel of nonzero intensity, `roi_zeros_as_data` off | INVALID | every pixel is background, so there is no matrix; every feature is the `--noval` substitute (`test_2d_constant_roi_zeros_mechanics`) |

## Why the production point is prod-only, measured

At `IBSI=false` Nyxus re-bins the ROI with the MATLAB scheme at `coarse_gray_depth`, while
PyRadiomics bins at `binWidth=1` over the values it is handed. The two therefore build their
dependence matrices over different level assignments, and the grey-level-weighted features diverge
most because each multiplies by its own notion of the level. Measured on the canonical 154-px ROI at
`coarse_gray_depth=64`: `GLDM_SDLGLE` **108%**, `GLDM_LGLE` **96%**, `GLDM_LDLGLE` **71%**, `GLDM_DV`
**24%**. Per SPEC §5 a tolerance cannot absorb a configuration mismatch, so this point is a drift
guard and not an oracle assertion at any band. The full table is in
`audit/gldm_2d_pyradiomics_vetting_report.md`.

## Why the IBSI point is a single row

`IBSI=true` makes `GREYDEPTH` inert — `calculate()` overwrites it with `0` — so the ibsi=true half of
the cross-product collapses to one point rather than one point per level count. That is why this
matrix has four rows where GLCM's has more: the axis exists in the settings but not in the
behaviour.

## Not measured

The radiomics binning path (`GREYDEPTH < 0`) is reachable and is a third distinct level assignment,
but no 2D GLDM assertion in the tree runs on it and this family's vetting did not measure it. It is
recorded here as an open point rather than omitted, so that the next revisit knows it was never
triaged rather than assuming it was ruled out.
