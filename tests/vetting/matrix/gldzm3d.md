# 3D GLDZM config matrix

Axes are the settings `D3_GLDZM_feature` actually reads, per SPEC §5.2 step 1 — extracted from
`calculate()` / `prepare_GLDZM_matrix_kit()` in `src/nyx/features/3d_gldzm.cpp`, not from the
settings struct at large:

```cpp
auto greyInfo = STNGS_NGREYS(s);
auto greyInfo_localFeature = D3_GLDZM_feature::n_levels;
if (greyInfo_localFeature != 0 && greyInfo != greyInfo_localFeature)
    greyInfo = greyInfo_localFeature;
if (STNGS_IBSI(s))
    greyInfo = 0;
```

Two settings, but **not two independent axes**: `IBSI=true` overwrites the grey depth with 0, and
every branch below keys off `greyInfo` alone through `ibsi_grey_binning` (`== 0`),
`matlab_grey_binning` (`> 0`) and `radiomics_grey_binning` (`< 0`). So the axis is the **binning
scheme**, it has exactly three values, and `IBSI=true` and `GREYDEPTH=0, IBSI=false` are two
spellings of one of them rather than two points. Everything else in `Fsettings` is ignored by this
family.

The static `D3_GLDZM_feature::n_levels` overrides `GREYDEPTH` for this family alone when non-zero.
No test assigns it and nothing on the command line reaches it, so it is not an axis.

Two things that are axes in some GLDZM implementations are **not settable** here, and that is part of
the verdicts below rather than a gap in them: the zone connectivity is fixed at 26 and the distance
metric at the city-block distance to the ROI border, which is what IBSI defines for both.

## Config points

Three, one per binning scheme. Each is listed once, with a measured disposition and the rows and
assertions that back it. Every point carries coverage for **all 18 features**: MIRP reaches 16, and
`3GLDZM_GLM` / `3GLDZM_ZDM`, which no tool computes, are held to their closed form at points 1 and 3.

| # | binning scheme | how it is spelled | verdict | rows | backed by |
|---|---|---|---|---|---|
| 1 | **none** — grey level = the voxel's own value | `IBSI=true` (any `GREYDEPTH`), or `GREYDEPTH=0, IBSI=false` | **VALID(mirp)** | 18 `vetted` at `gldzm3d.mirp_compat_phantom`: 16 mirp, 2 analytic; 16 `vetted` at `gldzm3d.mirp_constant_roi` | the 16 pinned in `test_3d_gldzm_mirp.h` at an absolute 1e-9, measured residual 5.7e-15; `GLM`/`ZDM` pinned in `test_3d_gldzm_analytic.h` at `abs=1e-9`. `gldzm3d.mirp_constant_roi` vets the 16 on `bench_constant_roi_3d`, a ROI of one intensity, in RAM and out of core. `test_3d_gldzm_no_binning_spellings_agree_mechanics` holds the two spellings to one set of values; `test_3d_gldzm_zero_level_voxels_are_zoned_mechanics` holds the level-0 lift this point needs |
| 2 | **MATLAB** — `floor(n·i / ROI max) + 1`, clipped into `[1, n]` | `GREYDEPTH > 0, IBSI=false` | **VALID-BUT-PRODUCTION-ONLY** | 18 `regression` at `gldzm3d.regression_ut_phantom` | all 18 pinned in `test_3d_gldzm_regression.h` at `rel=1e-9` on `bench_ut57_3d`. No tool reproduces this scheme — see "Why point 2 has no oracle" |
| 3 | **radiomics** — IBSI's fixed bin number, `floor(n (i − ROI min) / (max − min)) + 1` | `GREYDEPTH < 0, IBSI=false` | **VALID(mirp)**, at a bin count the scheme maps identically and at one that re-bins | 18 `vetted` at `gldzm3d.mirp_compat_phantom_radiomics`, 16 mirp and 2 analytic; 16 `vetted` at `gldzm3d.mirp_fbn20_negdepth`; 16 `vetted` at `gldzm3d.mirp_volmin_fbn8` | the 16 asserted against MIRP **at this cell's own settings** in `test_3d_gldzm_mirp.h`, `GREYDEPTH=-8` on `bench_compat_gldzm_3d`; `GLM`/`ZDM` asserted there too, in `test_3d_gldzm_analytic.h`. `test_3d_gldzm_negative_greydepth_mirp` asserts the 16 again at `GREYDEPTH=-20` on `bench_ut57_3d`, where 2001 levels fold into 20 and MIRP's `fixed_bin_number` bins for itself, worst residual 2.4e-16. `tests/python/test_3d_gldzm_mirp.py` asserts them at 8 bins on `bench_volmin_3d`, whose ROI holds the volume's lowest intensity and so has voxels stored as 0, and on its control, in RAM and out of core. `test_3d_gldzm_radiomics_binning_is_identity_here_mechanics` holds the identity that is the *reason* MIRP's goldens transfer — the coverage is the 16 rows, not the equivalence; `test_3d_gldzm_zero_level_voxels_are_zoned_radiomics_mechanics` holds that this point lifts no level: a raw 0 in the ROI is bin 1, so the levels it gathers as a set are 1 and 5 |

**What point 3 does and does not establish.** At `GREYDEPTH=-8` the scheme is the identity on this
fixture's levels 1..8: IBSI's fixed bin number maps them over a bin width of 7/8 back onto
themselves, the top level clipping into the last bin. So that recipe vets the cell **at that bin
count on that fixture**. A bin count that actually re-bins is `gldzm3d.mirp_fbn20_negdepth`: the
scheme bins from the ROI minimum, as the tools do, so MIRP's `fixed_bin_number` is config-matched to
it with no level reproduction on the MIRP side, and the 16 features agree at 20 bins on the segmented
phantom. `gldzm3d.mirp_volmin_fbn8` re-bins too, at 8 bins on a ROI with voxels stored as 0.

## Reference mappings, and the evidence behind the verdicts

These are **tool** configurations, not Nyxus config points, so they are not rows above. Each says how
MIRP was set to answer one of the points, and what the answer was. All three are reproduced by
`oracles/gen_gldzm3d_mirp.py`; the measurements are in
`audit/gldzm_3d_mirp_vetting_report.md`.

| mapping | MIRP settings | answers | result |
|---|---|---|---|
| `gldzm3d.mirp_compat_phantom` | `by_slice=False`, `base_discretisation_method="none"`, on `bench_compat_gldzm_3d` | point 1 | agrees to 5.7e-15 absolute; **this is what makes point 1 VALID** |
| `gldzm3d.mirp_fbn64` | `fixed_bin_number` n=64 on `bench_ut57_3d` | nothing | **A CONFIG-MISMATCHED MAPPING, not a Nyxus config point and not an invalid one.** MIRP's `fixed_bin_number` bins over `[ROI min, ROI max]` and lands the ROI on levels 1-64; Nyxus' MATLAB scheme bins from a lower edge of 0 and lands it on 22-64, 43 distinct. The two never share a level set, so the residual measures the two discretisations rather than the GLDZM, and no row can be written from it. Point 2 is a perfectly valid Nyxus configuration; what is mismatched is this attempt to map a tool onto it |
| `gldzm3d.mirp_samelevels` | `base_discretisation_method="none"` on the grey levels Nyxus produced, on `bench_ut57_3d` | point 1, at scale | agrees to 1.0e-14 over a 274,432-voxel ROI, which is what says point 1's agreement is not an artifact of the compatibility phantom's size. Not a Nyxus configuration: no command line produces it |

## Why point 2 has no oracle

Not because the GLDZM is in doubt — point 1 settles that — but because the MATLAB scheme's lower bin
edge is **0 rather than the ROI minimum**, over a volume the loader has already shifted by its own
minimum. Every `fixed_bin_number` tool bins over the ROI's range instead, so on a CT-like fixture the
two never share a level set. The shape of the `mirp_fbn64` residual says exactly that: the
grey-level-weighted features are the ones far from 1 (`LDLGLE` 0.13x, `LGLZE` 0.29x) while `GLNU`,
which sums a marginal without weighting it by grey level, is 0.94x.

That is a property of Nyxus' binning shared by every texture family, not of this one, and it is
tracked as its own backlog item. Closing it would make point 2 assertable against MIRP, and its rows
would then sit beside point 1's rather than replacing them.

## What is not covered

**Nothing at the three points.** Point 3 is vetted both at a bin count it maps identically and at one
that re-bins, so the radiomics scheme is covered where it changes the levels as well as where it does
not. Point 2 has no oracle, for the reason given above, and is drift-pinned.

`3GLDZM_GLM` and `3GLDZM_ZDM` have no MIRP column and no IBSI definition. They are vetted against their
closed form at points 1 and 3 (`audit/texture_means_analytic_vetting_report.md`), and drift-pinned with
the rest of the family at point 2. At the two re-binning recipes of point 3 they are not asserted.
