# 3D GLDM config matrix

Axes are the settings `D3_GLDM_feature` actually reads, per SPEC §5.2 step 1 — extracted from
`calculate()` in `src/nyx/features/3d_gldm.cpp`, not from the settings struct at large:

```cpp
auto greyInfo = STNGS_GLDM_GREYDEPTH(s);
if (STNGS_IBSI(s))
    greyInfo = 0;
SimpleCube<PixIntens> D;
Nyxus::bin_roi_3d (D, r, greyInfo, Nyxus::roi_level_lift (r, greyInfo));
```

`bin_roi_3d` (`3d_ooc_volume.h`) writes each ROI voxel at its grey level and every other cell of the
bounding box at 0. Under both binning schemes every ROI voxel, one stored as 0 included, takes a
level of 1 or more (`TextureFeature::bin_roi_voxel`). With no binning a level is the intensity, and
`roi_level_lift` raises every level of a ROI that holds intensity 0 by one. So level 0 is the
background at every setting.

**One and a half axes, not two.** `GLDM_GREYDEPTH` is the family's own binning, and its *sign*
selects the scheme rather than its magnitude alone:

| `GLDM_GREYDEPTH` | scheme (`texture_feature.h:101-103`) |
|---|---|
| `< 0` | radiomics — magnitude is the bin count |
| `> 0` | MATLAB — magnitude is the level count |
| `= 0` | IBSI — no binning, the ROI's own levels, raised by one if the ROI holds intensity 0 |

`IBSI=true` does not add a dimension: it **forces `greyInfo` to 0**, so it collapses onto the third
row above rather than crossing with it. That is why the table below is a list of points and not a
cross-product. `GREYDEPTH` is read by other families but never by this one, so a recipe that names it
is recording an inert setting, not a config point.

Three things that would be axes in the IBSI definition are **not settable** here, and that is itself
part of the verdict:

- the **neighbourhood distance** *d* is fixed at Chebyshev 1 by the 26-entry `shifts` table;
- the **coarseness parameter** *alpha* is fixed at 0 — `pi == neig_pi`, an exact grey-level match;
- there is **no angle axis**. A dependence count sums the whole neighbourhood at once, so unlike GLCM
  and GLRLM this family has no per-direction values and no aggregation step.

There is no GPU axis either: `D3_GLDM_feature::calculate()` has no `STNGS_USEGPU` branch.

## Config points

| `GLDM_GREYDEPTH` | `IBSI` | benchmark | verdict | recipe / oracle |
|---|---|---|---|---|
| `-20` (binCount 20) | false | `bench_compat_liver_3d` | **VALID(pyradiomics)** | `gldm3d.pyradiomics_bincount20`; all 14 features asserted in `test_3d_gldm_pyradiomics.h` at `abs=1e-9`, `3GLDM_DE` at `abs=4e-3` |
| `-8` (binCount 8) | false | `bench_volmin_3d`, `bench_volmin_ctrl_3d` | **VALID(pyradiomics)** | `gldm3d.pyradiomics_volmin_bincount8`; 13 features asserted in `tests/python/test_3d_gldm_pyradiomics.py` at `rel=1e-9`, in RAM and out of core, on a ROI holding the volume's lowest intensity and on its control; `3GLDM_DE` left out for `fast_log10` |
| `0` — no binning | false and true | `bench_compat_ngtdm_3d_ball`, label 57 | **VALID(pyradiomics)** | `gldm3d.pyradiomics_binwidth1_ball`; all 14 features asserted in `tests/python/test_3d_gldm_pyradiomics.py`, 13 at `rel=1e-9` and `3GLDM_DE` at `abs=4e-3`, in RAM and out of core, on a ROI holding intensity 0 and on its control; the matrix in `test_3d_gldm_pyradiomics.h` |
| `64` (MATLAB levels) — **the default**, the coarse grey depth | false | `bench_ut57_3d` | **VALID-prod-only** → regression | `gldm3d.regression_ut_phantom`; all 14 pinned in `test_3d_gldm_regression.h` at `rel=1e-9`; no oracle claim |
| `0` — no binning | false | `bench_ut57_3d` | **VALID-prod-only** → regression | `gldm3d.regression_ut_phantom_nobinning`; all 14 pinned in `test_3d_gldm_regression.h` at `rel=1e-9`; no oracle claim — see below |
| any | true | — | **same cell as the row above** | forced to `greyInfo = 0`, i.e. the same code path, reached a different way; the pins above are what guard it |
| `-8` (binCount 8) | false | `bench_constant_roi_3d` | **VALID(pyradiomics)** | a ROI of one intensity: `gldm3d.pyradiomics_constant_roi`; all 14 features asserted in `test_3d_gldm_pyradiomics.h` at `abs=1e-9`, relative to a pin above 1, `3GLDM_DE` at `abs=4e-3`, in RAM and out of core; see below |

## The measured cell

PyRadiomics 3.0.1 and Nyxus agree at the first cell without a convention allowance, which is what
makes SPEC §7's exact tier honest here rather than generous:

| | worst | where |
|---|---|---|
| absolute | 7.11e-15 | `3GLDM_SDHGLE` |
| relative | 8.79e-16 | `3GLDM_LDLGLE` |

Eight of the fourteen agree to the last bit; the other six carry a residual of at most 7.11e-15. The band is `abs=1e-9`, six orders inside the worst
measurement. `3GLDM_DE` is the single exception at `abs=4e-3` against a measured `1.7512e-3`, for
`fast_log10()` — a documented fast path in this codebase, banded rather than reported.

Three facts make the cell comparable at all, and all three are asserted rather than assumed:
`distances=[1]` against the 26-entry `shifts` table, `gldm_a=0` against `pi == neig_pi`, and the
dependence offset — PyRadiomics puts a voxel with no dependent neighbour in column `j=1`, Nyxus
starts `nd = 1` — so the two index the same column. `TEST_3D_GLDM_SMALLMATRIX_PYRADIOMICS` is the
direct check: a 4×4×3 volume with two identical populated slices, where every dependence must come
out `2 * (in-slice matches) + 2`. It runs that check against two matrices — the `P` that
`D3_GLDM_feature::calculate()` built on those voxels, read off the feature object, and one written
out in the test file independently of it — so the neighbourhood under assertion is production's own,
and so are the allocation, the row mapping and the fill loop on top of it.
`gen_gldm3d_pyradiomics.py` rebuilds the whole matrix from the definition and requires all 163 cells
to match PyRadiomics' C extension.

## The no-binning cell

`GLDM_GREYDEPTH = 0` is the family's no-binning production point: `--coarseGrayDepth=0` or
`3gldm/greydepth=0` selects it, and `IBSI=true` reaches the same path deliberately. A run that names
neither starts at the coarse grey depth, 64 — `Environment::compile_feature_settings()` gives
`GLDM_GREYDEPTH` that value — which is the row above it. On a ROI of integer intensities whose lowest
is 0 or 1 PyRadiomics at `binWidth=1` has the same levels, and `gldm3d.pyradiomics_binwidth1_ball`
vets the cell there. Above that Nyxus keeps the raw intensities where PyRadiomics numbers from 1, so on
`bench_ut57_3d` the cell is **VALID-BUT-PRODUCTION-ONLY** under SPEC §5.1, i.e. a regression row.

The `64` snapshot cannot stand in for it. It is a genuinely different quantity, not a rounding — on
`bench_ut57_3d` the same ROI gives:

| feature | `GLDM_GREYDEPTH=64` | `GLDM_GREYDEPTH=0` |
|---|---|---|
| `3GLDM_HGLE` | 1957.1946 | 4275550.79 |
| `3GLDM_GLV` | 153.0947 | 341996.30 |
| `3GLDM_SDE` | 0.15361 | 0.86996 |
| `3GLDM_DE` | 8.40347 | 11.48909 |

All fourteen are pinned at this cell in `test_3d_gldm_regression.h`
(`test_3d_gldm_<feature>_nobinning_regression`, recipe `gldm3d.regression_ut_phantom_nobinning`,
`rel=1e-9`), regenerated by `test_3d_gldm_dump_nobinning_regression()`. Those pins claim **no
vetting**: whether PyRadiomics can be made to skip discretisation on a non-integer intensity volume
is an open question, so what the row establishes is that the no-binning values on this phantom cannot
move silently.

## A ROI of one intensity

Such a ROI is computed like any other: one grey level, and a dependence per voxel. On
`bench_constant_roi_3d` PyRadiomics 3.0.1 at `binWidth=1`, `gldm_a=0`, `distances=[1]` builds a 1×4
`P_gldm`, `[8, 20, 16, 4]`, and Nyxus reproduces every feature. PyRadiomics-style binning puts the one
intensity in level 1, MATLAB-style binning in level *n*, and no binning keeps the intensity, so only the
grey-level-weighted features move with the setting (`test_3d_constant_roi_is_computed_mechanics`).

With no binning the matrix has the one row of the ROI's level, not a row per intensity below it
(`TextureFeature::unbinned_grey_levels()`). A ROI whose voxels all have intensity 0 is lifted
to level 1 and computed there (`test_3d_constant_roi_zeros_mechanics`).

## What would move a cell to VALID

For `GLDM_GREYDEPTH = 0` / `IBSI=true` on `bench_ut57_3d`: a PyRadiomics run with binning disabled on
the same ROI. The fixture, the generator and the recipe machinery are all in place, so it is a
re-measurement rather than new plumbing — the open part is whether the two tools mean the same thing
by "no discretisation" on a non-integer intensity volume.
