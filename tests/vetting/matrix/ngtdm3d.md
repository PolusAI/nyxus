# 3D NGTDM config matrix

Axes are the settings `D3_NGTDM_feature` actually reads, per SPEC §5.2 step 1 — extracted from
`calculate()` in `src/nyx/features/3d_ngtdm.cpp`, not from the settings struct at large:

```cpp
auto greyInfo = STNGS_NGTDM_GREYDEPTH(s);
if (STNGS_IBSI(s)) greyInfo = 0;
...
int neig_r = STNGS_NGTDM_RADIUS (s);
```

Three, therefore: **`NGTDM_GREYDEPTH`** (the family's own binning — `0` none, positive a MATLAB bin
count, negative a PyRadiomics-style bin count), **`IBSI`** (which forces `greyInfo` to 0 and makes the
level set a `1..max` ladder rather than the distinct values present), and **`NGTDM_RADIUS`** (the
Chebyshev radius of the neighbourhood). `GREYDEPTH` is read by the loader but not by this feature, so
it is not an axis.

Unlike the 3D NGLDM family, both of the quantities IBSI parameterises — the neighbourhood distance
*d* and the grey discretisation — **are** settable here, so the matrix has a real cross-product
rather than one usable cell.

## Config points

| NGTDM_GREYDEPTH | IBSI | NGTDM_RADIUS | verdict | recipe / oracle |
|---|---|---|---|---|
| 0 (no binning) | false | 1 | **VALID(pyradiomics)** | `ngtdm3d.pyradiomics_binwidth1` — all five features on `bench_compat_ngtdm_3d`, plus the 18-entry matrix, at `rel=1e-9`; measured residual **0** |
| 0 (no binning) | false | 1 | **VALID(pyradiomics)** | `ngtdm3d.pyradiomics_binwidth1_ball` — the same config point on `bench_compat_ngtdm_3d_ball`, a ROI that does not fill its bounding box: all five features plus the six-row matrix at `rel=1e-9`; measured residual **≤ 3e-16**. The out-of-core path is asserted against the same oracle in `tests/python/test_3d_ngtdm_pyradiomics.py` |
| 0 (no binning) | false | 1 | **VALID(mirp)** | `ngtdm3d.mirp_fbn_mixed` — the same config point on label 59 of `bench_compat_ngtdm_3d_ball`, a ROI holding voxels with a neighbour and one without, at a level of its own: all five features and the three-row matrix (one row empty, `N_g,p = 2`) against MIRP 2.6.0 at `rel=1e-9`; measured residual **0**. Held to MIRP, not PyRadiomics, because PyRadiomics keeps a voxel with no neighbour (see below). The out-of-core path is asserted against the same oracle in `tests/python/test_3d_ngtdm_mirp.py` |
| 64 (MATLAB) | false | 1 | **VALID-prod-only** → regression | `ngtdm3d.regression_ut_phantom`; five pins in `test_3d_ngtdm_regression.h` on `bench_ut57_3d` at `rel=1e-9` |
| 0 (no binning) | false | 1 | **VALID(mirp)**, **VALID(pyradiomics)** | `ngtdm3d.mirp_edges`, `ngtdm3d.pyradiomics_edges` — the volumes of `bench_ngtdm3d_edge_rois`, at their own levels and raised by 9, in RAM and out of core: all five features at `abs=1e-9`; measured residual **0**. They reach the definitions' degenerate cases (a constant volume, one active level, a busyness denominator of 0) and show that an intensity offset changes nothing |
| any | true | 1 | **VALID(mirp)**, **VALID(pyradiomics)** | `ngtdm3d.mirp_edges`, `ngtdm3d.pyradiomics_edges` — the same assertions run in IBSI mode too. IBSI mode builds the `1..max` ladder, which includes levels with `n_i = 0`; an empty row adds nothing to any feature, so the values are the same as with no binning and the same pins hold; measured residual **0** |
| any | any | **0** | **INVALID — degenerate** | the neighbourhood is empty, no voxel is recorded as having a neighbour, the matrix is empty and every feature is reported as the soft-NaN value — the same path a ROI none of whose voxels has a neighbour takes (`test_3d_ngtdm_isolated_voxels_mechanics`). `compile_feature_settings()` defaults `NGTDM_RADIUS` to 1, and `test_3d_ngtdm_default_radius_mechanics` holds it there |
| 0 (no binning) | false | 2 | **VALID(pyradiomics)** | `ngtdm3d.pyradiomics_binwidth1_r2` — all five features on `bench_compat_ngtdm_3d` plus the six-row matrix, at `rel=1e-9`; measured residual **0** |
| any | any | ≥3 | **VALID in principle, not exercised** | the setting is honoured, and PyRadiomics' `distances` reaches any radius, but the phantom is 4×4×3: at radius 3 every voxel neighbours every other one and the matrix stops depending on the radius at all. A wider fixture, not a missing oracle |

## Why the first cell is measured VALID rather than assumed

Both sides index the same six grey levels for a reason that is a property of the fixture, not of an
agreement: `bench_compat_ngtdm_3d`'s minimum intensity is 0 and its values are integers, so
PyRadiomics' `binWidth=1` (`floor(x) − floor(min) + 1`) and Nyxus' numbering of the levels from 1 at the
ROI's lowest (`x − min + 1`) both land on `1..6`. The residual is 0 in all 53 mantissa bits, and the
independent numpy reference in `oracles/gen_ngtdm3d_pyradiomics.py` reproduces the same values to
2.7e-16.

The two numberings are the same rule for integer intensities, whatever the minimum: `ngtdm3d.mirp_edges`
and `ngtdm3d.pyradiomics_edges` assert it on volumes raised by 9. On non-integer intensities
`floor(x)` and `x` part, and the settings would **not** be config-matched — which is why the recipe
records the reason rather than only the settings.

## Why the ball phantom is a second fixture at the same config point

`bench_compat_ngtdm_3d` is its own bounding box: every cell of the cube `calculate()` builds is a ROI
voxel. On it, a neighbourhood confined to the ROI and one that takes in the whole bounding box are
the same neighbourhood, so its assertions cannot tell them apart. The family reads ROI membership off
the voxel cloud — the binned cube gives background the same value, 0, as a ROI voxel of intensity 0 —
and `bench_compat_ngtdm_3d_ball` is the fixture that holds it to that: 64% of the ball's bounding box
is background, and 18 of its ROI voxels are at 0. Its grey levels are 0..5 as well, so the
coincidence of the two discretisations described above carries over unchanged.

## A voxel with no ROI neighbour, and why that case is held to MIRP

Nyxus follows IBSI, as MIRP does: a ROI voxel with no other ROI voxel within the radius is in no
matrix row and counts towards none of `n_i`, `N_v,p`, `N_v,c` or `N_g,p`, and `N_g,p` is the number of
non-empty rows. A ROI with no neighboured voxel at all has an empty matrix and reports the soft-NaN
value, which MIRP's NaN agrees with (`test_3d_ngtdm_isolated_voxels_mechanics` in RAM,
`test_3d_ngtdm_ooc_empty_matrix_mechanics` out of core).

PyRadiomics keeps such a voxel as a row with `s_i = 0`. So **any** ROI holding one parts from
PyRadiomics on all five features, not only the all-isolated ROI. Every PyRadiomics fixture is
therefore a ROI in which every voxel has a neighbour, which the generator enforces, and the mixed case
is the MIRP row `ngtdm3d.mirp_fbn_mixed` above.

## Why the MATLAB-binning cell carries no oracle

At `NGTDM_GREYDEPTH > 0` the binning is MATLAB-style, which puts background and the ROI's dimmest
voxels in the same bin, 1. ROI membership comes from the voxel cloud, so that collision changes
nothing about which voxels count. What has no counterpart is the binning itself: PyRadiomics bins by
width or by count from the ROI's own minimum, MATLAB-style binning scales from 0 to the maximum. The
cell is production-only and its pins are drift guards.

## What would move a cell

- **IBSI mode**: closed. Its empty rows add nothing to any feature, so the edge recipes hold it to the
  same MIRP and PyRadiomics pins as no binning.
- **radius 2**: closed. PyRadiomics' `distances` reaches it, and the cell is now asserted at
  `rel=1e-9` against `ngtdm3d.pyradiomics_binwidth1_r2`.
- **radius ≥ 3**: needs a wider fixture rather than a wider oracle. `bench_compat_ngtdm_3d` is
  4×4×3, so a Chebyshev radius of 3 already covers the whole volume from every voxel and radius 4
  computes the same matrix as radius 3. Nothing distinguishes an implementation that clamps the
  radius from one that honours it on this phantom.

## What `distances` means, which is not what it reads like

PyRadiomics' `distances` names Chebyshev **shells**, not a radius: `distances=[2]` is the 98 offsets
at Chebyshev distance exactly 2 and drops the 26 at distance 1. Nyxus' `gather_zones()` scans the
solid cube `-r..r`. The config-match for `NGTDM_RADIUS=2` is therefore `distances=[1, 2]`, and
`distances=[2]` is a different neighbourhood that produces different `s_i` on this phantom (`s_1` is
21.27 against the solid neighbourhood's 29.49). `distances_semantics_check()` in the generator
measures both readings against the same numpy neighbourhood every run, so a PyRadiomics release that
changed the convention would fail the generator rather than quietly re-pin the wrong cell.
