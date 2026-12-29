# NGLDM and GLDZM means vs their closed form — vetting report

**Verdict: vetted, with no value change.** Eight features, the grey-level mean and the dependence-count
or zone-distance mean of each family in 2D and 3D, are asserted at `abs=1e-9` against integer ratios:

| features | recipe | test |
|---|---|---|
| `GLDZM_GLM`, `GLDZM_ZDM` | `gldzm.ibsi_phantom_2d`, per slice | `test_2d_gldzm_analytic.h` |
| `NGLDM_GLM`, `NGLDM_DCM` | `ngldm.ibsi_phantom_2d`, per slice | `test_2d_ngldm_analytic.h` |
| `3GLDZM_GLM`, `3GLDZM_ZDM` | `gldzm3d.mirp_compat_phantom`, `gldzm3d.mirp_compat_phantom_radiomics` | `test_3d_gldzm_analytic.h` |
| `3NGLDM_GLM`, `3NGLDM_DCM` | `ngldm3d.mirp_samelevels`, `ngldm3d.mirp_ibsi_rawlevels` | `test_3d_ngldm_analytic.h` |

Generator: `oracles/gen_texture_means_analytic.py`, numpy only, offline.

## Why analytic

MIRP emits no mean column for either matrix and IBSI defines none, so no tool can be pinned. Each
feature is still a closed form over a matrix MIRP is compared on:

- the NGLDM has one entry per ROI pixel: `GLM` = sum of levels / N, `DCM` = sum of dependence counts / N;
- the GLDZM has one entry per zone: `GLM` = sum of zone levels / Ns, `ZDM` = sum of zone distances / Ns.

Every sum is an integer, so the goldens are written as ratios and carry no rounding of their own.

## What makes the reference independent

The generator builds each matrix from the IBSI definition and reads nothing Nyxus computed. Two checks
tie it to MIRP, both at `rel=1e-12`:

1. **The matrix.** Every MIRP golden pinned for the family at these recipes is recomputed from it: 64
   per-slice values and 16 four-slice means for 2D GLDZM, 17 four-slice means for 2D NGLDM, 16 values
   for 3D GLDZM, 16 at each of the two 3D NGLDM recipes. All 145 reproduce.
2. **The mean.** A variance is the second moment less the squared mean, and MIRP emits both, so
   `sqrt(HGLZE - GLV)` and its three siblings are the means inside MIRP's own variances. They match
   wherever the pins are one ROI's values. The 2D NGLDM pins are averages over four slices, to which
   the identity does not apply, so that family rests on the first check.

## Scope

At `ngldm3d.mirp_samelevels` the grey levels are Nyxus' `GREYDEPTH=64` binning reproduced in numpy, as
for the MIRP rows there, so that cell covers the matrix and the mean but not the binning (SPEC 4). The two
level-zero recipes below, which bin at `GREYDEPTH=4` and `8`, are narrowed the same way. At the other
recipes nothing is binned, or the binning is the identity on the fixture. The generator measures what is
left out at `ngldm3d.mirp_samelevels`: over IBSI's fixed bin number at 64 bins, which is how MIRP bins the
ROI, `3NGLDM_GLM` is 31.2017 against 41.4747 and `3NGLDM_DCM` 4.0232 against 5.10127, 25% and 21% off.
Both are the means inside MIRP's own variances at `ngldm3d.mirp_fbn64`, which the generator checks.

Three of the four 2D slices have every zone at distance 1, so `GLDZM_ZDM` is discriminated by slice 2
alone, where two of the seven zones are at distance 2. The 3D phantom has 250/182.

## A ROI with grey level 0

`NGLDM_GLM`, `NGLDM_DCM` and their 3D twins divide by the count of all ROI pixels, while `LGLCE`,
`LDLGLE` and `HDLGLE`, which divide by the squared grey level, are means over the pixels of nonzero
level. The two counts differ only on a ROI with a pixel at level 0, which the fixtures above do not
have, so the four means are asserted on one that does:

| features | recipe | level-0 pixels | test |
|---|---|---|---|
| `NGLDM_GLM`, `NGLDM_DCM` | `ngldm.mirp_level_zero_depth4` | 11 of 53 | `test_2d_ngldm_analytic.h` |
| `3NGLDM_GLM`, `3NGLDM_DCM` | `ngldm3d.mirp_volmin_level_zero_depth8` | 55 of 560 | `python/test_3d_ngldm_analytic.py` |

There the matrix is tied to MIRP by the three values MIRP pins at each recipe, reproduced from the
entries of nonzero level. The levels are Nyxus' binning reproduced in numpy, so the binning is not
covered (SPEC 4).

## Negative controls

Each mean was mutated at the line that accumulates it, in all four sources, and the two families'
C++ tests rerun:

| mutation | fails |
|---|---|
| `DCM` and `ZDM` weighted by the matrix column `j` instead of `j + 1` | all six `DCM` and `ZDM` cases |
| `GLM` weighted by the grey level plus one | all six `GLM` cases |
| `GLM` weighted by the row index plus one instead of the grey level | the three NGLDM `GLM` cases; **no GLDZM one** |

Dividing `GLM` and `DCM` by the count of the pixels at nonzero level, in `ngldm.cpp` and `3d_ngldm.cpp`,
fails the four level-zero cases and no other case of either mean.

The last row of the table is a limit of the GLDZM recipes, not of the goldens: with no binning 2D GLDZM's rows are the
levels 1 to the maximum, and the 3D phantom holds every level from 1 to 8, so there the row index plus one
is the level. In 3D, `test_3d_gldzm_glm_regression` on `bench_ut57_3d`, whose levels start at 22, does
fail, which is why that snapshot stays beside the analytic rows. In 2D
`docs/examples/gldzm_worked_example.py`, which `test_docs_examples_mechanics.py` runs, holds `GLDZM_GLM`
at the default binning, where the levels have gaps.
