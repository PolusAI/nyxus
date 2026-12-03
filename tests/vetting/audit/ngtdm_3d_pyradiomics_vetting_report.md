# 3D NGTDM vs PyRadiomics — vetting report

All five 3D NGTDM features reproduce PyRadiomics 3.0.1 **exactly** — every one identical in all 53
bits of the mantissa — on the fixture the family's test header already named. So the five `vetted`
rows were right, and what this audit changes is everything around them: the band they were asserted
at, the recipe they record, the matrix underneath them, and one defect that made the family
unusable in the configuration a default run reaches.

| what | before | after |
|---|---|---|
| oracle band | `agrees_gt(..., 10.)` = ±10% | `rel=1e-9` |
| NGTDM matrix (`n_i`, `p_i`, `s_i`) on the phantom | not asserted | 18 values pinned per grey level, read off the run that produced the five scalars |
| the hand-worked 4×4 example | 8 values at `agrees_gt(..., 1)` = **±100%** | 12 values at `rel=1e-9` |
| drift guards on `bench_ut57_3d` | 5 pins in a file nothing included | wired in, re-pinned at `%.17g` |
| `NGTDM_RADIUS` with no `set_metaparam("3ngtdm/radius=...")` | 0 → every feature NaN | 1, guarded by a mechanics test |
| recorded provenance | the wrong two files and a GLCM sentence | the fixture the test actually loads |
| `NGTDM_RADIUS=2` | honoured but never asserted | a second recipe, five features and the matrix, at `rel=1e-9` |

---

## Tool and configuration

| | |
|---|---|
| Tool | PyRadiomics **3.0.1** (SimpleITK 2.3.1, Python 3.8), conda env `nyxus_oracle` |
| Generator | `tests/vetting/oracles/gen_ngtdm3d_pyradiomics.py` |
| Benchmarks | `bench_compat_ngtdm_3d` — `compat_int_ngtdm_3d.nii` + `compat_seg_ngtdm_3d.nii`, label 57; `bench_compat_ngtdm_3d_ball` — `compat_int_ngtdm_3d_ball.nii` + `compat_seg_ngtdm_3d_ball.nii`, label 57 |
| Recipes | `ngtdm3d.pyradiomics_binwidth1`, `ngtdm3d.pyradiomics_binwidth1_r2`, `ngtdm3d.pyradiomics_binwidth1_ball`; and against MIRP 2.6.0 (`nyxus_mirp`, `gen_ngtdm3d_mirp.py`), `ngtdm3d.mirp_fbn_mixed` on label 59 of the ball file — see "Voxels with no ROI neighbour" |
| PyRadiomics settings | `binWidth=1`, `distances=[1]` (or `[1, 2]`), `resampledPixelSpacing=None`, `force2D=False`, `imageType=Original` |
| Nyxus settings | `GREYDEPTH=100`, `IBSI=false`, `NGTDM_GREYDEPTH=0`, `NGTDM_RADIUS=1` (or 2) |

The phantom is 4×4×3 = 48 voxels: one populated slice of the discrete values 1..5 between two
all-zero slices, with **every** voxel labelled 57.

**The two grey-level scales coincide, they are not made to.** PyRadiomics' `binWidth=1` maps a value
to `floor(x/1) − floor(min/1) + 1`, and the phantom's minimum is 0, so its levels 0..5 become 1..6.
Nyxus does not bin at all at `NGTDM_GREYDEPTH=0`, but `D3_NGTDM_feature::calculate()` shifts every
level by one when the minimum is zero — landing on the same 1..6. Nothing is background on either
side. That is why a `rel=1e-9` band is honest here rather than optimistic: there is no discretisation
convention left to absorb.

### PyRadiomics cannot load this phantom through its public API

`imageoperations.getMask()` raises

```
ValueError: No labels found in this mask (i.e. nothing is segmented)!
```

whenever `numpy.unique(mask)` has a single entry. This mask is label 57 in all 48 voxels, so it trips
that check, and `RadiomicsFeatureExtractor.execute()` goes through `getMask()`. **The invocation the
test header recorded —**

```
pyradiomics mri.nii.gz liver.nii.gz --param settings1.yaml
```

**— has therefore never been runnable against this fixture**, and it named two files
(`ut_inten.nii` as both image and mask) that the test does not load either. The generator constructs
`radiomics.ngtdm.RadiomicsNGTDM` directly, which reaches the same feature code without the loader
check. That limitation is now recorded in `TOOLS.md` and in the benchmark entry, because it applies
to any future oracle run against a background-free mask, not only to this family.

### Two references, not one

Because the oracle had to be driven through a non-public entry point, `gen_ngtdm3d_pyradiomics.py`
carries `reference_ngtdm()`: a plain-numpy NGTDM built from the IBSI definition, in exact rational
arithmetic, with no `radiomics` import in its path. Every value in this report is produced by both.

| comparison | worst relative difference |
|---|---|
| PyRadiomics vs the independent reference, 6 levels × (`p_i`, `s_i`) | **2.7e-16** |
| PyRadiomics vs the independent reference, 5 features | **0** |
| PyRadiomics vs the independent reference, doc example, 4 levels | **0** |

So the numbers Nyxus is held to are the definition's, not one implementation's reading of it.

---

## Results — Nyxus reproduces all five bit-for-bit

Nyxus values from `test_3d_ngtdm_dump_pyradiomics()`, at `%.17g`:

| feature | PyRadiomics 3.0.1 | Nyxus | rel. diff | verdict |
|---|---|---|---|---|
| `3NGTDM_BUSYNESS` | 4.5534015564267669 | 4.5534015564267669 | 0 | agree |
| `3NGTDM_COARSENESS` | 0.030118770647251797 | 0.030118770647251797 | 0 | agree |
| `3NGTDM_COMPLEXITY` | 32.130372204003443 | 32.130372204003443 | 0 | agree |
| `3NGTDM_CONTRAST` | 0.23138014315250832 | 0.23138014315250832 | 0 | agree |
| `3NGTDM_STRENGTH` | 1.2458005968884538 | 1.2458005968884538 | 0 | agree |

Not "agree to 1e-15" — identical doubles. The band is set at `rel=1e-9` rather than at equality
because a cross-tool assertion should survive a compiler's reassociation of the same sum, not because
anything was measured off it.

**No feature in this family goes through `fast_log10`.** Coarseness, Contrast, Busyness, Complexity
and Strength are sums of products, absolute differences and squares — there is no logarithm anywhere
in `3d_ngtdm.cpp`. That is why this family holds the exact tier where 2D GLDM's `GLDM_DE`, 2D GLSZM's
entropy and 3D GLRLM's `RE` each needed a measured band.

---

## The radius is asserted at two values, not one

`NGTDM_RADIUS` is the one axis of this family a run gets wrong by leaving it alone, and a single
config point cannot tell an implementation that honours it from one that ignores it. So the same
phantom is asserted a second time at radius 2, against PyRadiomics at `distances=[1, 2]`:

| feature | radius 1 | radius 2 | change | rel. diff vs PyRadiomics |
|---|---|---|---|---|
| `3NGTDM_BUSYNESS` | 4.5534015564267669 | 2.939225091018405 | −35% | 0 |
| `3NGTDM_COARSENESS` | 0.030118770647251797 | 0.046659528581847694 | +55% | 0 |
| `3NGTDM_COMPLEXITY` | 32.130372204003443 | 21.8284982055839 | −32% | 0 |
| `3NGTDM_CONTRAST` | 0.23138014315250832 | 0.17445848889575338 | −25% | 0 |
| `3NGTDM_STRENGTH` | 1.2458005968884538 | 1.6522756918969699 | +33% | 0 |

Exact again, and the matrix under them is pinned per level as well
(`test_3d_ngtdm_matrix_r2_pyradiomics`). Negative control: rebuilding the five `*_r2_pyradiomics`
assertions and `test_3d_ngtdm_matrix_r2_pyradiomics` at radius 1 fails all six, each reporting the
whole gap above rather than a rounding difference.

### `distances` is a list of shells, not a radius

The obvious reading of "radius 2 is `distances=[2]`" is wrong. PyRadiomics' `distances` names the
Chebyshev shells the neighbourhood is drawn from, so `distances=[2]` is the 98 offsets at distance
exactly 2 and excludes the 26 at distance 1; `gather_zones()` scans the solid cube `-2..2`. Measured
on this phantom against an independent numpy neighbourhood at `delta=2`:

| PyRadiomics setting | worst `s_i` rel. diff vs the solid radius-2 neighbourhood |
|---|---|
| `distances=[1, 2]` | 2.4e-16 |
| `distances=[2]` | 0.334 |

`distances_semantics_check()` in the generator re-measures both readings on every run and fails if
either verdict flips, so a PyRadiomics release that changed the convention would stop the generator
rather than silently re-pin the wrong neighbourhood.

### Why the phantom supports no third radius

`bench_compat_ngtdm_3d` is 4×4×3. At radius 3 a Chebyshev neighbourhood already reaches every voxel
of the volume from every voxel, so radius 3 and radius 4 compute the same matrix (checked against the
numpy reference) and an implementation that clamped the radius would be indistinguishable from one
that honoured it. Radius ≥ 3 therefore needs a wider fixture, not a wider oracle — which is a
different thing from the missing-reference reason the matrix used to give for radius ≥ 2.

---

## The matrix, not only the five scalars

All five features are contractions of one table over the grey levels present:

```
Coarseness = 1 / Σ p_i s_i
Contrast   = [ Σ_i Σ_j p_i p_j (i−j)² / (N_g,p (N_g,p − 1)) ] · [ Σ_i s_i / N_v,p ]
Busyness   = Σ p_i s_i / Σ_i Σ_j |i p_i − j p_j|
Complexity = Σ_i Σ_j |i−j| (p_i s_i + p_j s_j) / (p_i + p_j) / N_v,p
Strength   = Σ_i Σ_j (p_i + p_j) (i−j)² / Σ s_i
```

Eighteen numbers decide all five, and every one of those five is a sum — so two errors in the table
can cancel inside any of them. Five scalar assertions cannot tell that apart from a correct matrix.
PyRadiomics computes `P_ngtdm` **before** any feature formula runs, so intercepting it costs one
attribute read and reimplements nothing:

| grey level `i` | `n_i` | `p_i` | `s_i` |
|---:|---:|---|---|
| 1 | 32 | 0.6666666666666666 | 47.05118411000764 |
| 2 | 6 | 0.125 | 0.8266145619086798 |
| 3 | 2 | 0.041666666666666664 | 2.358288770053476 |
| 4 | 4 | 0.08333333333333333 | 9.10880296174414 |
| 5 | 1 | 0.020833333333333332 | 3.1923076923076925 |
| 6 | 3 | 0.0625 | 12.916289592760181 |

`test_3d_ngtdm_matrix_pyradiomics` asserts all 18, plus `N_v,p = 48` and the row order. Level 1
holding 32 of the 48 voxels is the two all-zero slices: they are ROI voxels, not padding.

**The table it asserts is the one the featurisation built**, read back off the feature object after
`calculate()` returns: `D3_NGTDM_feature` now exposes the levels it indexed and their `n_i`, `p_i`,
`s_i` (`get_levels()`, `get_N()`, `get_P()`, `get_S()`, `get_Nvp()`), and `extract_3d_ngtdm()` hands
them out beside `fvals`. So this assertion and the five scalar ones describe one run and one matrix,
and nothing in the test rebuilds the levels, the binning or the neighbourhoods.

Getting there took two passes, and the intermediate one is worth recording because it looked
finished. The first version carried a 48-entry literal of the phantom's levels — SPEC §5.2's
fixture-encodes-the-model shape, which would have kept passing after the loader started producing
something else. The second took the voxel cube out of the run and rebuilt the matrix from it by
calling `gather_zones()` and `calc_NGTDM()` itself. That reads the right input, but it is still a
**second** computation: it reproduced `calculate()`'s level numbering rather than observing it,
so nothing in `calculate()`'s preamble was under the assertion at all. The negative control below
measures exactly that gap. This is the same finding the reviewer raised on #438 item 2 — a mean
recomputed from a second featurisation of the same slices, where "only the accident that both are
deterministic kept them agreeing".

`test_3d_ngtdm_docmatrix_pyradiomics` keeps the reconstruction, and says so: the doc example is a
published 4×4 literal with no file behind it, so there is no featurisation to read a matrix off. It
drives `gather_zones()` and `calc_NGTDM()` directly and therefore covers those two, not the preamble
around them.

### Negative control

The rule this pass exists to satisfy is that a new assertion shape must be shown to fail. The pinned
`s_5` was moved from `3.1923076923076925` to `3.1923077242307694` — a relative error of **1e-8**,
chosen so that it exceeds the `rel=1e-9` band while level 5's share of every scalar (2% of `Σ p_i s_i`,
4% of `Σ s_i`) keeps all five features inside it.

| | result |
|---|---|
| `TEST_3D_NGTDM_MATRIX_PYRADIOMICS` | **FAILED**, `Google Test trace: grey level 5`, `3.19231e-08 > tolerance=3.19231e-09` |
| the five `TEST_3D_NGTDM_*_PYRADIOMICS` | all passed |
| `gen_ngtdm3d_pyradiomics.py` | exit 1, `FAIL ... i=5 s_i: oracle=3.1923076923076925 pinned=3.1923077242307696 rel=1e-08` |

So the per-level table catches an error in the matrix that every scalar assertion in the family is
blind to, and the generator catches it independently of the build.

**A second control, for the property reading production state adds.** Measured when `calculate()`
lifted every level by 1 where the lowest was 0 (it now numbers the levels from 1 at the ROI's lowest,
at ROI voxels only), that zero-min correction was disabled in `src/nyx/features/3d_ngtdm.cpp` (`if (false && I[0] == 0)`) with every
golden left alone. Level 0 then stays level 0, `zeroI` still names 0 as background, and the 32
zero-intensity voxels drop out of the matrix entirely:

| | result |
|---|---|
| `TEST_3D_NGTDM_MATRIX_PYRADIOMICS`, matrix read off the run | **FAILED**, `(size_t)m.Nvp Which is: 16` against `expected_nvp Which is: 48` |
| the same two assertions in their previous, reconstructing shape | **passed**, both radii |
| the ten `TEST_3D_NGTDM_*_PYRADIOMICS` scalar assertions | failed |

The middle row is the point. The reconstruction built its own level list from the cube and applied
the `+1` itself, so removing the production shift could not reach it: it went on reporting the
matrix as correct while every scalar contracted from that matrix was wrong. Reading the state
`calculate()` left behind closes that, and the five scalar assertions are not what closed it — they
say a number moved, not which of the eighteen did.

All perturbations were reverted.

### The hand-worked example was asserted at ±100%

`test_3d_ngtdm_matrix_correctness_pyradiomics` compared eight values through
`agrees_gt(P[0], 0.375, 1)`. `agrees_gt`'s third argument is a **divisor** — `tolerance = golden /
frac` — so `1` makes the tolerance equal the golden and the assertion accepts anything in
`[0, 2×golden]`. That is not a loose band on the `P` and `S` vectors the whole family is derived
from; it is no band.

The values themselves were three-significant-figure copies of PyRadiomics' documentation, and one of
them is visibly rounded: `s_3` was pinned at `3.03` where the exact value is `91/30 =
3.033333333333333`, an 1.1e-3 relative error that `rel=1e-9` rejects and `1` never could. The test is
now `test_3d_ngtdm_docmatrix_pyradiomics`, pinning all twelve entries at full precision against a
fresh run.

Two details of that example are worth recording because both tools handle them the same way and a
reader of the PyRadiomics docstring may not expect it. Grey level 4 does not occur in the image;
both tools **drop empty levels**, so the table has four rows and not the five the docstring's table
shows. And the docstring's own table and its worked arithmetic disagree on `s_3` — the table says
`2.63`, the text computes `3.03`. The run agrees with the text.

---

## The family returns NaN in the default configuration

`Environment::compile_feature_settings()` (`src/nyx/env_features.cpp`) zero-fills each family's
settings vector and then writes back the ones that must not be zero. It covered `GLCM_OFFSET`,
`GLCM_GREYDEPTH` and `GLCM_NUMANG`; it did not cover `NGTDM_RADIUS`.

`NGTDM_RADIUS` is the Chebyshev radius of the neighbourhood. At 0, `gather_zones()`'s scan is

```cpp
for (int dz = -0; dz <= 0; dz++)
  for (int dy = -0; dy <= 0; dy++)
    for (int dx = -0; dx <= 0; dx++)
      { if (neig == centre) continue; ... }
```

— one iteration, which is the voxel of consideration, which is skipped. `nd` stays 0 for every voxel,
no zone is pushed, `N` is all zeros, `Nvc = 0`, and `P[i] = 0/0`.

Measured against the settings vector the environment actually compiles, on the phantom above:

```
[PROBE] default NGTDM_RADIUS=0 NGTDM_GREYDEPTH=0
[PROBE] fcode 699 = -nan(ind)      3NGTDM_COARSENESS
[PROBE] fcode 700 = -nan(ind)      3NGTDM_CONTRAST
[PROBE] fcode 701 = -nan(ind)      3NGTDM_BUSYNESS
[PROBE] fcode 702 = -nan(ind)      3NGTDM_COMPLEXITY
[PROBE] fcode 703 = -nan(ind)      3NGTDM_STRENGTH
```

Every 3D run that asks for these features and calls no `set_metaparam("3ngtdm/radius=...")` gets
five NaNs. Nothing caught it because every assertion in the tree sets the radius explicitly: the C++
tests build their own `Fsettings`, and `tests/python/test_nyxus.py::test_3d_ngtdm_compatibility`
calls `set_metaparam("3ngtdm/radius=1")`.

**Fixed**, one line beside the GLCM default it mirrors, and guarded by
`test_3d_ngtdm_default_radius_mechanics`, which compiles the real settings vector, requires the
radius to be exactly 1 and the five values to be finite. Exactly 1, not merely finite: radius 2 is a
valid setting that produces different numbers for all five features
(`ngtdm3d.pyradiomics_binwidth1_r2`), so a lower bound would pass on a drifted default. The guard is the point: the value could be reverted by anyone reformatting
that block, and a `1` in a settings assignment does not look like a correctness constraint.

This is the same failure the tree already knows about in 2D GLCM —
`test_2d_glcm_contrast_nonzero_by_default_mechanics` exists for `GLCM_OFFSET=0`, and
`check_test_names.py`'s `KIND_EXCEPTIONS` still carries its reason. Worth a sweep: any
`NyxSetting` whose zero value is degenerate rather than merely a default needs an entry in that
block, and the two found so far were both found by accident.

---

## The drift guards ran for the first time

`test_3d_ngtdm_regression.h` held five functions, a five-entry golden table and a `#if 0` block, and
**no translation unit included it** — its five `TEST()` registrations did not exist either. It has
now been wired in, and two things about it are worth recording.

Its settings vector set `GREYDEPTH=64` and nothing NGTDM-specific, so `NGTDM_RADIUS` would have been
0 and all five assertions would have compared NaN against their pins on first execution. The file now
runs at `ngtdm3d.regression_ut_phantom` — `GREYDEPTH=64`, `NGTDM_GREYDEPTH=64`, `NGTDM_RADIUS=1` —
matching what the 3D peers' regression recipes do.

At that recipe the old pins turn out to have been roughly right and uselessly imprecise:

| feature | old pin | Nyxus, `%.17g` | rel. diff | at ±10% |
|---|---|---|---|---|
| `3NGTDM_COARSENESS` | 0.00004 | 4.1204162221171236e-05 | 2.9e-2 | passes |
| `3NGTDM_CONTRAST` | 0.66 | 0.64067304737766795 | 3.0e-2 | passes |
| `3NGTDM_BUSYNESS` | 46.0 | 45.088896286519478 | 2.0e-2 | passes |
| `3NGTDM_COMPLEXITY` | 2936.0 | 2857.3201047656198 | 2.8e-2 | passes |
| `3NGTDM_STRENGTH` | 0.024 | 0.024330922991243304 | 1.4e-2 | passes |

Every one would have passed its own ±10% band, so wiring the file in at the band it carried would
have found nothing. They are re-pinned at `%.17g` and the band tightened to `rel=1e-9`; the file
carries `test_3d_ngtdm_dump_regression()` to regenerate them.

Note the shape of that: the orphan's real problem was not that its numbers had rotted, it was that
its **settings** had never executed. A file nobody includes is untested at a configuration nobody has
run, and the configuration is the part that fails first.

---

## Range and identity checks on the pinned goldens

Run mechanically over every pin in the header by `gen_ngtdm3d_pyradiomics.py` (`range_checks`,
`cross_table_checks`), not spot-checked — 35 pinned values across three tables.

| check | scope | result |
|---|---|---|
| `> 0` | the five features | pass |
| `n_i ≥ 1` | both matrix tables (empty levels are dropped, so no row may be empty) | pass |
| `s_i ≥ 0` | both matrix tables | pass |
| levels ascending | both matrix tables | pass |
| `p_i == n_i / N_v,p` | both matrix tables, `rel=1e-12` | pass |
| `Σ n_i == N_v,p` (48 / 16) | both matrix tables | pass |
| `Σ p_i == 1` | both matrix tables, `rel=1e-12` | pass |
| **cross-table**: the five feature pins recomputed from the matrix pins alone | 5 values, `rel=1e-12` | pass |

Both groups were negative-controlled on the plumbing rather than only on the values, because the
failure mode #435 shipped was a bounds check that no longer gated the exit code:

| planted | result |
|---|---|
| `range_checks`: require `Σ p_i == 1.5` | exit 1, 2 failures named, **with every pin verification passing** |
| `cross_table_checks`: scale the derived value by 1.001 | exit 1, all 5 named |

The cross-table check is the one that earns its place. The two tables come from the same PyRadiomics
object but through different attributes, so nothing in the run itself stops one being edited without
the other; since every feature is a contraction of `(i, p_i, s_i)`, the matrix determines all five
scalars exactly. A copy-paste into one table and not the other cannot survive it.

As on 2D GLDZM: these catch a rotted pin, not a wrong definition. They are a complement to running
the oracle, not a substitute — the ±10% and ±100% bands this pass replaced would have passed every
one of them.

---

## Include hygiene

The family's two headers each opened with the same eight includes and the same twenty-line mock 3D
workflow. `test_3d_ngtdm_common.h` now holds the phantom accessor, the settings recipe and that
workflow; both files include it and repeat none of its includes.

What the audit turned up in the originals:

- **`agrees_gt` was never included.** Both files call it and neither reached `test_main_nyxus.h`;
  they compiled because `test_all.cc` includes it earlier in the translation unit. The same is true
  of `gatherRoisMetrics_3D`, `scanTrivialRois_3D`, `allocateTrivialRoisBuffers_3D` and
  `clear_slide_rois`, which are declared in `globals.h` — also reached only transitively.
- **`raw_nifti.h`** was included by the pyradiomics file and no symbol from it was used.
- `Fsettings` and `NyxSetting` came transitively through the feature header, `SimpleCube` and
  `PixIntens` through `image_cube.h` two levels down, `std::tuple` / `std::unordered_set` /
  `std::sort` through headers that happen to include them.

`test_3d_ngtdm_common.h` includes `test_main_nyxus.h` (which supplies `agrees_gt`, `globals.h`,
`roi_cache.h` and `environment.h`), the feature header, `fsystem.h`, and `<string>` / `<tuple>` /
`<vector>` for its own signatures — the shape `test_2d_gldm_common.h` and `test_2d_ngldm_common.h`
already use. Each oracle/regression file adds only what it spells itself.

Applying the reviewer's line (`code-review-818.md` §11 — *drop what a header the file already
includes explicitly supplies, and say so on that include line*) took three more out after the first
pass: `<iostream>` from the oracle and regression files and `<cmath>` from the mechanics file, all
three supplied explicitly by `test_main_nyxus.h` through the common header. `<iomanip>`,
`<algorithm>` and `<unordered_set>` stay, because nothing these files include actually supplies them
— that is the half of the rule that says not to strip what is only reachable by accident. Every
include now carries a trailing comment naming what it is for.

**All four reference tables are `static const`.** `code-review-818.md` §6 flagged new tables declared
`static` without `const`; the two most recently merged families (2D GLDM, 2D GLDZM) are `const`
throughout, and the pre-existing 3D tables are the ones that are not.

## History removed from the headers

Per SPEC and revet §6, the headers state current-state facts. Removed: the `#if 0` copy of an older
regression body, the provenance block naming `ut_inten.nii` as both image and mask, and the sentence
`(100 grey levels, offset 1, and asymmetric cooc matrix)` — a GLCM description, in the NGTDM file,
describing settings this family has no concept of. The recipe, the fixture and the two tools' binning
are recorded instead, and this report carries the rest.

---

## The generic 3D coverage sweep, and what its retirement dropped

`test_3d_ngtdm_coverage.h` is gone: upstream `ef0d2d92` deleted it together with the gldm and glszm
instantiations and the shared `Test3DFeature_WITH_3P_EMBEDDED_GT` fixture in
`test_3d_coverage_common.h`, which had no caller left after them. NGTDM is now covered by its named
tests alone, which is the condition the retirement was made under: every one of the family's five
features has its own `TEST_3D_NGTDM_<FEATURE>_PYRADIOMICS`, and the sweep's oracle half called the
same `assert_3d_ngtdm_feature_pyradiomics` those tests call, so its cases were duplicates.

They were not duplicates in full, and the difference is worth recording rather than losing.
`Test3DFeature_WITH_3P_EMBEDDED_GT`'s body was three assertions and only the third was the duplicate.
The second, `assert_3d_feature_is_registered_and_computable`, was itself five checks, and they were
not covered equally — measured across `871ebfc` and the families that had retired by then:

| | check | covered elsewhere? |
|---|---|---|
| A1 | `find_3D_FeatureByString(name, fcode)` resolves | **yes** — `resolve_3d_ngtdm_fcode` in this family, and the retired families' `_regression.h` files call it too (1–3 sites each) |
| A2 | the name maps to the expected `Feature3D` code | **yes**, same place |
| A3 | the feature is in some `D3_*::featureset` | **yes**, by a different route — `FeatureManager::check_11_correspondence()` runs inside `test_feature_manager_mechanics.h` and its zero-provider branch is this property over the whole enum. Substitution rather than identity: A3 read the nine `D3_*::featureset` statics, `check_11_correspondence` reads `FeatureManager::full_featureset`, and those coincide only while the constructor registers exactly those nine classes |
| A4 | the feature's slot exists and is non-empty in the global value table | **no** |
| A5 | something finite was written there by the calculators | **no** |

A4 and A5 are what nothing else asserts: that `calculate()` followed by `save_value()` actually
populates the feature's slot. Every named test in every family — including this one's — reads
`r.fvals[fcode][0]` off an ROI it built itself. `grep` for `implemented_3d_feature_codes` or
`computed_3d_feature_values` in the retired `_regression.h` files returns 0 in all of them, so that
pair is now asserted for no 3D family. **This is an open gap, not a resolved one** — the retirement
deleted A4/A5 rather than porting them, and closing it needs a home that is not per-family.

**One thing A5 was not.** `make_3d_coverage_settings()` hand-set `NGTDM_RADIUS = 1` and every family
greydepth to 64, so the sweep exercised the calculators under a correctly-configured `Fsettings` and
never through `compile_feature_settings()`. It could not have caught the NaN defect above, and should
not be credited with that class of check — `test_3d_ngtdm_default_radius_mechanics` is the only thing
covering it.

## Registry corrections

The family had five rows and now has fifteen — one per `(feature x config recipe x oracle)`
assertion, per SPEC 3. All five originals were already `status=vetted`, `oracle=pyradiomics`,
`agreement=agreed`, and that verdict survives. What changed on them:

- `config_recipe` was **empty** on all five → `ngtdm3d.pyradiomics_binwidth1`.
- `tolerance` was **empty** on all five → `rel=1e-9`. An empty tolerance column on a vetted row is
  how a ±10% band goes unnoticed.
- `target_test` named `test_3d_ngtdm_pyradiomics.h`, which is where the assertions already were →
  cleared. `source` `tracker` → `audit`.
- `notes` read `test_3d_ngtdm_regression.h ORPHANED (not #included; never run) - left per decision A`
  on all five → replaced with what backs the row.
- `test_name` and `benchmark` were empty (the columns postdate these rows) →
  `TEST_NYXUS.TEST_3D_NGTDM_<F>_PYRADIOMICS` and `bench_compat_ngtdm_3d`.

**The radius-2 recipe gets five rows of its own**, carrying `config_recipe`
`ngtdm3d.pyradiomics_binwidth1_r2`, `current_test` `test_3d_ngtdm_pyradiomics.h` and `test_name`
`TEST_NYXUS.TEST_3D_NGTDM_<F>_R2_PYRADIOMICS`, and the radius-2 narrative moves out of the
radius-1 rows' `notes` and into them.

**The drift guards get five rows of their own too**, at `config_recipe`
`ngtdm3d.regression_ut_phantom`, `status=regression`, no oracle, `current_test`
`test_3d_ngtdm_regression.h`, `test_name` `TEST_NYXUS.TEST_3D_NGTDM_<F>_REGRESSION` and benchmark
`bench_ut57_3d` — and `test_3d_ngtdm_regression.h` comes **out** of the ten PyRadiomics rows'
`current_test`, where it had been folded in beside the oracle file. It never belonged there: that
header asserts a different fixture (`bench_ut57_3d`, not `bench_compat_ngtdm_3d`) at a different
recipe (`NGTDM_GREYDEPTH=64` MATLAB binning, where bin 1 is background) against Nyxus' own snapshots
and no oracle. A row's `config_recipe`, `tolerance` and `benchmark` describe one assertion, so a row
that names two files describing two recipes has columns that are false of one of them — and the
drift pins, having no row, had no recipe, no band and no benchmark recorded anywhere a checker
reads. `tests/python/test_nyxus.py` stays on the radius-1 rows: `test_3d_ngtdm_compatibility` asserts
the same five goldens on the same fixture at the same recipe through the Python API, so it is the
same assertion in a second language binding, not a second config point.

An earlier draft of this section kept the second config point in `notes` instead, on the grounds
that "the registry keys a row by feature" and that ten rows would overstate the family's coverage.
Both halves are wrong, and both are measurable:

- The registry does not key by feature. SPEC 3 is explicit -- "one row per assertion, a
  `(feature x config recipe x oracle)` triple ... a feature can (and for confidence should) have
  several rows" -- and this scanner's own docstring repeats it. Twenty-two features in
  `oracle_coverage.csv` already carry more than one row, **including 2D NGTDM**, which splits
  `ngtdm.ibsi_phantom_2d` from `ngtdm.default_fbn100`. The 3D rows were the outlier.
- Ten rows do not inflate the rollup. `check_coverage.py`'s headline metric is per feature -- "is
  there at least one row with `outcome=vetted`" -- so the split is invisible to it: regenerating
  `coverage_report.md` after adding the five rows leaves it byte-identical.

Burying the radius-2 assertion in `notes` cost something concrete. `config_recipe`, `tolerance`,
`current_test`, `test_name` and `benchmark` are the columns every checker reads, and prose in
`notes` is read by none of them, so `TEST_3D_NGTDM_<F>_R2_PYRADIOMICS` could have been deleted with
`scan_ngtdm3d_coverage.py --check`, `check_coverage.py --check` and `check_test_names.py --check`
all staying green -- the same hole the coverage-sweep retirement had to close. It is now guarded:
renaming one of the five to a case that does not exist is reported as
`test_name ... resolves to no registered case in test_all.cc`.

No row changes status, and no feature in this family lacks an oracle.

## A ROI that does not fill its bounding box

`bench_compat_ngtdm_3d` is its own bounding box, so every assertion above holds equally for a
neighbourhood confined to the ROI and for one that takes in the whole cube `calculate()` builds. The
family's neighbourhood is the ROI's: `calculate()` builds a ROI mask over the bounding box from the
voxel cloud, takes its grey levels from the ROI's voxels alone, and lets only ROI voxels be centres
or neighbours; `osized_calculate()` does the same with the mask its plane window carries. Value
alone cannot decide membership, because the binned cube gives background 0 and a ROI voxel of
intensity 0 is also 0.

`ngtdm3d.pyradiomics_binwidth1_ball` asserts this on `bench_compat_ngtdm_3d_ball`: a digital ball of
radius 3, 123 voxels in a 7×7×7 box that is 64% background, 18 of them at 0. PyRadiomics' public
extractor loads it, and the generator requires the extractor, `RadiomicsNGTDM` and the numpy NGTDM to
agree before pinning (worst 1.8e-16). Nyxus matches all five features and the six-row matrix to
≤ 3e-16, at `rel=1e-9`.

What the fixture discriminates, measured by running the five assertions against two other
neighbourhood rules:

| neighbourhood rule | ball assertions | busyness | coarseness |
|---|---|---|---|
| ROI voxels only (the family) | pass | 2.8044 | 0.030332 |
| every cell of the bounding box | fail | ×8.0 | ×0.22 |
| bounding box, background told apart by value (`!= 0`) | fail | — | — |

The table was measured when `calculate()` lifted background to 1 along with every ROI level, so a
test for 0 matched nothing; the ball's ROI voxels at 0 would have defeated a test for the lifted value
just as well. `calculate()` now numbers the levels at ROI voxels only and takes neighbours from the
mask, so no rule that tells background apart by value is involved.

**The out-of-core path** is asserted against the same oracle in
`tests/python/test_3d_ngtdm_pyradiomics.py`, on a 24×60×60 ellipsoid (37,792 voxels in an
86,400-voxel box, 3,664 at level 0) at `ram_limit` 1000 MB and 1 MB, each at `NGTDM_RADIUS` 1 and 2
(PyRadiomics `distances=[1]` and `[1, 2]`); the test reads the run's log to confirm the 1 MB run is
processed as oversized and goes through `osized_calculate()`. Radius 1 is the default, so it cannot
show that a path reads the requested radius; radius 2 can, and with `osized_calculate()` held at
radius 1 the out-of-core radius-2 case is the one that fails. The generator cross-checks both
radii's goldens against its numpy NGTDM (worst 1.6e-15 at radius 1, 6.9e-16 at radius 2). The
in-RAM/out-of-core equality test in `test_ooc_mechanics.py` uses a whole-volume mask and cannot
reach this case.

## Voxels with no ROI neighbour: Nyxus follows IBSI, so the oracle is MIRP

A ROI voxel with no other ROI voxel within the radius has no neighbourhood mean. Nyxus follows IBSI
here, as MIRP does: such a voxel is in no matrix row and counts towards none of `n_i`, `N_v,p`,
`N_v,c` or `N_g,p`. `N_g,p`, the denominator of Contrast's `N_g,p (N_g,p − 1)` and the `N_g,p = 1`
test in Busyness, is the number of **non-empty rows**, so a level that only such voxels carry keeps a
row with `n_i = 0` and does not count. IBSI, MIRP (`n_p` after the neighbourless voxels are removed)
and PyRadiomics (`sum(n_i > 0)`) all define `N_g,p` that way.

PyRadiomics parts from the other two on the voxel itself: it keeps it as a row with `s_i = 0`, which
adds to `n_i`, `N_v,p` and `N_g,p`. So **any ROI holding even one such voxel** gives different values
in PyRadiomics on all five features, not only a ROI made of nothing else. That is why every
PyRadiomics fixture in this report is a ROI in which every voxel has a neighbour (the generator fails
on the ball or the out-of-core ellipsoid otherwise), and why the mixed case is held to MIRP.

| ROI | Nyxus | MIRP 2.6.0 | PyRadiomics 3.0.1 |
|---|---|---|---|
| none of its voxels has a neighbour (label 58 of the ball file) | soft-NaN, all five (`test_3d_ngtdm_isolated_voxels_mechanics`; out-of-core: `test_3d_ngtdm_ooc_empty_matrix_mechanics`) | NaN, all five | Coarseness 1e6, the other four 0 |
| some voxels have a neighbour, one does not, at a level of its own (label 59) | the MIRP values | Coarseness 0.2, Contrast 6, Busyness 1.0714, Complexity 10, Strength 2 | Coarseness 0.2667, Contrast 1.125, Busyness 0.5357, Complexity 11, Strength 2.1111 |

Recipe **`ngtdm3d.mirp_fbn_mixed`**: label 59 of `bench_compat_ngtdm_3d_ball` — three voxels in a
chain at levels 3, 0, 3 and a lone voxel at level 2 — at the Nyxus settings of
`ngtdm3d.pyradiomics_binwidth1`. MIRP runs at `by_slice=False`, distance 1,
`base_discretisation_method="fixed_bin_number"` with 4 bins; over the ROI's integer levels 0..3 that
maps `x` to `x + 1`, the levels Nyxus' numbering from 1 at the ROI's lowest produces, and the generator asserts the
identity rather than relying on it. It also requires MIRP without discretisation on the levels `x + 1`,
and an independent numpy NGTDM, to agree before pinning (residual 0). `test_3d_ngtdm_mirp.h` asserts
the five features at `rel=1e-9` (measured residual 0) and the matrix: the lone voxel's level keeps an
empty row, `N_v,p = 3`, and `N_g,p = 2`, not the ROI's three levels.

The out-of-core path is held to the same recipe in `tests/python/test_3d_ngtdm_mirp.py`: the
out-of-core ellipsoid plus one voxel at a corner, outside its reach, at level 12, which the ellipsoid
(levels 0..11) does not carry. MIRP runs with 13 bins. Under the IBSI convention that voxel changes
nothing, and the five MIRP values equal the ellipsoid's PyRadiomics ones to 1e-15; the in-RAM run and
the 1 MB run, which the run's own log reports oversized, both match at `rel=1e-9`. The level-12 row is
what moves Contrast if `N_g,p` counts the ROI's levels rather than the non-empty rows: by
12·11 / (13·12), a factor of 0.846.

## Reproduction

```
conda run -n nyxus_oracle python tests/vetting/oracles/gen_ngtdm3d_pyradiomics.py
conda run -n nyxus_mirp python tests/vetting/oracles/gen_ngtdm3d_mirp.py
python tests/vetting/audit/scan_ngtdm3d_coverage.py --check
python tests/vetting/check_coverage.py --check
python tests/vetting/check_test_names.py --check
runAllTests --gtest_filter=*3D_NGTDM*
```

Full steps, including how to regenerate each table from scratch: `ngtdm_3d_golden_regen.md`.
