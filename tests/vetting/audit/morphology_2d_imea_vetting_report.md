# 2D morphology vs imea — vetting report

> **Current state.** The Nyxus shape2d `PERIMETER` the ISO transforms are fed is 22.970562748477146
> (vetted against OpenCV in `test_2d_contour_opencv.h`), and the three transform pins are
> regenerated from it: 7.311757214045382, 8.384216364883956, 3.101065009354617. The 26.935 below is
> the earlier value.

This family's imea rows were not part of the planned gap, but running the oracle showed the tree
disagreed with the registry in a way no naming check could catch. This report records what was
measured and what changed.

## Tool and configuration

| | |
|---|---|
| Tool | imea 0.3.5, numpy, env `nyxus_mirp` (conda) |
| Generator | `tests/vetting/oracles/gen_morphology_imea.py` |
| Recipes | `morphology.shape2d_native` (ISO transforms), `morphology.caliper_ellipse` (calipers), `morphology.chord_rectangle`, `morphology.chord_oblique` and `morphology.chord_sector` (chords, Feret angle) |
| Test | `test_2d_morphology_imea.h` |

```
python tests/vetting/oracles/gen_morphology_imea.py
```

Verifies every golden in the five tables, checks the ranges the maxima are held to, prints the evidence blocks below, and exits non-zero on
mismatch. Current run: **37 verified, 0 failed, 0 unproducible**.

## Finding 1 — an imea-named table held Nyxus snapshots

`morphology_2d_imea_shape2d_ref_vals` pinned 19 caliper/chord statistics on the 8×8 `shape2d` mask,
read by a helper named `assert_caliper_imea()` inside `test_2d_morphology_caliper_stats_imea()`.
Those values had never been compared to imea. Running imea on the same mask
(`dalpha=10`, matching Nyxus' sweep):

| feature | pinned (Nyxus) | imea | rel |
|---|---|---|---|
| STAT_FERET_DIAM_MIN | 4.47301 | 6.00000 | 34.1% |
| STAT_FERET_DIAM_MAX | 6.32220 | 8.00000 | 26.5% |
| STAT_MARTIN_DIAM_MIN | 4.25885 | 4.00000 | 6.1% |
| STAT_MARTIN_DIAM_MAX | 6.12801 | 7.00000 | 14.2% |
| STAT_NASSENSTEIN_DIAM_MIN | 1.67316 | 3.00000 | 79.3% |
| STAT_NASSENSTEIN_DIAM_MAX | 6.24165 | 6.00000 | 3.9% |

The 8×8 raster is too coarse for the hull-vs-raster conventions to converge, which is why the real
imea comparison was always done on a clean ellipse instead. The 19 snapshots now live in
`test_2d_morphology_regression.h` under a `_regression`-suffixed function and claim nothing.

**Why this matters beyond the rows.** An oracle-named test asserting a snapshot table passes every
automated check in the repo: `check_test_names.py`, `report_feature_tests.py` and
`scan_morphology_coverage.py` all attribute an oracle from the function-name suffix. Only running
the tool finds it. This is the case revet.txt step 3 warns about.

## Finding 2 — the ellipse goldens were a mix of angular steps

The ellipse table is genuinely imea-derived (11 of its 12 values sat closer to imea than to Nyxus),
but the values came from different `dalpha` settings and one — `STAT_NASSENSTEIN_DIAM_MIN` = 16.0 —
matched no run at any step tested (5, 9, 10, 15, 18, 20, 30, 36; the closest was 17.0).

Nyxus sweeps its calipers at a fixed 10° step (`rot_angle_increment`, `src/nyx/features/caliper.h`),
so `dalpha=10` is the matched configuration. Regenerated at that step, all 17 goldens come from one
run and the worst Nyxus-vs-imea residual is **4.76%**, down from 8.9%, which let the assertion
tolerance tighten from `reltol=0.10` to `0.06` (`DIAMETER_MIN_ENCLOSING_CIRCLE`: `0.05`). The old 10% bound existed to accommodate the stale
pin.

| feature | imea (dalpha=10) | Nyxus | rel |
|---|---|---|---|
| STAT_MARTIN_DIAM_MIN | 19.0 | 19.870567 | 4.58% |
| STAT_MARTIN_DIAM_MAX | 41.0 | 39.933333 | 2.60% |
| STAT_MARTIN_DIAM_MEAN | 27.5 | 27.114361 | 1.40% |
| STAT_MARTIN_DIAM_MEDIAN | 25.5 | 24.999570 | 1.96% |
| STAT_MARTIN_DIAM_STDDEV | 7.197607627229728 | 6.898214 | 4.16% |
| STAT_NASSENSTEIN_DIAM_MIN | 18.0 | 17.423218 | 3.20% |
| STAT_NASSENSTEIN_DIAM_MAX | 41.0 | 40.000000 | 2.44% |
| STAT_NASSENSTEIN_DIAM_MEAN | 24.833333333333332 | 24.239812 | 2.39% |
| STAT_NASSENSTEIN_DIAM_MEDIAN | 21.0 | 20.208603 | 3.77% |
| STAT_NASSENSTEIN_DIAM_STDDEV | 7.365459931328117 | 7.384585 | 0.26% |
| STAT_FERET_DIAM_MIN | 21.0 | 20.000000 | 4.76% |
| STAT_FERET_DIAM_MAX | 41.0 | 40.000000 | 2.44% |
| STAT_FERET_DIAM_MEAN | 31.555555555555557 | 30.658959 | 2.84% |
| STAT_FERET_DIAM_MEDIAN | 32.0 | 31.364076 | 1.99% |
| STAT_FERET_DIAM_STDDEV | 6.7595382996689475 | 6.969182 | 3.10% |
| ALLCHORDS_MIN | 1.0 | 1.000000 | 0 |
| DIAMETER_MIN_ENCLOSING_CIRCLE | 40.00019836425781 | 40.000198 | 0 |

The floor is `STAT_FERET_DIAM_MIN` at 4.76%: imea measures the rotated raster's pixel extent (21
across the minor axis), Nyxus the convex hull of the pixel centres (20). All three Nyxus calipers sweep
`theta = 0..170`, as imea does, so the gap is the hull-vs-raster convention, not a sampling or
precision difference.

## Finding 3 — the MODE statistics cannot be vetted, at any tolerance

`STAT_{FERET,MARTIN,NASSENSTEIN}_DIAM_MODE` carried `status=vetted, oracle=imea` with no imea
comparison anywhere. Attempting one shows why none is possible: the mode of a caliper distribution is
an artifact of the angular sampling step, so the oracle disagrees with *itself* by more than it
disagrees with Nyxus.

| dalpha | feret_mode | martin_mode | nassenstein_mode |
|---|---|---|---|
| 5 | 21 | 19 | 20 |
| 9 | 21 | 21 | 24 |
| 10 | 22 | 20 | 20 |
| 15 | 23 | 22 | 19 |
| 18 | 24 | 20 | 21 |
| 30 | 21 | 22 | 21 |
| **Nyxus** | **20** | **19** | **18** |

A tolerance wide enough to admit these would be wide enough to admit a genuinely wrong value, which
SPEC §7 calls a test bug. All three are demoted to `status=regression` and drift-pinned in
`test_2d_morphology_regression.h`.

The standard deviations behave the opposite way — stable to ~3% in the oracle across that same sweep
and agreeing with Nyxus to 0.26–4.8% — so they, and `ALLCHORDS_MIN` (exact), are newly vetted.

## Finding 4 — three goldens were pinned twice, and had already drifted

`DIAMETER_EQUAL_PERIMETER`, `GEODETIC_LENGTH` and `THICKNESS` each existed in the ref-vals table
*and* as a literal inside the assertion, with the assertions reading the literals — so the table
entries were dead and only the generator checked them. The two copies of
`DIAMETER_EQUAL_PERIMETER` had already diverged: `8.57365809435587` in the table against
`8.573658094355881` in the assertion. The assertions now read the table.

## Chords and the angle of the largest Feret diameter

`imea.measure_2d.statistical_length.compute_statistical_lengths(mask, 9)` turns the mask by nearest
neighbour and returns the lengths of every rotation. It gets each mask cropped to its bounding box, as
`shape_measurements_2d` crops it. The step of 9 degrees gives the 20 rotations of `ChordsFeature`; its rotation `a`
is Nyxus' rotation `90 - a` (mod 180). The standard deviations in the imea columns are taken from those
lengths with `n - 1`, as Nyxus takes them; imea's own `maxchords_std`, 20.663 on the
rectangle, and `allchords_std` divide by `n`. Recipes `morphology.chord_rectangle` and
`morphology.chord_oblique`:

| feature | rectangle: imea | Nyxus | gap | oblique outline: imea | Nyxus | gap |
|---|---|---|---|---|---|---|
| MAXCHORDS_MAX | 86 | 85 | 1 px | 139 | 139 | 0 |
| MAXCHORDS_MIN | 31 | 31 | 0 | | | |
| MAXCHORDS_MEDIAN | 43.5 | 43 | 0.5 px | 43 | 43 | 0 |
| MAXCHORDS_MEAN | 52.8 | 52.8 | 0 | 59.4 | 59.6 | 0.34% |
| MAXCHORDS_STDDEV | 21.199801 | 21.212211 | 0.06% | | | |
| ALLCHORDS_MAX | 86 | 85 | 1 px | 139 | 139 | 0 |
| ALLCHORDS_MIN | 1 | 1 | 0 | | | |
| ALLCHORDS_MEDIAN | 33 | 33 | 0 | | | |
| ALLCHORDS_MEAN | 35.452684 | 35.368124 | 0.24% | | | |
| ALLCHORDS_MODE | 31 | 31 | 0 | | | |
| ALLCHORDS_STDDEV | 18.396743 | 18.410052 | 0.07% | | | |
| MAXCHORDS_MAX_ANG, ALLCHORDS_MAX_ANG | | | | 36° | 36° | 0 |
| MAX_FERET_ANGLE | | | | 130° | 130° | 0 |

`MAXCHORDS_MODE` has an outline of its own, the double sector of `morphology.chord_sector`: 81 in both
tools. `MAXCHORDS_MIN` and `MAXCHORDS_MIN_ANG` are compared there too, 47 at 144° in both.

The rest of the gap is where the two rasters lie: Nyxus turns the ROI about a pixel, imea about the
middle of the mask, so a run can round a pixel longer in one of them. imea's own values move the same
way when empty pixels are added around the mask, and the tolerances are set to cover that. With 0 to 35
empty pixels drawn for each side of the mask, 150 draws, on every outline:

| feature | largest move of imea's value | tolerance |
|---|---|---|
| MAXCHORDS_MAX, ALLCHORDS_MAX, oblique outline | 2 px (138 to 141) | that range |
| MAXCHORDS_MAX, ALLCHORDS_MAX, rectangle | 1 px (85 to 86) | that range |
| MAXCHORDS_MEDIAN | 0.5 px | 0.5 px |
| MAXCHORDS_STDDEV | 1.2%, on the rectangle | 2% |
| MAXCHORDS_MEAN, ALLCHORDS_MEAN, ALLCHORDS_STDDEV | 0.7% | 1% |
| MAXCHORDS_MIN, ALLCHORDS_MIN, ALLCHORDS_MEDIAN, MAXCHORDS_MODE, ALLCHORDS_MODE and the angles | 0 | exact |

`MAXCHORDS_MIN` is compared on the rectangle and the double sector and not on the oblique outline, where it is
40 in imea, 40 or 41 over the same draws, and 41 in Nyxus. That is a pixel of rounding, and a band wide enough
for it would have nothing to spare.

`MAXCHORDS_STDDEV` is compared on the rectangle only. On the oblique outline imea's value, 29.837,
runs from 29.594 to 30.431 over the same draws. The largest move, 1.99%, would leave almost nothing of the 2%
band. `ALLCHORDS_STDDEV` does not tell `n` from `n - 1`: over the rectangle's 1416 chords they differ by 0.04%.

**The two tools define a chord differently.** imea counts every run of a line; Nyxus takes one chord
per column, its longest run. On the rectangle each line is one run and the two sets are the same. The
raster of a curved outline has a ragged rim, so a line can cross it in several runs, most of the extra
ones a pixel long. On the oblique outline imea's mean chord is 25.147 counting every run and 27.675
taking its own longest run per line; Nyxus' is 27.724. `ALLCHORDS` MEDIAN, MEAN, MODE and STDDEV are
therefore vetted on the rectangle and not compared on a curved outline. `MAXCHORDS` is the same
quantity in both tools as long as the rotated raster is under 200 pixels wide; beyond that Nyxus reads
every `floor(width/100)`-th column and imea every line.

The caliper modes are not vetted (Finding 3); `ALLCHORDS_MODE` is, on the rectangle. imea's most frequent chord of the rectangle depends on
the angular step too: it is 31 at steps of 5, 9, 10 and 18 degrees, 32 at 15 and 36 at 20 and 30. But on the
rectangle a chord is the same quantity in both tools, one run of whole pixels per line, and at the 20 rotations of
9 degrees that both use 31 occurs 187 times in imea and the next length 124 times. That lead outlasts the
difference between the two rasters: over the 150 draws imea's mode stays 31, which is Nyxus' too.
The longest chord of the double sector is its
81 pixels at 5 of imea's 20 rotations, and no other length occurs twice; over the 150 draws it stays 81
and unique. The shortest, the median and the longest of the 20 are 47, 70.5 and 105, and over the draws none
comes within 10 pixels of 81. `MAXCHORDS_MODE` is not compared on the rectangle: its symmetry about the
image axes pairs the rotations, so seven of imea's lengths occur twice each and the mode is only the
smallest of them. Nor is it on the oblique outline, where it is the disk's width and the disk also sets
the minimum: an implementation returning the minimum would pass there.
`ALLCHORDS_MIN_ANG` has no oracle, only regression and out-of-core invariant rows: the shortest chord, one pixel, occurs at many rotations.
`ALLCHORDS_MIN` is that one pixel in both tools on the ellipse and the rectangle, where it is compared.

**imea is not compared on rasters 200 pixels wide or more.** On a solid 130 × 400 bar imea's `ALLCHORDS` mean, median
and standard deviation are 154.594, 137 and 84.632 and Nyxus' 180.795, 146 and 109.118, because Nyxus reads
every few columns of a wide raster. Nyxus' values there are regression rows, recipe
`morphology.chord_wide_raster`.

## Scope of the ISO-transform claims

`DIAMETER_EQUAL_PERIMETER` (perimeter/π) and `GEODETIC_LENGTH` / `THICKNESS` (the DIN ISO 9276-6
rectangle model) are vetted as **transforms**: imea's `macro` functions, fed the Nyxus area and
perimeter, reproduce the Nyxus values exactly. imea's end-to-end values on the same mask do not
agree, because it derives its own perimeter from `cv2.arcLength` (12.657) rather than a chain-code
walk (26.935). That gap is inherited entirely from PERIMETER, which is vetted separately against
scikit-image on the circles benchmark.
