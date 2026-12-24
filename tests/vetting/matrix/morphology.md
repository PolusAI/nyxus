# 2D morphology config matrix — contour, edge-intensity, radius and chord cells

Axes = the settings the feature actually reads; verdicts are **measured**, per SPEC §5.2, not
hand-labelled. The three run-mode cells of the contour, `MASS_DISPLACEMENT` and `ROI_RADIUS_*` are measured
on `bench_disk64_diagonal_boundary` (`benchmarks.md`), the chords on the fixtures their own section names.
The disk is built by `tests/python/test_data.py::disk64_arrays` so that every module reading
it reads one definition. The CellProfiler oracle cell for the `EDGE_*` statistics is measured on
`bench_shape8_concave_holed`, which is the fixture its recipe pins.

**Dispositions are SPEC §5.1's, used literally.** `VALID` means *an external tool computes this and
agrees* — oracle-backed, nothing else. `VALID-BUT-PRODUCTION-ONLY` means a real config no tool
reproduces, kept as a snapshot. `INVALID` means degenerate or nonsensical, dropped with a reason.
The out-of-core cells here are none of those and are labelled accordingly:

- **`INVARIANT`** — backed by a required relation between two Nyxus code paths, with no tool
  involved. SPEC §3 lists `invariant` among the outcome values; it is not a weaker `vetted`, and
  reading path-equality as evidence of correctness is exactly the mistake it exists to prevent.

**Scope.** This file covers the features `ContourFeature` produces — `PERIMETER`,
`DIAMETER_EQUAL_PERIMETER` and the five `EDGE_*` statistics — plus `MASS_DISPLACEMENT` and
`ROI_RADIUS_*` and the chords, which have their own producers and their own axes. The rest of the family (hull,
caliper, moments-fit ellipse, fractal) has no rows here yet; its recipes are in `config_recipes.md`
and that gap is stated rather than left to read as covered.

## The producers and their axes

`MASS_DISPLACEMENT` does **not** inherit a contour-builder cell, and no statement about
`buildWholeSlideContour()` or `buildRegularContour_nontriv()` applies to it. It is computed by
`BasicMorphologyFeatures::calculate()` from the geometric and intensity-weighted centroids, reads no
contour at any setting, and has its own `BasicMorphologyFeatures::osized_calculate()`.

`ROI_RADIUS_*` comes from `RoiRadiusFeature`. It *does* consume the contour, but it is not
`ContourFeature`'s output feature, and it consumes the contour differently — as a set of positions
measured against every ROI pixel, rather than as a walk. That distinction is why its out-of-core
cell is asserted on its own rather than read off `PERIMETER`'s: `PERIMETER` tells two paths that
*summarise* the contour differently, `ROI_RADIUS_*` two paths that place its pixels differently. Its
section is below.

The chords come from `ChordsFeature`, which reads no contour. Its axes are in its section below.

### `ContourFeature` — the axis is which contour builder runs

| cell | path | `EDGE_*` | `PERIMETER`, `DIAMETER_EQUAL_PERIMETER` |
|---|---|---|---|
| segmented, in-RAM | `calculate()` at `SINGLEROI=false` → `buildRegularContour()` | **VALID** — cellprofiler, recipe `morphology.cellprofiler_edge_intensity` (shape8 fixture) | **VALID** — skimage, recipe `morphology.perimeter_circles` |
| forced out-of-core | `osized_calculate()` → `buildRegularContour_nontriv()` | **INVARIANT** — measured equal to the in-RAM cell | **INVARIANT** — measured equal to the in-RAM cell, see below |
| whole-slide | `calculate()` at `SINGLEROI=true` → `buildWholeSlideContour()` | **VALID-BUT-PRODUCTION-ONLY** — degenerate, and CellProfiler measured as not comparable | **VALID-BUT-PRODUCTION-ONLY** — AABB walk |

### `BasicMorphologyFeatures` — `MASS_DISPLACEMENT`

| cell | path | verdict |
|---|---|---|
| segmented, in-RAM | `calculate()` | **VALID** — cellprofiler, recipe `morphology.cellprofiler_edge_intensity` |
| forced out-of-core | `osized_calculate()` | **INVARIANT** — measured equal to the in-RAM cell |
| whole-slide | `calculate()`, ROI = the whole frame | **VALID** — cellprofiler, recipe `morphology.cellprofiler_wholeslide_massdisp`, `rel=7e-9` |

That last cell is the one the run changed. It was provisionally written production-only on the
assumption that whole-slide mode is not comparable; running CellProfiler with one object over the
full frame showed it **is** — 3.345311793150965 against Nyxus' 3.3453118163885427 — because this
feature never touches the contour and is the same quantity whether the object is a disk or a frame.
Its `EDGE_*` siblings at the same cell are *not*: CellProfiler returns exactly 0 for each, because
an all-ones label image has an empty `find_boundaries(mode="inner")` set. A tool that emits a number
under a matching name is not thereby an oracle for it, and
`oracles/gen_morphology_wholeslide_cellprofiler.py` asserts that zero rather than describing it.

## The measurements

| feature | segmented in-RAM | forced out-of-core | whole-slide |
|---|---:|---:|---:|
| `PERIMETER` | 131.88225099390849 | 131.88225099390849 | 256.0 |
| `DIAMETER_EQUAL_PERIMETER` | 41.97942430353313 | 41.97942430353313 | 81.48733086305042 |
| `MASS_DISPLACEMENT` | 2.7526140113386943 | 2.7526140113386943 | 3.3453118163885427 |
| `EDGE_MEAN_INTENSITY` | 257.0 | 257.0 | 397.0 |
| `EDGE_STDDEV_INTENSITY` | 98.12659593009853 | 98.12659593009853 | 0.0 |
| `EDGE_MAX_INTENSITY` | 397.0 | 397.0 | 397.0 |
| `EDGE_MIN_INTENSITY` | 117.0 | 117.0 | 397.0 |
| `EDGE_INTEGRATED_INTENSITY` | 28784.0 | 28784.0 | 1588.0 |

**What backs each column, because they are not backed the same way.** The segmented and whole-slide
columns are pinned literally, in `SEGMENTED` and `WHOLE_SLIDE` in
`tests/python/test_2d_morphology_regression.py`. The out-of-core column is asserted **equal to the
segmented column** by `test_2d_ooc_2d_contour_intensity_matches_in_ram_on_diagonal_boundary_invariant`
in `test_2d_ooc_invariant.py`, not pinned independently — so a change that moved both paths together
would keep the columns agreeing while the segmented pin caught it. Every cell has its own registry
row naming its recipe.

## `RoiRadiusFeature` — the axis is the run mode, and the contour it is handed

`ROI_RADIUS_MEAN`, `ROI_RADIUS_MAX` and `ROI_RADIUS_MEDIAN` are statistics of the ROI's inradius
map: every ROI pixel's distance to the nearest contour pixel. The feature reads no setting of its
own, so its only axis is the run mode — which decides which contour builder fills `K` — and, for the
oracle cell, which fixture it is measured on.

| run mode | fixture | verdict | oracle / reason |
|---|---|---|---|
| in-RAM (`calculate`) | disks R = 10, 20, 40 | **VALID** | `skimage` on `morphology.radius_disks` for all three, and `analytic` for `MAX` on the same recipe |
| in-RAM (`calculate`) | 8×8 `shape2d` | drift guard | recipe `morphology.shape2d_native`; the skimage reference gives the same three values, but on 26 pixels a distance and its square coincide, so the vetting claim lives on the disks |
| out-of-core (`osized_calculate`) | disk64 | **INVARIANT** | equal to the in-RAM cell; recipe `morphology.disk64_forced_ooc` |
| whole-slide (`SINGLEROI=true`) | disk64 frame | **VALID-BUT-PRODUCTION-ONLY** | a real config no tool reproduces; recipe `morphology.disk64_wholeslide` |

**Why the vetting claim lives on the disks.** The reference — `find_boundaries(connectivity=1,
mode='inner')` plus a minimum over it — reproduces all three statistics to double precision on the
disks and on the 8×8 raster alike, because the traced contour walks exactly the reference's
boundary pixels. On the raster every distance is 0 or 1 (`MEAN` = 8/26, `MAX` = 1, `MEDIAN` = 0), so
a squared distance would read the same; across three radii it would not.

### The whole-slide cell is reached, and it is a distance-to-corner map

`reduce_trivial_2d_wholeslide()` (`reduce_trivial_rois.cpp`) calls `ContourFeature::extract()`
whenever `RoiRadiusFeature::required()` holds, and then `RoiRadiusFeature::extract()` — so this is
production, not a configuration nobody reaches. What the feature is handed at `SINGLEROI=true` is
`buildWholeSlideContour()`'s four AABB corners, so "distance to the nearest contour pixel" becomes
"distance to the nearest corner", taken over every pixel of the frame rather than over an object.

Measured on the 64×64 `bench_disk64_diagonal_boundary` frame, against the segmented cell on the same
image:

| | whole-slide | segmented |
|---|---|---|
| pixels measured | 4096 (the frame) | 1257 (the disk) |
| `ROI_RADIUS_MEAN` | 24.490797504013532 | 6.047026418093836 |
| `ROI_RADIUS_MAX` | 45.254833995939045 | 19.026297590440446 |
| `ROI_RADIUS_MEDIAN` | 25.495097567963924 | 5.0 |

All three follow in closed form from four corners on an AABB spanning **0..64** — one pixel past the
image extent, which `BBOX_WIDTH`/`BBOX_HEIGHT` report as 65. The frame centre is `32√2` from a
corner, and that is the maximum, to the last digit; the median is `√650`. Recomputing the same
statistics from those four corner coordinates reproduces all three exactly, and from corners at
0..63 it does not, which is what identifies the geometry rather than assuming it.

**`VALID-BUT-PRODUCTION-ONLY`, not `INVALID`.** The config is real and reachable and the values are
deterministic; no external tool computes "distance to the four corners of a bounding box" as a shape
descriptor, so nothing can vet it, and it is kept as a snapshot. That is the same disposition the
`EDGE_*` and `PERIMETER` whole-slide cells carry, for the same reason. Pinned by
`test_2d_morphology_whole_slide_roi_radius_is_corner_distance_regression` in
`test_2d_morphology_regression.py`, which asserts the closed forms alongside the literals so a change
that made whole-slide mode trace the real slide boundary breaks all three.

### The out-of-core cell equals the in-RAM cell, on a disk away from the image origin

Both paths take `sqrt(exact_min_sqdist(K))` over the same ROI pixels, so the only input that could
differ is `K`, and `buildRegularContour_nontriv` returns the in-RAM contour, in absolute image
coordinates. Measured on `bench_disk64_diagonal_boundary`:

| | in-RAM | out-of-core |
|---|---|---|
| contour pixels | 112 | 112 |
| `ROI_RADIUS_MEAN` | 6.047026418093836 | 6.047026418093836 |
| `ROI_RADIUS_MEDIAN` | 5.0 | 5.0 |
| `ROI_RADIUS_MAX` | 19.026297590440446 | 19.026297590440446 |

**What the assertion discriminates.** The disk's bounding box starts at (12, 12), so a contour left
relative to the bounding box is measured against ROI pixels 12 pixels away along each axis: the
scikit-image inner boundary shifted by (−12, −12) gives `MEAN` 7.423593657857253 and `MEDIAN` 7.0,
and an out-of-core path returning those fails
`test_2d_ooc_2d_contour_intensity_matches_in_ram_on_diagonal_boundary_invariant`. `MAX` comes out the
same in both frames, so its row records the agreement without discriminating the frame.
`test_2d_ooc_2d_contour_features_match_in_ram_invariant` holds the three on eight further fixtures,
among them a 3 × 5 rectangle away from the origin whose analytic values
`test_2d_ooc_2d_offset_rectangle_contour_features_are_analytic_invariant` asserts on both paths.

## `ChordsFeature` — the axes are the outline, the raster's width and the run mode

The feature reads no setting. It takes one chord per column, the column's longest run, where imea takes
every run of a line, and it reads every column of a rotated raster under 200 pixels wide and every
`floor(width/100)`-th column of a wider one, where imea reads every line.

Five cells: in memory with every line of the raster one run (a rectangle), in memory on an outline that a
line can cross in several runs (a curved one), in memory on a raster 200 pixels wide or more at some
rotation, out of core, and a whole slide. The recipes named are `morphology.<name>`; a snapshot is the
`morphology.shape2d_native` one, on an 8 × 8 mask. The measured values and gaps of the imea cells are in
`audit/morphology_2d_imea_vetting_report.md`.

| output | in-RAM, one run per line, under 200 | in-RAM, several runs, under 200 | in-RAM, 200 or wider | out-of-core | whole-slide |
|---|---|---|---|---|---|
| `MAXCHORDS_MAX` | **VALID** — imea, `chord_rectangle` | **VALID** — imea, `chord_oblique`; analytic, `caliper_chord_closed_forms` | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` (a) | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `MAXCHORDS_MAX_ANG` | **INVALID** — tied (b) | **VALID** — imea, `chord_oblique` | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` (g) | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `MAXCHORDS_MIN` | **VALID** — imea, `chord_rectangle`; analytic, `caliper_chord_closed_forms` | **VALID** — imea, `chord_sector`; analytic, `caliper_chord_closed_forms` (h) | **VALID** — analytic, `caliper_chord_closed_forms` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `MAXCHORDS_MIN_ANG` | **VALID** — analytic, `caliper_chord_closed_forms` | **VALID** — imea, `chord_sector` (c) | **VALID** — analytic, `caliper_chord_closed_forms` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `MAXCHORDS_MEDIAN` | **VALID** — imea, `chord_rectangle` | **VALID** — imea, `chord_oblique` | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `MAXCHORDS_MEAN` | **VALID** — imea, `chord_rectangle` | **VALID** — imea, `chord_oblique` | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `MAXCHORDS_MODE` | **INVALID** — tied (b) | **VALID** — imea, `chord_sector` | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` (g) | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `MAXCHORDS_STDDEV` | **VALID** — imea, `chord_rectangle` | **VALID-BUT-PRODUCTION-ONLY** — snapshot (d) | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `ALLCHORDS_MAX` | **VALID** — imea, `chord_rectangle` | **VALID** — imea, `chord_oblique` | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `ALLCHORDS_MAX_ANG` | **INVALID** — tied (b) | **VALID** — imea, `chord_oblique` | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` (g) | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `ALLCHORDS_MIN` | **VALID** — imea, `chord_rectangle` | **VALID** — imea, `caliper_ellipse` | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `ALLCHORDS_MIN_ANG` | **INVALID** — tied (e) | **VALID-BUT-PRODUCTION-ONLY** — snapshot (e) | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` (g) | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `ALLCHORDS_MEDIAN` | **VALID** — imea, `chord_rectangle` | **VALID-BUT-PRODUCTION-ONLY** — snapshot (f) | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `ALLCHORDS_MEAN` | **VALID** — imea, `chord_rectangle` | **VALID-BUT-PRODUCTION-ONLY** — snapshot (f) | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `ALLCHORDS_MODE` | **VALID** — imea, `chord_rectangle` | **VALID-BUT-PRODUCTION-ONLY** — snapshot (f) | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |
| `ALLCHORDS_STDDEV` | **VALID** — imea, `chord_rectangle`, not its divisor (i) | **VALID-BUT-PRODUCTION-ONLY** — snapshot (f) | **VALID-BUT-PRODUCTION-ONLY** — `chord_wide_raster` | **INVARIANT** | **VALID-BUT-PRODUCTION-ONLY** — `chord_wholeslide` |

- (a) The closed forms also bound it, to [400, 421] on the 130 × 400 bar.
- (b) The rectangle is symmetric about the image axes, so an oblique rotation and its mirror image have the
  same longest chord. In imea the largest length is at two rotations, and seven lengths occur twice each, so
  none is the most frequent.
- (c) Not compared on `chord_oblique`: its shortest longest chord is the disk's width, which ten of imea's
  rotations share to within a pixel.
- (d) Not compared on `chord_oblique`: imea's own value moves by 1.99% with the raster, which would leave
  almost nothing of the 2% band.
- (e) The shortest chord, one pixel, occurs at several rotations.
- (f) imea counts every run of a line and Nyxus the longest, so the two take statistics of different chords. The
  medians of `caliper_ellipse` are both 19, which is chance: they are 20 and 21 on `chord_oblique` and 24 and 36
  on `chord_sector`.
- (g) The bar is symmetric too, so its value is tied. Other wide outlines have an untied one, so the cell is
  valid, and on the bar the snapshot also holds which of the tied values is taken.
- (h) Not compared on `chord_oblique`: imea reads 40 or 41 as the raster moves and Nyxus 41.
- (i) Over the rectangle's 1416 chords `n` and `n - 1` differ by 0.04%, inside the tolerance.

**The wide and the whole-slide cells are snapshots, not endorsements.** They record what Nyxus gives today on a
130 × 400 frame. Whether the column step of a wide raster stays is undecided, and the whole-slide bounding box, one
pixel larger than the frame in each direction, is a known defect (#493); a change to either is
meant to fail the pins and re-pin them.
`test_2d_morphology_chords_wide_raster_regression` fails when the step is 1, `width/20`, `width/50` or
`width/110` instead of `width/100`. A whole slide over the RAM limit is refused, so it has no out-of-core cell.

**The out-of-core cell** is a required relation between two code paths:
`ChordsFeature::osized_calculate()` reads the ROI back into memory and calls `calculate()`. These tests in
`test_2d_ooc_invariant.py` compare it with the in-RAM value:

- `test_2d_ooc_2d_one_pixel_roi_after_ordinary_roi_matches_in_ram_invariant` names `MAXCHORDS_MAX`,
  `MAXCHORDS_MEAN`, `ALLCHORDS_MAX` and `ALLCHORDS_MEAN`, on a square, a one-pixel ROI and a ROI of
  intensity 0 in one image. These four have `status=invariant` rows, recipe
  `morphology.one_pixel_roi_forced_ooc`.
- `test_2d_ooc_2d_contour_features_match_in_ram_invariant` (eight fixtures, among them a disk, a holed square
  and two fragments), `test_2d_ooc_2d_striped_over_one_tile_matches_in_ram_invariant` and, on a full-image
  square, `test_2d_ooc_2d_morphology_matches_in_ram_invariant`,
  `test_2d_ooc_2d_all_groups_match_in_ram_invariant` and `test_2d_ooc_2d_blank_matches_in_ram_invariant`
  compare all 16 outputs, as columns of the whole frame, on rasters under 200 pixels wide.
- `test_2d_ooc_2d_chords_wide_raster_match_in_ram_invariant` names all 16 outputs, on a 200 × 200 square whose
  raster is 200 or more wide at every rotation. They have `status=invariant` rows, recipe
  `morphology.chord_wide_raster_forced_ooc`.

**Why the wide cell is not vetted.** Reading every few columns can miss the longest one, and it gives a
rotation with a wide raster fewer chords than it has columns, so the rotations do not weigh in
`ALLCHORDS_*` as they do in imea. No tool reads every few columns, so where imea's value does match on the bar,
as for `ALLCHORDS_MIN` (1) and `ALLCHORDS_MODE` (146), that rests on the bar's shape. Measured on the solid 130 × 400 bar, whose every line is one run, with Nyxus' column step and with a step of 1,
which leaves only where the two rasters fall. The step 1 column is not pinned: it is what
`test_2d_morphology_chords_wide_raster_regression` reports in a build whose `step` in
`ChordsFeature::calculate()` is set to 1. The imea column is the generator's `wide raster` block:

| | Nyxus | Nyxus, step 1 | imea |
|---|---:|---:|---:|
| `MAXCHORDS_MAX` | 418 | 419 | 420 |
| `MAXCHORDS_MEAN` | 235.7 | 235.8 | 235.85 |
| `ALLCHORDS_MEDIAN` | 146 | 137 | 137 |
| `ALLCHORDS_MEAN` | 180.795 | 154.600 | 154.594 |
| `ALLCHORDS_STDDEV` | 109.118 | 84.648 | 84.632 |

## The out-of-core contour is the in-RAM contour

`buildRegularContour()` and `buildRegularContour_nontriv()` fill the same padded image of the ROI,
the second one held on disk, and trace it with the same Suzuki-Abe border following: every border,
the outer border of each fragment and each hole's border, in the same order. Both then go through
the same `measure_contour()`, which sums the Euclidean steps of each closed walk for `PERIMETER` and
takes `DIAMETER_EQUAL_PERIMETER` as `PERIMETER / M_PI`. The gtest
`TEST_2D_CONTOUR_OUT_OF_CORE_TRACES_THE_SAME_BORDERS_INVARIANT` (`test_2d_contour_invariant.h`)
requires the two builders to return identical borders.

**What the disk discriminates.** On the disk the contour has 112 pixels (`benchmarks.md`) and a
length of 131.882, so an out-of-core `PERIMETER` that counted the contour's pixels would read 112.0
and `DIAMETER_EQUAL_PERIMETER` 35.651, and both fail the out-of-core invariant.

**Why the fixture is a disk.** `test_2d_ooc_invariant.py` also asserts `*ALL_MORPHOLOGY*` equality
across the two paths on a full-image **rectangle**. Around a rectangle every contour step is an
axis-aligned unit step, so the pixel count and the Euclidean sum are the same number, and the
rectangle's bounding box starts where the image does: that shape cannot tell a pixel count from a
length, nor a contour relative to the bounding box from one in image coordinates. The general form
is recorded in `not_covered.md` §G: *a path-equality fixture symmetric in the axis under test proves
nothing about that axis.*

## The whole-slide cell is degenerate by construction

`buildWholeSlideContour()` does not trace a boundary: it pushes the four AABB corners, each carrying
`r.aux_max`. So `EDGE_MIN == EDGE_MAX == EDGE_MEAN ==` the image maximum, `EDGE_STDDEV == 0`, and
`EDGE_INTEGRATED == 4 × maximum` — confirmed by the table above (397, 397, 397, 0, 1588) — while
`PERIMETER` is the AABB walk. These are statistics of four synthesised points, not of an object's
edge, which is why the `vetted` `EDGE_*` rows state their scope as the segmented in-RAM path and why
`test_2d_morphology_regression.py` asserts that the two cells actually disagree.

## EDGE_STDDEV_INTENSITY is off the oracle axis by definition

At every cell above, `EDGE_STDDEV_INTENSITY` divides the variance by n-1 (`Moments4::std()`) and
CellProfiler by n, so the two differ by exactly `sqrt(n/(n-1))` — 2.9% at n=18 on the oracle
fixture — regardless of which contour builder produced the pixel set. That is a definitional gap
rather than a config point, so the feature is never `VALID` at any cell. Its n form,
`EDGE_STDDEV_INTENSITY_BIASED` (`Moments4::std_biased()`), is CellProfiler's `StdIntensityEdge` and
is `VALID` at the segmented in-RAM cell, like its four siblings; the two are tied to each other by
`morphology.edge_stddev_estimators` in RAM and out of core. See `not_covered.md` §C.
