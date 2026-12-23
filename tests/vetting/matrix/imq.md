# IMQ config matrix

Axes = the settings the four image-quality feature classes actually read; verdicts are measured, not
assigned (SPEC §5.1).

**There is one, and it is not a knob.** `FocusScoreFeature` reads the soft-NaN setting
(`STNGS_NAN`), the value it publishes for a `LOCAL_FOCUS_SCORE` no tile fits; `SaturationFeature`,
`PowerSpectrumFeature` and `SharpnessFeature` read no `NyxSetting` at all — grep the four `.cpp`
files for `NyxSetting`, `STNGS_` or `theEnvironment`. Every knob these features have is a
compile-time constant or default, so the cross-product is over defaults rather than
over configuration, and a recipe here names a fixture
and a set of defaults instead of a settings bundle. So the cells below are separated by INPUT, not by
settings: four IMQ recipes include the same 8×12 ROI, and the other ROIs exist because a single spike,
a constant ROI, a narrow mask, steps at a threshold and ROIs at least 32 px on their short side are the
only ways to reach the remaining branches at all.

Every verdict below is one of SPEC §5.1's three dispositions — VALID, VALID-BUT-PRODUCTION-ONLY,
INVALID — and each carries the test it maps to, because the disposition *is* the claim about which
test exists. A reachable production cell no external tool reproduces is
VALID-BUT-PRODUCTION-ONLY and gets a regression guard; recording a defect is not a substitute for
one, and a cell whose guard is still outstanding says so in its own row rather than being labelled
something outside the vocabulary.

**Scope: this matrix vets the in-RAM paths.** Every VALID row below is a cell `calculate()` reaches.
The out-of-core cell — `osized_calculate()`, entered when a ROI exceeds the RAM limit — is split by
feature. The two focus scores and the two saturations share their code with `calculate()` and are held
bit-equal to it by invariant tests. The other two features' out-of-core cells are classified and
described here but still unguarded, and the follow-up that closes them is scoped at the end of this file.

| feature | knob | value | verdict | recipe / oracle / test |
|---|---|---|---|---|
| `FOCUS_SCORE` | `ksize` | 1, the only value `calculate()` passes | VALID | `imq.laplacian_ksize1_zeropad` — opencv, SPEC §7 exact tier |
| `FOCUS_SCORE` | `ksize` | >1, kernel `{{2,0,2},{0,-8,0},{2,0,2}}` | INVALID | unreachable from `calculate()`; the stencil itself is `cv2.Laplacian`'s ksize=3 aperture, pinned by `test_imq_focus_score_kernel_per_call_opencv` |
| `LOCAL_FOCUS_SCORE` | `scale` | 2, the only value `calculate()` passes | VALID | `imq.laplacian_ksize1_zeropad` — opencv, the mean over the 2×2 tile grid (see below) |
| `LOCAL_FOCUS_SCORE` | ROI | each tile carrying the texture in turn, both side parities | VALID | analytic, `test_imq_local_focus_score_{each_tile,all_tiles}_analytic` — `20v²/(P·scale²)` per tile (see below) |
| `LOCAL_FOCUS_SCORE` | ROI side | not a multiple of `scale` | VALID-BUT-PRODUCTION-ONLY | mechanics, `test_imq_local_focus_score_remainder_mechanics` — the leftover row/column is in no tile, pinned 0; a Nyxus convention, not a closed form |
| `LOCAL_FOCUS_SCORE` | ROI side | shorter than `scale` (a 1 px thin ROI) | VALID-BUT-PRODUCTION-ONLY | mechanics, `test_imq_local_focus_score_thin_roi_mechanics` — no tile fits, the score is undefined and reads as the soft-NaN setting; `test_imq_local_focus_score_smallest_tiled_roi_mechanics` pins the 2×2 ROI on the other side of that guard at a defined 0 |
| `LOCAL_FOCUS_SCORE` | `scale` | ≠2 | INVALID | no config reaches it: `calculate()` hardcodes 2, the parameter has a default and no plumbing, and nothing else calls `get_local_focus_score()` |
| `MIN`/`MAX_SATURATION` | — | in-RAM path | VALID | `imq.saturation_observed_extremum` — cellprofiler, SPEC §7 exact tier |
| `MIN`/`MAX_SATURATION` | ROI | constant (`min == max`) | VALID | cellprofiler, exact: 1 and 1, each extreme counted on its own — `test_imq_{min,max}_saturation_constant_roi_cellprofiler` |
| `MIN`/`MAX_SATURATION` | mask | narrower than the bounding box | VALID | cellprofiler run with the mask, exact: 1/5 and 1/5, both count the ROI's pixels only — `test_imq_{min,max}_saturation_narrow_mask_cellprofiler` |
| `POWER_SPECTRUM_SLOPE` | ROI short side | < 24 px, no radius to fit | VALID | `imq.power_spectrum_cellprofiler` — cellprofiler, exact: 0 on the 8×12 fixture, `test_imq_power_spectrum_slope_cellprofiler` |
| `POWER_SPECTRUM_SLOPE` | ROI short side | 24 to 31 px, one radius | VALID | cellprofiler, exact: 0 on a 24×24 ROI, `test_imq_power_spectrum_slope_one_radius_cellprofiler` |
| `POWER_SPECTRUM_SLOPE` | ROI short side | ≥ 32 px, the fit | VALID | cellprofiler, absolute 1e-6 (below): 70×45 and 64×45 pseudo-random ROIs and a 96×80 disk, `test_imq_power_spectrum_slope_{random,pow2_side,disk}_cellprofiler` |
| `POWER_SPECTRUM_SLOPE` | ROI | constant | VALID | cellprofiler, exact: 0, `test_imq_power_spectrum_slope_constant_cellprofiler` |
| `POWER_SPECTRUM_SLOPE` | ROI | median absolute deviation 0 | VALID | cellprofiler read as 16-bit, absolute 1e-6: both fit the slope (below), `test_imq_power_spectrum_slope_zero_mad_cellprofiler` |
| `POWER_SPECTRUM_SLOPE` | mask | narrower than the bounding box | VALID | cellprofiler, absolute 1e-6: pseudo-random boxes under an inscribed ellipse (48×40, 79% covered) and a diagonal band (64×64, 28%), and the band again over a ramp whose mean is exact, CellProfiler run with each mask; both set the pixels outside it to the mean inside (below), `test_imq_power_spectrum_slope_{ellipse,band,exact_mean}_mask_cellprofiler` |
| `POWER_SPECTRUM_SLOPE` | ROI | no power on the fitted radii | VALID | cellprofiler, exact: 0 on a 40×40 checkerboard, whose fitted rings hold only the transform's rounding (below), `test_imq_power_spectrum_slope_checkerboard_cellprofiler` |
| `POWER_SPECTRUM_SLOPE` | ROI | the docs blur series, `sigma` 0, 1, 2, 4 | VALID | mechanics, `tests/python/test_imq_mechanics.py` — the slope is negative and falls with blur, as an array (128×128) and in whole-image mode (129×129); the values are CellProfiler's (see the fitted cells) |
| `SHARPNESS` | `width`, sharpness threshold, edge threshold | 2, 2, 0.0001, the reference's defaults and the only values compiled in | VALID | `imq.sharpness_pydom` — pydom, SPEC §7 exact tier: `test_imq_sharpness_pydom` and `test_imq_sharpness_{random,disk,constant}_pydom` |
| `SHARPNESS` | mask | narrower than the bounding box | VALID | pydom on the image matrix, 0 outside the mask (below), `test_imq_sharpness_ellipse_mask_pydom` |
| `SHARPNESS` | ROI | gradients on both sides of the edge threshold | VALID | pydom, `test_imq_sharpness_faint_steps_pydom` |
| `SHARPNESS` | ROI | ratios of sums exactly at the sharpness threshold | VALID | pydom with exact sums (below), `test_imq_sharpness_ties_pydom` |
| `SHARPNESS` | ROI | the docs blur series, `sigma` 0, 1, 2, 4 | VALID | mechanics, `tests/python/test_imq_mechanics.py` — falls with blur, as an array and in whole-image mode |
| `FOCUS_SCORE`, `LOCAL_FOCUS_SCORE` | out-of-core (`osized_calculate`) | — | VALID-BUT-PRODUCTION-ONLY | invariant, `test_imq_focus_score_out_of_core_invariant` in `test_imq_invariant.h` and `tests/python/test_imq_ooc_invariant.py` — bit-equal to the in-RAM scores |
| `MIN`/`MAX_SATURATION` | out-of-core (`osized_calculate`) | — | VALID-BUT-PRODUCTION-ONLY | invariant, `test_imq_saturation_out_of_core_invariant` in `test_imq_invariant.h` and `tests/python/test_imq_ooc_invariant.py` — equal to the in-RAM fractions |
| `POWER_SPECTRUM_SLOPE`, `SHARPNESS` | out-of-core (`osized_calculate`) | — | VALID-BUT-PRODUCTION-ONLY | reachable and **still unguarded** — the open row; see below and `not_covered.md` |

## Two things that look like knobs and are not

- **The Laplacian kernel.** `laplacian()` picks one of two constant stencils per call from its
  `ksize` argument — `{{0,1,0},{1,-4,1},{0,1,0}}` for 1, `{{2,0,2},{0,-8,0},{2,0,2}}` otherwise — so
  no call changes the kernel a later one sees. `calculate()` always passes 1. The two stencils are
  `cv2.Laplacian`'s ksize=1 and ksize=3 apertures exactly, and
  `test_imq_focus_score_kernel_per_call_opencv` runs a `ksize=3` call and then a `ksize=1` one on a
  single spike and asserts each against cv2's own unit-spike response, re-verified by
  `gen_imq_opencv.py`.
- **`Fsettings`** itself. The test files pass one laid out like the production settings, with the
  soft-NaN set to a value no focus score can take, so the thin-ROI assertion can tell it from a
  computed score. Only that one slot is read.

## `LOCAL_FOCUS_SCORE` is the mean over a `scale × scale` tile grid

`get_local_focus_score()` cuts the ROI into `scale²` non-overlapping tiles of `M = height/scale` by
`N = width/scale` pixels, tile `(tx, ty)` starting at `(tx·N, ty·M)`, and returns the mean of their
focus scores. The last `height % scale` rows and `width % scale` columns belong to no tile. A side
shorter than `scale` gives `M` or `N` = 0: no tile fits, the score is undefined, and it reads as the
soft-NaN setting (`--noval`, 0 by default) - the same no-value substitute the texture families
publish - rather than as a computed score. At the `scale=2`
`calculate()` passes, the 8×12 fixture has four 4×6 tiles, and `gen_imq_opencv.py` asserts that
count and prints each tile's score.

The opencv assertion vets the mean on the fixture. Which tiles take part is asserted separately,
analytically, because every tile of the fixture is textured and a mean over them cannot say which
ones contributed. A single spike of height `v` clear of the tile edge has a ksize=1 Laplacian of
`-4v` at the spike and `+v` at its four neighbours, so its tile scores exactly `20v²/P` with `P`
the tile's pixel count, and every all-zero tile scores 0. `test_imq_analytic.h` puts the spike in
each tile in turn on 8×12, 9×12, 8×13 and 9×13 ROIs — all a 2×2 grid of 4×6 tiles — and asserts
`20·36/24/4 = 7.5` for every placement. Both parities matter: a `y < height - M` loop bound stops
after the first tile on an even side but still reaches the second on an odd one, so only the
even-sided ROIs separate the two bounds.

## `POWER_SPECTRUM_SLOPE` is CellProfiler's `PowerLogLogSlope`

`power_spectrum_slope()` follows `MeasureImageQuality.calculate_power_spectrum()` and
`centrosome.radial_power_spectrum.rps` step for step: divide by the median absolute deviation from
the mean, subtract the mean, take the 2D Fourier transform at the ROI's own size, sum magnitude and
power over rings of radius `floor(sqrt(min(y, h-1-y)² + min(x, w-1-x)²)) + 1`, and fit log power
against log radius over radii 2 to `floor(min(h, w)/8) - 1` that hold any magnitude. The transform
is double precision: radix-2 for a power-of-2 side, Bluestein's chirp convolution otherwise; the
64×45 cell takes one of each.

The algorithm has three cells by ROI size. Under 24 px there is no radius to fit, at 24 to 31 px
there is one, and a line through one point has no slope, so both are 0 — in CellProfiler by the same
rule, and both are asserted against it. From 32 px on the fit runs. A constant ROI gives 0 although
it is wide enough.

On the seven fitted ROIs CellProfiler's own run is 2.0e-7 (70×45), 7.8e-8 (64×45), 7.4e-8 (disk),
3.2e-7 (ellipse), 7.5e-8 (band), 4.9e-8 (exact-mean band) and 1.2e-7 (zero median deviation) away
from Nyxus.
That is CellProfiler's storage, not a difference of method: `cellprofiler_core.image.Image` casts
every image to float32, so CellProfiler transforms a single-precision image, while centrosome's `rps`
and CellProfiler's fit run on the float64 arrays agree with Nyxus to 3e-14. The assertions take
CellProfiler's own digits at an absolute 1e-6, and `gen_imq_cellprofiler.py` checks that the float64
value lies within that band of them.

**A narrow mask is filled as CellProfiler fills it.** Unlike the focus scores and `SHARPNESS`, which
score the bounding box with 0 outside the mask, `calculate()` sets every box pixel that is not one of the
ROI's `raw_pixels` to the mean of those that are, as `calculate_power_spectrum()` does with the
pixels outside its mask. Left at 0 the mask outline is an edge with power at every frequency: on a
48×40 box of pseudo-random grey levels under an inscribed ellipse the slope is 1.1635714 filled
(CellProfiler with that mask 1.1635717) and −2.6930197 unfilled. The ROI's own pixels are told
from the box by `raw_pixels`, not by value, so an in-ROI pixel of intensity 0 stays 0. In
whole-image mode the row and column of 0 the image matrix carries past the image (#493) are not
pixels of the ROI either, so they take the image's mean: −4.341 at σ = 4 on the docs blur series,
against −6.400 on the 128×128 image itself.

**A median absolute deviation of 0 is skipped, not divided by.** It is 0 when more than half the
pixels sit at the mean: a ROI mostly at one grey level, or one that covers less than half its box,
whose filled pixels then hold the median. CellProfiler divides by it. Reading a 16-bit image, scaled
by 1/65535 in float32, it usually keeps a rounding residue and fits; where the residue is 0 by
chance, or the image comes as exact floats, its spectrum is NaN and it gives 0. Measured on a 40×40
of one grey level with ten pixels above and ten below it by the same step, read as 16-bit: 2.4450147
at levels 1000 ± 3, 1000 ± 7, 777 ± 5 and 40000 ± 1234, but 0 at 12345 ± 11, and 0 for all of them
as floats. The slope does not depend on the scale, so Nyxus skips the division and fits, which is
CellProfiler's 16-bit result wherever it keeps a residue: 2.4450148 on the 1000 ± 3 cell, and on the
64×64 band (28% covered) 1.5155944 against CellProfiler's 1.5155943, and on the band over
`1000 + 50 (x - y)`, whose mean is exact, −2.6131108 against −2.6131108.

**A ring that holds only rounding counts as empty.** Bluestein's transform leaves rounding of up
to 1.1e-16 of the root mean square coefficient, measured on checkerboards from 40×41 to
4096×4094, in coefficients that are 0 in exact arithmetic;
FFTPACK, on the small sizes tested, gives exact zeros there. On a 40×40 checkerboard, whose power is all at the folded
frequency 19, the fitted rings 2 to 4 hold nothing else, and fitting them gave −0.698 where
CellProfiler gives 0 (alternating columns: −0.869). A ring whose coefficients average at most
1e-14 of the root mean square coefficient is therefore treated as 0. That root mean square equals
the 2-norm of the mean-subtracted image the transform reads (Parseval), and one grey level is at least 2 / (range × √n) of it,
range being the image's grey-level range: above 1e-14 on any 16-bit image and on 32-bit images up
to 2e9 pixels. `test_imq_mechanics.h` pins the
case: one pixel raised by 1 on a 512×512 checkerboard of 0 and 4294967295, about 9e-13 of the root
mean square, keeps the slope of the lone pixel. Where CellProfiler's own transform leaves rounding on such rings it fits
that rounding: on a 3000×2999 checkerboard, whose 3000-row axis is periodic and puts nothing on the
fitted rings, it gives 1.465 from a float64 image and 1.436 from its float32 run, and Nyxus 0. Where
the pattern is not periodic, as along an odd side, the rings hold real power and the two agree:
1.0427314 on a 999×1001 checkerboard.

## The saturations count the ROI's pixels

`SaturationFeature` counts `raw_pixels` in RAM and `raw_pixels_NT` out of core with one template, and
reads no image matrix. So the pixels of the bounding box outside the mask, and the row and column of 0
whole-image mode adds past the image (#493), are not counted, as CellProfiler counts only the pixels in
its mask. Each extreme is counted on its own: on a constant ROI both fractions are 1.

## `SHARPNESS` is the reference DOM measure

`SharpnessFeature` implements the difference-of-differences-of-medians sharpness of Kumar, Chen and
Doermann (ICPR 2012) and reproduces its reference implementation, pydom. It runs the same steps down the
columns and along the rows: the edge pixels are those whose central difference exceeds 0.0001 of the
largest rise along that axis; at each of them the second differences of the median-filtered image, taken
two pixels apart, and its first differences at edge pixels are summed over a window of four; the pixel is
sharp when the first sum is at least twice the second; and the score of the axis is the fraction of its
edge pixels that are sharp. `SHARPNESS` is the root of the sum of the two squares, from 0 to √2.

**The sums are integers.** pydom divides the median-filtered image by 255 before it sums, which does not
change a ratio but rounds it, and on an integer image a ratio of exactly 2 is common: on 1000 random
images the rounding moved pydom's own value on 238. Run on the same median-filtered image in grey levels,
pydom equals the definition on all 1000. The paraboloid cell pins the difference: 0.1544 with exact sums,
0.1483 as shipped.

**The reference has no mask.** The pixels of the bounding box outside the mask are 0 in the image matrix,
as for the focus scores, so the mask's outline is an edge; the ellipse cell gives pydom the same array.
In whole-image mode the added row and column of 0 are read too (#493).

**It does not always fall with blur.** Any step above the edge threshold counts, however small, so a
heavily blurred edge stored in whole grey levels, a staircase of single levels, scores as sharp. The docs
disk at grey level 30 instead of 255 gives 0.263, 0.372 and 0.519 at `sigma` 4, 8 and 16. That is the
measure's own behaviour, not a difference from the reference.

Report: `audit/imq_pydom_vetting_report.md`.

## The out-of-core paths

`phase3.cpp:112` calls `osized_scan_whole_image()` on every registered feature method for an
oversized ROI, and all four IMQ feature methods are registered in `feature_mgr_init.cpp`, so every
IMQ out-of-core cell is reachable production — VALID-BUT-PRODUCTION-ONLY, not "not covered". The
feature methods are long-lived: one instance per class serves every oversized ROI of a run, and
nothing resets it between ROIs.

### The focus scores are held equal to the in-RAM path

`FocusScoreFeature::osized_calculate()` builds the same bounding-box image `calculate()` reads, from
the ROI's disk-backed pixels, and passes it to the same two scoring templates,
`laplacian_variance()` and `get_local_focus_score()`. They read the image only through a
`px(row, col)` accessor and filter it three rows at a time, so an oversized ROI is never held whole,
and the two paths share every arithmetic step. Out of core the accessor keeps the last image row it
read, and `WriteImageMatrix_nontriv::get_row()` fetches a row in one disk read, so each pass costs
one read per row visited rather than one per pixel. Both members are assigned on every call,
constant ROIs included, so nothing carries over from one ROI to the next.

Measured on one square ROI of random 16-bit intensities, `ImageQuality(["FOCUS_SCORE",
"LOCAL_FOCUS_SCORE"], ram_limit=0).featurize_directory`, best of 2-3 runs on Windows (MSVC
Release): 1.42 s at 512×512 and 7.57 s at 1024×1024, against 0.06 s and 0.23 s in RAM. Most of the
out-of-core time is building the disk-backed image, which writes and flushes one pixel at a time.

Two invariant tests assert the out-of-core scores **equal** to the in-RAM ones, not close to them:

- `test_imq_focus_score_out_of_core_invariant` in `test_imq_invariant.h` calls `osized_calculate()`
  directly, through one feature instance, on pseudo-random ROIs larger than 30 px on both sides and
  on one side only, a constant ROI, a 1 px thin one and the im_quality fixture.
- `tests/python/test_imq_ooc_invariant.py` drives `ImageQuality(..., ram_limit=0)` through
  `featurize_directory`, so the real oversized-ROI loop runs, on one slide carrying a textured, a
  constant and a thin ROI in that order.

Equality with the in-RAM path is the whole claim: it establishes no vetting of its own.

### The saturations are held equal to the in-RAM path

`SaturationFeature::osized_calculate()` runs the counting template of `calculate()` over the ROI's
disk-backed pixels and assigns both members on every call, constant ROIs included.
`test_imq_saturation_out_of_core_invariant` in `test_imq_invariant.h` runs the im_quality fixture, a
constant ROI, an elliptic mask and a thin ROI through one feature instance, and
`tests/python/test_imq_ooc_invariant.py` compares both fractions through the oversized-ROI loop.

### The other two are still without a guard

Read off the source, not measured:

- **`PowerSpectrumFeature::osized_calculate()` is empty** — `{}` at `power_spectrum.h:27`, overriding
  the base's pure virtual. `FeatureMethod::osized_scan_whole_image()` (`feature_method.cpp:49`) calls
  it and then `save_value()` unconditionally, so `POWER_SPECTRUM_SLOPE` is published from `slope_`
  without anything having computed it.
- **`SharpnessFeature::osized_calculate()` is empty** — `{}` in `sharpness.h`, the same shape,
  publishing `sharpness_`.
- **Their members have no default initializer.** `slope_` and `sharpness_` are bare `double x;`, no
  constructor assigns them, and `cleanup_instance()` is
  `virtual void cleanup_instance() {}` (`feature_method.h:43`) with no override in either class. Combined with the two items above, the first oversized ROI publishes an
  **indeterminate** double rather than a zero.

### What the follow-up carries

One PR for the two features above:

1. one matrix row per feature in place of the shared open row, each with its own SPEC §5.1
   disposition and its own assertion — the two focus-score invariant tests are the pattern, and
   their harnesses (a disk-backed `raw_pixels_NT` in gtest, `ImageQuality(..., ram_limit=0)` in
   Python) already exist;
2. a fix for every defect listed above.

It changes what these features publish on the out-of-core path, so it is a source change and lands
on its own branch under the standing rule.

The in-RAM values the out-of-core paths are to match are vetted, `POWER_SPECTRUM_SLOPE` against
CellProfiler in `test_imq_cellprofiler.h` and `SHARPNESS` against pydom in `test_imq_pydom.h`, so the follow-up needs a harness, not an oracle.

## Measured agreement at the VALID points

| feature | oracle | oracle value | Nyxus | abs | rel |
|---|---|---|---:|---:|---:|
| `FOCUS_SCORE` | opencv 4.13.0 | 34.956597222222221 | 34.956597222222229 | 7.1e-15 | 2.0e-16 |
| `LOCAL_FOCUS_SCORE` | opencv 4.13.0 | 28.341145833333336 | 28.341145833333343 | 7.1e-15 | 2.5e-16 |
| `MIN_SATURATION` | cellprofiler 4.2.8 | 0.1875 | 0.1875 | 0 | 0 |
| `MAX_SATURATION` | cellprofiler 4.2.8 | 0.16666666666666669 | 0.16666666666666666 | 2.8e-17 | 1.7e-16 |
| `MIN`/`MAX_SATURATION`, constant ROI | cellprofiler 4.2.8 | 1 and 1 | 1 and 1 | 0 | 0 |
| `MIN`/`MAX_SATURATION`, narrow mask | cellprofiler 4.2.8 | 0.2 and 0.2 | 0.2 and 0.2 | 0 | 0 |
| `SHARPNESS`, 8×12 fixture | pydom 0.1 | 0.54592951157710823 | 0.54592951157710823 | 0 | 0 |
| `SHARPNESS`, 70×45 random | pydom 0.1 | 0.91041101350936771 | 0.91041101350936771 | 0 | 0 |
| `SHARPNESS`, 96×80 disk | pydom 0.1 | 0.75428786294943995 | 0.75428786294943995 | 0 | 0 |
| `SHARPNESS`, constant 40×40 | pydom 0.1 | 0 | 0 | 0 | 0 |
| `SHARPNESS`, 48×40 ellipse mask | pydom 0.1 | 0.98570834832008647 | 0.98570834832008647 | 0 | 0 |
| `SHARPNESS`, 30×24 faint steps | pydom 0.1 | 0.93428943532853914 | 0.93428943532853914 | 0 | 0 |
| `SHARPNESS`, 30×24 paraboloid | pydom 0.1, exact sums | 0.15439405201740106 | 0.15439405201740106 | 0 | 0 |
| `POWER_SPECTRUM_SLOPE`, 70×45 random | cellprofiler 4.2.8 | 1.0866060272907354 | 1.0866058307091377 | 2.0e-7 | 1.8e-7 |
| `POWER_SPECTRUM_SLOPE`, 64×45 random | cellprofiler 4.2.8 | 1.3103907800297123 | 1.3103908582730144 | 7.8e-8 | 6.0e-8 |
| `POWER_SPECTRUM_SLOPE`, 48×40 ellipse mask | cellprofiler 4.2.8 | 1.1635716864254535 | 1.163571365025466 | 3.2e-7 | 2.8e-7 |
| `POWER_SPECTRUM_SLOPE`, 64×64 band mask | cellprofiler 4.2.8 | 1.5155943401938861 | 1.5155944151253604 | 7.5e-8 | 4.9e-8 |
| `POWER_SPECTRUM_SLOPE`, 64×64 band, exact mean | cellprofiler 4.2.8 | −2.6131108346477512 | −2.6131107852284696 | 4.9e-8 | 1.9e-8 |
| `POWER_SPECTRUM_SLOPE`, 40×40 median deviation 0 | cellprofiler 4.2.8 | 2.4450146894826243 | 2.445014809924591 | 1.2e-7 | 4.9e-8 |
| `POWER_SPECTRUM_SLOPE`, 96×80 disk | cellprofiler 4.2.8 | −2.6419873400551723 | −2.6419872664827722 | 7.4e-8 | 2.8e-8 |

All three files assert at SPEC §7's exact tier, an **absolute** 1e-9 band. On the focus scores the tier
applies because the two sides filter the image identically — `gen_imq_opencv.py` asserts the
filtered images are equal cell for cell — and differ only in the order the variance is summed. On the
saturations both tools count the same 18 and 16 of 96 pixels; the one-ulp gap on `MAX_SATURATION` is
CellProfiler reporting a percentage that the generator divides by 100. On `SHARPNESS` both sides divide
the same counts. The power-spectrum slopes are
asserted at an absolute 1e-6 instead, because CellProfiler computes them from a float32 image (see
above); the four cells where both tools give 0 are asserted at the exact tier.

Before this pass all four asserted at `rel=1e-3`, which was not a measurement: no call site passed a
tolerance and `assert_feature`'s signature ends `double frac_tolerance = 1000`. The registry read
`rel=1e-3` because that default did.

## No GPU axis, and no coverage sweep

None of the four features has a GPU path, an IBSI mode, or a 3D twin — `FeatureIMQ` is its own
enum and `dim=IMQ` is its own registry dimension. IMQ is also the one family with no
`*_coverage.h` sweep to retire: every feature has a named test, and the features whose matrix has
more than one reachable cell have one test per cell.
