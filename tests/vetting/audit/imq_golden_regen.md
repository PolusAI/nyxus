# Regenerating the IMQ goldens

Concrete steps to reproduce every pinned number in `tests/test_imq_{opencv,cellprofiler,regression}.h`
from scratch. Two oracles and one snapshot. Most pins sit on the same 8×12 ROI; the power-spectrum
cells and the production-only cells are ROIs the test files build from integer formulas
(`bench_imq_matrix_cell_rois`).

## The fixture

`im_quality_intensity` + `im_quality_mask` in `tests/test_data.h`, benchmark
`bench_imq_quality_roi`. Nothing needs exporting: every script below parses the two arrays out of
`test_data.h` itself and rebuilds the ROI image matrix the way Nyxus does — the axis-aligned bounding
box of the masked pixels, with positions inside the box but never assigned left at 0.

That last clause is load-bearing. Rows y=7..9 of the intensity literal repeat the *coordinates* of
rows 1..3 for x=3..8, so those 18 positions are never written and stay 0. The ROI's observed minimum
is therefore 0 and not 1, which is what `MIN_SATURATION` counts. A hand-transcribed copy of the ROI
that "fixed" the repeated rows would produce different goldens for four of the six features.

The resulting matrix, 8 wide × 12 tall:

```
1 4 4 1 1 4 1 1        4 4 6 4 1 6 4 1
1 4 6 1 1 6 1 1        1 4 0 0 0 0 0 0
4 1 6 4 1 6 4 1        1 4 0 0 0 0 0 0
4 4 6 4 1 6 4 1        4 1 0 0 0 0 0 0
4 4 6 4 1 6 4 1        4 4 6 4 1 6 4 1
4 4 6 4 1 6 4 1        4 4 6 4 1 6 4 1
                       4 4 6 4 1 6 4 1
```

## `FOCUS_SCORE`, `LOCAL_FOCUS_SCORE` — OpenCV

```
conda activate nyxus_mirp        # already has cv2 4.13.0, numpy 2.4.6, python 3.11.15
python tests/vetting/oracles/gen_imq_opencv.py
```

No dedicated environment: `nyxus_mirp` carries `opencv-python` and that is now recorded in
`TOOLS.md`. The generator prints one line per check and exits non-zero on any failure.

Recipe `imq.laplacian_ksize1_zeropad`. What the tool is asked for:

| | |
|---|---|
| filter | `cv2.Laplacian(roi_float64, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_CONSTANT)` |
| statistic | `ndarray.var()` — population variance, `ddof=0` |
| `LOCAL_FOCUS_SCORE` | the same call on each tile of the `scale × scale` grid, `scale=2`, averaged |

**Name mapping**: none. OpenCV computes a filtered image, not a named feature; the two Nyxus names
are the two ways this generator reduces it.

**Conventions to account for:**

- `ksize=1` in cv2 selects the plain `[[0,1,0],[1,-4,1],[0,1,0]]` stencil, the one `calculate()`
  uses. cv2's `ksize=3` is `[[2,0,2],[0,-8,0],[2,0,2]]`, Nyxus' `ksize>1` kernel, which no score
  uses: the generator checks it as a stencil, and computing the scores with it would give a
  different statistic.
- `BORDER_CONSTANT` is what matches Nyxus dropping out-of-range taps. `BORDER_REPLICATE`, cv2's
  default, does not.
- `ndarray.var()` is the population variance. `numpy.var(ddof=1)` would be off by `N/(N-1)`.
- **The tile grid is part of the recipe, not an implementation detail.** `get_local_focus_score()`
  averages a `scale × scale` grid of `(height/scale) × (width/scale)` tiles, so at `scale=2` the
  8×12 fixture gives four 4×6 tiles. The generator asserts `len(tiles) == 4` and prints each
  tile's score, and asserts the pin is more than 1% away from the one-tile value a truncated
  `y < height - M` loop would give.

## `MIN_SATURATION`, `MAX_SATURATION`, `POWER_SPECTRUM_SLOPE` — CellProfiler

```
conda activate nyxus_cellprofiler
set JAVA_HOME=%CONDA_PREFIX%\Library\lib\jvm
set JDK_HOME=%JAVA_HOME%
set PATH=%JAVA_HOME%\bin;%JAVA_HOME%\bin\server;%PATH%
cd %TEMP%
python <repo>/tests/vetting/oracles/gen_imq_cellprofiler.py
```

Environment build-out is in `TOOLS.md`. Three things that will otherwise waste an hour:

- **`JAVA_HOME`/`JDK_HOME` must be `<env>\Library\lib\jvm`**, and `<jvm>\bin` plus
  `<jvm>\bin\server` must be on `PATH` so `jvm.dll` resolves. Without them the process dies with a
  bare **exit 127** and no Python traceback, which reads as a missing interpreter rather than a
  missing JVM.
- Run from a directory on the **same drive** as the CellProfiler install. Importing
  `cellprofiler.modules.measureimagequality` pulls in `cellprofiler.gui.help.content`, which calls
  `os.path.relpath()` against the cwd and raises `path is on mount 'C:', start on mount 'D:'`.
- `cellprofiler_core.preferences.set_headless()` must run **before** `Measurements()` is
  constructed, or it imports wx.

Recipe `imq.saturation_observed_extremum`. What the tool is asked for:

| | |
|---|---|
| module | `MeasureImageQuality`, `images_choice = O_SELECT`, `check_saturation = True`, everything else off |
| call | `module.calculate_saturation(group, workspace)` on one grayscale image, no mask |
| outputs | `Image_ImageQuality_PercentMinimal`, `Image_ImageQuality_PercentMaximal` |

**Name mapping and the one conversion:**

| CellProfiler | Nyxus | conversion |
|---|---|---|
| `Image_ImageQuality_PercentMinimal` | `MIN_SATURATION` | ÷ 100 |
| `Image_ImageQuality_PercentMaximal` | `MAX_SATURATION` | ÷ 100 |

**That division is why `MAX_SATURATION` is pinned at `0.16666666666666669` and not
`...666`.** Both tools count 16 of 96 pixels, but CP computes `100.0*16/96` and the generator divides
by 100, which lands one ulp above `16/96`. The pin carries CellProfiler's digits. `MIN_SATURATION`
has no gap because 18/96 = 0.1875 is exactly representable.

**Other conventions:** the metric compares pixels to the image's *own* extremum, not to a fixed
bit-depth threshold, so it is scale-invariant — the generator checks that by running the raw and
max-normalized image and requiring the same answer, which is what lets CP's `[0,1]` floats vet Nyxus'
integer pixels. Do **not** point this generator at CP's `FocusScore`/`LocalFocusScore`: those names
exist in CP but denote the normalized variance of the raw image, a different statistic from Nyxus'
variance-of-Laplacian. The generator fails if either name appears in the header's table.

**`POWER_SPECTRUM_SLOPE`, recipe `imq.power_spectrum_cellprofiler`.** The same generator, the same
environment and the same run:

| | |
|---|---|
| module | `MeasureImageQuality`, `check_blur = True` |
| call | `module.calculate_power_spectrum(group, workspace)` on one grayscale image, with CP's own mask on the ellipse and the two band cells and none on the others |
| output | `Image_ImageQuality_PowerLogLogSlope`, no conversion |

It runs on eleven ROIs: the 8×12 fixture, and ten built from integer formulas the generator repeats,
by `imq_*_intensity()` in `test_imq_cellprofiler.h` and `test_imq_common.h` (a 24×24 ramp, the
70×45 and 64×45 LCG ROIs, a 96×80 disk, a constant 40×40 and a zero-median-deviation one, a 40×40
checkerboard, a 48×40 LCG box under an inscribed ellipse, a 64×64 one under a diagonal band, and
that band over a ramp whose mean is exact, which the generator runs with CP's own masks and, for
the exact-mean and zero-median-deviation cells, as uint16 images, the way a 16-bit file reaches CP). A formula changed on one side and not
the other leaves the pins unvetted, so change both together.

**The slope pins carry CellProfiler's single-precision digits.** `cellprofiler_core.image.Image`
casts every image to float32, so CP's FFT is single precision and its seven fitted slopes sit
2.0e-7, 7.8e-8, 7.4e-8, 3.2e-7, 7.5e-8, 4.9e-8 and 1.2e-7 from Nyxus' double-precision ones. The generator also runs centrosome's `rps` and CP's
fit on the float64 arrays, prints that value, and requires it within the C++ band (absolute 1e-6)
of CP's own; it is the value Nyxus reproduces to ~1e-14. The scale check runs here too, at the same
band. Where the median absolute deviation is 0, rps divides by it; the float64 run then leaves
the image unscaled, as Nyxus does.

## `SHARPNESS` — no oracle

Recipe `imq.regression_quality_roi`. These are Nyxus' own output pinned at full `%.17g` precision as
drift guards, so "regenerating" them means reading them out of a build:

```
cmake --build build-test --target runAllTests
build-test/tests/runAllTests.exe --gtest_filter=*IMQ*
```

and, if a pin has to move, printing the value with `%.17g` rather than copying what a failure
message rounds to. A pin truncated to five digits — which is where `SHARPNESS`' `2.19047` came from
— starts 3.8e-7 away from the value it guards.

**The four `SATURATION_*` cell pins** are exact fractions of pixel counts on ROIs built in the same
file (`k/16`), so they are derived by counting rather than regenerated by a tool.

**`SHARPNESS` has a candidate oracle that has been measured and refuted.** The reference is the
GPL-3.0 pydom package, installed rather than copied into this tree — re-run the comparison with

```
conda activate nyxus_mirp
pip install git+https://github.com/umang-singhal/pydom.git    # once; audit env only
python tests/vetting/audit/imq_sharpness_reference_dom.py
```

which also re-checks that its Python port still reproduces the C++ pin — the thing that keeps
`imq_pydom_sharpness_vetting_report.md` describing the shipped algorithm.

## Checking the family after any change

```
python tests/vetting/check_coverage.py --check
python tests/vetting/check_test_names.py --check
python tests/vetting/audit/scan_imq_coverage.py --check
```

`scan_imq_coverage.py` also diffs each golden table's keys against the assertions that read them and
against the `TEST()` registrations, and cross-checks the registry's six IMQ features against
`FeatureIMQ` in `featureset.cpp` in both directions.
