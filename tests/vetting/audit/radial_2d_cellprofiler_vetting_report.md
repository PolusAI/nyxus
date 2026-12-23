# 2D radial intensity distribution vs CellProfiler — vetting report

**Verdict: vetted.** `FRAC_AT_D`, `MEAN_FRAC` and `RADIAL_CV` are CellProfiler's
`RadialDistribution_FracAtD`, `MeanFrac` and `RadialCV` at 8 scaled bins. All 24 (feature × bin) values
agree within 4.4e-8 relative on a ROI with a hole, a deep notch and a second fragment; the band is
`rel=1e-6`.

- Oracle: `cellprofiler` 4.2.8 (module package), `cellprofiler-core` 4.2.8.1, `centrosome` 1.2.3,
  numpy 1.26.4, scipy 1.10.1, python 3.9.23, headless. The generator reads all five back from the
  installed distributions and refuses to run against any other, so this line is checked rather than
  asserted.
- Module: `MeasureObjectIntensityDistribution`, `center_choice="These objects"`, `bin_count=8`,
  `wants_scaled=True`, Zernikes off. Recipe `radial.cellprofiler_8bin`.
- Fixture: `radial_2d_cp_{mask,intensity}` (`tests/test_2d_radial_common.h`), benchmark
  `bench_radial_two_fragments`.
- Test: `test_2d_radial_distribution_cellprofiler` in `tests/test_2d_radial_cellprofiler.h`.
- Generator: `tests/vetting/oracles/gen_radial_cellprofiler.py`. It parses the fixture and the pins out
  of the test headers, so it holds no copy of anything it checks.
- Config matrix: `tests/vetting/matrix/radial.md`. Regeneration:
  `tests/vetting/audit/radial_2d_golden_regen.md`.

---

## 1. The definition both tools compute

Read from `cellprofiler/modules/measureobjectintensitydistribution.py` (the `do_measurements` body) and
from `src/nyx/features/radial_distribution.cpp`.

| step | definition |
|---|---|
| distance to the edge `e` | Euclidean, to the nearest background pixel centre |
| centre | the pixel of largest `e` |
| distance from the centre `c` | the shortest 8-connected path inside the object, steps of 1 and √2 |
| pixels measured | those a path from the centre reaches; other fragments belong to no bin |
| radial coordinate | `c / (c + e + 0.001)`, per pixel |
| bin index | `int(radial coordinate × 8)` |
| `FracAtD` | the bin's intensity ÷ the intensity of all bins |
| `MeanFrac` | `FracAtD` ÷ (the bin's pixel count ÷ that of all bins) |
| octant | `(Δy > 0) + 2 (Δx > 0) + 4 (|Δy| > |Δx|)` from the centre |
| `RadialCV` | population standard deviation ÷ mean of the mean intensities of the bin's non-empty octants |

An empty bin is 0 in all three.

## 2. The fixture

234 pixels of one label: 212 in the fragment that holds the centre and 22 in another. What each
property is there for:

- **one pixel, (12, 10), farthest from the background** (√34), so CellProfiler's centre is not a
  tie-break;
- **all 8 bins occupied**, by 1, 8, 8, 16, 22, 45, 64 and 48 pixels;
- **a notch between the centre and a part of the object**: 9 pixels fall in another bin when the
  straight distance replaces the path;
- **the second fragment**: counting its pixels changes the total every `FracAtD` divides by;
- **pixels near a bin boundary**: 6 fall in another bin without the 0.001. The nearest is 5e-4 of a bin's
  width off, far above rounding;
- **background around the label on every side**, since CellProfiler does not count the image's border
  as an edge;
- **intensities up to 977**, which divided by 1024 are exact in float32.

## 3. The comparison was verified independently

The generator rebuilds the three measurements from the table in §1 with numpy and scipy only —
`distance_transform_edt`, a Dijkstra propagation and the three statistics — with no `centrosome` call in
the path. The rebuild and the module agree within 4.35e-8 over the 24 values, the module accumulating in
float32. So the pinned table is the tool's answer and not an artefact of how the module was driven.

The same rebuild, with the tie rule of §4, reproduces the 24 regression pins of the shape2d ROI.

Beyond the pinned ROI, 250 random ROIs with a single farthest pixel, 189 of them in several fragments,
were measured by both tools: the largest relative difference over the 6000 values was 4e-6, on images
divided by 255, which float32 rounds. This run is not part of the tree.

## 4. Where the two tools differ

**Tied centre.** CellProfiler takes the pixel `scipy.ndimage.maximum_position` returns, which moves with
the shape of the label image. Nyxus takes the smallest (y, x), whatever the order the pixels are read
in. On the shape2d ROI 8 of the 26 pixels are tied, so that ROI is pinned as regression.

**The image's border.** CellProfiler's distance transform sees no background beyond the label image, so
an object that touches the border has larger distances to the edge than the same object padded. Nyxus
reads every ROI as surrounded by background, and its values do not depend on where in the image the ROI
lies.

**No intensity.** CellProfiler divides 0 by 0 and reports NaN for `FracAtD` and `MeanFrac`; Nyxus reports
the not-available value. Both report 0 for `RadialCV`.

**Non-square pixels.** CellProfiler has none. Nyxus takes the distances in units of the smaller side of
a pixel, with steps of the pixel's own sides and diagonal.
