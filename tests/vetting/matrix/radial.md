# 2D radial config matrix

`RadialDistributionFeature::calculate()` reads no setting but the not-available value. The number of
radial bins and octants is the compile-time constant `num_bins = 8`; the centre, the radius, the
bin-index rule and the three reported quantities are the definition of the features, not config knobs.
The curated cross-product required by SPEC §5 therefore contains one production point.

| radial bins | runtime settings read | oracle mapping | measured result | verdict / disposition |
|---:|---|---|---|---|
| 8 (compile-time) | none that changes a measurable ROI | `radial.cellprofiler_8bin` — CellProfiler `MeasureObjectIntensityDistribution`, scaled 8-bin mode | all 24 feature-bin values within 4.4e-8 relative | **VETTED** — `cellprofiler`, `rel=1e-6` |

## Pixel size

The anisotropy factors reach the family as the size of a pixel along x and y. CellProfiler has square
pixels only, so a non-square pixel is not a cell of this matrix. `test_2d_radial_mechanics.h` compares
the features with exhaustive scans of the same distances at five pixel sizes, one of them
with a tie that only rounding breaks, and asserts that a
spacing common to both axes changes nothing.

## What the two tools do differently

- **Tied centre.** Where several pixels are equally far from the background Nyxus takes the smallest
  (y, x); CellProfiler takes whichever `scipy.ndimage.maximum_position` returns.
- **The border of the image.** CellProfiler does not count it as an edge of an object that touches it.
  Nyxus reads every ROI as surrounded by background.
- **No intensity.** CellProfiler's `FracAtD` and `MeanFrac` are NaN; Nyxus reports the not-available
  value.

The oracle fixture avoids all three. They are written up in
`../audit/radial_2d_cellprofiler_vetting_report.md`.

## Execution paths

The in-memory, out-of-core and whole-slide paths are execution paths of the same point, not config
axes. `tests/python/test_2d_radial_mechanics.py` and `test_2d_ooc_invariant.py` require the first two to
agree, and `tests/python/test_2d_radial_regression.py` pins the third.
