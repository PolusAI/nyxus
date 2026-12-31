# Audit: SHARPNESS vs the reference DOM implementation

**Verdict: `SHARPNESS` reproduces.** Nyxus equals pydom, the reference implementation of the
difference-of-differences-of-medians (DOM) sharpness, on all seven cells to the last digit, once pydom
is run without the rounding of its scaling by 255. As shipped it differs on one cell, for that reason.

Covers `tests/test_imq_pydom.h` (goldens and assertions), `tests/test_imq_common.h` (ROI builders) and
`tests/vetting/oracles/gen_imq_pydom.py` (generator).

## Method

- **Reference**: Kumar, Chen, Doermann, *Sharpness estimation for document and scene images*
  (ICPR 2012), as implemented in `https://github.com/umang-singhal/pydom` at `2554af8`, entry point
  `DOM.get_sharpness` with its defaults `width=2`, `sharpness_threshold=2`, `edge_threshold=0.0001`.
  Run with numpy 2.4.6, cv2 4.13.0 and python 3.11.15 in the `nyxus_mirp` conda env.
- **Licence**: pydom is GPL-3.0 and Nyxus is MIT. The generator imports the installed package and calls
  its public methods; no line of it is in this repository. It is not a Nyxus dependency and CI never
  runs it.
- **Config**: recipe `imq.sharpness_pydom`. `SharpnessFeature` reads no `NyxSetting`; pydom's defaults
  are its constants.

## The definition

Both axes run the same steps, one down the columns and one along the rows, on the image `I` and its
3 × 3 median `M`, whose border pixels are repeated outward. Pixels outside the image are 0 everywhere
else. With `i` the position along the axis:

1. `G(i) = (I(i+1) - I(i-1)) / 2`; `i` is an edge pixel when `|G(i)| / (max G + 1e-8) > 0.0001`. The
   maximum is the largest rise along this axis, not the largest magnitude.
2. `D(i) = |(M(i+2) - M(i)) - (M(i) - M(i-2))|`, and `C(i) = |M(i) - M(i-1)|` at edge pixels, 0 elsewhere.
3. An edge pixel at least two pixels from both ends is sharp when the sum of `D` over `i-2 .. i+1` is at
   least twice the sum of `C` over the same pixels, and that sum is not 0.
4. `R` is the number of sharp pixels over the number of edge pixels plus 1e-8.

`SHARPNESS = sqrt(Rx^2 + Ry^2)`, from 0 to `sqrt(2)`.

## Result

| cell | pydom as shipped | pydom, exact sums (pinned) | Nyxus |
|---|---:|---:|---:|
| 8×12 fixture | 0.54592951157710823 | 0.54592951157710823 | 0.54592951157710823 |
| 70×45 random | 0.91041101350936771 | 0.91041101350936771 | 0.91041101350936771 |
| 96×80 disk | 0.75428786294943995 | 0.75428786294943995 | 0.75428786294943995 |
| constant 40×40 | 0 | 0 | 0 |
| 48×40 ellipse mask | 0.98570834832008647 | 0.98570834832008647 | 0.98570834832008647 |
| 30×24 faint steps | 0.93428943532853914 | 0.93428943532853914 | 0.93428943532853914 |
| 30×24 paraboloid | 0.14834230321033778 | 0.15439405201740106 | 0.15439405201740106 |

All assert at SPEC §7's exact tier, an absolute 1e-9.

## Why one pin is not pydom's own number

`load()` divides the median-filtered image by 255. The ratio of step 3 does not depend on that scale, but
the sums are then rounded, and on integer images a ratio of exactly 2, the threshold, is common: some of
those ties come out just below it and the pixel is lost. The generator therefore runs the package twice:
`get_sharpness()` as shipped, and `load()`, `edges()` and `sharpness_measure()` in sequence with the
median-filtered image back in grey levels, where every sum is an exact integer. The two runs are the same
number on six cells. On the paraboloid, chosen because many of its ratios are exact ties, they are
0.1483 and 0.1544.

Nyxus sums integers, so it reproduces the second run. The rounding is not reproduced: it would make the
value depend on which multiples of 1/255 round down.

## Checks the generator runs

- every pin re-verified at full precision, with no pin it cannot produce and no value left unpinned;
- the two runs equal on every cell but the paraboloid, and different there;
- every value in [0, sqrt(2)];
- the definition above, stated in numpy, against the exact run on 1000 random 8- and 16-bit images of 3 to
  39 pixels a side: 0 differ. The rounding moves pydom's own value on 238 of them;
- the value falls along the blur series of the documentation page: 1.414, 0.811, 0.576, 0.275 at
  sigma 0, 1, 2, 4.

## What the claim does not cover

- **Masks.** pydom scores a rectangular image. Nyxus gives it one, the ROI's bounding box with 0 outside
  the mask, so the mask's outline is an edge. The ellipse cell confirms the arithmetic on such an array,
  not the choice of 0.
- **Whole-image mode**, whose image matrix carries a row and a column of 0 past the image (#493).
- **Out of core**, held to the in-RAM value by the `imq.spectrum_sharpness_ooc_parity` recipe.

## Reproduction

```
conda activate nyxus_mirp
pip install git+https://github.com/umang-singhal/pydom.git@2554af8    # the reference, GPL-3.0, offline env only
python tests/vetting/oracles/gen_imq_pydom.py
```
