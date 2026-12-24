# Audit: 2D moments vs a fresh scikit-image run

**Verdict: all 180 features are vetted against scikit-image**, the 62 distance-weighted ones on an
image weighted by an exact distance transform. The 32 rows that carried a `vetted` verdict with no in-tree oracle assertion
(`NORM_SPAT_MOMENT_ij`, `IMOM_NRM_ij`) now have one, and they reproduce skimage **exactly** - a
relative difference of 0.0e+00 on all 32.

Covers `tests/test_2d_moments_skimage.h`, `tests/test_2d_moments_common.h` (fixtures) and
`tests/vetting/oracles/gen_moments_skimage.py`.

## Method

- **Tool**: scikit-image **0.26.0**, scipy 1.17.1, numpy 2.4.6, conda env `nyxus_mirp`
  (`conda create -n nyxus_mirp -c conda-forge python=3.11 mirp numpy scipy scikit-image`).
- **Fixtures**: the pinned 48x40 rectangle of `test_2d_moments_common.h` -
  `I(x,y) = 10 + 3x + 5y + (x*y)%7` - the thin right wedge (`5y <= x`) for the Hu invariants, and a
  disk of radius 30 with an off-centre hole for the distance-weighted moments.
- **Convention**: Nyxus `m_pq` has `p` on x and `q` on y, so the generator indexes arrays `A[x, y]`
  and skimage's `moments(A)[i, j]` lands on `i == p`, `j == q` with no transposition and no h7 sign
  flip. Getting this wrong silently swaps `m_12` with `m_21`.
- **Command**: `conda run -n nyxus_mirp python tests/vetting/oracles/gen_moments_skimage.py`.

The fixture reconstruction is self-checking: skimage's `m_00` comes out 1920 on the shape fixture
and 346635 on the intensity one, which are exactly the pinned `SPAT_MOMENT_00` / `IMOM_RM_00`.

**Every** golden in `test_2d_moments_skimage.h` is re-verified against the run, not a sample: 204 of
204 across the three fixtures, none without a skimage counterpart. The generator previously validated a
hand-picked list of 25 names, which is the kind of subset that stops covering whatever is added
later.

## The 32 rows this PR closes

`NORM_SPAT_MOMENT_pq` and `IMOM_NRM_pq` are **normalized raw moments**:

```
NORM_SPAT_MOMENT_pq = m_pq / m_00^((p+q)/2 + 1)
```

skimage has **no native function for this**. Its `moments_normalized()` applies that same exponent
to the **central** moments, which is a different quantity - and one Nyxus already exposes separately
as `NORM_CENTRAL_MOMENT_pq` / `IMOM_NCM_pq`. Measured on the shape fixture:

| p,q | Nyxus `NORM_SPAT_MOMENT` | skimage `moments_normalized` | Nyxus `NORM_CENTRAL_MOMENT` |
|---|---|---|---|
| 2,0 | 0.3875868055555556 | 0.09995659722222222 | 0.09995659722222222 |
| 0,2 | 0.2674479166666667 | 0.06940104166666666 | 0.06940104166666666 |

So the two families are not interchangeable, and the right column confirms which one
`moments_normalized` actually answers.

**Why this is still a skimage verdict and not a circular one.** The non-trivial part - the moment
sums `m_pq` themselves - is skimage's, computed by an independent implementation from the same
pixels. The only step layered on top is the normalization exponent `(p+q)/2 + 1`, which is not a
Nyxus invention: it is the exponent skimage's own `moments_normalized` uses, just applied to the raw
matrix instead of the central one. Result over all 32 features, both fixtures:

```
worst relative difference: 0.0e+00
```

The generator asserts, as a guard, that normalized-raw and `moments_normalized` are numerically
**distinct**, so a later edit cannot quietly swap one for the other and still pass.

A closed form alone would only restate Nyxus. Here the tool supplies the quantity and agreement is
exact.

## The 62 distance-weighted moments

`WEIGHTED_SPAT_MOMENT_*`, `WEIGHTED_CENTRAL_MOMENT_*`, `WT_NORM_CTR_MOM_*`, `WEIGHTED_HU_M*` and the
`IMOM_W*` intensity twins weigh each pixel by `I(p) * ln(1 + d(p))`, `d` being the exact Euclidean
distance to the nearest contour pixel (`BasicGeomoms2D::apply_dist2contour_weighting`,
`Nyxus::exact_sqdists_to_sites`). The reference is built from two independent tools: SciPy's
`distance_transform_edt`, seeded at the ROI pixels with a 4-neighbour outside the ROI, gives `d`, and
scikit-image takes the raw, central, normalized and Hu moments of the weighted image. The logarithm
is Nyxus' own definition, stated in the feature reference, and is taken from there.

Measured on the holed disk (2541 pixels, two borders), all 62 values:

```
worst relative difference: 1.2e-12
```

Why this fixture: on a symmetric shape the odd-order weighted moments and Hu invariants 3-7 are 0, so
a comparison there tests rounding, not the distance. The hole sits off the centre, no value is 0, and
the assertion is relative to each value (1e-6) with no absolute floor, which the Hu invariants, down
to 1e-22, need. What it discriminates: a distance search that visits only part of a border fails it, as
does the weight `I(p) * ln(d(p) + 0.001)` of the releases up to 0.13.0. On the 48x40 rectangle that
search puts `WEIGHTED_SPAT_MOMENT_00` at 3432.2 against 3383.6, 1.4% off.

A contour pixel weighs 0. On a ROI of contour pixels only - a single pixel, a line, a bar two pixels wide,
a ring one pixel wide - the weights sum to 0: the raw weighted moments are 0, and the other 42 features
have no value (`--noval`), in memory, out of core and on the GPU
(`test_2d_moments_all_contour_roi_mechanics`, `test_2d_moments_gpu_all_contour_roi_mechanics`).

The out-of-core path runs the same function over the ROI's pixels. The GPU sums weights that
the same function computed on the CPU, and is held to the CPU's zeroth and higher raw moments by
`test_2d_moments_gpu_weighted_distance_parity_mechanics`, in builds with a GPU. The whole-slide
variant measures distance to the slide's edge pixels. It has an invariant, and gives the values of a mask
that covers the slide (`test_2d_moments_wholeslide_full_mask_parity_mechanics`).

## What this report does and does not establish

The in-tree goldens were emitted by the generator named above, so "golden == fresh run" only shows
the pin is reproducible. The vetting claim rests on the **Nyxus vs skimage** comparison: an
independent implementation of the same published definitions, on the same pixels, in a coordinate
convention that is stated and checked rather than assumed.
