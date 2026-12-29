# 2D GABOR — scikit-image vetting report

Vetting of the 2D `gabor` family (one feature, `GABOR`, four filter values per ROI) against a
scikit-image run. Every pinned golden is compared against the oracle re-run from scratch, not merely
against "the C++ test passes".

**Result:** every pinned value reproduces exactly (`max |diff| = 0.000e+00`, 32 of 32 values), at the
default frequency and angle pairs with a kernel size of 16 (`gabor.defaults`) and of 15
(`gabor.odd_kernel`).

## 1. Reproduction

| item | value |
|---|---|
| oracle | scikit-image 0.26.0 (`skimage.filters.gabor_kernel`) |
| support | scipy 1.17.1 (`scipy.signal.convolve2d`), numpy 2.4.6, Python 3.11.15 |
| env | conda `nyxus_mirp` (see TOOLS.md) |
| generator | `tests/vetting/oracles/gen_gabor_skimage.py` |
| fixture | the 4 DSB2018 ROIs in `tests/test_dsb2018_data.h`, whole image as one ROI |
| Nyxus build | `runAllTests`, MSVC 19.44, Release, `USEGPU=OFF` |

```
python tests/vetting/oracles/gen_gabor_skimage.py      # exit 0 = every pin re-derived
```

The generator parses **both** golden tables out of `tests/test_2d_gabor_skimage.cc` and re-derives
every value in them; it does not carry its own copy of the numbers and has no hand-picked
validation list.

## 2. Result table — pinned vs fresh run

Shared settings for both recipes: `gamma=0.1`, `sig2lam=0.8`, baseline `f0LP=0.1` at `theta=pi/2`,
`GRAYthr=0.025`, pairs f0 = {4, 16, 32, 64} at theta = {0, pi/4, pi/2, 3pi/4}.

#### gabor.defaults (n = 16)

| ROI | filter (f0, theta rad) | pinned | fresh skimage run | rel diff |
|---|---|---|---|---|
| 0 | (4.0000, 0.0000) | 0.9775280898876404 | 0.9775280898876404 | 0.0e+00 |
| 0 | (16.0000, 0.7854) | 1.0 | 1.0 | 0.0e+00 |
| 0 | (32.0000, 1.5708) | 1.0112359550561798 | 1.0112359550561798 | 0.0e+00 |
| 0 | (64.0000, 2.3562) | 0.9101123595505618 | 0.9101123595505618 | 0.0e+00 |
| 1 | (4.0000, 0.0000) | 0.5874439461883408 | 0.5874439461883408 | 0.0e+00 |
| 1 | (16.0000, 0.7854) | 0.9955156950672646 | 0.9955156950672646 | 0.0e+00 |
| 1 | (32.0000, 1.5708) | 0.9282511210762332 | 0.9282511210762332 | 0.0e+00 |
| 1 | (64.0000, 2.3562) | 0.8340807174887892 | 0.8340807174887892 | 0.0e+00 |
| 2 | (4.0000, 0.0000) | 0.8494623655913979 | 0.8494623655913979 | 0.0e+00 |
| 2 | (16.0000, 0.7854) | 0.9731182795698925 | 0.9731182795698925 | 0.0e+00 |
| 2 | (32.0000, 1.5708) | 0.9516129032258065 | 0.9516129032258065 | 0.0e+00 |
| 2 | (64.0000, 2.3562) | 0.8387096774193549 | 0.8387096774193549 | 0.0e+00 |
| 3 | (4.0000, 0.0000) | 0.6649484536082474 | 0.6649484536082474 | 0.0e+00 |
| 3 | (16.0000, 0.7854) | 0.9432989690721649 | 0.9432989690721649 | 0.0e+00 |
| 3 | (32.0000, 1.5708) | 0.9639175257731959 | 0.9639175257731959 | 0.0e+00 |
| 3 | (64.0000, 2.3562) | 0.8814432989690721 | 0.8814432989690721 | 0.0e+00 |

#### gabor.odd_kernel (n = 15)

| ROI | filter (f0, theta rad) | pinned | fresh skimage run | rel diff |
|---|---|---|---|---|
| 0 | (4.0000, 0.0000) | 0.9550561797752809 | 0.9550561797752809 | 0.0e+00 |
| 0 | (16.0000, 0.7854) | 1.0 | 1.0 | 0.0e+00 |
| 0 | (32.0000, 1.5708) | 1.0112359550561798 | 1.0112359550561798 | 0.0e+00 |
| 0 | (64.0000, 2.3562) | 0.9101123595505618 | 0.9101123595505618 | 0.0e+00 |
| 1 | (4.0000, 0.0000) | 0.5515695067264574 | 0.5515695067264574 | 0.0e+00 |
| 1 | (16.0000, 0.7854) | 0.9955156950672646 | 0.9955156950672646 | 0.0e+00 |
| 1 | (32.0000, 1.5708) | 0.9282511210762332 | 0.9282511210762332 | 0.0e+00 |
| 1 | (64.0000, 2.3562) | 0.8340807174887892 | 0.8340807174887892 | 0.0e+00 |
| 2 | (4.0000, 0.0000) | 0.8279569892473119 | 0.8279569892473119 | 0.0e+00 |
| 2 | (16.0000, 0.7854) | 0.9731182795698925 | 0.9731182795698925 | 0.0e+00 |
| 2 | (32.0000, 1.5708) | 0.9516129032258065 | 0.9516129032258065 | 0.0e+00 |
| 2 | (64.0000, 2.3562) | 0.8387096774193549 | 0.8387096774193549 | 0.0e+00 |
| 3 | (4.0000, 0.0000) | 0.634020618556701 | 0.634020618556701 | 0.0e+00 |
| 3 | (16.0000, 0.7854) | 0.9432989690721649 | 0.9432989690721649 | 0.0e+00 |
| 3 | (32.0000, 1.5708) | 0.9639175257731959 | 0.9639175257731959 | 0.0e+00 |
| 3 | (64.0000, 2.3562) | 0.8814432989690721 | 0.8814432989690721 | 0.0e+00 |

Verdict for both tables: **vetted**, `rel=1e-3` (SPEC 7 same-definition tier).

## 3. What the tests assert

| recipe | table | test |
|---|---|---|
| `gabor.defaults` | `gabor_2d_skimage_defaults_ref_vals` | `TEST_NYXUS.TEST_2D_GABOR_DEFAULTS_SKIMAGE` |
| `gabor.odd_kernel` | `gabor_2d_skimage_odd_kernel_ref_vals` | `TEST_NYXUS.TEST_2D_GABOR_ODD_KERNEL_SKIMAGE` |

The default pairs are the ones compiled into `GaborFeature::f0_theta_pairs`, so the first test sets
no Gabor option. The second installs the odd kernel size into the process-wide `GaborFeature::n`
through an RAII guard. At n = 15 the response of pixel (0,0) is at offset 7 of the full convolution,
the kernel's centre tap; reading it from offset 8 moves the last three filters of ROI 0 to 0.943820,
0.898876 and 0.853933, so the table discriminates the offset. The GPU path is asserted separately and
size-only in `tests/test_2d_gabor_mechanics.h`, so no case named `_skimage` runs a branch that has no
oracle.

## 4. Is the oracle independent, or a re-encoding of Nyxus?

The circularity question this framework insists on. Answer, stated exactly:

- **The kernel is skimage's.** `skimage.filters.gabor_kernel(frequency=f0/2pi, theta=theta,
  sigma_x=sig2lam*2pi/f0, sigma_y=sigma_x/gamma, offset=0)`, cropped to the n×n Nyxus grid and
  L1-normalized, is what produces every pinned value. Cross-checked against the hand-derived
  canonical Gabor closed form at every (f0, theta, n) point of the two recipes:
  `max |kernel diff|` <= 1.1e-16.
- **The scoring pipeline is Nyxus' own definition, reproduced.** skimage has no equivalent of the
  WND-CHARM Gabor score (count of response pixels above `GRAYthr × baseline_max`, over the baseline
  count), so there is no native function to compare the *feature* against — only the filter. The
  claim this family can honestly carry is therefore "the filter is the canonical Gabor filter, and
  the score is the documented count ratio over it", which is what the registry notes say.

### 4.1 How much of the recipe is Nyxus' own convention — measured, not asserted

The three legs the framework asks for (Nyxus / our reimplementation / the tool's own machinery) were
all run. A and B agree exactly, as tabled above. **C — scoring off `skimage.filters.gabor()`, i.e.
skimage's own kernel support, border mode and convolution — does not reproduce the feature at all.**
This leg is generator **part D2**, so the numbers below are re-derived on every run rather than
quoted from a one-off script:

| config | border mode | max abs diff vs pinned | values saturated at 0 or ≥1 |
|---|---|---|---|
| `gabor.defaults` | `constant` (zero pad, as Nyxus) | **0.417** | 8/16 |
| `gabor.odd_kernel` | `constant` | **0.453** | 8/16 |
| `gabor.defaults` | `reflect` (skimage default) | ≈1.0 | varies |
| `gabor.odd_kernel` | `reflect` | ≈1.0 | varies |

**The cause is the n×n kernel crop, not only the border mode.** `gamma = 0.1` is what makes the crop
matter: `sigma_y = sigma_x / gamma` is ten times `sigma_x`, so the analytic kernel is much wider than
the window at the lowest default frequency, while the fixture ROIs are 9×10 … 17×11:

| f0 | sigma_x | sigma_y | skimage's own support | L1 mass inside 16×16 | inside 15×15 |
|---|---|---|---|---|---|
| 4.0000 | 1.26 | 12.57 | 77×9 | 47.64% | 45.05% |
| 16.0000 | 0.31 | 3.14 | 15×15 | 100.00% | 100.00% |
| 32.0000 | 0.16 | 1.57 | 3×11 | 100.00% | 100.00% |
| 64.0000 | 0.08 | 0.79 | 5×5 | 100.00% | 100.00% |

**The `reflect` rows are approximate because they are not reproducible.** `skimage.filters.gabor`
with `mode='reflect'` pads these ROIs by many times their own extent with the baseline kernel
(`sigma_x = 50.3`, `sigma_y = 502.7`), and its response varies between runs of the same input by up to
about 8e-4 on values of order 0.3, which flips pixels across the `GRAYthr` cut. The same call at
`mode='constant'` is bit-identical across runs. Only the `constant` rows are measurements.

**What this means for the claim.** The vetting is exact at kernel level (§4 bullet 1) and exact at
value level *given Nyxus' crop-to-n×n + zero-padded-full-convolution convention*. It is not evidence
that an independent Gabor implementation would report these numbers. That convention is therefore
recorded as part of both recipes in `config_recipes.md`. Generator part D1 prints the mass table and
part D2 re-runs the native-filtering control on every run.

**The registry says so too.** `scan_gabor_coverage.py`'s note on GABOR in `report_output.csv` names
the analytic half, and both `oracle_coverage.csv` rows carry the split in `notes`: kernel from skimage,
count-ratio score analytic. The `oracle` column itself stays `skimage` because `check_coverage.py`
takes one SPEC §4 token per row — the same arrangement SPEC §4 already documents for `matlab`.

## 5. Tolerance

`rel=1e-3` (SPEC 7 same-definition tier), asserted as `agrees_gt(..., 1000.)`.

The measured agreement is exact, so the band is not covering a residual. It is also not loose enough
to hide a real disagreement: the feature is a ratio of pixel counts, so the smallest possible wrong
answer differs by one counted pixel, i.e. by `1/baseline_count`. Measured on the fixture
(generator part C): baseline counts 89, 223, 186, 194 → one pixel is **4.5e-3 … 1.1e-2**, four to
eleven times the tolerance.

## 6. Scope limits

- **The GPU path is not vetted.** `calculate_gpu` (FFT-based convolution) diverges from the
  direct-convolution CPU path on these ROIs, so the size-only GPU run lives in
  `tests/test_2d_gabor_mechanics.h` as `TEST_NYXUS.TEST_2D_GABOR_GPU_RUNS_MECHANICS`, rather than
  inside a case named for an oracle. The Python-side `test_gabor_gpu`
  (`tests/python/test_nyxus.py`, `skip_ci`) compares GPU against CPU and asserts no oracle value.
- **No full-feature oracle.** scikit-image supplies the kernel and nothing else; the score has no
  second implementation here. SPEC §4 names `wndcharm` (Nyxus' own lineage) and `feature2djava` as
  the right oracles for this class of feature, and neither is built in this tree. Recorded in
  `not_covered.md`.
- **One fixture.** Four DSB2018 ROIs, whole image as one ROI, no anisotropy.
- The CLI help describes `--gaborfreqs` as denominators of pi, while the list reaches the filter as
  raw angular frequency (`lambda = 2*pi/f0`).
