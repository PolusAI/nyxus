# 2D GABOR config matrix

Axes are the settings `GaborFeature` actually reads, per SPEC §5.2 step 1 — extracted from
`calculate()` and `GaborEnergy()`/`Gabor()` in `src/nyx/features/gabor.cpp`, not from the settings
struct at large. `calculate (LR&, const Fsettings& s)` takes the NaN placeholder of the degenerate
branch from `s`; every parameter that changes a value is a member of the `GaborParams` of the
instance's `Environment`, which `s` points to:

| member | CLI / Python knob | what it does |
|---|---|---|
| `f0_theta_pairs` | `--gaborfreqs` + `--gabortheta` / `gabor_freqs` + `gabor_thetas` | the (frequency, angle) set — one feature value per pair |
| `n` | `--gaborkersize` / `gabor_kersize` | kernel side, 16 |
| `gamma` | `--gaborgamma` / `gabor_gamma` | envelope aspect ratio, 0.1 |
| `sig2lam` | `--gaborsig2lam` / `gabor_sig2lam` | sigma over lambda, 0.8 |
| `f0LP` | `--gaborf0` / `gabor_f0` | baseline lowpass frequency, 0.1, always at theta = pi/2 |
| `GRAYthr` | `--gaborthold` / `gabor_thold` | response/baseline-max cut, 0.025 |

The vetted points are the default pair set at an even and at an odd kernel size; the other settings
keep their defaults.

## Config points

| `f0_theta_pairs`, `n` | reached by | verdict | recipe / oracle |
|---|---|---|---|
| default pairs f0 = {4, 16, 32, 64}, theta = {0, pi/4, pi/2, 3pi/4} rad, n = 16 | every run that names no Gabor options: CLI, Python API, the gtest fixture | **VALID** → oracle | `gabor.defaults` — skimage at kernel level, `rel=1e-3`, `TEST_NYXUS.TEST_2D_GABOR_DEFAULTS_SKIMAGE` on `bench_dsb2018_2d` |
| default pairs, n = 15 | `--gaborkersize=15` / `gabor_kersize=15` | **VALID** → oracle | `gabor.odd_kernel` — same oracle and band, `TEST_NYXUS.TEST_2D_GABOR_ODD_KERNEL_SKIMAGE` |
| any pair set, n = 1 | `--gaborkersize=1` | **degenerate** → `_mechanics` | the single tap is 1, so every response is the image; `TEST_NYXUS.TEST_2D_GABOR_KERNEL_SIZE_1_MECHANICS` |
| the frequency list read as denominators of pi | **nothing** — no code path divides by pi | **not reachable** | the units the CLI help describes |
| any pair set, on the GPU | `--useGpu=true` | **INVALID for an oracle** → `_mechanics` | `calculate_gpu` convolves through an FFT and diverges from the CPU path on this benchmark; guarded size-only by `TEST_NYXUS.TEST_2D_GABOR_GPU_RUNS_MECHANICS` |

## What would move a cell

- **A full-feature oracle.** Both VALID cells are vetted at kernel level only, because scikit-image
  has no equivalent of the WND-CHARM count-ratio score. SPEC §4 names `wndcharm` and
  `feature2djava` as the highest-value oracles for exactly this class of Nyxus-original feature;
  building either would upgrade both cells from "the filter is canonical and the score is the
  documented ratio over it" to a second implementation of the whole feature.
