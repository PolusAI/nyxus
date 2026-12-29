"""OFFLINE scikit-image oracle for the 2D GABOR feature (SPEC 4, oracle=skimage), on the
4 DSB2018 test ROIs (tests/test_dsb2018_data.h). Validates every golden pinned in
tests/test_2d_gabor_skimage.cc, at both config points the file pins.

What makes this an independent oracle (not a re-encoding of Nyxus):
  1. KERNEL: Nyxus' Gabor kernel is the canonical Gabor filter. It maps exactly onto
     skimage.filters.gabor_kernel with
         frequency = f0 / (2*pi),  theta = theta,
         sigma_x   = sig2lam * 2*pi / f0,  sigma_y = sigma_x / gamma,  offset = 0.
     skimage_kernel() below is the ONLY kernel used to produce the pinned values: it calls
     skimage.filters.gabor_kernel and crops it to Nyxus' n x n grid. Part A additionally
     prints the residual against a hand-derived closed form, purely as a cross-check that
     the parameter mapping is the one documented above.
  2. PIPELINE: given that canonical kernel, the feature is the documented WND-CHARM Gabor
     score -- L1-normalize, full-convolve, crop, and count response pixels above
     GRAYthr*baseline_max, over the baseline count. Part B reproduces it and matches every
     pinned value to machine precision.

  SCOPE of the vetting -- what "oracle = skimage" does and does not cover here:
    * skimage supplies the KERNEL at every (f0, theta) point.
    * The SCORING PIPELINE is Nyxus' own definition, reproduced here -- skimage has no native
      equivalent of the WND-CHARM count-ratio score, so there is no second implementation of
      the whole feature to compare against.
  The registry therefore records this family as skimage-at-kernel-level, not as a full-feature
  skimage comparison. Parts C and D bound how much the numbers can carry: the score is a ratio of
  pixel counts, so it is insensitive to kernel differences below the counting threshold (C), and
  Nyxus' n x n crop is a defining part of the recipe rather than a detail (D) -- because gamma=0.1
  makes sigma_y ten times sigma_x, the analytic kernel is far wider than the window at the low
  frequencies and only part of its mass lies inside it. Part D2 runs the same score off skimage's
  own filtering (skimage.filters.gabor, untruncated support) and measures how far that lands from
  the pinned values.

TWO CONFIG POINTS (tests/vetting/config_recipes.md), at the default frequency and angle pairs
    f0 = {4, 16, 32, 64}, theta = {0, pi/4, pi/2, 3pi/4}
(GaborFeature::f0_theta_pairs as compiled in gabor.cpp, and what the option parser builds from
gabor_freqs=[4,16,32,64], gabor_thetas=[0,45,90,135] deg):
  * gabor.defaults    -- kernel size 16, an even size.
  * gabor.odd_kernel  -- kernel size 15, an odd size: the centre tap is row and column n//2, so the
    response of pixel (0,0) is read at offset n//2 of the full convolution.

Tolerance: the pinned goldens are ratios of pixel counts, so agreement is exact -- measured
max |diff| = 0.000e+00 over all 16 values at either config point. The gtest asserts at the SPEC 7
same-definition tier (rel 1e-3); one miscounted pixel would move a value by 1/baseline_count,
which part C measures at 4.5e-3 .. 1.1e-2 on these ROIs, so that tolerance cannot mask a real
disagreement.

Runtime: parts A-C are instant; part D2 convolves with skimage's own untruncated kernels, which
at the baseline frequency run to ~3000 pixels a side, so the whole script takes ~40 s.

Provenance: tool=scikit-image 0.26.0 (skimage.filters.gabor_kernel); scipy 1.17.1
(scipy.signal.convolve2d); numpy 2.4.6; env=nyxus_mirp (conda, see TOOLS.md);
generator=tests/vetting/oracles/gen_gabor_skimage.py. Run offline.
"""
import os, re
import numpy as np
from scipy.signal import convolve2d
from skimage.filters import gabor, gabor_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.normpath(os.path.join(HERE, "..", ".."))

# Nyxus gabor parameters shared by both configs (gabor.cpp / test_2d_gabor_skimage.cc)
GAMMA = 0.1; SIG2LAM = 0.8; F0LP = 0.1; GRAYTHR = 0.025

# the default (frequency, angle) pairs
PAIRS = [(4.0, 0.0), (16.0, np.pi/4), (32.0, np.pi/2), (64.0, np.pi*3/4)]

# (table name in test_2d_gabor_skimage.cc) -> (recipe id, kernel size n, pairs)
CONFIGS = {
    "gabor_2d_skimage_defaults_ref_vals": ("gabor.defaults", 16, PAIRS),
    "gabor_2d_skimage_odd_kernel_ref_vals": ("gabor.odd_kernel", 15, PAIRS),
}


def crop_to_nyxus_grid(K, n):
    """Centre-crop an arbitrary-sized kernel onto Nyxus' grid tx,ty = -(n//2) .. n-1-n//2."""
    cy, cx = K.shape[0]//2, K.shape[1]//2
    out = np.zeros((n, n), complex)
    for iy in range(n):
        for ix in range(n):
            sy, sx = cy + (iy - n//2), cx + (ix - n//2)
            if 0 <= sy < K.shape[0] and 0 <= sx < K.shape[1]:
                out[iy, ix] = K[sy, sx]
    return out


def skimage_kernel(f0, theta, n):
    """The oracle kernel: skimage.filters.gabor_kernel, cropped to Nyxus' grid, L1-normalized."""
    sigma_x = SIG2LAM*2*np.pi/f0
    sk = gabor_kernel(frequency=f0/(2*np.pi), theta=theta, sigma_x=sigma_x,
                      sigma_y=sigma_x/GAMMA, offset=0,
                      n_stds=int(np.ceil((n/2)/sigma_x)) + 1)
    sk = sk/np.abs(sk).sum()             # L1-normalize before cropping, as Nyxus normalizes its full kernel
    skN = crop_to_nyxus_grid(sk, n)
    return skN/np.abs(skN).sum()


def closed_form_kernel(f0, theta, n):
    """Hand-derived canonical Gabor on the Nyxus grid -- cross-check only, not the value path."""
    lam = 2*np.pi/f0
    sig = SIG2LAM*lam
    t = np.arange(n) - n//2
    X, Y = np.meshgrid(t, t)
    xte = X*np.cos(theta) + Y*np.sin(theta)
    yte = Y*np.cos(theta) - X*np.sin(theta)
    ge = np.exp(-(xte**2 + GAMMA**2*yte**2)/(2*sig*sig))
    K = ge*(np.cos(xte*f0) + 1j*np.sin(xte*f0))
    return K/np.abs(K).sum()


def parse_images():
    txt = open(os.path.join(TESTS, "test_dsb2018_data.h")).read()
    txt = txt[txt.index("dsb_data"):]
    out = []
    for m in re.finditer(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*\{([\d,\s]*)\}\s*\}", txt):
        w, h = int(m.group(1)), int(m.group(2))
        px = [int(v) for v in m.group(3).split(",") if v.strip() != ""]
        if len(px) == w*h:
            out.append(np.array(px, float).reshape(h, w))
    return out


def parse_table(name):
    """The rows of one ref_vals table in test_2d_gabor_skimage.cc, comments stripped.

    Every pinned value is read back and re-verified -- a hand-picked validation list is the
    failure mode this guards against, since it silently stops covering whatever is added later.
    """
    txt = open(os.path.join(TESTS, "test_2d_gabor_skimage.cc")).read()
    txt = re.sub(r"//[^\n]*", "", txt)                       # drop line comments (they hold digits too)
    start = txt.index(name)
    body = txt[txt.index("{", start): txt.index("};", start)]
    rows = [[float(v) for v in m.group(1).split(",") if v.strip() != ""]
            for m in re.finditer(r"\{([^{}]*)\}", body)]
    return [r for r in rows if r]


def energy(img, f0, theta, n):
    K = skimage_kernel(f0, theta, n)
    C = convolve2d(img, K, mode="full")
    off = n//2; h, w = img.shape
    return np.abs(C[off:off+h, off:off+w])   # real magnitude (no unsigned-int truncation)


def score(img, pairs, energy_of):
    """The WND-CHARM count ratio, over whatever filtering `energy_of(img, f0, theta)` supplies.

    Both the oracle path (parts B/C) and the native-filtering control (part D2) score the same
    way, so the control isolates the filtering convention and nothing else.
    """
    base = energy_of(img, F0LP, np.pi/2)
    mv, cv = base.max(), base.min()
    if mv == cv:
        return None                        # the branch where Nyxus returns NaN
    bscore = int((base > cv).sum())
    return [int((energy_of(img, f0, th)/mv > GRAYTHR).sum())/bscore for f0, th in pairs]


def feature(img, pairs, n):
    got = score(img, pairs, lambda im, f, t: energy(im, f, t, n))
    return [0.0]*len(pairs) if got is None else got


def native_energy(img, f0, theta, mode):
    """skimage's OWN filtering: untruncated kernel support and skimage's border handling.

    This is the negative control, not the value path -- it is what the feature becomes if the
    n x n crop and the zero-padded 'full' convolution are treated as implementation detail.
    """
    sigma_x = SIG2LAM*2*np.pi/f0
    re, im = gabor(img, frequency=f0/(2*np.pi), theta=theta, sigma_x=sigma_x,
                   sigma_y=sigma_x/GAMMA, offset=0, mode=mode, cval=0.0)
    return np.hypot(re, im)


def main():
    all_ok = True
    images = parse_images()

    # ---- Part A: cross-check -- the skimage kernel used below == the documented closed form ----
    print("=== A. skimage.filters.gabor_kernel (value path) vs documented closed form ===")
    seen = set()
    for _, n, pairs in CONFIGS.values():
        for f0, theta in pairs:
            if (f0, theta, n) in seen:
                continue
            seen.add((f0, theta, n))
            d = np.abs(skimage_kernel(f0, theta, n) - closed_form_kernel(f0, theta, n)).max()
            ok = d < 5e-3
            all_ok &= ok
            print(f"  {'OK ' if ok else 'FAIL'} n={n} f0={f0:.4f} theta={theta:.4f}: max|kernel diff|={d:.2e}")

    # ---- Part B: full-pipeline reproduction vs the pinned goldens, table by table ----
    for table, (recipe, n, pairs) in CONFIGS.items():
        print(f"\n=== B. {table} ({recipe}) ===")
        truth = parse_table(table)
        print(f"  ({len(images)} ROIs, {len(truth)} pinned rows, {sum(len(r) for r in truth)} pinned values)")
        if len(truth) != len(images):
            print("  FAIL: pinned row count does not match the fixture ROI count")
            all_ok = False
            continue
        maxd = 0.0
        for i, img in enumerate(images):
            got = feature(img, pairs, n)
            if len(got) != len(truth[i]):
                print(f"  FAIL: ROI{i} pins {len(truth[i])} values, the config produces {len(got)}")
                all_ok = False
                continue
            for j in range(len(got)):
                maxd = max(maxd, abs(got[j] - truth[i][j]))
        ok = maxd <= 1e-9
        all_ok &= ok
        print(f"  max |diff| over all pinned values = {maxd:.3e}  ({'OK' if ok else 'FAIL'})")

    # ---- Part C: what the count-ratio scoring can resolve ----
    # The score counts pixels over a threshold, so it only moves in steps of 1/baseline_count.
    # Printing that step is what keeps the rel=1e-3 assertion tolerance honest: it is two orders
    # of magnitude below the smallest difference a real disagreement could produce.
    print("\n=== C. resolution of the score (smallest difference one miscounted pixel makes) ===")
    for i, img in enumerate(images):
        for _, n, _ in CONFIGS.values():
            base = energy(img, F0LP, np.pi/2, n)
            bscore = int((base > base.min()).sum())
            print(f"  ROI{i} n={n}: baseline count = {bscore}, one pixel = {1.0/bscore:.3e}")

    # ---- Part D: how much of the recipe is the n x n crop? (informational, never fails) ----
    # gamma=0.1 makes sigma_y ten times sigma_x, so the analytic Gabor is far wider than Nyxus'
    # window at the low frequencies. D1 measures what the window keeps; D2 scores the feature off
    # skimage's own filtering instead, which is the reproducible form of the claim that Nyxus'
    # truncate-and-zero-pad convention is part of the recipe. Printed, not asserted: it states the
    # scope of the vetting claim, and re-measures it whenever skimage changes.
    print("\n=== D1. the n x n crop is part of the recipe, not a detail ===")
    print("  n   f0       sigma_x  sigma_y  skimage support  L1 mass inside n x n")
    for _, n, pairs in CONFIGS.values():
        for f0, theta in pairs:
            sigma_x = SIG2LAM*2*np.pi/f0
            K = gabor_kernel(frequency=f0/(2*np.pi), theta=theta, sigma_x=sigma_x,
                             sigma_y=sigma_x/GAMMA, offset=0)          # skimage's own n_stds=3
            cy, cx = K.shape[0]//2, K.shape[1]//2
            sub = K[max(0, cy - n//2):cy - n//2 + n, max(0, cx - n//2):cx - n//2 + n]
            print(f"  {n:2d}  {f0:7.4f}  {sigma_x:7.2f}  {sigma_x/GAMMA:7.2f}  {K.shape[0]:5d}x{K.shape[1]:<5d}"
                  f"      {100*np.abs(sub).sum()/np.abs(K).sum():6.2f}%")

    print("\n=== D2. the same score off skimage's own filtering (negative control) ===")
    print("  Nyxus' convention replaced by skimage.filters.gabor: untruncated kernel support and")
    print("  skimage's border handling. 'constant' is zero padding, the border Nyxus uses.")
    print("  recipe                     border    max |diff| vs pinned  saturated at 0 or >=1")
    for table, (recipe, n, pairs) in CONFIGS.items():
        truth = parse_table(table)
        for mode in ("constant", "reflect"):
            rows = [score(img, pairs, lambda im, f, t: native_energy(im, f, t, mode))
                    for img in images]
            vals = [v for r in rows if r is not None for v in r]
            diffs = [abs(rows[i][j] - truth[i][j])
                     for i in range(len(rows)) if rows[i] is not None
                     for j in range(len(rows[i]))]
            sat = sum(1 for v in vals if v == 0.0 or v >= 1.0)
            note = "  <- NOT reproducible run to run, see below" if mode == "reflect" else ""
            # every ROI degenerate would leave nothing to compare -- say so rather than raising
            shown = f"{max(diffs):20.3f}" if diffs else f"{'all baselines constant':>20s}"
            print(f"  {recipe:26s} {mode:9s} {shown}  {sat:3d}/{len(vals)}{note}")
    print("  reflect padding is not a stable measurement here: skimage.filters.gabor pads with a")
    print("  kernel that is far larger than these 9x10..17x11 ROIs, and the response then varies")
    print("  between runs of the same input (~8e-4 on values of order 0.3), which flips pixels")
    print("  across the GRAYthr cut. Only the 'constant' rows are quoted as measurements.")

    print(f"\n{'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED -- do not promote'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
