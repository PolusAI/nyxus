"""OFFLINE golden generator for tests/test_2d_intensity_histogram_mirp.h (SPEC 6.4).

Runs MIRP's intensity-histogram family on the IBSI digital phantom and prints the golden table to
paste into the oracle test. Run offline; CI never invokes it - the reference tool is not a runtime
dependency.

    conda create -n nyxus_mirp -c conda-forge python=3.11 mirp numpy
    python tests/vetting/oracles/gen_intensity_histogram_mirp.py

Provenance to record at the pinned goldens: tool=mirp, version (printed by this script),
config=ih.ibsi_fbn (fixed bin number, 6 bins, IBSI mode), fixture=the IBSI phantom as
tests/test_data.h stores it, read through ibsi_phantom.py so there is one copy of the pixels.

MIRP's intensity histogram works entirely in the discretised domain, so its features correspond to
the Nyxus `_IDX` family - the statistics over bin indices. A `_VAL` feature is the same statistic over
the bin centres, X_min + (i - 0.5) w, which MIRP's intensity statistics report when they are given the
image of those centres. CENTRE_FEATURES, the percentile-based `_VAL` features, are pinned that way on
every fixture but the gradient rows; the rest of the `_VAL` family is vetted analytically, see
gen_intensity_histogram_analytic.py. The bin-centre image is binned here, by discretise(), and
run_centres() requires its P10, P90, IQR and RMAD to be the centre map of the ones MIRP's own binning
gives.

More fixtures are pinned beside the phantom:

- bench_square12_graded (square12_graded.py) at 20 bins, where 14 pixels sit exactly on a bin edge.
  IBSI's fixed bin number puts each in the bin above its edge; a division by the bin width sends the
  5 at 181 one bin low.
- three one-row ROIs whose histograms decrease, increase and stay flat (IH_GRADIENT_FIXTURES, the
  same values as the ih_gradient_* arrays of test_2d_intensity_histogram_common.h). A histogram that
  never rises has a maximum gradient of 0 or below.
- two mirror-image one-row ROIs with an outlying tail (IH_TAIL_FIXTURES), where the 10th or the 90th
  percentile falls between two occupied bins, and a third ROI where both quartiles do.
"""
import json
import logging
import os
import re
from importlib import metadata

import numpy as np

# MIRP narrates at INFO into the same stream as the golden table, and configures its own logger
# during the run, so the level has to be suppressed globally rather than set on a logger
logging.disable(logging.INFO)
import mirp   # noqa: E402

from gen_intensity_histogram_analytic import discretise   # noqa: E402
from ibsi_phantom import phantom_slices   # noqa: E402
import square12_graded   # noqa: E402

NBINS = 6   # IH_PHANTOM_NBINS in the C++ tests

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "..", "..")
COMMON_H = os.path.join(TESTS, "test_2d_intensity_histogram_common.h")
MIRP_H = os.path.join(TESTS, "test_2d_intensity_histogram_mirp.h")

# one-row ROIs: name -> (C++ array in COMMON_H, intensities, bins)
IH_GRADIENT_FIXTURES = {
    "decreasing": ("ih_gradient_decreasing_values", [1, 1, 1, 1, 2, 2, 3], 3),
    "increasing": ("ih_gradient_increasing_values", [1, 2, 2, 3, 3, 3, 3], 3),
    "flat":       ("ih_gradient_flat_values", [1, 2], 2),
}
# the same for the percentile ROIs; the tails' values repeat, so they are given as counts per intensity
IH_TAIL_FIXTURES = {
    "low_tail":  ("ih_low_tail_values", [10] * 3 + [14] * 10 + [17] * 17, 7),
    "high_tail": ("ih_high_tail_values", [10] * 17 + [12] * 10 + [17] * 3, 7),
    "split_quartiles": ("ih_split_quartiles_values", [10, 10, 12, 13, 13, 14, 17, 17], 7),
}
TAIL_FEATURES = ("IH_P10_IDX", "IH_P90_IDX", "IH_INTERQUANTILE_RANGE_IDX",
                 "IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX", "IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX")
GRADIENT_FEATURES = ("IH_MAX_GRADIENT", "IH_MAX_GRADIENT_IDX", "IH_MIN_GRADIENT", "IH_MIN_GRADIENT_IDX")

# MIRP column (before the discretisation suffix) -> the Nyxus feature it covers
MIRP_TO_NYXUS = {
    "ih_mean":        "IH_MEAN_IDX",
    "ih_var":         "IH_VARIANCE_IDX",
    "ih_skew":        "IH_SKEWNESS_IDX",
    "ih_kurt":        "IH_EXCESS_KURTOSIS_IDX",
    "ih_median":      "IH_MEDIAN_IDX",
    "ih_min":         "IH_MINIMUM_IDX",
    "ih_p10":         "IH_P10_IDX",
    "ih_p90":         "IH_P90_IDX",
    "ih_max":         "IH_MAXIMUM_IDX",
    "ih_mode":        "IH_MODE_IDX",
    "ih_iqr":         "IH_INTERQUANTILE_RANGE_IDX",
    "ih_range":       "IH_RANGE_IDX",
    "ih_mad":         "IH_MEAN_ABSOLUTE_DEVIATION_IDX",
    "ih_rmad":        "IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_IDX",
    "ih_medad":       "IH_MEDIAN_ABSOLUTE_DEVIATION_IDX",
    "ih_cov":         "IH_COEFFICIENT_OF_VARIATION_IDX",
    "ih_qcod":        "IH_QUANTILE_COEFFICIENT_OF_DISPERSION_IDX",
    "ih_entropy":     "IH_ENTROPY_IDX",
    "ih_uniformity":  "IH_UNIFORMITY_IDX",
    "ih_max_grad":    "IH_MAX_GRADIENT",
    "ih_max_grad_g":  "IH_MAX_GRADIENT_IDX",
    "ih_min_grad":    "IH_MIN_GRADIENT",
    "ih_min_grad_g":  "IH_MIN_GRADIENT_IDX",
}

SUFFIX = "_fbn_n%d" % NBINS

# MIRP intensity statistic, taken over the bin-centre image -> the Nyxus feature it covers
CENTRE_FEATURES = {
    "stat_p10":  "IH_P10_VAL",
    "stat_p90":  "IH_P90_VAL",
    "stat_iqr":  "IH_INTERQUANTILE_RANGE_VAL",
    "stat_qcod": "IH_QUANTILE_COEFFICIENT_OF_DISPERSION_VAL",
    "stat_rmad": "IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL",
}


def run():
    slices = phantom_slices()
    volume = np.stack([a for a, _ in slices]).astype(float)
    mask = np.stack([m for _, m in slices])
    # by_slice=False: the Nyxus IH test builds one ROI out of all 4 slices, and the histogram is
    # over that whole voxel set
    res = mirp.extract_features(image=volume, mask=mask, by_slice=False,
                                base_discretisation_method="fixed_bin_number",
                                base_discretisation_n_bins=NBINS)
    df = res[0] if isinstance(res, list) else res
    return {c: float(df.iloc[0][c]) for c in df.columns if c.endswith(SUFFIX)}


def run_square12():
    """-> {Nyxus feature: value} of MIRP's intensity histogram on bench_square12_graded, 20 bins."""
    square12_graded.check_square_in_header()
    mapping = {nyx: column for column, nyx in MIRP_TO_NYXUS.items()}
    return {nyx: v for nyx, (v, _) in square12_graded.mirp_fbn("intensity_histogram", mapping).items()}


def run_centres(image, mask, by_slice, nbins, idx_values):
    """-> {Nyxus _VAL feature: value} of MIRP's intensity statistics on the bin-centre image.

    `idx_values` is MIRP's intensity histogram of the original image. Its percentiles, interquartile
    range and robust deviation carried through the centre map have to be the ones computed here, or
    discretise() and MIRP do not put the pixels in the same bins. All four are compared because a pixel
    one bin off can leave some of them unchanged: on square12 only the last two depend on the pixels
    that lie on a bin edge.
    """
    roi = mask > 0
    idx, lo, width = discretise(image[roi], nbins)
    centres = np.full(image.shape, lo, dtype=float)
    centres[roi] = lo + (idx - 0.5) * width
    res = mirp.extract_features(image=centres, mask=mask, by_slice=by_slice,
                                base_feature_families="statistics")
    row = (res[0] if isinstance(res, list) else res).iloc[0]
    out = {nyx: float(row[column]) for column, nyx in CENTRE_FEATURES.items()}
    for stat, offset in (("P10", lo - 0.5 * width), ("P90", lo - 0.5 * width),
                         ("INTERQUANTILE_RANGE", 0), ("ROBUST_MEAN_ABSOLUTE_DEVIATION", 0)):
        mapped = offset + idx_values["IH_%s_IDX" % stat] * width
        if abs(mapped - out["IH_%s_VAL" % stat]) > 1e-9 * abs(mapped):
            raise RuntimeError("%s: MIRP's own binning gives %r, discretise() %r"
                               % (stat, mapped, out["IH_%s_VAL" % stat]))
    return out


def check_row_fixtures_in_header():
    """The C++ arrays must hold the intensities MIRP is fed here."""
    src = open(COMMON_H, encoding="utf-8").read()
    for array, values, _ in (*IH_GRADIENT_FIXTURES.values(), *IH_TAIL_FIXTURES.values()):
        m = re.search(re.escape(array) + r"\s*\[\]\s*=\s*\{([^}]*)\}", src)
        if not m:
            raise RuntimeError("no %s in %s" % (array, COMMON_H))
        if [int(v) for v in m.group(1).split(",") if v.strip()] != values:
            raise RuntimeError("%s no longer holds %s" % (array, values))


def run_row(values, nbins, features):
    """-> {Nyxus feature: value} of MIRP's `features` on a one-row ROI of `values`."""
    img = np.array([[values]], dtype=float)
    res = mirp.extract_features(image=img, mask=np.ones_like(img, dtype=bool), by_slice=False,
                                base_discretisation_method="fixed_bin_number",
                                base_discretisation_n_bins=nbins)
    row = (res[0] if isinstance(res, list) else res).iloc[0]
    return {MIRP_TO_NYXUS[c]: float(row[c + "_fbn_n%d" % nbins])
            for c in MIRP_TO_NYXUS if MIRP_TO_NYXUS[c] in features}


def run_tail(values, nbins):
    """-> {Nyxus feature: value} of the percentile features, _IDX and _VAL, on a one-row ROI."""
    img = np.array([[values]], dtype=float)
    idx_values = run_row(values, nbins, TAIL_FEATURES)
    return {**idx_values, **run_centres(img, np.ones_like(img, dtype=bool), False, nbins, idx_values)}


def print_table(name, values):
    print("static const ref_vals_map<double> %s" % name)
    print("{")
    for feature in sorted(values):
        print('    {"%s", %.17g},' % (feature, values[feature]))
    print("};")


def verify_pins(header, table, computed, tol=1e-9):
    """Compare EVERY golden pinned in `table` against this run.

    Checking a hand-picked subset is the failure mode this exists to avoid: it silently stops
    covering whatever is added to the table later. Anything the generator cannot produce is
    reported rather than skipped quietly.
    """
    text = re.sub(r"//[^\n]*", "", open(header, encoding="utf-8").read())
    body = text.split(table, 1)[1].split("{", 1)[1].split("};", 1)[0]
    ok, checked, unknown = True, 0, []
    for name, pinned in re.findall(r'\{\s*"(\w+)"\s*,\s*([-0-9.e+]+)\s*\}', body):
        if name not in computed:
            unknown.append(name)
            continue
        got, want = computed[name], float(pinned)
        if abs(got - want) > tol * max(1.0, abs(want), abs(got)):
            print("  FAIL %s: oracle=%r pinned=%s" % (name, got, pinned))
            ok = False
        checked += 1
    print("  verified %d pinned goldens against this run" % checked)
    if unknown:
        print("  not produced by this generator: %s" % ", ".join(sorted(unknown)))
        ok = False
    unpinned = sorted(set(computed) - set(re.findall(r'\{\s*"(\w+)"', body)))
    if unpinned:
        print("  FAIL not pinned in %s: %s" % (table, ", ".join(unpinned)))
        ok = False
    return ok


def main():
    values = run()
    print("// mirp %s, recipe ih.ibsi_fbn (fixed bin number, %d bins), IBSI digital phantom"
          % (metadata.version("mirp"), NBINS))
    print("// generated by tests/vetting/oracles/gen_intensity_histogram_mirp.py")
    nyxus = {}
    for column in sorted(MIRP_TO_NYXUS):
        key = column + SUFFIX
        if key not in values:
            print("// MISSING from this mirp build: %s" % key)
            continue
        nyxus[MIRP_TO_NYXUS[column]] = values[key]
        print('    {"%s", %.17g},   // %s' % (MIRP_TO_NYXUS[column], values[key], column))
    print("\n// raw:", json.dumps(values, sort_keys=True))

    print("\n=== re-verify every pinned golden in test_2d_intensity_histogram_mirp.h ===")
    ok = verify_pins(MIRP_H, "intensity_histogram_2d_mirp_ref_vals", nyxus)

    print("\n=== bench_square12_graded, fixed bin number, %d bins ===" % square12_graded.NBINS)
    square = run_square12()
    print_table("intensity_histogram_2d_mirp_square12_ref_vals", square)
    ok = verify_pins(MIRP_H, "intensity_histogram_2d_mirp_square12_ref_vals", square) and ok

    slices = phantom_slices()
    img, msk = square12_graded.square12_graded()
    for name, centres in (
            ("phantom", run_centres(np.stack([a for a, _ in slices]).astype(float),
                                    np.stack([m for _, m in slices]), False, NBINS, nyxus)),
            ("square12", run_centres(img[np.newaxis], msk[np.newaxis], True, square12_graded.NBINS, square))):
        print("\n=== bin centres of the %s ===" % name)
        table = "intensity_histogram_2d_mirp_centres_%s_ref_vals" % name
        print_table(table, centres)
        ok = verify_pins(MIRP_H, table, centres) and ok

    check_row_fixtures_in_header()
    for name, (_, values, nbins) in IH_GRADIENT_FIXTURES.items():
        print("\n=== %s histogram %s, %d bins ===" % (name, values, nbins))
        table = "intensity_histogram_2d_mirp_gradient_%s_ref_vals" % name
        grads = run_row(values, nbins, GRADIENT_FEATURES)
        print_table(table, grads)
        ok = verify_pins(MIRP_H, table, grads) and ok
    for name, (_, values, nbins) in IH_TAIL_FIXTURES.items():
        print("\n=== %s, %d pixels, %d bins ===" % (name, len(values), nbins))
        table = "intensity_histogram_2d_mirp_%s_ref_vals" % name
        tail = run_tail(values, nbins)
        print_table(table, tail)
        ok = verify_pins(MIRP_H, table, tail) and ok

    print("\n%s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- do not paste goldens"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
