"""OFFLINE golden generator for the phantom table in tests/test_2d_intensity_histogram_analytic.h.

It covers the `_VAL` family except its percentile features, plus `IH_ROBUST_MEAN_IDX`. The `_VAL`
features carry the intensity-histogram statistics back into the intensity domain, and no external
tool reports them as histogram features: MIRP and PyRadiomics both stay in the discretised domain,
which is the Nyxus `_IDX` family.
`IH_ROBUST_MEAN_IDX` - the mean over the [P10,P90]-trimmed histogram - is a Nyxus feature with no
counterpart in either tool or in the IBSI reference set, so it has no oracle but this one. So the
oracle here is `analytic` (SPEC 4) - closed forms, written from the published definitions rather
than from intensity_histogram.cpp, and evaluated here so the goldens are reproducible instead of
merely asserted.

    python tests/vetting/oracles/gen_intensity_histogram_analytic.py     # numpy only

Two conventions live in the features covered here, each stated and computed independently:

  bin centre        MEAN, VARIANCE, MEDIAN, MODE - the statistic over the bin centre each voxel
                    falls in, c_i = lo + (i - 0.5) * binsize.
  intensity domain  MINIMUM, MAXIMUM, RANGE - the untouched voxel values.

SKEWNESS, EXCESS_KURTOSIS, ENTROPY and UNIFORMITY are invariant under the affine map from bin index
to bin centre (the first two) or depend only on the bin counts (the last two), so their `_VAL` and
`_IDX` values coincide exactly and MIRP vets both; they are not repeated here.

P10, P90, the IQR and the QCoD are percentiles of the bin centres. MIRP's intensity statistics report
those from the bin-centre image, so gen_intensity_histogram_mirp.py pins them.
"""
import json
import os
import re

import numpy as np

from ibsi_phantom import phantom_slices

NBINS = 6   # IH_PHANTOM_NBINS in the C++ tests


def discretise(values, nbins=NBINS):
    """IBSI fixed-bin-number discretisation -> (1-based bin index per voxel, lo, binsize)."""
    lo, hi = float(values.min()), float(values.max())
    binsize = (hi - lo) / nbins
    idx = np.clip(np.floor(nbins * (values - lo) / (hi - lo)).astype(int) + 1, 1, nbins)
    return idx, lo, binsize


def run():
    values = np.array([v for a, m in phantom_slices() for v in a[m > 0].tolist()], float)
    idx, lo, binsize = discretise(values)
    n = len(values)
    counts = np.array([(idx == b).sum() for b in range(1, NBINS + 1)], float)
    cum = np.cumsum(counts)
    centre = lo + (idx - 0.5) * binsize

    mean_c, median_c = float(centre.mean()), lo + (int(np.argmax(cum >= 0.5 * n)) + 0.5) * binsize
    sd_c = float(centre.std())
    # the robust window is the voxel set whose bin index lies between the 10th and 90th percentiles
    # of the bin indices, as IBSI defines the robust set
    p10_idx, p90_idx = np.percentile(idx, [10, 90])
    window = (idx >= p10_idx) & (idx <= p90_idx)
    robust = centre[window]
    return {
        # bin-centre statistics
        "IH_MEAN_VAL": mean_c,
        "IH_VARIANCE_VAL": float(centre.var()),
        "IH_MEDIAN_VAL": median_c,
        "IH_MODE_VAL": lo + (int(np.argmax(counts)) + 0.5) * binsize,
        "IH_SKEWNESS_VAL": float((((centre - mean_c) / sd_c) ** 3).mean()),
        "IH_EXCESS_KURTOSIS_VAL": float((((centre - mean_c) / sd_c) ** 4).mean() - 3.0),
        "IH_MEAN_ABSOLUTE_DEVIATION_VAL": float(np.abs(centre - mean_c).mean()),
        "IH_MEDIAN_ABSOLUTE_DEVIATION_VAL": float(np.abs(centre - median_c).mean()),
        "IH_ROBUST_MEAN_ABSOLUTE_DEVIATION_VAL": float(np.abs(robust - robust.mean()).mean()),
        "IH_ROBUST_MEAN_VAL": float(robust.mean()),
        "IH_COEFFICIENT_OF_VARIATION_VAL": sd_c / mean_c,
        # the one _IDX feature no tool reports, so it is closed-form here rather than by MIRP;
        # bin indices are 1-based, the convention the whole _IDX family is read in
        "IH_ROBUST_MEAN_IDX": float(idx[window].mean()),
        # shape of the bin-count distribution alone, so identical in either domain
        "IH_ENTROPY_VAL": float(-sum((c / n) * np.log2(c / n) for c in counts if c)),
        "IH_UNIFORMITY_VAL": float(sum((c / n) ** 2 for c in counts)),
        # intensity domain
        "IH_MINIMUM_VAL": float(values.min()),
        "IH_MAXIMUM_VAL": float(values.max()),
        "IH_RANGE_VAL": float(values.max() - values.min()),
        # the histogram's own shape
        "IH_NUM_BINS": float(NBINS),
        "IH_BIN_SIZE": binsize,
    }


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
    print("  %s: verified %d pinned goldens against this run" % (table, checked))
    if unknown:
        print("  not produced by this generator: %s" % ", ".join(sorted(unknown)))
        ok = False
    return ok


def main():
    values = run()
    print("// analytic closed forms on the IBSI digital phantom, fixed bin number, %d bins" % NBINS)
    print("// generated by tests/vetting/oracles/gen_intensity_histogram_analytic.py")
    for feature in sorted(values):
        print('    {"%s", %.17g},' % (feature, values[feature]))
    print("\n// raw:", json.dumps(values, sort_keys=True))

    # The one table this generator feeds. The other tables of that file belong to small fixtures and
    # are derived in the comments above them.
    print("\n=== re-verify every pinned golden this generator produces ===")
    here = os.path.dirname(os.path.abspath(__file__))
    tests = os.path.join(here, "..", "..")
    ok = verify_pins(os.path.join(tests, "test_2d_intensity_histogram_analytic.h"),
                     "intensity_histogram_2d_analytic_phantom_ref_vals", values)
    print("\n%s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- do not paste goldens"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
