"""OFFLINE mirp oracle for the 2D NGTDM features, on the IBSI digital phantom.

    python tests/vetting/oracles/gen_ngtdm_mirp.py        (from the repository root)

Prints the paste-ready goldens AND re-verifies every golden pinned in test_2d_ngtdm_mirp.h -- both
the per-slice table and the four-slice means -- exiting non-zero on any mismatch, on any pin this
generator cannot produce, or on any feature it produces that the header pins nothing for.

Recipe `ngtdm.ibsi_phantom_2d`: the four IBSI digital-phantom slices, each featurised on its own.
Each slice is its own ROI and yields its own scalar; their mean is what the IBSI "2D, averaged"
aggregation publishes. Both quantities are pinned, because a mean is weaker than the four values
behind it. mirp runs `by_slice=True` with `base_discretisation_method="none"` (the phantom is already
discrete 1..6), which is what Nyxus computes in IBSI mode.

mirp and Nyxus discretise the phantom the same way and walk the same d=1 8-neighbourhood, so nothing
but floating-point summation order separates them: worst absolute residual 3.6e-15, worst relative
3.2e-16, over the 25 comparisons the five features make. That is why the header pins them at SPEC 7's
"exact" tier -- an ABSOLUTE 1e-9 band -- rather than at a cross-tool relative one. PyRadiomics 3.0.1
was run on the same fixture and agrees with mirp to 1.6e-16; that run is recorded in the audit report
rather than pinned, since a second table identical to this one would be redundancy and not coverage.

NGTDM takes no distance parameter on either side: the neighbourhood is the d=1 8-neighbourhood the
IBSI definition fixes, which is why a pixel distance in the Nyxus settings would change nothing.

Recipe `ngtdm.mirp_edges` (`ngtdm_2d_mirp_edges_ref_vals`, in the same header): the ROIs of
bench_ngtdm2d_edge_rois, read out of tests/test_2d_ngtdm_common.h by ngtdm_edge_rois.py. Each runs
twice: at its own levels with no discretisation (pinned), and raised by 9 under fixed_bin_number with
one bin per level from the ROI's lowest. The two must agree, which is what lets one pin stand for
Nyxus at both offsets.

Provenance: tool=mirp (version printed by this script); numpy; env=nyxus_mirp (conda);
generator=tests/vetting/oracles/gen_ngtdm_mirp.py. Run offline; CI never invokes it.
"""
import importlib.util
import logging
import os
import re
from importlib import metadata

import numpy as np

logging.disable(logging.INFO)          # mirp logs at INFO onto stdout, into the golden table

import mirp

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
TEST_H = os.path.join(TESTS, "test_2d_ngtdm_mirp.h")

RELTOL = 1e-9          # the pins are mirp's own digits, so they must round-trip exactly

# Nyxus feature -> mirp column stem. mirp abbreviates the family as "ngt" and spells the five
# features out in full, so this map is one-to-one and unusually boring -- unlike GLSZM/NGLDM, where
# the abbreviations diverge.
MIRP_COLUMN = {
    "NGTDM_COARSENESS": "ngt_coarseness",
    "NGTDM_CONTRAST": "ngt_contrast",
    "NGTDM_BUSYNESS": "ngt_busyness",
    "NGTDM_COMPLEXITY": "ngt_complexity",
    "NGTDM_STRENGTH": "ngt_strength",
}


def phantom_slices():
    """The IBSI phantom, read out of tests/test_data.h by the shared helper."""
    spec = importlib.util.spec_from_file_location(
        "ibsi_phantom", os.path.join(HERE, "ibsi_phantom.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.phantom_slices()


def _entries(body):
    """Yields (name, value) for every {"NAME", value} pair in a table body."""
    return re.findall(r'\{\s*"(\w+)"\s*,\s*([-0-9.eE+]+)\s*\}', body)


def parse_pins(txt, table):
    """The header's own table. Parsed out of the header rather than kept as a copy here: a
    validation list living in the generator only ever compares this script against itself."""
    m = re.search(re.escape(table) + r"\s*\{", txt)
    if not m:
        raise RuntimeError(f"table {table} not found in {os.path.basename(TEST_H)}")
    body = txt[m.end():].split("\n};", 1)[0]
    body = re.sub(r"//[^\n]*", "", body)          # a commented-out golden is not a pin
    return {n: float(v) for n, v in _entries(body)}


def run():
    """-> {feature: [value per phantom slice, in z order]}."""
    per_slice = {k: [] for k in MIRP_COLUMN}
    for intensity, mask in phantom_slices():
        image = np.asarray(intensity, dtype=float)[None, :, :]
        roi = (np.asarray(mask) > 0).astype(int)[None, :, :]
        res = mirp.extract_features(image=image, mask=roi, by_slice=True,
                                    base_discretisation_method="none")
        df = res[0] if isinstance(res, list) else res
        for feature, stem in MIRP_COLUMN.items():
            col = [c for c in df.columns if c == stem + "_2d"]
            if not col:
                raise RuntimeError(f"mirp produced no column for {feature} ({stem})")
            per_slice[feature].append(float(df.iloc[0][col[0]]))
    return per_slice


def verify(pins, got, label):
    """Compares one pinned table against this run. -> (verified, failed, unproducible)."""
    print("")
    print(f"# verifying {len(pins)} pinned {label} goldens against this run")
    nok = nfail = nmiss = 0
    for name in sorted(pins):
        want = pins[name]
        if name not in got:
            print(f"  MISSING {name}: pinned {want!r} but mirp produces no such value")
            nmiss += 1
            continue
        have = got[name]
        rel = abs(have - want) / max(abs(want), 1e-12)
        if rel <= RELTOL:
            print(f"  OK   {name}: mirp={have!r} pinned={want!r} rel={rel:.3g}")
            nok += 1
        else:
            print(f"  FAIL {name}: mirp={have!r} pinned={want!r} rel={rel:.3g}")
            nfail += 1
    return nok, nfail, nmiss


EDGES_TABLE = "ngtdm_2d_mirp_edges_ref_vals"
EDGE_ROIS = ("shape_isolated", "constant", "single_active_level", "equal_weighted_levels")
EDGE_ABSTOL = 1e-12     # several values are exactly 0 or 10^6, so the band is absolute (floored at 1)


def mirp_2d(image, mask, **discretisation):
    """-> {nyxus feature: value} for one (1, h, w) ROI, by_slice=True."""
    res = mirp.extract_features(image=image.astype(float), mask=mask.astype(int), by_slice=True,
                                base_feature_families="ngtdm", **discretisation)
    df = res[0] if isinstance(res, list) else res
    out = {}
    for feature, stem in MIRP_COLUMN.items():
        col = [c for c in df.columns if c.startswith(stem + "_2d")]
        if len(col) != 1:
            raise RuntimeError(f"mirp produced {col} for {feature} ({stem})")
        out[feature] = float(df.iloc[0][col[0]])
    return out


def edges_run():
    """Recipe ngtdm.mirp_edges: every ROI of bench_ngtdm2d_edge_rois at its own levels with no
    discretisation, and raised by 9 under fixed_bin_number with one bin per level from the ROI's
    lowest. The two number the levels alike, so they must agree; the first is pinned.
    -> ({"<feature>__<roi>": value}, failure count)."""
    spec = importlib.util.spec_from_file_location("ngtdm_edge_rois", os.path.join(HERE, "ngtdm_edge_rois.py"))
    edges = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(edges)

    got, bad = {}, 0
    print("")
    print("# recipe ngtdm.mirp_edges (bench_ngtdm2d_edge_rois)")
    for roi in EDGE_ROIS:
        image, mask = edges.roi_2d(roi)
        none = mirp_2d(image, mask, base_discretisation_method="none")
        image9, mask9 = edges.roi_2d(roi, 9)
        n = edges.level_span(image9, mask9)
        fbn = mirp_2d(image9, mask9, base_discretisation_method="fixed_bin_number",
                      base_discretisation_n_bins=n)
        worst = max(abs(none[k] - fbn[k]) / max(1.0, abs(none[k])) for k in MIRP_COLUMN)
        print(f"  {roi}: {int(mask.sum())} pixels, levels {sorted(set(image[mask > 0].tolist()))}; "
              f"none vs +9 fixed_bin_number n={n}: worst {worst:.3g}")
        if worst > EDGE_ABSTOL:
            print(f"  FAIL {roi}: raising the levels by 9 moves mirp's values under fixed_bin_number")
            bad += 1
        for k in MIRP_COLUMN:
            got[f"{k}__{roi}"] = none[k]
    return got, bad


def verify_edges(pins, got):
    """Every pin against this run, and every value of this run against a pin. -> failures."""
    print("")
    print(f"# verifying the {len(pins)} pins of {EDGES_TABLE} against this run")
    bad = 0
    for name in sorted(set(pins) | set(got)):
        if name not in got or name not in pins:
            print(f"  FAIL {name}: {'pinned but not produced' if name in pins else 'produced but not pinned'}")
            bad += 1
            continue
        d = abs(pins[name] - got[name]) / max(1.0, abs(pins[name]))
        print(f"  {'OK  ' if d <= EDGE_ABSTOL else 'FAIL'} {name}: mirp={got[name]!r} pinned={pins[name]!r}")
        bad += d > EDGE_ABSTOL
    return bad


def main():
    try:
        version = metadata.version("mirp")       # mirp exposes no __version__
    except metadata.PackageNotFoundError:
        version = "unknown"

    slices = run()
    means = {k: float(np.mean(v)) for k, v in slices.items()}
    by_slice = {f"{k}_z{z + 1}": v for k, vs in slices.items() for z, v in enumerate(vs)}

    print(f"# mirp {version}, numpy {np.__version__}, recipe ngtdm.ibsi_phantom_2d")
    print("# paste-ready goldens (mean over the four IBSI phantom slices)")
    for name in sorted(means):
        print(f'\t{{"{name}", {means[name]!r}}},')
    print("# paste-ready per-slice goldens")
    for name in sorted(by_slice):
        print(f'\t{{"{name}", {by_slice[name]!r}}},')

    if not os.path.exists(TEST_H):
        print("")
        print(f"{os.path.basename(TEST_H)} does not exist yet - nothing to verify")
        return 0

    # Both tables the header pins, not just the means: a per-slice golden nothing re-derives is
    # exactly the kind of pin that stops being checked the moment it is written.
    text = open(TEST_H, encoding="utf-8", errors="replace").read()
    mean_pins = parse_pins(text, "ngtdm_2d_mirp_ref_vals")
    slice_pins = parse_pins(text, "ngtdm_2d_mirp_slice_ref_vals")
    nok, nfail, nmiss = verify(mean_pins, means, "mean")
    a, b, c = verify(slice_pins, by_slice, "per-slice")
    nok, nfail, nmiss = nok + a, nfail + b, nmiss + c

    # the reverse gap: a value this oracle produces that the header pins nothing for. Without it a
    # header that quietly loses a row still reports all-clear.
    missing = [k for k in means if k not in mean_pins] + \
              [k for k in by_slice if k not in slice_pins]
    for gap in sorted(missing):
        print(f"  UNPINNED {gap}: mirp produces it but the header pins nothing")

    edge_got, edge_bad = edges_run()
    print("# paste-ready goldens: " + EDGES_TABLE)
    for name in sorted(edge_got):
        print(f'\t{{"{name}", {edge_got[name]!r}}},')
    edge_bad += verify_edges(parse_pins(text, EDGES_TABLE), edge_got)

    print("")
    print(f"{nok} verified, {nfail} failed, {nmiss} unproducible, {len(missing)} unpinned; "
          f"{edge_bad} edge-recipe failures")
    if nfail or nmiss or missing or edge_bad:
        print("SOME CHECKS FAILED -- do not promote")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
