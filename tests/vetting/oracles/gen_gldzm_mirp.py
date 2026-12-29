"""OFFLINE mirp oracle for the 2D GLDZM features, on the IBSI digital phantom, bench_square12_graded and
bench_disk15_holed.

    python tests/vetting/oracles/gen_gldzm_mirp.py           (from the repository root)
    python tests/vetting/oracles/gen_gldzm_mirp.py --check   (verify only, no paste-ready tables)

Prints the paste-ready goldens AND re-verifies every golden pinned in test_2d_gldzm_mirp.h -- the
per-slice table, the four-slice means, the negative-grey-depth table and the holed-disk table -- exiting
non-zero on any mismatch or on any pin this generator cannot produce.

Recipe `gldzm.ibsi_phantom_2d`: the four IBSI digital-phantom slices, each featurised on its own.
Each slice is its own ROI and yields its own scalar; their mean is what the IBSI "2D, averaged"
aggregation publishes. Both quantities are pinned, because a mean is weaker than the four values
behind it -- errors in two slices that cancel leave it unmoved, and on this family the disagreement
that mattered lived in one slice. mirp runs `by_slice=True` with `base_discretisation_method="none"`
(the phantom is already discrete 1..6), which is what Nyxus computes in IBSI mode.

mirp and Nyxus build the same 8-connected zones over the same distance-to-border metric, so nothing
but float summation order separates them: worst absolute residual 1.3e-15, worst relative 7.0e-16,
over the 80 comparisons. That is why the header pins at SPEC 7's "exact" tier -- an ABSOLUTE 1e-9
band -- rather than at a cross-tool relative one.

Recipe `gldzm.mirp_fbn20_negdepth`, table gldzm_2d_mirp_negdepth_ref_vals: the negative coarse grey
depth. GREYDEPTH=-20 bins the ROI into 20 PyRadiomics-style bins over its own [min, max], which is
IBSI's fixed bin number, floor(20 (x - min) / (max - min)) + 1, and exactly what mirp's
`base_discretisation_method="fixed_bin_number"`, n_bins=20, computes. So mirp discretises here
itself: nothing of Nyxus' binning is reproduced on the mirp side, and the comparison covers the
binning as well as the zones and the feature formulas. The fixture is bench_square12_graded, built
by square12_graded.py (shared with gen_ngldm_mirp.py), `by_slice=True`. 14 of its 144 pixels sit
exactly on a bin edge at 20 bins, and the 5 at 181 are the ones a division by the bin width sends
one bin low; square12_graded.py has the arithmetic. Every run also checks that test_main_nyxus.h
still builds the square from the same formula. The pins are printed at full precision, so they are
held at rel 1e-12 -- a staleness check, not a vetting band.

Recipe `gldzm.mirp_disk15_holed`, table gldzm_2d_mirp_disk15_holed_ref_vals: the distance to the ROI
border on an ROI that does not fill its bounding box. bench_disk15_holed is a disk with a hole, already
discrete at levels 1..5, so mirp runs `by_slice=True` with `base_discretisation_method="none"` and Nyxus
in IBSI mode. The square above fills its box, where the distance to the border is the distance to the
box's edge; here the nearest pixel outside the ROI is a step of the disk's edge or the hole, and for 20 of the
160 pixels it is on neither the pixel's row nor its column. The table is read from
test_2d_gldzm_common.h, so there is one copy of the disk. Pinned and checked like the negdepth table.

NOT covered here: GLDZM_GLM and GLDZM_ZDM. mirp exposes no grey-level-mean or zone-distance-mean
column -- neither is an IBSI GLDZM feature -- so those two are vetted against their closed form
(gen_texture_means_analytic.py).

Provenance: tool=mirp (version printed by this script); numpy; env=nyxus_mirp (conda);
generator=tests/vetting/oracles/gen_gldzm_mirp.py, with tests/vetting/oracles/square12_graded.py.
Run offline; CI never invokes it.
"""
import argparse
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
TEST_H = os.path.join(TESTS, "test_2d_gldzm_mirp.h")
COMMON_H = os.path.join(TESTS, "test_2d_gldzm_common.h")

RELTOL = 1e-9          # this script's own golden-vs-mirp check, not the test tier; current run: rel = 0
FULL_RELTOL = 1e-12    # the negdepth and disk pins are printed in full; a staleness check, not a band
NEGDEPTH_TABLE = "gldzm_2d_mirp_negdepth_ref_vals"
DISK_TABLE = "gldzm_2d_mirp_disk15_holed_ref_vals"

# Nyxus feature -> mirp column stem. mirp writes "zone" where Nyxus writes "zone level", and
# abbreviates emphasis as lge/hge against Nyxus' LGLZE/HGLZE, so map by meaning, not by spelling.
MIRP_COLUMN = {
    "GLDZM_SDE": "dzm_sde",              # small distance emphasis
    "GLDZM_LDE": "dzm_lde",              # large distance emphasis
    "GLDZM_LGLZE": "dzm_lgze",           # low grey level zone emphasis
    "GLDZM_HGLZE": "dzm_hgze",           # high grey level zone emphasis
    "GLDZM_SDLGLE": "dzm_sdlge",
    "GLDZM_SDHGLE": "dzm_sdhge",
    "GLDZM_LDLGLE": "dzm_ldlge",
    "GLDZM_LDHGLE": "dzm_ldhge",
    "GLDZM_GLNU": "dzm_glnu",
    "GLDZM_GLNUN": "dzm_glnu_norm",
    "GLDZM_ZDNU": "dzm_zdnu",
    "GLDZM_ZDNUN": "dzm_zdnu_norm",
    "GLDZM_ZP": "dzm_z_perc",            # zone percentage
    "GLDZM_GLV": "dzm_gl_var",
    "GLDZM_ZDV": "dzm_zd_var",
    "GLDZM_ZDE": "dzm_zd_entr",
}


def _helper(name):
    """A shared fixture module from this directory, loaded by path."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def phantom_slices():
    """The IBSI phantom, read out of tests/test_data.h by the shared helper."""
    return _helper("ibsi_phantom").phantom_slices()


SQUARE = _helper("square12_graded")


def disk15_holed():
    """-> (intensity, mask) of bench_disk15_holed, read out of test_2d_gldzm_common.h."""
    text = re.sub(r"//[^\n]*", "", open(COMMON_H, encoding="utf-8").read())
    body = text.split("gldzm_2d_disk15_holed_levels[15][15]", 1)[1].split("=", 1)[1].split(";", 1)[0]
    levels = np.array([int(v) for v in re.findall(r"\d+", body)], dtype=float).reshape(15, 15)
    return levels, (levels > 0).astype(int)


def parse_pins(txt, table):
    # the opening brace may sit on the declaration line or the next one, so match across whitespace
    m = re.search(re.escape(table) + r"\s*\{", txt)
    if not m:
        raise RuntimeError(f"table {table} not found in {os.path.basename(TEST_H)}")
    body = txt[m.end():].split("};", 1)[0]
    body = re.sub(r"//[^\n]*", "", body)          # a commented-out golden is not a pin
    return {n: float(v) for n, v in
            re.findall(r'\{\s*"([A-Za-z0-9_]+)"\s*,\s*([-0-9.eE+]+)\s*\}', body)}


def undiscretised(intensity, mask):
    """-> {feature: (value, mirp column)} of one 2D ROI whose intensities are its grey levels."""
    res = mirp.extract_features(image=np.asarray(intensity, dtype=float)[None, :, :],
                                mask=(np.asarray(mask) > 0).astype(int)[None, :, :], by_slice=True,
                                base_discretisation_method="none")
    df = res[0] if isinstance(res, list) else res
    out = {}
    for feature, stem in MIRP_COLUMN.items():
        col = stem + "_2d"
        if col not in df.columns:
            raise RuntimeError(f"mirp produced no column for {feature} ({stem})")
        out[feature] = (float(df.iloc[0][col]), col)
    return out


def run():
    """-> {feature: [value per phantom slice, in z order]}."""
    slices = [undiscretised(intensity, mask) for intensity, mask in phantom_slices()]
    return {k: [s[k][0] for s in slices] for k in MIRP_COLUMN}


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


def verify_full(table, pins, got):
    """-> (verified, failed, unproducible) for a table pinned in full: scope and values both."""
    print("")
    print(f"# verifying {len(pins)} goldens pinned in {table} against this run, at rel<={FULL_RELTOL:g}")
    nok = nfail = nmiss = 0
    for name in sorted(set(pins) - set(got)):
        print(f"  MISSING {name}: pinned {pins[name]!r} but is outside this table's scope")
        nmiss += 1
    for name in sorted(set(got) - set(pins)):
        print(f"  FAIL {name}: mirp computes it in this table's scope and the header does not pin it")
        nfail += 1
    for name in sorted(set(pins) & set(got)):
        have, want = got[name][0], pins[name]
        rel = abs(want - have) / max(abs(have), 1e-300)
        if rel <= FULL_RELTOL:
            print(f"  OK   {name}: mirp={have!r} pinned={want!r} rel={rel:.3g}")
            nok += 1
        else:
            print(f"  FAIL {name}: mirp={have!r} pinned={want!r} rel={rel:.3g}")
            nfail += 1
    return nok, nfail, nmiss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="verify the pins without printing the paste-ready tables")
    args = ap.parse_args()

    try:
        version = metadata.version("mirp")       # mirp exposes no __version__
    except metadata.PackageNotFoundError:
        version = "unknown"

    slices = run()
    means = {k: float(np.mean(v)) for k, v in slices.items()}
    by_slice = {f"{k}_z{z + 1}": v for k, vs in slices.items() for z, v in enumerate(vs)}
    full = {
        NEGDEPTH_TABLE: ("bench_square12_graded, fixed_bin_number n=20", SQUARE.mirp_fbn("gldzm", MIRP_COLUMN)),
        DISK_TABLE: ("bench_disk15_holed, no discretisation", undiscretised(*disk15_holed())),
    }

    print(f"# mirp {version}, numpy {np.__version__}, "
          f"recipes gldzm.ibsi_phantom_2d, gldzm.mirp_fbn20_negdepth and gldzm.mirp_disk15_holed")
    if not args.check:
        print("# paste-ready goldens (mean over the four IBSI phantom slices)")
        for name in sorted(means):
            print(f'\t{{"{name}", {means[name]!r}}},')
        print("# paste-ready per-slice goldens")
        for name in sorted(by_slice):
            print(f'\t{{"{name}", {by_slice[name]!r}}},')
        for table, (what, got) in full.items():
            print("")
            print(f"# paste-ready {table} ({what})")
            print(f"static const ref_vals_map<double> {table}{{")
            items = list(got.items())
            for i, (name, (v, col)) in enumerate(items):
                sep = "," if i < len(items) - 1 else ""
                print(f'\t\t{{ "{name}",\t{v!r} }}{sep}\t\t// {col}')
            print("};")

    if not os.path.exists(TEST_H):
        print("")
        print(f"{os.path.basename(TEST_H)} does not exist yet - nothing to verify")
        return 0

    # Both tables the header pins, not just the means: a per-slice golden nothing re-derives is
    # exactly the kind of pin that stops being checked the moment it is written.
    text = open(TEST_H, encoding="utf-8", errors="replace").read()
    nok, nfail, nmiss = verify(parse_pins(text, "gldzm_2d_mirp_ref_vals"), means, "mean")
    a, b, c = verify(parse_pins(text, "gldzm_2d_mirp_slice_ref_vals"), by_slice, "per-slice")
    nok, nfail, nmiss = nok + a, nfail + b, nmiss + c

    SQUARE.check_square_in_header()
    print("")
    print("# test_main_nyxus.h builds bench_square12_graded from the same formula")
    for table, (_, got) in full.items():
        a, b, c = verify_full(table, parse_pins(text, table), got)
        nok, nfail, nmiss = nok + a, nfail + b, nmiss + c

    print("")
    print(f"{nok} verified, {nfail} failed, {nmiss} unproducible")
    if nfail or nmiss:
        print("SOME CHECKS FAILED -- do not promote")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
