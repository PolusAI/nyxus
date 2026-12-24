"""Scan the 3D GLCM tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_glcm3d_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree. `--check` runs the acceptance checks against `oracle_coverage.csv`. The coverage rule and the
checks live in scanlib.py; `report_features.py` joins the scan into `report_output.csv`. This file is
the family's declaration, plus the one reading rule that is its own (chained_helper_hits below).
"""
import os
import re
import sys

import scanlib

VOLMIN_TEST = os.path.join("python", "test_3d_glcm_pyradiomics.py")
ANALYTIC_TEST = os.path.join("python", "test_3d_glcm_analytic.py")

SOURCES = [
    "test_3d_glcm_pyradiomics.h",
    "test_3d_glcm_mirp.h",
    "test_3d_glcm_regression.h",
    "test_3d_glcm_analytic.h",
    "test_3d_glcm_mechanics.h",
    "test_3d_glcm_invariant.h",
    os.path.join("python", "test_nyxus.py"),
    VOLMIN_TEST,
    ANALYTIC_TEST,
]

ORACLE_SUFFIX = {"pyradiomics": "pyradiomics", "mirp": "mirp", "analytic": "analytic"}


def chained_helper_hits(feat_re):
    """-> {test function: features} in ANALYTIC_TEST, read through helpers that call helpers.

    Its two cases assert through `_assert_matches_definition()`, which compares against the dict
    `_reference()` returns, and only `_reference()` names the features. scanlib credits a case with
    the features of the helpers it calls directly; this follows the calls from helper to helper,
    so the case is credited with what the chain it runs compares.
    """
    with open(os.path.join(scanlib.TESTS, ANALYTIC_TEST), encoding="utf-8", errors="replace") as fh:
        text = scanlib.strip_comments(fh.read())
    starts = [m.start() for m in scanlib.TOPLEVEL_DEF.finditer(text)] + [len(text)]
    blocks = {re.match(r"def\s+(\w+)", text[a:]).group(1): text[a:b]
              for a, b in zip(starts, starts[1:])}

    def reach(name, seen):
        feats = set(feat_re.findall(blocks[name])) if name.startswith("_") else set()
        for callee in blocks:
            if (callee.startswith("_") and callee not in seen
                    and re.search(r"\b" + re.escape(callee) + r"\s*\(", blocks[name])):
                feats |= reach(callee, seen | {callee})
        return feats

    return {name: reach(name, {name}) for name, block in blocks.items()
            if name.startswith("test_") and scanlib.ASSERTION.search(block)}


MIRP_TEST = "test_3d_glcm_mirp.h"
# {golden table: the case that hands it to the asserting helper}
MIRP_TABLES = {
    "glcm_3d_mirp_one_plane_ref_vals": "test_3d_glcm_one_plane_ave_mirp",
    "glcm_3d_mirp_three_plane_ref_vals": "test_3d_glcm_three_plane_ave_mirp",
}


def passed_table_hits(feat_re):
    """-> {test function: features} in MIRP_TEST, read through the golden table each case passes.

    Its two cases call `assert_3d_glcm_ave_mirp(table, depth)`, which loops the table it is handed, so
    no feature is spelled on an assertion line. A case is credited with a table's keys only when its
    own body names that table.
    """
    with open(os.path.join(scanlib.TESTS, MIRP_TEST), encoding="utf-8", errors="replace") as fh:
        text = scanlib.strip_comments(fh.read())
    hits = {}
    for table, fn in MIRP_TABLES.items():
        body = text.split(table, 1)[1].split("{", 1)[1].split("};", 1)[0]
        case = re.search(r"void\s+" + fn + r"\s*\(\s*\)\s*\{(.*?)\n\}", text, re.S)
        if case and table in case.group(1):
            hits[fn] = set(feat_re.findall(body))
    return hits


def collect(fam, feat_re):
    """-> the five coverage maps: scanlib's, with the chained-helper credit of ANALYTIC_TEST and the
    passed-table credit of MIRP_TEST added."""
    # the featureset loop credits every feature of the family, so collect() needs the names, as
    # coverage() passes them when no override is declared
    names = {r["feature"] for r in scanlib.registry_rows(fam)}
    asserted, oracles, regression, other, where = scanlib.collect(fam, feat_re, names)
    for fn, feats in passed_table_hits(feat_re).items():
        where[fn] = MIRP_TEST
        for feat in feats:
            asserted.setdefault(feat, set()).add(fn)
            oracles.setdefault(feat, set()).add("mirp")
    for fn, feats in chained_helper_hits(feat_re).items():
        where[fn] = os.path.basename(ANALYTIC_TEST)
        token = ORACLE_SUFFIX.get(fn.rsplit("_", 1)[-1])
        for feat in feats:
            if token:
                asserted.setdefault(feat, set()).add(fn)
                oracles.setdefault(feat, set()).add(token)
            else:
                other.setdefault(feat, set()).add(fn)
    return asserted, oracles, regression, other, where


FAMILY = scanlib.Family(
    dim="3D", family="glcm",
    sources=SOURCES,
    oracle_suffix=ORACLE_SUFFIX,
    # the volmin case asserts the keys of its dict through a shared helper, so the table is credited
    # to the case that loops it; the family's C++ tables need no owner
    table_owner={"GLCM_3D_VOLMIN_PYRADIOMICS": "test_3d_glcm_volmin_pyradiomics"},
    table_dialect="python",
    enum_dim_prefix=True,
    # the _AVE test aliases the enum (`using F = Nyxus::Feature3D;`), so cover `F::` too
    enum_alias="GLCM",
    other_note="asserted",
    scan_helpers=True, loop_tables=True,
    # the in-memory against out-of-core invariant cases range-loop the calculator's own featureset
    featureset_loop=re.compile(r"for\s*\(\s*auto\s+\w+\s*:\s*D3_GLCM_feature::featureset\s*\)"),
    collect_override=collect,
    # the no-pairs guard loops the whole featureset; it is not a vetting claim, so current_test need
    # not name it
    current_exempt=("test_3d_glcm_mechanics.h",),
    # assertions with no row of their kind yet, not_covered.md A.4
    unclaimed={
        "regression": "*",
    },
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
