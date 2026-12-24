"""Scan the 2D moments tests for the feature -> test mapping. Stdlib only.

    python tests/vetting/audit/scan_moments_coverage.py --check

The mapping is read out of the test sources rather than written by hand, so it cannot drift from the
tree, and `report_features.py` joins it into `report_output.csv`. `--check` runs the acceptance checks,
which live in scanlib.py.

This family reads the tree its own way, so it overrides scanlib's collect. The oracle and
regression cases name no feature on an assertion line: each passes a golden TABLE to the looping
helper `assert_2d_geomoment_features(...)`, so their coverage is resolved table by table -- which
function uses which table, and which features that table holds. The invariant cases assert a
relation between two computed values and name the feature on the assertion line, which the shared
line rule reads.
"""
import os
import re
import sys

import scanlib

SOURCES = ["test_2d_moments_skimage.h", "test_2d_moments_regression.h", "test_2d_moments_common.h",
           "test_2d_moments_invariant.h"]
ORACLE_SUFFIX = {"skimage": "skimage", "pyradiomics": "pyradiomics", "mirp": "mirp",
                 "ibsi": "ibsi", "analytic": "analytic"}

# Block comments only: a `#` line is a preprocessor directive in these headers, not a comment.
COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
TABLE = re.compile(r"ref_vals_list<GeomomentGoldenValue>\s+(\w+)\s*\{(.*?)\n\};", re.S)
ENTRY = re.compile(r'\{\s*Nyxus::Feature2D::(\w+)\s*,\s*"(\w+)"')
USES = re.compile(r"assert_2d_geomoment_features\s*\([^,]+,\s*(\w+)")

NORMALIZED = re.compile(r"^(NORM_SPAT_MOMENT|IMOM_NRM)_\d\d$")
WEIGHTED = re.compile(r"^(WEIGHTED_|WT_NORM_CTR_MOM_|IMOM_W)")


def note(feature, cov):
    if NORMALIZED.match(feature):
        return ("normalized raw moment; skimage has no native function - moments_normalized() "
                "is the central-moment quantity")
    if WEIGHTED.match(feature):
        return ("distance-to-contour weighted; dist comes from the approximate min_sqdist, "
                "measured 1.372x over the exact distance, so no tool reproduces it")
    return ""


def collect(fam, feat_re):
    """-> the five coverage maps, resolved through the golden tables rather than assertion lines."""
    covers, where, tables = {}, {}, {}
    for rel in fam.sources:
        with open(os.path.join(scanlib.TESTS, rel), encoding="utf-8", errors="replace") as fh:
            text = COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), fh.read())
        for name, body in TABLE.findall(text):
            feats = set()
            for m in ENTRY.finditer(body):
                if m.group(1) != m.group(2):
                    print(f"ERROR: {rel}: enum/name mismatch {m.group(1)} vs {m.group(2)}")
                feats.add(m.group(1))
            tables[name] = feats

        def by_line(block):
            """the shared rule: a feature named in an assertion"""
            return scanlib.block_features(fam, rel, block, feat_re)

        helped = scanlib.cpp_helper_credit(text, by_line)
        for fn, block in scanlib.test_blocks(rel, text):
            where[fn] = os.path.basename(rel)
            for tbl in USES.findall(block):
                for feat in tables.get(tbl, ()):
                    covers.setdefault(feat, set()).add(fn)
            for feat in by_line(block) | helped.get(fn, set()):
                covers.setdefault(feat, set()).add(fn)

    asserted, oracles, regression, other = {}, {}, {}, {}
    for feat, fns in covers.items():
        for fn in fns:
            kind = fn.rsplit("_", 1)[-1]
            if kind in ORACLE_SUFFIX:
                asserted.setdefault(feat, set()).add(fn)
                oracles.setdefault(feat, set()).add(ORACLE_SUFFIX[kind])
            elif kind == "regression":
                regression.setdefault(feat, set()).add(fn)
            else:
                other.setdefault(feat, set()).add(fn)
    return asserted, oracles, regression, other, where


FAMILY = scanlib.Family(
    dim="2D", family="moments",
    sources=SOURCES,
    oracle_suffix=ORACLE_SUFFIX,
    notes=note,
    collect_override=collect,
    # assertions with no row of their kind yet, not_covered.md A.4
    unclaimed={
        "regression": {"IMOM_NRM_00", "IMOM_NRM_01", "IMOM_NRM_02", "IMOM_NRM_03", "IMOM_NRM_10",
            "IMOM_NRM_11", "IMOM_NRM_12", "IMOM_NRM_13", "IMOM_NRM_20", "IMOM_NRM_21",
            "IMOM_NRM_22", "IMOM_NRM_23", "IMOM_NRM_30", "IMOM_NRM_31", "IMOM_NRM_32",
            "IMOM_NRM_33", "NORM_SPAT_MOMENT_00", "NORM_SPAT_MOMENT_01", "NORM_SPAT_MOMENT_02",
            "NORM_SPAT_MOMENT_03", "NORM_SPAT_MOMENT_10", "NORM_SPAT_MOMENT_11",
            "NORM_SPAT_MOMENT_12", "NORM_SPAT_MOMENT_13", "NORM_SPAT_MOMENT_20",
            "NORM_SPAT_MOMENT_21", "NORM_SPAT_MOMENT_22", "NORM_SPAT_MOMENT_23",
            "NORM_SPAT_MOMENT_30", "NORM_SPAT_MOMENT_31", "NORM_SPAT_MOMENT_32",
            "NORM_SPAT_MOMENT_33"},
    },
)

if __name__ == "__main__":
    sys.exit(scanlib.run(FAMILY))
