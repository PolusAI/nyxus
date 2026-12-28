"""Negative controls for the coverage rule itself. Stdlib only, no build, no test tree needed.

    python tests/vetting/audit/scanlib_selftest.py

The per-family `--check` compares the registry to the scan; nothing there can say whether the RULE
that produced the scan is right, because the scan is the only reading of the tree it has.
These are the other direction: a fixture where the answer is known, and a fault injected into it.

Every case here is a shape that once read as evidence and is not:

  a literal the function holds but never loops     the loop says WHICH list is compared
  a loop that reads its list without comparing     the loop has to do the asserting, or feed it
  a returned value the caller discards             coverage is an assertion, not a read
  a case registered on one line                    the body must be brace-matched, not line-matched
  an oracle case under a regression row            a row answers to evidence of its own kind
  the wrong tool's case under a vetted row         and to the oracle it actually claims
  the feature from one case, the recipe from       one function has to answer the whole row
    another
  an assertion beside the loop, not about it       the loop variable has to reach the assertion
  an oracle case under a regression row, with      a row without a test_name still has a kind
    no test_name to scope it
  a C++ helper below a test                        its assertions are its callers', not the test's
  a C++ helper that reads without comparing        coverage is an assertion, there as anywhere
  a feature named after the assertion's statement  the statement is what asserts, not the lines by it
  a group code handed to some other helper         only the declared one compares every column
  an assertion of a kind no row records            the checks that start from a row cannot see it

Each is written twice, once where the feature IS covered and once where the same text stops just
short of covering it, because a check that only ever sees the passing half is not a check.
"""
import os
import re
import sys
import tempfile

import scanlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FAILURES = []


def check(name, got, want):
    got, want = sorted(got), sorted(want)
    if got != want:
        FAILURES.append(f"{name}: got {got}, want {want}")
    print(f"  {'ok  ' if got == want else 'FAIL'}  {name}")


def scanned(text, names, suffix=".py", **kw):
    """-> {function: features} for `text` written to a temp file and read by the shared scan."""
    fam = scanlib.Family(dim="2D", family="selftest", sources=[],
                         oracle_suffix={"analytic": "analytic"}, **kw)
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        return scanlib.scan(fam, path, scanlib.feature_re(names), names)
    finally:
        os.remove(path)


# ---------------------------------------------------------------- py_loop_tables
# The concession: a case that names its features in a list and loops the list never puts a name on
# an assertion line. The control: a list it does not loop is not that.
LITERALS = '''
def test_2d_selftest_reach_analytic():
    unused = ("PERIMETER",)
    ellipse = ("ECCENTRICITY",)
    cols = [c for c in frame if c.startswith("EROSIONS_2_VANISH") or c in ellipse]
    for c in cols:
        assert frame[c] == other[c]
'''


def literals():
    print("py_loop_tables")
    names = {"PERIMETER", "ECCENTRICITY", "EROSIONS_2_VANISH", "AREA"}
    hits = scanned(LITERALS, names, py_loop_tables=True)["test_2d_selftest_reach_analytic"]
    # `cols` is looped; `ellipse` is reached through it; `unused` is neither
    check("iterated literal is credited", hits & {"EROSIONS_2_VANISH"}, {"EROSIONS_2_VANISH"})
    check("literal a reached literal names is credited", hits & {"ECCENTRICITY"}, {"ECCENTRICITY"})
    check("literal beside a real loop is NOT credited", hits & {"PERIMETER"}, set())

    no_loop = LITERALS.replace("    for c in cols:\n        assert frame[c] == other[c]\n",
                               "    assert cols\n")
    check("no loop at all credits no literal",
          scanned(no_loop, names, py_loop_tables=True)["test_2d_selftest_reach_analytic"], set())

    check("the concession is opt-in",
          scanned(LITERALS, names)["test_2d_selftest_reach_analytic"], set())

    # the shape the tree actually uses: the loop collects and the assertion is below it, outside
    accumulating = LITERALS.replace(
        "    for c in cols:\n        assert frame[c] == other[c]\n",
        "    bad = []\n"
        "    for c in cols:\n"
        "        if frame[c] != other[c]:\n"
        "            bad.append(c)\n"
        "    assert not bad, bad\n")
    check("a loop that collects for an assertion below it is credited",
          scanned(accumulating, names, py_loop_tables=True)["test_2d_selftest_reach_analytic"],
          {"ECCENTRICITY", "EROSIONS_2_VANISH"})

    # the control: the same loop, doing nothing with what it iterates, beside a real assertion
    logging = LITERALS.replace(
        "    for c in cols:\n        assert frame[c] == other[c]\n",
        "    for c in cols:\n        print(c)\n    assert frame is not other\n")
    check("a loop that only reads its list is NOT credited",
          scanned(logging, names, py_loop_tables=True)["test_2d_selftest_reach_analytic"], set())

    # and the control one step in: the loop body DOES assert, but about something the loop never
    # iterates. The asserted name is credited by the ordinary line rule; the list is not.
    unrelated = LITERALS.replace(
        "        assert frame[c] == other[c]\n",
        '        assert frame["PERIMETER"] == other["PERIMETER"]\n')
    check("an assertion inside the loop that ignores the iterator credits only what it names",
          scanned(unrelated, names, py_loop_tables=True)["test_2d_selftest_reach_analytic"],
          {"PERIMETER"})

    # a dict of goldens looped by `.items()`: the key is the feature, and the key is what reaches the
    # assertion. The same dict looped only for its values says nothing about which column it read.
    goldens = ('''
def test_2d_selftest_goldens_analytic():
    unused = {"PERIMETER": 1.0}
    goldens = {"ECCENTRICITY": 0.5, "AREA": 9.0}
    for key, gold in goldens.items():
        assert row[key] == gold
''')
    check("a dict looped by .items() whose key reaches the assertion is credited",
          scanned(goldens, names, py_loop_tables=True)["test_2d_selftest_goldens_analytic"],
          {"ECCENTRICITY", "AREA"})
    values_only = goldens.replace("assert row[key] == gold", "assert gold > 0")
    check("the same dict whose key never reaches the assertion is NOT credited",
          scanned(values_only, names, py_loop_tables=True)["test_2d_selftest_goldens_analytic"],
          set())


# ---------------------------------------------------------------- helper attribution
# The concession: a pytest case asserts on a scalar a helper returns, so the feature name is in the
# helper. The control: the half of the return the caller throws away is not asserted by it.
HELPERS = '''
def _fd(label):
    """Return (box-count D, perimeter D)."""
    row = _run(label)
    bc = [c for c in row.index if c.endswith("FRACT_DIM_BOXCOUNT")][0]
    pf = [c for c in row.index if c.endswith("FRACT_DIM_PERIMETER")][0]
    return float(row[bc]), float(row[pf])


def _area(label):
    return float(_run(label)["AREA"])


def test_2d_selftest_boxcount_analytic():
    bc, _ = _fd(mask)
    assert abs(bc - 2.0) < 0.1


def test_2d_selftest_perimeter_analytic():
    _, pf = _fd(disk)
    assert abs(pf - 1.0) < 0.05


def test_2d_selftest_bound_analytic():
    both = _fd(disk)
    assert both[0] >= both[1]


def test_2d_selftest_area_analytic():
    assert _area(mask) > 0
'''


def helpers():
    print("helper attribution")
    names = {"FRACT_DIM_BOXCOUNT", "FRACT_DIM_PERIMETER", "AREA"}
    hits = scanned(HELPERS, names, scan_helpers=True)
    check("caller asserting the first of two gets only the first",
          hits["test_2d_selftest_boxcount_analytic"], {"FRACT_DIM_BOXCOUNT"})
    check("caller asserting the second of two gets only the second",
          hits["test_2d_selftest_perimeter_analytic"], {"FRACT_DIM_PERIMETER"})
    check("caller that does not unpack keeps the whole helper",
          hits["test_2d_selftest_bound_analytic"],
          {"FRACT_DIM_BOXCOUNT", "FRACT_DIM_PERIMETER"})
    check("a single-value helper is unchanged", hits["test_2d_selftest_area_analytic"], {"AREA"})

    # the fault: the caller binds the value it never asserts. Coverage has to follow the assertion,
    # not the binding, or `_` is the only thing keeping the rule honest.
    bound = HELPERS.replace("    bc, _ = _fd(mask)\n    assert abs(bc - 2.0) < 0.1",
                            "    bc, pf = _fd(mask)\n    assert abs(bc - 2.0) < 0.1")
    check("a bound name that reaches no assertion is not coverage",
          scanned(bound, names, scan_helpers=True)["test_2d_selftest_boxcount_analytic"],
          {"FRACT_DIM_BOXCOUNT"})


# ---------------------------------------------------------------- C++ helper attribution
# The concession: a C++ case asserts through a helper whose name, not whose features, is on the call
# line. The control: the helper sits between two cases, and only the one that calls it is credited.
CPP_HELPERS = r'''
void test_2d_selftest_first_analytic()
{
    ASSERT_TRUE (agrees_gt (area, 1.0)) << "AREA actual=" << area;
}

static void assert_box (bool single)
{
    printf ("{ unbalanced on purpose");
    ASSERT_TRUE (agrees_gt (volume, 1.0))
        << "PERIMETER actual=" << volume;
}

static void assert_both (bool single)
{
    assert_box (single);
    ASSERT_EQ (hull, 2.0) << "CIRCULARITY";
}

void test_2d_selftest_direct_analytic()
{
    assert_box (true);
}

void test_2d_selftest_chained_analytic()
{
    assert_both (true);
}
'''


def cpp_helpers():
    print("C++ helper attribution")
    names = {"AREA", "PERIMETER", "CIRCULARITY", "ECCENTRICITY"}
    hits = scanned(CPP_HELPERS, names, suffix=".h")
    check("the case above a helper keeps only its own assertions",
          hits["test_2d_selftest_first_analytic"], {"AREA"})
    check("the case that calls the helper gets the helper's",
          hits["test_2d_selftest_direct_analytic"], {"PERIMETER"})
    check("a helper reached through a helper is credited too",
          hits["test_2d_selftest_chained_analytic"], {"PERIMETER", "CIRCULARITY"})

    reading = CPP_HELPERS.replace("ASSERT_TRUE (agrees_gt (volume, 1.0))\n        <<", "std::cout <<")
    check("a helper that prints a feature credits nobody with it",
          scanned(reading, names, suffix=".h").get("test_2d_selftest_direct_analytic", set()), set())

    uncalled = CPP_HELPERS.replace("    assert_box (true);\n", "    ASSERT_TRUE (ran);\n")
    check("a helper nothing calls credits nobody",
          scanned(uncalled, names, suffix=".h")["test_2d_selftest_direct_analytic"], set())

    # an unnamed namespace indents the helpers it holds; `else if (...) {` is no function
    head, rest = CPP_HELPERS.split("static void assert_box", 1)
    box, rest = rest.split("static void assert_both", 1)
    box = ("static void assert_box" + box).replace(
        "    ASSERT_TRUE", "    if (single) {\n    }\n    else if (volume > 0) {\n    }\n    ASSERT_TRUE", 1)
    inside = "namespace\n{\n" + "".join(f"    {ln}\n" for ln in box.splitlines()) + "}\n\n"
    namespaced = head + inside + "static void assert_both" + rest
    hits = scanned(namespaced, names, suffix=".h")
    check("an indented helper credits the case that calls it",
          hits["test_2d_selftest_direct_analytic"], {"PERIMETER"})
    check("an indented helper credits no other case",
          hits["test_2d_selftest_first_analytic"], {"AREA"})
    check("a control-flow keyword is not read as a function",
          [n for n, _ in scanlib.cpp_functions(namespaced)],
          ["test_2d_selftest_first_analytic", "assert_box", "assert_both",
           "test_2d_selftest_direct_analytic", "test_2d_selftest_chained_analytic"])
    loose = "TEST (A, B)\n{\n    if (x) {\n    }\n    else if (y) {\n    }\n}\n"
    check("nor is one in a block that is no function itself", scanlib.cpp_functions(loose), [])

    templated = CPP_HELPERS.replace("    assert_box (true);", "    assert_box <std::vector<int>> (true);")
    check("a call with template arguments reaches the helper",
          scanned(templated, names, suffix=".h")["test_2d_selftest_direct_analytic"], {"PERIMETER"})

    beyond = CPP_HELPERS.replace('<< "AREA actual=" << area;',
                                 '<< "AREA";\n    double e = fvals[ECCENTRICITY][0];')
    check("a read below the asserting statement is NOT credited",
          scanned(beyond, names, suffix=".h")["test_2d_selftest_first_analytic"], {"AREA"})


# ---------------------------------------------------------------- whole-group comparison
GROUPS = '''
def _ooc_vs_ram(tmp_path, feats):
    a, b = _run(feats)
    assert not [c for c in a if a[c] != b[c]]


def _named_only(feats):
    assert _run(feats)["AREA"] > 0


def test_2d_selftest_group_mechanics():
    _ooc_vs_ram(tmp_path, ["*SELF*", "*OTHER*"])


def test_2d_selftest_foreign_mechanics():
    """not *SELF*"""
    _ooc_vs_ram(tmp_path, ["*OTHER*"])


def test_2d_selftest_named_mechanics():
    _named_only(["*SELF*"])
'''


def group_comparison():
    print("whole-group comparison")
    names = {"AREA", "PERIMETER"}
    kw = dict(group_compare=("_ooc_vs_ram", "*SELF*"))
    hits = scanned(GROUPS, names, **kw)
    check("the family's group through the comparing helper is the whole family",
          hits.get("test_2d_selftest_group_mechanics", set()), names)
    check("another family's group through it is NOT credited",
          hits.get("test_2d_selftest_foreign_mechanics", set()), set())
    check("the family's group through another helper is NOT credited",
          hits.get("test_2d_selftest_named_mechanics", set()), set())
    silent = GROUPS.replace("assert not [", "print([").replace("!= b[c]]", "!= b[c]])")
    check("a helper that prints the comparison is NOT credited",
          scanned(silent, names, **kw).get("test_2d_selftest_group_mechanics", set()), set())
    check("the concession is opt-in",
          scanned(GROUPS, names).get("test_2d_selftest_group_mechanics", set()), set())


# ---------------------------------------------------------------- assertions with no row
def unclaimed():
    print("assertions with no row")

    def found(statuses, **kw):
        fam = scanlib.Family(dim="2D", family="selftest", sources=[],
                             oracle_suffix={"ibsi": "ibsi", "mirp": "mirp"}, **kw)
        rows = [{"feature": "AREA", "status": s, "oracle": o} for s, o in statuses]
        cov = scanlib.Coverage(rows, {"AREA": {"test_a_ibsi", "test_a_mirp"}},
                               {"AREA": {"ibsi", "mirp"}}, {"AREA": {"test_a_regression"}},
                               {"AREA": {"test_a_invariant", "test_a_mechanics"}}, {})
        return [("ibsi" in p, "mirp" in p, "regression" in p, "invariant" in p, "left" in p)
                for p in scanlib.unclaimed_assertions(fam, cov)]

    every = [("vetted", "ibsi"), ("vetted", "mirp"), ("regression", ""), ("invariant", "")]
    check("a row of each kind leaves nothing", found(every), [])
    for i, kind in enumerate(("ibsi", "mirp", "regression", "invariant")):
        gap = tuple(j == i for j in range(4)) + (False,)
        rest = every[:i] + every[i + 1:]
        check(f"no {kind} row", found(rest), [gap])
        check(f"no {kind} row, the gap declared", found(rest, unclaimed={kind: {"AREA"}}), [])
        check(f"no {kind} row, the kind declared", found(rest, unclaimed={kind: "*"}), [])
        check(f"a declared {kind} gap that is closed",
              found(every, unclaimed={kind: {"AREA"}}), [gap[:4] + (True,)])
        check(f"a declared {kind} kind that is closed",
              found(every, unclaimed={kind: "*"}), [gap[:4] + (True,)])

    # the gate as a scanner runs it, through problems(), on a SPEC 4 token the family does not declare
    fam = scanlib.Family(dim="2D", family="selftest", sources=[], oracle_suffix={"ibsi": "ibsi"},
                         checks=frozenset())
    cov = scanlib.Coverage([], {}, {}, {}, {"AREA": {"test_a_pydicom", "test_a_mechanics"}}, {})
    check("problems() reports an assertion with no row",
          [("AREA" in p, "pydicom" in p) for p in scanlib.problems(fam, cov)], [(True, True)])


# ---------------------------------------------------------------- case -> function
# test_all.cc writes a fifth of its registrations on one line. A body read to the first `}` at the
# start of a line runs past every one of them into the next multi-line case.
REGISTRATIONS = '''
TEST(TEST_NYXUS, TEST_2D_SELFTEST_ONE_LINE_ANALYTIC) { ASSERT_NO_THROW (test_2d_selftest_one_line_analytic()); }

TEST(TEST_NYXUS, TEST_2D_SELFTEST_MULTI_LINE_ANALYTIC)
{
\tASSERT_NO_THROW(test_2d_selftest_multi_line_analytic());
}
'''


def registrations():
    print("case -> function")
    fam = scanlib.Family(dim="2D", family="selftest", sources=[],
                         oracle_suffix={"analytic": "analytic"})
    cov = scanlib.Coverage([], {}, {}, {}, {},
                           {"test_2d_selftest_one_line_analytic": "test_2d_selftest_analytic.h",
                            "test_2d_selftest_multi_line_analytic": "test_2d_selftest_analytic.h"})
    fd, path = tempfile.mkstemp(suffix=".cc")
    os.close(fd)
    real = scanlib.TEST_ALL
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(REGISTRATIONS)
        scanlib.TEST_ALL = path
        cases = scanlib.case_to_fns(fam, cov)
    finally:
        scanlib.TEST_ALL = real
        os.remove(path)
    check("a one-line registration resolves to its own function",
          cases.get("TEST_NYXUS.TEST_2D_SELFTEST_ONE_LINE_ANALYTIC", []),
          ["test_2d_selftest_one_line_analytic"])
    check("and does not swallow the case below it",
          cases.get("TEST_NYXUS.TEST_2D_SELFTEST_MULTI_LINE_ANALYTIC", []),
          ["test_2d_selftest_multi_line_analytic"])


# ---------------------------------------------------------------- the row-scoped verdict
# Read against the real registry and the real tree, because the fault being controlled for is a row
# agreeing with a tree it was never compared to.
def verdicts():
    print("row-scoped verdict")
    import report_features as rf

    cov, rows = rf.scan_all(), rf.registry()
    vetted = {(r["dim"], r["feature"]) for r in rows if r["status"].strip() == "vetted"}
    row = next(r for r in rows
               if r["dim"] == "3D" and r["feature"] == "3GLSZM_GLN"
               and r["config_recipe"].strip() == "glszm3d.pyradiomics_bincount20")
    check("the row as it stands", [rf.verdict_of(row, cov, vetted)], [("agree", "row+config")])

    swapped = dict(row, config_recipe="glszm3d.pyradiomics_constant_roi")
    check("its recipe swapped for another of the family's",
          [rf.verdict_of(swapped, cov, vetted)], [("recipe-mismatch", "row+config")])

    unknown = dict(row, config_recipe="glszm3d.not_a_recipe")
    check("a recipe the family declares no reader for",
          [rf.verdict_of(unknown, cov, vetted)], [("recipe-unreadable", "row+config")])

    # the case exists and asserts the family, but not this feature
    other = dict(row, test_name="TEST_NYXUS.TEST_3D_GLSZM_SAE_PYRADIOMICS")
    check("test_name pointing at another feature's case",
          [rf.verdict_of(other, cov, vetted)], [("row-test-lacks-feature", "row")])

    bogus = dict(row, test_name="TEST_NYXUS.TEST_3D_GLSZM_NO_SUCH_CASE")
    check("test_name naming no registered case",
          [rf.verdict_of(bogus, cov, vetted)], [("test-name-unresolved", "row")])

    # the feature and the recipe have to be answered by the SAME case. The first of these asserts
    # GLN at the wrong recipe and the second asserts SAE at the right one, so each question has an
    # answer and the row still has no evidence.
    split = dict(row, test_name="TEST_NYXUS.TEST_3D_GLSZM_IBSI_GAPPED_PYRADIOMICS;"
                                "TEST_NYXUS.TEST_3D_GLSZM_SAE_PYRADIOMICS")
    check("feature proven by one case and recipe by another",
          [rf.verdict_of(split, cov, vetted)], [("recipe-mismatch", "row+config")])

    # a regression row answers to the snapshot guard, not to an oracle case that happens to assert
    # the same feature
    guard = next(r for r in rows
                 if r["dim"] == "2D" and r["feature"] == "NGTDM_COARSENESS"
                 and r["status"].strip() == "regression")
    check("the regression row as it stands", [rf.verdict_of(guard, cov, vetted)], [("agree", "row")])
    check("a regression row pointed at an oracle case",
          [rf.verdict_of(dict(guard, test_name="TEST_NYXUS.TEST_2D_NGTDM_COARSENESS_IBSI"),
                         cov, vetted)],
          [("row-test-wrong-kind", "row")])

    # and a vetted row answers to the oracle it claims, not to whichever tool the tree asserts
    claim = next(r for r in rows
                 if r["dim"] == "2D" and r["feature"] == "NGTDM_COARSENESS"
                 and r["status"].strip() == "vetted")
    check("the vetted row as it stands", [rf.verdict_of(claim, cov, vetted)], [("agree", "row")])
    check("oracle=mirp with only the IBSI case named",
          [rf.verdict_of(dict(claim, test_name="TEST_NYXUS.TEST_2D_NGTDM_COARSENESS_IBSI"),
                         cov, vetted)],
          [("row-test-wrong-oracle", "row")])

    blank = dict(row, test_name="")
    check("a row naming no assertion falls back to the feature",
          [rf.verdict_of(blank, cov, vetted)], [("agree", "feature")])

    # ...and that fallback still reads the row's own KIND. A regression row whose feature is
    # covered only by an oracle case records a drift guard that does not exist, and the union of
    # the buckets used to call that agreement.
    mesh = next(r for r in rows
                if r["dim"] == "3D" and r["feature"] == "3MESH_VOLUME"
                and r["oracle"].strip() == "mirp")
    check("the vetted 3D morphology row as it stands",
          [rf.verdict_of(mesh, cov, vetted)], [("agree", "feature")])
    check("the same row demoted to a guard nothing guards",
          [rf.verdict_of(dict(mesh, status="regression", oracle=""), cov, vetted)],
          [("wrong-kind", "feature")])


def main():
    literals()
    helpers()
    cpp_helpers()
    group_comparison()
    unclaimed()
    registrations()
    verdicts()
    for f in FAILURES:
        print("ERROR:", f)
    print(f"{'clean' if not FAILURES else str(len(FAILURES)) + ' failure(s)'}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
