"""Shared machinery for the per-family `scan_*_coverage.py` scanners. Stdlib only.

Every scanner reads the same thing out of the tree in the same way and differs only in which files
it reads, how the family spells its feature names in C++, and which of the acceptance checks it
runs. This module is that common part, held once, so a change to the coverage rule takes effect
everywhere it applies. A `scan_*_coverage.py` file is the family's declaration on top of it, plus
whatever is genuinely its own.

A scanner writes nothing. What it reads out of the tree reaches a reader through
`report_features.py`, which imports every declaration and joins the scan into `report_output.csv`;
running a scanner on its own runs the family's acceptance checks.

## The coverage rule

A feature is covered by a test function when its name appears on an ASSERTION line in that function,
or in a golden table that the function loops over while asserting. Comments are stripped first --
several of them name features they do not assert. A C++ assertion is read to the end of its statement,
since `ASSERT_TRUE (...)` often names the feature in the `<<` message wrapped below it.

A C++ helper's assertions belong to the tests that call it. `assert_foo (single_roi)` names no feature
on the call line, so the features the helper asserts in its own body are credited to each test that
reaches it, through other helpers too, and to nothing else in the file: a test's block is its own
braces, so a helper or a table defined below a test is no part of that test.

Deliberately NOT counted: a line that merely READS a feature out of the buffer. A
readout-counts-as-coverage rule credits an oracle test with vetting features it never checks --
report_feature_tests.py does exactly that, which is how the 2D morphology gap count came out two
rows short of the real one.

The kind of coverage comes from the function-name suffix, per SPEC 2 naming, so only an
oracle-suffixed function contributes an oracle token.

## What a row means

A registry row describes ONE assertion -- feature x config x reference (SPEC 3) -- so its
`current_test` names the file that assertion lives in, not every file that touches the feature. The
scan is the other shape: a feature -> test rollup, one entry per feature.

## Checks

`Family.checks` selects which acceptance checks run. The four in `CORE_CHECKS` are what every
scanner has always run. The three in `IDENTITY_CHECKS` -- SPEC 3's "a row must say which assertion
covers it" tier -- are opt-in, because only four families carry the `test_name` column densely
enough to pass them today. Adding a family to that tier is one word in its declaration; doing it for
a family whose registry rows are not ready would turn a real gap into twenty failing lines rather
than a plan, which is what `PR/todo.md` tracks instead.

One check runs for every family whatever its `checks`: an assertion of a kind -- an oracle, a
regression snapshot, an invariant -- that no row of the feature records. The other checks start from a
row, so a test added without one is invisible to them. A family whose rows lag its tests declares the
kinds in `unclaimed`.
"""
import argparse
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VETTING = os.path.dirname(HERE)
TESTS = os.path.dirname(VETTING)
REGISTRY = os.path.join(VETTING, "oracle_coverage.csv")
TEST_ALL = os.path.join(TESTS, "test_all.cc")

sys.path.insert(0, VETTING)
from check_coverage import ALLOWED_ORACLES  # noqa: E402 - the SPEC 4 tokens

# `inline void` is a legal way to declare a case, so the optional keyword is part of the pattern --
# without it such a function is invisible and its features look uncovered.
FUNC = re.compile(r"^(?:inline\s+)?(?:void|def)\s+(test_\w+)|^\s+def\s+(test_\w+)", re.M)
# A module-level helper in the pytest files, e.g. `def _fd(label)`. The python tests read the
# dataframe column inside such a helper and assert on the returned scalar, so the feature name never
# appears in the test body -- credit the helper's features to the test functions that call it, minus
# the returned values a caller discards (see helper_credit).
HELPER = re.compile(r"^def\s+(_\w+)\s*\(", re.M)
# Every top-level def, helper or test. A helper's body ends at the NEXT TOP-LEVEL DEF OF ANY KIND,
# which is what bounds it correctly -- ending it at the next *helper* instead lets the last helper in
# a file swallow every test function below it, so the helper picks up every feature name in the file
# and each test that calls it inherits the lot.
TOPLEVEL_DEF = re.compile(r"^def\s+\w+\s*\(", re.M)
# `return bc, pf` at the tail of such a helper, and the `bc = ...` that named the column above it:
# together they say which of the features the helper reads reaches which returned position, which
# is what lets a caller be credited with the half it asserts rather than with both.
PY_RETURN = re.compile(r"^[ \t]+return\s+(.+?)\s*$", re.M)
PY_ASSIGN = re.compile(
    r"^[ \t]*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=(?!=)\s*(.+)$", re.M)
# No trailing \b after `assert`: these families assert through per-oracle helpers
# (assert_gldzm_feature_mirp, assert_caliper_imea, ...), so the call line that names the feature is
# `assert_<something>(fvals, Feature2D::X, "X")`, not a bare ASSERT_ macro.
ASSERTION = re.compile(r"\b(ASSERT_|EXPECT_|assert)")
# A C++ function's head up to its parameter list, indented or not: an unnamed namespace indents the
# helpers it holds. The type part admits no `=`, `(` or `{`, which is what keeps an initialised table
# from reading as a function, and the name is no keyword, which keeps `else if (...) {` from it.
CPP_HEAD = re.compile(r"^[ \t]*[A-Za-z_][\w:<>,&* \t\[\]]*?[\s&*>]"
                      r"(?!(?:if|for|while|switch|catch)\b)(\w+)[ \t]*\(", re.M)
# a call by name, its template arguments given or not: `assert_x (v)`, `assert_x <F> (v)`
CPP_CALL = re.compile(r"\b(\w+)\s*(?:<[^;(){}]*>\s*)?\(")
CPP_LITERAL = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])\'')
LOOP_LIST = re.compile(r"for\s*\([^)]*:\s*\{([^}]*)\}\s*\)"
                       r"|for\s+\w+\s+in\s*[\[(]([^\])]*)[\])]\s*:", re.S)
COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/|^\s*#[^\n]*", re.S | re.M)

CORE_CHECKS = frozenset({"vetted_no_oracle", "oracle_mismatch", "stale_current", "unregistered"})
# The whole-covering-set reading of `current_test`: every file that covers the feature must be
# named. Fifteen families read it that way. The four reworked under SPEC 3's one-row-one-assertion
# reading (3D gldm, glszm, ngldm, ngtdm, and 3D gldzm with them) deliberately do not -- there
# `current_test` names the file the row's own assertion lives in, and demanding the whole set is
# what put the parameterized sweep and the drift guard in one field. Those families take
# IDENTITY_CHECKS instead, which pin the assertion by name rather than by set membership.
SET_CHECKS = frozenset({"missing_current"})
# A row that names an oracle must name the file its own oracle assertion lives in. Only meaningful
# where a feature carries several oracle rows -- otherwise `missing_current` already says it.
ORACLE_FILE_CHECK = frozenset({"oracle_file"})
# The reverse of oracle_mismatch: an oracle-suffixed test asserts the feature while the row claims
# no oracle at all. 2D neighbor and 2D zernike run it -- the families carrying rows that
# claim no oracle, where it is the guard that would catch an oracle quietly appearing for a feature
# the registry still calls untested.
NO_ORACLE_CLAIMED_CHECK = frozenset({"no_oracle_claimed"})
IDENTITY_CHECKS = frozenset({"missing_test_name", "unresolved_test_name", "test_name_file"})
ALL_CHECKS = (CORE_CHECKS | SET_CHECKS | ORACLE_FILE_CHECK | NO_ORACLE_CLAIMED_CHECK
              | IDENTITY_CHECKS)
DEFAULT_CHECKS = CORE_CHECKS | SET_CHECKS


class Family:
    """One family's declaration. Everything else is in this module.

    dim / family      the registry rows this scanner owns.
    sources           test files to scan, repo-tests-relative.
    oracle_suffix     {function-name suffix: oracle token}. Empty means the family has no oracle
                      test, and `--check` then enforces only that no row claims to be vetted.
    notes             {feature: note} or a callable(feature, ctx) -> str; reported as `scan_notes`.
    table_owner       {golden-table name: the function to credit its keys to}, for a table keyed by
                      a foreign feature name that the asserting function never spells out.
    table_dialect     how to read such a table: "cpp" for a brace-initialiser list of {"KEY", value}
                      pairs ending in `};`, "python" for a dict literal ending in `}`.
    enum_dim_prefix   True for 3D families: C++ names the feature `Feature3D::GLCM_ASM` while the
                      registry carries the leading dimension digit, `3GLCM_ASM`.
    enum_alias        a family stem, when a test aliases the enum (`using F = Nyxus::Feature3D;`)
                      and so spells features `F::GLCM_ASM`.
    fn_prefix         the test-function name stem used to find registrations in test_all.cc.
    other_note        how the functions whose kind is neither oracle nor regression appear in the
                      notes as well as in `scan_other_tests`: "asserted" names each one, "guarded"
                      appends the family's production-config phrasing, None says nothing.
    current_exempt    files `missing_current` does not fault a row for omitting. A drift guard is
                      not a vetting claim, so families whose `current_test` deliberately lists the
                      oracle files only name their regression and mechanics files here.
    uncredited        {file: why}, for a file that is scanned and reported but must never be
                      credited as coverage -- a file pinning values a vetting report shows are wrong,
                      which crediting would turn into acceptance criteria. Checked in both
                      directions: omitting it is fine, naming it in `current_test` is an error, so the
                      decision cannot be reversed from the registry alone.
    order             "registry" keeps the registry's order, "sorted" sorts by feature name.
    count_noun        what the --check summary counts, for families that count features not rows.
    checks            which acceptance checks to run; CORE_CHECKS | SET_CHECKS by default.
    scan_helpers      credit module-level python helpers to their callers (pytest sources only).
    featureset_loop   a compiled pattern for `for (auto fc : D3_X_feature::featureset)`. A function
                      that range-loops the calculator's own featureset asserts every feature of the
                      family while naming none of them, which is stronger than naming its members:
                      a feature added to the calculator is covered the day it is added.
    py_loop_tables    the Python twin of loop_tables: a pytest case that builds a local sequence
                      literal of column names and then range-loops it while asserting names no
                      feature on any assertion line, so the shared rule cannot see it. Opt-in for
                      the same reason as loop_tables -- a plain lookup list is not coverage.
    loop_tables       credit a table the function builds and then range-loops over while asserting
                      -- the equivalence tests put their feature pairs in a local vector, so the
                      names never reach an assertion line. Opt-in: a family without such a test does
                      not want a local lookup table read as coverage.
    extra_problems    callable(fam, cov) -> [str], for a check that is genuinely this family's own.
    boundary          how a feature name is delimited when matched; see feature_re().
    extra_summary     callable(cov) -> str or None, printed after the check's summary line.
    collect_override  callable(fam, feat_re) -> the five collect() maps, for a family whose tests do
                      not name features on assertion lines at all. 2D moments is the case: its
                      assertions pass a golden TABLE to a looping helper, so coverage is resolved
                      table by table rather than line by line.
    current_scope     what `missing_current` measures a covering file against. "row" is each row's
                      own `current_test`; "feature" is the union over the feature's rows, reported
                      once at the end. A family whose registry carries several oracle rows per
                      feature needs "feature", or every row is faulted for the files the others name.
    fn_oracle         {function: oracle token}, for a function whose oracle its NAME cannot say --
                      3D gldm asserts against PyRadiomics through the Python API in
                      `test_3d_gldm_compatibility`, whose suffix is no oracle suffix. Without it
                      `oracle_token` reads such a function as carrying no oracle, and a row naming
                      it could not be checked against the oracle it claims.
    recipe_reader     {config_recipe: a pattern the asserting function's name must match}. This is
                      the only thing in the tree that answers a row's CONFIGURATION: a recipe names
                      the configuration the numbers were taken at, and the function name is where
                      that configuration lives, so a row pairing one with the other is checkable.
                      Nothing else here can see a config -- without this map a row's recipe can be
                      swapped for another of the family's and every check still passes. 3D gldm, 3D
                      glszm and 3D ngtdm declare one -- the families whose recipes are told apart
                      by the function name rather than by the file or the kind. A family that
                      declares none is config-unchecked, which `report_features.py` reports per row
                      rather than leaving to be assumed.
    group_compare     (python helper, feature-group code), e.g. ("_ooc_vs_ram_3d", "*3D_GLRLM*"), for
                      a helper that featurizes the groups it is handed and asserts on every column.
                      A pytest case that hands it the code compares every feature of the family and
                      names none; it is credited with all of them. The helper is declared because a
                      helper handed the same code may compare only the columns it names.
    unclaimed         {oracle token, "regression" or "invariant": the features asserted at that kind
                      that carry no row of it, or "*" for whichever do}. Listed in not_covered.md A.4.
                      An entry nothing answers to is an error, so the list shrinks as rows are added.
    """

    def __init__(self, dim, family, sources, oracle_suffix, notes=None, table_owner=None,
                 table_dialect="cpp",
                 enum_dim_prefix=False, enum_alias=None, fn_prefix=None,
                 other_note=None, order="registry", count_noun="rows", checks=None,
                 scan_helpers=False, loop_tables=False, py_loop_tables=False, featureset_loop=None,
                 extra_problems=None, collect_override=None, boundary="word", extra_summary=None,
                 current_scope="row", recipe_reader=None, fn_oracle=None,
                 current_exempt=(), uncredited=None, group_compare=None, unclaimed=None):
        self.dim, self.family = dim, family
        self.sources, self.oracle_suffix = sources, oracle_suffix
        self.notes, self.table_owner = notes or {}, table_owner or {}
        self.table_dialect = table_dialect
        self.enum_dim_prefix, self.enum_alias = enum_dim_prefix, enum_alias
        # imq names its own dimension and its functions carry no dim token, so the default follows
        # the dim token rather than assuming 2D whenever the dim is not 3D -- `test_2d_imq_*`
        # matches nothing in the tree, and a prefix that matches nothing makes every registration
        # check pass by finding no registrations at all.
        self.fn_prefix = fn_prefix or f"test_{ {'2D': '2d_', '3D': '3d_'}.get(dim, '') }{family}"
        self.other_note = other_note
        self.recipe_reader = recipe_reader or {}
        self.fn_oracle = fn_oracle or {}
        self.current_exempt = frozenset(current_exempt)
        self.uncredited = uncredited or {}
        self.group_compare, self.unclaimed = group_compare, unclaimed or {}
        self.order, self.count_noun = order, count_noun
        self.checks = frozenset(DEFAULT_CHECKS if checks is None else checks)
        self.scan_helpers, self.loop_tables = scan_helpers, loop_tables
        self.py_loop_tables = py_loop_tables
        self.featureset_loop = featureset_loop
        self.extra_problems, self.current_scope = extra_problems, current_scope
        self.collect_override = collect_override
        self.boundary, self.extra_summary = boundary, extra_summary
        bad = self.checks - ALL_CHECKS
        assert not bad, f"unknown check(s): {sorted(bad)}"


class Coverage:
    """What the scan found, and the registry rows it is measured against."""

    def __init__(self, rows, asserted, oracles, regression, other, where):
        self.rows, self.where = rows, where
        self.asserted, self.oracles = asserted, oracles
        self.regression, self.other = regression, other

    def features(self, order):
        names = list(dict.fromkeys(r["feature"] for r in self.rows))
        return sorted(names) if order == "sorted" else names


def registry_rows(fam):
    with open(REGISTRY, newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh)
                if r["dim"] == fam.dim and r["family"] == fam.family]


def feature_re(names, boundary="word"):
    """Longest first, so GLDZM_SDLGLE wins over GLDZM_SDE and MAXCHORDS_MAX_ANG over MAXCHORDS_MAX.

    boundary="strict" opens with a negative lookbehind instead of \\b, so a name cannot match at the
    tail of a longer SCREAMING_SNAKE identifier. \\b does not stop that on its own -- the character
    before is a word character on both sides -- and longest-first settles it only when both names
    are in the set being matched.
    """
    ordered = sorted(names, key=len, reverse=True)
    open_ = r"(?<![A-Z0-9_])(" if boundary == "strict" else r"\b("
    return re.compile(open_ + "|".join(re.escape(n) for n in ordered) + r")\b")


def strip_comments(text):
    """Blank comments while preserving line count.

    The newline-preserving replacement is not cosmetic: the block splitter below indexes into this
    text, so collapsing lines would shift every function boundary after the first comment.
    """
    return COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def helper_features(text, feat_re):
    """-> {module-level python helper name: (features it reads, features per returned position)}.

    The second half is what stops a helper from crediting a caller with a value the caller throws
    away: `_fd()` in test_2d_morphology_fraclac.py reads both fractal dimensions and returns them as
    a pair, and each of its three callers asserts exactly one of them. Crediting the whole helper to
    every caller says the box-count case vets the perimeter dimension, which it does not -- coverage
    is an assertion, and that is the rule this module exists to hold. `helper_credit` below reads
    the caller's unpacking against these positions. It is None for anything but a single
    tuple return, and the whole set is then credited as it was before.
    """
    out = {}
    bounds = [m.start() for m in TOPLEVEL_DEF.finditer(text)]
    for m in HELPER.finditer(text):
        pos = m.start()
        after = [b for b in bounds if b > pos]
        block = text[pos:after[0] if after else len(text)]
        feats = set(feat_re.findall(block))
        if feats:
            out[m.group(1)] = (feats, helper_positions(block, feat_re))
    return out


def _split_top(text):
    """`text` split on its top-level commas, so a comma inside a call or a subscript does not."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and not depth:
            parts.append(text[start:i])
            start = i + 1
    return parts + [text[start:]]


def helper_positions(block, feat_re):
    """-> [features per returned position] for a helper returning a tuple, else None.

    A returned element rarely names the feature itself -- `_fd` returns `float(row[bc])`, and `bc`
    is the local the column lookup named -- so the local assignments in the body are followed one
    hop back. A name assigned several features at once stays ambiguous and carries all of them,
    which over- rather than under-credits, the same direction every other concession here takes.
    """
    rets = [m.group(1) for m in PY_RETURN.finditer(block)]
    if len(rets) != 1:
        return None
    parts = _split_top(rets[0])
    if len(parts) < 2:
        return None

    assigned = {}
    for m in PY_ASSIGN.finditer(block):
        feats = set(feat_re.findall(m.group(2)))
        if not feats:
            continue
        for name in m.group(1).split(","):
            assigned.setdefault(name.strip(), set()).update(feats)

    out = []
    for part in parts:
        feats = set(feat_re.findall(part))
        for name in PY_IDENT.findall(part):
            feats |= assigned.get(name, set())
        out.append(feats)
    return out


def helper_credit(block, helper, feats, positions, asserted_names):
    """Which of a helper's features THIS caller asserts.

    Only the positions the caller both binds to a name and asserts on. `_` is the discard the
    language already spells, and a bound name that never reaches an assertion line is the same
    thing said less plainly. A caller that does not unpack the helper -- it takes the tuple whole,
    or passes the call along -- says nothing about which half it uses, so it keeps the whole set,
    as does any feature the return positions do not account for.
    """
    if not positions:
        return feats
    selected, matched = set(), False
    call = re.compile(r"^[ \t]*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=\s*"
                      + re.escape(helper) + r"\s*\(", re.M)
    for targets in call.findall(block):
        names = [t.strip() for t in targets.split(",")]
        if len(names) != len(positions):
            continue
        matched = True
        for name, at_position in zip(names, positions):
            if name != "_" and name in asserted_names:
                selected |= at_position
    if not matched:
        return feats
    return selected | (feats - set().union(*positions))


def asserted_names(block):
    """-> the identifiers this function names on an assertion line."""
    out = set()
    for line in block.splitlines():
        if ASSERTION.search(line):
            out.update(PY_IDENT.findall(line))
    return out



# `cols = [...]` / `ellipse = (...)` / `goldens = {...}` at the top of a pytest case: the literal is
# the whole right-hand side, so a call that merely takes a list argument (`row = _one([...], label)`)
# is not one of these. The name is captured because it, not the literal, is what the loop below
# names.
PY_ASSIGN_LITERAL = re.compile(r"^[ 	]*(\w+)\s*=\s*[\[({]", re.M)
# `for c in cols:`, or `for key, gold in goldens.items():` over a dict of goldens -- a loop over a
# local NAME, which is what says WHICH literal is iterated rather than merely held. The indent bounds
# the body, and the first loop VARIABLE is captured because an assertion in the body that never
# mentions it is not an assertion about the list -- a loop can hold an unrelated check as easily as
# it can hold the real one. For a dict that variable is the key, which is the feature name.
PY_LOOP_NAME = re.compile(
    r"^([ \t]*)for\s+(\w+)(?:\s*,\s*\w+)*\s+in\s+(\w+)(?:\.(?:items|keys)\(\))?\s*:", re.M)
# `bad.append(...)`, `p = float(...)` -- what a loop that compares without asserting hands to the
# assertion after it. `=[^=]` so a comparison is not read as a binding.
PY_ACCUMULATE = re.compile(
    r"^[ \t]*(\w+)\s*(?:\.\s*(?:append|add|extend|update)\s*\(|[-+|&]?=[^=])", re.M)
# an identifier inside a literal, so `cols = [... if c in ellipse]` can be followed back to
# `ellipse`. Deliberately not a feature pattern: this is the reference graph, not the payload.
PY_IDENT = re.compile(r"[A-Za-z_]\w*")


def _bracketed(text, start):
    """The text between the bracket at `start` and its match, or "" if it never closes."""
    pairs = {"[": "]", "(": ")", "{": "}"}
    close = pairs[text[start]]
    depth, i = 1, start + 1
    while i < len(text) and depth:
        if text[i] == text[start]:
            depth += 1
        elif text[i] == close:
            depth -= 1
        i += 1
    return text[start + 1:i - 1] if not depth else ""


def loop_bodies(block):
    """-> [(the loop variable, the name it iterates, the lines indented under it)].

    Indentation is the only structure available here -- this module reads text, not an AST -- and it
    is enough for the question being asked: does THIS loop compare, or does it merely run.
    """
    lines = block.expandtabs().splitlines()
    out = []
    for i, line in enumerate(lines):
        m = PY_LOOP_NAME.match(line)
        if not m:
            continue
        indent, body = len(m.group(1)), []
        for nxt in lines[i + 1:]:
            if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= indent:
                break
            body.append(nxt)
        out.append((m.group(2), m.group(3), "\n".join(body)))
    return out


def iterator_reaches_assertion(body, var, asserted):
    """Does the loop over `var` compare what it iterates, or merely run beside an assertion?

    Two shapes count, and only these two: the body asserts ON the loop variable, or the body feeds
    the variable into something the function asserts on afterwards (`bad.append((lab, c, p, q))`
    under `assert not bad`). An assertion in the body that never mentions the variable is an
    assertion about something else that happens to sit inside the loop.
    """
    at = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(var) + r"(?![A-Za-z0-9_])")
    for line in body.splitlines():
        if not at.search(line):
            continue
        if ASSERTION.search(line):
            return True
        m = PY_ACCUMULATE.match(line)
        if m and m.group(1) in asserted:
            return True
    return False


def py_literal_features(block, feat_re):
    """Feature names in the local sequence literals a case actually iterates while asserting.

    A pytest case can name every feature it compares in a list it builds and then iterates -- the
    ellipse tuple in test_2d_ooc_invariant.py is the case -- so no name ever reaches an assertion
    line and the shared rule sees nothing. This is the same concession loop_tables makes for the C++
    equivalence tests, and it is gated the same way: the function has to both assert and range-loop.

    Only the literals the loop REACHES are credited, resolved by name. A literal the function holds
    but never iterates is not coverage, and reading every local literal because the function happens
    to loop somewhere would credit it anyway -- which is the false positive this rule exists to
    refuse. The reach is transitive because the case builds one list from another
    (`cols = [c for c in df if c in ellipse]`, then `for c in cols:`), so a literal named inside a
    reached literal is reached too.

    The LOOP has to do the comparing, not merely exist, and it has to compare what it ITERATES. A
    function that loops a list to print it and asserts something unrelated below satisfies "asserts
    somewhere and range-loops somewhere"; one whose loop body holds an assertion about a different
    column satisfies "the body asserts". Neither says anything about the list. So the loop variable
    itself has to reach an assertion -- on an assertion line in the body, or through the
    accumulation the function asserts on afterwards, which is the `bad.append(..., c, ...)` /
    `assert not bad` shape these cases actually use, where the assertion is outside the loop by
    construction.
    """
    literals = {}
    for m in PY_ASSIGN_LITERAL.finditer(block):
        literals.setdefault(m.group(1), []).append(_bracketed(block, m.end() - 1))
    asserted = asserted_names(block)
    reached = {name for var, name, body in loop_bodies(block)
               if name in literals and iterator_reaches_assertion(body, var, asserted)}
    frontier = list(reached)
    while frontier:
        for text in literals[frontier.pop()]:
            for name in PY_IDENT.findall(text):
                if name in literals and name not in reached:
                    reached.add(name)
                    frontier.append(name)
    out = set()
    for name in reached:
        for text in literals[name]:
            out.update(feat_re.findall(text))
    return out


def _closing(text, start):
    """The index just past the bracket matching the one at `start`, or -1 if it never closes."""
    pair = {"(": ")", "{": "}"}
    depth = 0
    for i in range(start, len(text)):
        if text[i] == text[start]:
            depth += 1
        elif text[i] == pair[text[start]]:
            depth -= 1
            if not depth:
                return i + 1
    return -1


def cpp_functions(text):
    """-> [(name, block)] for every C++ function DEFINED in comment-stripped `text`, at file or
    namespace scope or in a class.

    The block runs from the function's head to its own closing brace. Brackets are matched on a copy
    whose string and character literals are blanked, because the dump helpers print unbalanced braces.
    A declaration, `static std::tuple<...> get_phantom();`, has no body and is not returned.
    """
    blank = CPP_LITERAL.sub(lambda m: " " * len(m.group(0)), text)
    out, end = [], 0
    for m in CPP_HEAD.finditer(blank):
        if m.start() < end:             # inside the function before it
            continue
        params = _closing(blank, m.end() - 1)
        body = re.compile(r"[\s\w]*\{").match(blank, params) if params > 0 else None
        if not body:
            continue
        end = _closing(blank, body.end() - 1)
        if end < 0:
            raise ValueError(f"{m.group(1)}: the function's braces do not balance")
        out.append((m.group(1), text[m.start():end]))
    return out


def test_blocks(path, text):
    """-> [(test function, its block)] of a source file, C++ or pytest."""
    if not path.endswith(".py"):
        return [(fn, block) for fn, block in cpp_functions(text) if fn.startswith("test_")]
    marks = [(m.start(), m.group(1) or m.group(2)) for m in FUNC.finditer(text)]
    return [(fn, text[pos:marks[i + 1][0] if i + 1 < len(marks) else len(text)])
            for i, (pos, fn) in enumerate(marks)]


def cpp_helper_credit(text, features_of):
    """-> {test function: the features asserted by the C++ helpers it reaches}.

    `features_of(block)` is the family's own rule for what a block asserts, applied to a helper as it
    is to a test, so a helper that merely reads a feature credits nobody. Helpers call helpers --
    `assert_x_ibsi` forwards to `assert_x_against_golden_values` -- so the calls are followed.
    """
    blocks = {}
    for name, block in cpp_functions(text):         # overloads share a name and are read together
        blocks[name] = blocks.get(name, "") + block
    helpers = {n: features_of(b) for n, b in blocks.items() if not n.startswith("test_")}
    calls = {n: {c for c in CPP_CALL.findall(b) if c in helpers and c != n}
             for n, b in blocks.items()}

    out = {}
    for name in blocks:
        if not name.startswith("test_"):
            continue
        reached, frontier = set(), list(calls[name])
        while frontier:
            helper = frontier.pop()
            if helper not in reached:
                reached.add(helper)
                frontier.extend(calls[helper])
        feats = set().union(*(helpers[h] for h in reached))
        if feats:
            out[name] = feats
    return out


def assertion_text(path, block):
    """-> [the text of each assertion in `block`]: its line, and in C++ the rest of its statement.

    A C++ statement ends at the first `;` outside parentheses. A `{` outside parentheses ends it as
    well: that is the body of an `assert_*` helper, whose head reads as an assertion line.
    """
    if path.endswith(".py"):
        return [line for line in block.splitlines() if ASSERTION.search(line)]
    blank = CPP_LITERAL.sub(lambda m: " " * len(m.group(0)), block)
    out, pos = [], 0
    for line in block.splitlines(keepends=True):
        m = ASSERTION.search(line)
        if m:
            depth, end = 0, pos + m.start()
            while end < len(blank):
                ch = blank[end]
                if ch in "()":
                    depth += 1 if ch == "(" else -1
                elif ch in ";{" and depth <= 0:
                    break
                end += 1
            out.append(block[pos:max(end, pos + len(line))])
        pos += len(line)
    return out


def block_features(fam, path, block, feat_re, all_names=()):
    """-> the features a test's or a C++ helper's own block asserts, by the coverage rule."""
    if not ASSERTION.search(block):
        return set()
    out = set()
    for statement in assertion_text(path, block):
        out.update(feat_re.findall(statement))
    for m in LOOP_LIST.finditer(block):
        out.update(feat_re.findall(m.group(1) or m.group(2) or ""))
    if fam.py_loop_tables and path.endswith(".py"):
        out.update(py_literal_features(block, feat_re))
    if fam.featureset_loop and fam.featureset_loop.search(block):
        out.update(all_names)
    # A table the function builds and then loops over while asserting -- the equivalence tests
    # put their feature pairs in `std::vector<Pair> pairs = { ... };` and assert inside the
    # loop, so the names never appear on an assertion line. Credited only when the function
    # both asserts and range-loops, so a plain lookup table is not mistaken for coverage.
    if fam.loop_tables and re.search(r"for\s*\([^)]*:\s*\w+\s*\)", block):
        for m in re.finditer(r"=\s*\{(.*?)\};", block, re.S):
            out.update(feat_re.findall(m.group(1)))
    return out


def group_compare_cases(fam, text):
    """-> the pytest cases that hand the family's group code to its whole-frame comparison helper.

    The helper has to assert, and the code has to be in the call: a case that compares another
    family's group through the same helper says nothing about this one.
    """
    helper, code = fam.group_compare
    head = re.search(r"^def\s+" + re.escape(helper) + r"\s*\(", text, re.M)
    if not head:
        return set()
    after = TOPLEVEL_DEF.search(text, head.end())
    if not ASSERTION.search(text[head.end():after.start() if after else len(text)]):
        return set()
    call = re.compile(r"\b" + re.escape(helper) + r"\s*\(")
    return {fn for fn, block in test_blocks("a.py", text)
            for m in call.finditer(block) if f'"{code}"' in _bracketed(block, m.end() - 1)}


def scan(fam, path, feat_re, all_names=()):
    """-> {test function name: {features it covers}}."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = strip_comments(fh.read())
    if fam.enum_dim_prefix:
        # 3D tests name features by enum (Feature3D::GLCM_ASM) while the registry carries the
        # leading dimension digit (3GLCM_ASM). Normalise so one pattern matches both spellings.
        text = text.replace("Feature3D::", "Feature3D::3")
    if fam.enum_alias:
        text = re.sub(r"\bF::(?=" + re.escape(fam.enum_alias) + r"_)", "F::3", text)

    hits = {}
    # `{"KEY", v}` and `{ "KEY", v }` are both how the tree writes a table entry
    close, key = (("};", r'\{\s*"([A-Z0-9_]+)"') if fam.table_dialect == "cpp"
                  else ("}", r'"([A-Z0-9_]+)"'))
    for table, owner in fam.table_owner.items():
        if table not in text:
            continue
        body = text.split(table, 1)[1].split("{", 1)[1].split(close, 1)[0]
        for m in re.finditer(key, body):
            hits.setdefault(owner, set()).add(m.group(1))
        text = text.replace(body, "")   # keep the table out of the block scan below

    helpers = helper_features(text, feat_re) if fam.scan_helpers else {}

    for fn, block in test_blocks(path, text):
        if not ASSERTION.search(block):
            continue
        hits.setdefault(fn, set()).update(block_features(fam, path, block, feat_re, all_names))
        named = None
        for name, (feats, positions) in helpers.items():
            if not re.search(r"\b" + re.escape(name) + r"\s*\(", block):
                continue
            if named is None:
                named = asserted_names(block)
            hits.setdefault(fn, set()).update(
                helper_credit(block, name, feats, positions, named))
    if not path.endswith(".py"):
        credit = cpp_helper_credit(
            text, lambda block: block_features(fam, path, block, feat_re, all_names))
        for fn, feats in credit.items():
            hits.setdefault(fn, set()).update(feats)
    elif fam.group_compare:
        for fn in group_compare_cases(fam, text):
            hits.setdefault(fn, set()).update(all_names)
    return hits


def collect(fam, feat_re, all_names=()):
    """-> Coverage, with each covering function bucketed by the kind its name-suffix declares."""
    asserted, oracles, regression, other, where = {}, {}, {}, {}, {}
    for rel in fam.sources:
        for fn, feats in scan(fam, os.path.join(TESTS, rel), feat_re, all_names).items():
            where[fn] = os.path.basename(rel)
            kind = fn.rsplit("_", 1)[-1]
            for feat in feats:
                if kind in fam.oracle_suffix:
                    asserted.setdefault(feat, set()).add(fn)
                    oracles.setdefault(feat, set()).add(fam.oracle_suffix[kind])
                elif kind == "regression":
                    regression.setdefault(feat, set()).add(fn)
                else:                   # invariant / mechanics - coverage, never vetting
                    other.setdefault(feat, set()).add(fn)
    return asserted, oracles, regression, other, where


def note_for(fam, feature, cov):
    """The `scan_notes` cell: the family's own note, plus whatever it says about the other-kind functions.

    A function whose name-suffix is neither an oracle nor `regression` contributes coverage but no
    oracle token, so without one of these it would be invisible in the notes -- which is how a
    second assertion on the same golden stops being visible as something to re-tighten together.
    """
    note = fam.notes(feature, cov) if callable(fam.notes) else fam.notes.get(feature, "")
    others = sorted(cov.other.get(feature, ()))
    if not others or not fam.other_note:
        return note
    if fam.other_note == "guarded":
        return note + "; also guarded on the production config by " + ";".join(others)
    parts = [note] if note else []
    parts += [f"also asserted by {fn} (kind is neither oracle nor regression)" for fn in others]
    return " | ".join(parts)


def dual_oracle_notes(notes, dual):
    """A `notes` callable for the families that mark every dual-oracle feature the same way.

    Four of them assert the same feature against both IBSI and mirp on purpose -- IBSI fixes the
    DEFINITION at its published three-significant-figure precision, mirp fixes the DIGITS at the
    exact tier -- so the notes say so on every such feature rather than only where NOTE has an
    entry. An explicit NOTE still wins, because it says something this default cannot.
    """
    def note(feature, cov):
        if feature in notes:
            return notes[feature]
        return dual if len(cov.oracles.get(feature, ())) > 1 else ""
    return note


def _test_all():
    with open(TEST_ALL, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def unregistered_tests(fam, cov):
    """gtest functions that exist but no TEST() in test_all.cc calls - they never run.

    Only the C++ headers are checked; pytest collects the .py functions by name. 3D GLDZM is why
    this check matters: 3GLDZM_ZDM carried a golden with no function and no registration, so a
    value 14.5x off could not fail.
    """
    registered = set(re.findall(r"(" + fam.fn_prefix + r"_\w+)\s*\(\s*\)", _test_all()))
    return sorted(fn for fn, src in cov.where.items()
                  if src.endswith(".h") and fn not in registered)


def _braced(text, start):
    """The body of the block whose opening `{` is at `start`."""
    depth, i = 1, start + 1
    while i < len(text) and depth:
        depth += (text[i] == "{") - (text[i] == "}")
        i += 1
    return text[start + 1:i - 1]


def oracle_token(fam, fn):
    """-> the oracle a function asserts against, or None if its kind is not an oracle at all.

    SPEC 2 puts the kind in the name suffix, so the suffix is the answer for all but the handful of
    functions a family has to name outright. This is what lets a row's CLAIMED oracle be checked
    against the function its `test_name` resolves to: the feature-wide `oracles` set says some test
    asserts the feature under that oracle, which is a different statement and a weaker one.
    """
    return fam.fn_oracle.get(fn) or fam.oracle_suffix.get(fn.rsplit("_", 1)[-1])


def case_to_fns(fam, cov):
    """-> {gtest case name: the scanned functions its body calls}.

    test_all.cc registers `TEST(SUITE, CASE) { ASSERT_NO_THROW(fn()); }`, and `where` already maps a
    test function to the file that defines it, so the two compose into case -> function -> file.
    That is what lets a row's test_name be read as the assertion it names rather than as a string.

    The body is brace-matched rather than read to the first newline-then-`}`: a fifth of the
    registrations are written on one line, and a pattern that has to reach a `}` at the start of a
    line runs straight past those into the next multi-line case, so the case resolves to a function
    it never calls. The families reading this today all register over several lines, so nothing was
    mis-resolved; a family that registered on one line would have been, and silently.
    """
    text = _test_all()
    out = {}
    for m in re.finditer(r"TEST\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*\{", text):
        fns = [fn for fn in re.findall(r"(" + fam.fn_prefix + r"_\w+)\s*\(\s*\)",
                                       _braced(text, m.end() - 1))
               if fn in cov.where]
        if fns:
            out[f"{m.group(1)}.{m.group(2)}"] = fns
    return out


def case_to_file(fam, cov):
    """-> {gtest case name: the source file defining the function it calls}.

    A case registers one function in this tree; where several are called the last one wins, as it
    always has.
    """
    return {case: cov.where[fns[-1]] for case, fns in case_to_fns(fam, cov).items()}


def pytest_invariant_row(cov, r):
    """-> True for an invariant row backed by a pytest `_invariant` case in a file it names.

    Such a row has no gtest case for `test_name` to hold, so the file is what identifies it.
    """
    claimed = set(r["current_test"].split(";"))
    return r["status"] == "invariant" and any(
        fn.endswith("_invariant") and cov.where[fn].endswith(".py") and cov.where[fn] in claimed
        for fn in cov.other.get(r["feature"], ()))


def disagreements(fam, cov):
    out = []
    cases = case_to_file(fam, cov) if fam.checks & IDENTITY_CHECKS else {}
    claimed_by_feature = {}
    for r in cov.rows:
        f = r["feature"]
        covering = (cov.asserted.get(f, set()) | cov.regression.get(f, set())
                    | cov.other.get(f, set()))
        files = {cov.where[fn] for fn in covering}
        claimed = {t for t in r["current_test"].split(";") if t}
        claimed_by_feature.setdefault(f, set()).update(claimed)

        if "vetted_no_oracle" in fam.checks and r["status"] == "vetted" and not cov.asserted.get(f):
            out.append(f"{f}: status=vetted but no oracle test asserts it")
        if "oracle_mismatch" in fam.checks and r["oracle"]                 and r["oracle"] not in cov.oracles.get(f, set()):
            out.append(f"{f}: registry oracle={r['oracle']!r} but the tests asserting it are "
                       f"{sorted(cov.oracles.get(f, ())) or 'none'}")
        if "no_oracle_claimed" in fam.checks and not r["oracle"] and cov.oracles.get(f):
            out.append(f"{f}: registry claims no oracle but {sorted(cov.oracles[f])} test(s) assert "
                       f"it under an oracle-suffixed name")
        if "oracle_file" in fam.checks and r["oracle"]:
            oracle_files = {cov.where[fn] for fn in cov.asserted.get(f, set())
                            if fam.oracle_suffix.get(fn.rsplit("_", 1)[-1]) == r["oracle"]}
            if oracle_files and not (claimed & oracle_files):
                out.append(f"{f}: oracle={r['oracle']!r} row omits its assertion file "
                           f"{sorted(oracle_files)}")
        if "stale_current" in fam.checks:
            for stale in sorted(claimed - files):
                out.append(f"{f}: current_test names {stale}, which covers nothing for it")
        for named in sorted(claimed & set(fam.uncredited)):
            out.append(f"{f}: current_test names {named}, which is uncredited on purpose - "
                       f"{fam.uncredited[named]}")
        if "missing_current" in fam.checks and fam.current_scope == "row":
            for gap in sorted(files - claimed - fam.current_exempt - set(fam.uncredited)):
                out.append(f"{f}: {gap} covers it but current_test omits it")

        # The row describes one assertion, so its two identifiers must agree: the file named in
        # current_test is the file the case named in test_name is defined in.
        name = r.get("test_name", "")
        if not name:
            if "missing_test_name" in fam.checks and not pytest_invariant_row(cov, r):
                out.append(f"{f}: no test_name, so current_test names an assertion nothing identifies")
        elif "unresolved_test_name" in fam.checks and name not in cases:
            out.append(f"{f}: test_name {name} resolves to no registered case in test_all.cc")
        elif "test_name_file" in fam.checks and name in cases and cases[name] not in claimed:
            out.append(f"{f}: test_name {name} is defined in {cases[name]}, which current_test "
                       f"({r['current_test'] or 'empty'}) does not name")

    if "missing_current" in fam.checks and fam.current_scope == "feature":
        for f in {r["feature"] for r in cov.rows}:
            covering = (cov.asserted.get(f, set()) | cov.regression.get(f, set())
                        | cov.other.get(f, set()))
            files = {cov.where[fn] for fn in covering}
            for gap in sorted(files - claimed_by_feature.get(f, set())):
                out.append(f"{f}: {gap} covers it but current_test omits it")
    return out


def unclaimed_assertions(fam, cov):
    """Assertions of a kind that no row of their feature records, and `unclaimed` entries left over."""
    # mechanics records no row: such a case claims nothing about a value (SPEC 2)
    # every SPEC 4 token claims a value, whether or not the family declares it as its own
    claiming = ALLOWED_ORACLES | set(fam.oracle_suffix.values()) | {"regression", "invariant"}
    recorded, found = {}, {}
    for r in cov.rows:
        recorded.setdefault(r["feature"], set()).add(r["oracle"] or r["status"])
    for bucket in (cov.asserted, cov.regression, cov.other):
        for feat, fns in bucket.items():
            for fn in fns:
                kind = oracle_token(fam, fn) or fn.rsplit("_", 1)[-1]
                if kind not in claiming or kind in recorded.get(feat, ()):
                    continue
                found.setdefault(kind, {}).setdefault(feat, set()).add(fn)
    out = []
    for kind, feats in sorted(found.items()):
        known = fam.unclaimed.get(kind, ())
        for feat in sorted(feats):
            if known != "*" and feat not in known:
                out.append(f"{feat}: {sorted(feats[feat])} assert it but no registry row records a "
                           f"{kind} assertion")
    for kind, known in sorted(fam.unclaimed.items()):
        left = [] if kind in found else [kind]
        if known != "*":
            left = sorted(set(known) - set(found.get(kind, ())))
        out += [f"{name}: listed under unclaimed[{kind!r}], but no such gap is left" for name in left]
    return out


def problems(fam, cov):
    """The built-in checks, then the family's own, then the never-runs sweep.

    extra_problems comes before the sweep because a family that replaces the built-in checks
    entirely -- 2D NGTDM reads `current_test` per test KIND rather than per feature -- still wants
    the sweep reported last, where every other family has it.
    """
    out = disagreements(fam, cov)
    if fam.extra_problems:
        out += fam.extra_problems(fam, cov)
    out += unclaimed_assertions(fam, cov)
    if "unregistered" in fam.checks:
        out += [f"{fn}: defined but no TEST() in test_all.cc calls it, so it never runs"
                for fn in unregistered_tests(fam, cov)]
    return out


def coverage(fam):
    """-> Coverage, the family's registry rows and what its sources assert about them."""
    rows = registry_rows(fam)
    names = {r["feature"] for r in rows}
    feat_re = feature_re(names, fam.boundary)
    if fam.collect_override:
        return Coverage(rows, *fam.collect_override(fam, feat_re))
    return Coverage(rows, *collect(fam, feat_re, names))


def run(fam, argv=None):
    """Run the family's acceptance checks; exit status 1 on any problem.

    `--check` is accepted and is what the recorded commands spell; there is no other mode, because
    the scan's output lives in `report_output.csv` and `report_features.py` is what writes it.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="run the acceptance checks (the only mode)")
    ap.parse_args(argv)

    cov = coverage(fam)
    probs = problems(fam, cov)
    n = len(cov.rows) if fam.count_noun == "rows" else len(cov.features(fam.order))
    for p in probs:
        print("ERROR:", p)
    print(f"checked {n} {fam.count_noun}: "
          f"{'clean' if not probs else str(len(probs)) + ' problem(s)'}")
    if fam.extra_summary:
        extra = fam.extra_summary(cov)
        if extra:
            print(extra)
    return 1 if probs else 0
