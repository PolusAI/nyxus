"""OFFLINE CellProfiler oracle for the 2D radial intensity distribution
(FRAC_AT_D, MEAN_FRAC, RADIAL_CV; SPEC 4, oracle=cellprofiler).

Runs the real cellprofiler.modules.measureobjectintensitydistribution module at 8 scaled radial bins
on the fixture `radial_2d_cp_{mask,intensity}` (tests/test_2d_radial_common.h) and compares it with
the 24 values pinned in tests/test_2d_radial_cellprofiler.h. `--print` writes that table instead.

It also rebuilds the three measurements from their published definitions with numpy and scipy alone,
which must give the module's values, and with the centre rule Nyxus documents (the smallest (y, x) of
the pixels farthest from the background) the 24 values pinned for the shape2d fixture in
tests/test_2d_radial_regression.h. That fixture cannot be compared with the module itself: 8 of its
26 pixels are tied for the centre, and which one the module takes depends on the padding.

Nothing here carries a copy of a fixture or of a pin; both are parsed out of the C++ headers.

Environment: a dedicated CellProfiler env is required (cellprofiler 4.2.8 + cellprofiler-core +
centrosome, headless, python 3.9). CI never invokes it -- CellProfiler is not a runtime dependency.
On Windows the interpreter's working directory must be on the SAME DRIVE as the cellprofiler package
or importing the module raises ValueError from os.path.relpath; see tests/vetting/TOOLS.md.
`--skip-cellprofiler` runs the rebuild alone and needs numpy and scipy only.

Provenance: tool=cellprofiler, version=4.2.8 (module package) / cellprofiler-core 4.2.8.1; python
3.9; MeasureObjectIntensityDistribution, center_choice="These objects", bin_count=8,
wants_scaled=True, zernikes off. generator=tests/vetting/oracles/gen_radial_cellprofiler.py. Run
offline.

    conda run -n nyxus_cellprofiler python tests/vetting/oracles/gen_radial_cellprofiler.py
"""
import argparse
import heapq
import math
import os
import re
import warnings

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.normpath(os.path.join(HERE, "..", ".."))

NBINS = 8
PAD = 3          # keeps the ROI off the label-image border, which CP does not treat as an edge
SCALE = 1024.0   # CP images live in [0, 1]; a power of two keeps every grey level exact in float32
FEATURES = ("FRAC_AT_D", "MEAN_FRAC", "RADIAL_CV")
CP_NAME = {"FRAC_AT_D": "FracAtD", "MEAN_FRAC": "MeanFrac", "RADIAL_CV": "RadialCV"}

# The versions the docstring above and the audit report claim these numbers came from. Read back
# from the installed distributions on every run by check_versions(), so a report that says 4.2.8
# has to have been produced by 4.2.8.
RECORDED_VERSIONS = {
    "cellprofiler": "4.2.8",
    "cellprofiler-core": "4.2.8.1",
    "centrosome": "1.2.3",
    "numpy": "1.26.4",
    "scipy": "1.10.1",
}

# The registry's tolerance for the three rows. The module accumulates in float32, which leaves it up to
# 4.4e-8 off the same definitions in double precision
CP_BAND = 1e-6
# The shape2d regression pins, which are Nyxus' own double-precision output
PIN_BAND = 1e-9


# ---------------------------------------------------------------------------- parsing

def _read(relpath):
    with open(os.path.join(TESTS, relpath), "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _braced_body(src, start):
    """The text between the brace at/after `start` and its matching close.

    Counts braces rather than matching with a non-greedy regex, which eats the last
    entry's closing brace and silently drops it.
    """
    i = src.index("{", start)
    depth, j = 0, i
    while j < len(src):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[i + 1:j]
        j += 1
    raise SystemExit("unbalanced braces while parsing a reference table")


def _table(relpath, name):
    """The braced initializer of the table 'name' in a header."""
    src = _read(relpath)
    m = re.search(r"\b%s\s*(?:\[\w*\]\s*)*=?\s*\{" % name, src)
    if not m:
        raise SystemExit("cannot find %s in %s" % (name, relpath))
    return _braced_body(src, m.end() - 1)


def parse_cp_fixture():
    """(mask, intensity) of the oracle fixture, as arrays padded by PAD."""
    rows = re.findall(r'"([.#]+)"', _table("test_2d_radial_common.h", "radial_2d_cp_mask"))
    mask = np.array([[c == "#" for c in r] for r in rows])
    img = np.array([[int(v) for v in r.split(",")] for r in
                    re.findall(r"\{([\d,\s]+)\}", _table("test_2d_radial_common.h", "radial_2d_cp_intensity"))])
    if mask.shape != img.shape:
        raise SystemExit("the fixture's mask is %s and its intensity %s" % (mask.shape, img.shape))
    return np.pad(mask, PAD), np.pad(img, PAD)


def parse_shape2d_fixture():
    """(mask, intensity) of the shape2d fixture of test_data.h, as arrays padded by PAD."""
    out = []
    for name in ("shape2d_morphology_mask", "shape2d_morphology_intensity"):
        t = np.array([[int(v) for v in m] for m in
                      re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}", _table("test_data.h", name))])
        a = np.zeros((t[:, 1].max() + 1, t[:, 0].max() + 1), dtype=int)
        a[t[:, 1], t[:, 0]] = t[:, 2]
        out.append(np.pad(a, PAD))
    return out[0] > 0, out[1]


def parse_pins(relpath, table):
    """The three 8-entry vectors of a reference table."""
    pins = {name: [float(v) for v in re.findall(r"[-+0-9.eE]+", values)]
            for name, values in re.findall(r'\{\s*"(\w+)"\s*,\s*\{([^}]*)\}', _table(relpath, table))}
    if sorted(pins) != sorted(FEATURES) or any(len(v) != NBINS for v in pins.values()):
        raise SystemExit("%s pins %s, expected %d bins of each of %s"
                         % (table, {k: len(v) for k, v in pins.items()}, NBINS, ", ".join(FEATURES)))
    return pins


# ------------------------------------------------------------------------- CellProfiler

def rebuild(mask, img):
    """The three measurements from their published definitions, numpy and scipy only.

    The distance to the edge is a Euclidean distance transform, the distance from the centre a
    Dijkstra propagation inside the mask (what propagate(weight=1) computes). Returns the values, the
    pixels tied for the centre as (y, x), of which the first is taken, and the number of pixels per
    ring; pixels no path reaches belong to no ring.
    """
    d_edge = ndimage.distance_transform_edt(mask)
    tied = [tuple(int(v) for v in p) for p in np.argwhere(d_edge == d_edge.max())]
    ci, cj = tied[0]

    d_centre = np.full(mask.shape, np.inf)
    d_centre[ci, cj] = 0.0
    pq = [(0.0, ci, cj)]
    while pq:
        d, i, j = heapq.heappop(pq)
        if d > d_centre[i, j]:
            continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                nd = d + math.hypot(di, dj)
                if mask[i + di, j + dj] and nd < d_centre[i + di, j + dj]:
                    d_centre[i + di, j + dj] = nd
                    heapq.heappush(pq, (nd, i + di, j + dj))

    i, j = np.nonzero(np.isfinite(d_centre))
    dc, v = d_centre[i, j], img[i, j].astype(float)
    ring = (dc / (dc + d_edge[i, j] + 0.001) * NBINS).astype(int)
    di, dj = i - ci, j - cj
    octant = (di > 0) + 2 * (dj > 0) + 4 * (abs(di) > abs(dj))

    count = np.bincount(ring, minlength=NBINS)
    frac = np.bincount(ring, weights=v, minlength=NBINS) / v.sum()
    mean_frac = np.divide(frac, count / count.sum(), out=np.zeros(NBINS), where=count > 0)
    cv = np.zeros(NBINS)
    for b in range(NBINS):
        means = np.array([v[(ring == b) & (octant == o)].mean() for o in range(8)
                          if ((ring == b) & (octant == o)).any()])
        if means.size and means.mean() > 0:
            cv[b] = means.std() / means.mean()
    return {"FRAC_AT_D": list(frac), "MEAN_FRAC": list(mean_frac), "RADIAL_CV": list(cv)}, tied, count


def installed_versions():
    """-> {distribution: version or None} for the packages the provenance line names."""
    try:
        from importlib.metadata import PackageNotFoundError, version   # py3.8+
    except ImportError:                                                # pragma: no cover
        from importlib_metadata import PackageNotFoundError, version
    out = {}
    for dist in RECORDED_VERSIONS:
        try:
            out[dist] = version(dist)
        except PackageNotFoundError:
            out[dist] = None
    return out


def check_versions(allow_drift):
    """Print what is actually installed, and refuse to pass its output off as another version.

    The docstring above and the audit report both name a CellProfiler version; nothing until now
    read the one that is actually importable, so a later environment could produce a run still
    presented as 4.2.8. Returns True if this run may be presented as RECORDED_VERSIONS. A missing
    distribution counts as a mismatch: an absent cellprofiler-core is not evidence that 4.2.8.1
    produced anything.
    """
    got = installed_versions()
    print("=== the CellProfiler environment this run is provenance for ===")
    bad = []
    for dist, recorded in RECORDED_VERSIONS.items():
        have = got[dist]
        same = have == recorded
        print("  %-18s recorded=%-8s installed=%-8s %s"
              % (dist, recorded, have or "MISSING", "" if same else "<-- MISMATCH"))
        if not same:
            bad.append("%s: recorded %s, installed %s" % (dist, recorded, have or "MISSING"))

    if not bad:
        print("  the run matches the recorded provenance")
        return True

    if allow_drift:
        print()
        print("  WARNING: %d version mismatch(es), continuing on --allow-version-drift." % len(bad))
        print("  The numbers below are THIS environment's and not the recorded provenance. Update")
        print("  RECORDED_VERSIONS and radial_2d_cellprofiler_vetting_report.md before quoting them.")
        return False

    print()
    print("  REFUSING to run: %s." % "; ".join(bad))
    print("  The audit report quotes this script's output as cellprofiler %s / cellprofiler-core %s."
          % (RECORDED_VERSIONS["cellprofiler"], RECORDED_VERSIONS["cellprofiler-core"]))
    print("  Install that environment (tests/vetting/TOOLS.md), or pass --allow-version-drift to")
    print("  re-probe deliberately.")
    raise SystemExit(2)


def run_cellprofiler(mask, img):
    warnings.filterwarnings("ignore")
    import cellprofiler_core.preferences as cpprefs
    cpprefs.set_headless()
    import cellprofiler_core.image as cpi
    import cellprofiler_core.measurement as cpmeas
    import cellprofiler_core.object as cpo
    import cellprofiler_core.pipeline as cpp
    import cellprofiler_core.workspace as cpw
    from cellprofiler.modules import measureobjectintensitydistribution as moid

    module = moid.MeasureObjectIntensityDistribution()
    module.images_list.value = "img"
    module.objects[0].object_name.value = "objs"
    module.bin_counts[0].bin_count.value = NBINS
    module.bin_counts[0].wants_scaled.value = True
    module.wants_zernikes.value = moid.Z_NONE

    objects = cpo.Objects()
    objects.segmented = mask.astype(np.int32)
    oset = cpo.ObjectSet()
    oset.add_objects(objects, "objs")
    imgset = cpi.ImageSetList().get_image_set(0)
    imgset.add("img", cpi.Image(img / SCALE))
    m = cpmeas.Measurements()
    module.run(cpw.Workspace(cpp.Pipeline(), module, imgset, oset, m, None))
    return {f: [float(m.get_current_measurement(
                    "objs", "RadialDistribution_%s_img_%dof%d" % (CP_NAME[f], b, NBINS))[0])
                for b in range(1, NBINS + 1)]
            for f in FEATURES}


# -------------------------------------------------------------------------------- main

def rel(a, b):
    if a == b:
        return 0.0
    if b == 0.0:
        return float("inf")
    return abs(a - b) / abs(b)


def compare(title, got, pins, band):
    """Print the 24 cells and return whether every one is within 'band' of its pin."""
    print("\n=== %s ===" % title)
    print("  %-10s %3s %24s %24s %10s" % ("feature", "bin", "computed", "pinned", "rel"))
    worst = 0.0
    for f in FEATURES:
        for i in range(NBINS):
            r = rel(got[f][i], pins[f][i])
            worst = max(worst, r)
            print("  %-10s %3d %24.17g %24.17g %10.3g%s"
                  % (f, i, got[f][i], pins[f][i], r, "" if r <= band else "  FAIL"))
    print("  worst relative difference %.3g, band %g" % (worst, band))
    return worst <= band


def print_table(values):
    for f in FEATURES:
        print('\t{"%s", {' % f)
        for k in range(0, NBINS, 4):
            print("\t\t%s," % ", ".join("%.17g" % v if v else "0.0" for v in values[f][k:k + 4]))
        print("\t}},")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true", dest="print_tables",
                    help="write the two reference tables as C++ initializers and compare nothing")
    ap.add_argument("--skip-cellprofiler", action="store_true",
                    help="run the numpy/scipy rebuild alone; needs no CP env")
    ap.add_argument("--allow-version-drift", action="store_true",
                    help="run against a CellProfiler env other than the recorded one, and say so")
    args = ap.parse_args()

    provenance_ok = args.skip_cellprofiler or check_versions(args.allow_version_drift)

    mask, img = parse_cp_fixture()
    built, tied, count = rebuild(mask, img)
    print("oracle fixture: %d ROI pixels, %d of them reached from the centre (x, y) = (%d, %d)"
          % (mask.sum(), count.sum(), tied[0][1] - PAD, tied[0][0] - PAD))
    print("  pixels per ring: %s" % ", ".join(str(int(c)) for c in count))
    ok = True
    if len(tied) != 1 or not count.all():
        print("  FAIL the centre is one of %d tied pixels, or a ring is empty: this ROI cannot vet the"
              " family" % len(tied))
        ok = False

    cp = built if args.skip_cellprofiler else run_cellprofiler(mask, img)
    small, small_tied, _ = rebuild(*parse_shape2d_fixture())

    if args.print_tables:
        print("\nradial_2d_cellprofiler_ref_vals:")
        print_table(cp)
        print("radial_2d_regression_ref_vals:")
        print_table(small)
        return 0 if ok else 1

    pins = parse_pins("test_2d_radial_cellprofiler.h", "radial_2d_cellprofiler_ref_vals")
    if not args.skip_cellprofiler:
        ok &= compare("CellProfiler MeasureObjectIntensityDistribution vs the pinned goldens", cp, pins,
                      CP_BAND)
    ok &= compare("the numpy/scipy rebuild vs the pinned goldens", built, pins, CP_BAND)
    print("\nshape2d fixture: %d pixels tied for the centre, the first of them taken" % len(small_tied))
    ok &= compare("the numpy/scipy rebuild vs the shape2d regression pins", small,
                  parse_pins("test_2d_radial_regression.h", "radial_2d_regression_ref_vals"), PIN_BAND)

    if not provenance_ok:
        print("\n  NOTE: this environment did not match the recorded provenance printed above.")
    if args.skip_cellprofiler:
        print("\n(CellProfiler itself was skipped on request)")
    print("\n%s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- do not ship"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
