"""OFFLINE analytic oracle for the mean features of NGLDM and GLDZM, 2D and 3D.

    python tests/vetting/oracles/gen_texture_means_analytic.py           (from the repository root)
    python tests/vetting/oracles/gen_texture_means_analytic.py --check   (verify only, no tables)

NGLDM_GLM, NGLDM_DCM, GLDZM_GLM, GLDZM_ZDM and their 3D twins are the grey-level mean and the
dependence-count or zone-distance mean of the family's matrix. No tool in the catalog has a column
for them, but each is a closed form over a matrix MIRP is already compared on:

    mean = sum over the matrix entries of (level or count or distance) / number of entries

Both sums are integers, so every golden is pinned as an exact ratio of two integers.

WHAT MAKES THIS AN ORACLE. The matrices are built here from the IBSI definitions, on the fixtures
the C++ tests load, with none of Nyxus' code or output:

  1. The matrix is the one MIRP builds. Every MIRP value pinned for the family at the same fixture
     and configuration, all 16 or 17 features of it, is recomputed from this matrix and has to match.
  2. The mean is the one MIRP uses. A variance is the second moment less the squared mean, and MIRP
     emits both, so sqrt(second moment - variance) of its pinned values is the mean inside MIRP's
     own variance. It has to match wherever the pins are one ROI's values. The 2D NGLDM pins are
     averages over four slices, which that identity does not hold for, so there step 1 stands alone.
  3. The goldens in the C++ headers are the integer ratios computed here, numerator and denominator.

A ROI with pixels of grey level 0 is where the number of entries, which both means divide by, parts
from the number of entries at a nonzero level. There the matrix is tied to MIRP by the three features
MIRP can be asked about, over the entries of nonzero level.

Configurations (config_recipes.md): ngldm.mirp_level_zero_depth4,
ngldm3d.mirp_volmin_level_zero_depth8, gldzm.ibsi_phantom_2d, ngldm.ibsi_phantom_2d,
gldzm3d.mirp_compat_phantom, gldzm3d.mirp_compat_phantom_radiomics (the same grey levels, so the
same goldens), ngldm3d.mirp_samelevels and ngldm3d.mirp_ibsi_rawlevels. At ngldm3d.mirp_samelevels and
at the two level-zero configurations the grey levels are Nyxus' binning reproduced in numpy, so those
cells cover the matrix and the mean and not the binning; the other cells do not bin, or bin to the
identity. The negative control for that gap at ngldm3d.mirp_samelevels takes the same two means over
IBSI's fixed bin number at 64 bins, which is how MIRP would bin the ROI, and prints how far they land
from the goldens.

Needs numpy only; no reference tool runs. Exits non-zero on any mismatch. Run offline; CI never
invokes it.
"""
import argparse
import importlib.util
import math
import os
import re
import sys
from itertools import product

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
RELTOL = 1e-12      # float summation order only; both sides evaluate one formula over one matrix


def _helper(name):
    """A sibling module from this directory, loaded by path. None of those used here runs mirp."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- the matrices, as one (level, count or distance) pair per entry ------------------------------

def shifts(ndim):
    """The 8 or 26 neighbours at Chebyshev distance 1."""
    return [s for s in product((-1, 0, 1), repeat=ndim) if any(s)]


def ngldm_entries(levels, roi):
    """-> (levels, dependence counts), one entry per ROI pixel.

    The count is the pixel itself plus its neighbours in the ROI at the same level (IBSI NGLDM at
    distance 1, coarseness 0).
    """
    lv = np.pad(levels, 1)
    m = np.pad(roi, 1)
    count = np.ones(lv.shape, np.int64)
    for s in shifts(lv.ndim):
        # the one-cell pad keeps np.roll's wrap-around off the ROI
        axes = tuple(range(lv.ndim))
        count += np.roll(m, s, axes) & (np.roll(lv, s, axes) == lv)
    return lv[m].astype(np.int64), count[m]


def gldzm_entries(levels, roi):
    """-> (levels, zone distances), one entry per zone.

    A zone is an 8- or 26-connected component of one level in the ROI. Its distance is the smallest
    city-block distance from any of its pixels to the outside of the ROI, 1 on the ROI's edge.
    """
    lv = np.pad(levels, 1)
    m = np.pad(roi, 1)

    # a pixel's distance is the number of 4- or 6-neighbour erosions it takes to remove it
    dist = np.zeros(lv.shape, np.int64)
    left = m.copy()
    while left.any():
        dist += left
        kept = left.copy()
        for axis in range(lv.ndim):
            kept &= np.roll(left, 1, axis) & np.roll(left, -1, axis)
        left = kept

    out = []
    todo = {tuple(int(v) for v in p) for p in np.argwhere(m)}
    while todo:
        first = todo.pop()
        level, nearest, stack = int(lv[first]), int(dist[first]), [first]
        while stack:
            p = stack.pop()
            for s in shifts(lv.ndim):
                q = tuple(a + b for a, b in zip(p, s))
                if q in todo and lv[q] == level:
                    todo.remove(q)
                    stack.append(q)
                    nearest = min(nearest, int(dist[q]))
        out.append((level, nearest))
    arr = np.array(out, np.int64)
    return arr[:, 0], arr[:, 1]


# --- the features over a matrix ------------------------------------------------------------------

def mirp_features(g, j, n_pixels, family):
    """-> every feature MIRP and Nyxus share, from the (level, count or distance) pairs."""
    n = len(g)
    cells = np.unique(np.stack([g, j]), axis=1, return_counts=True)[1] / n
    row = np.unique(g, return_counts=True)[1].astype(float)
    col = np.unique(j, return_counts=True)[1].astype(float)
    g, j = g.astype(float), j.astype(float)

    def variance(v):
        return float(np.mean((v - v.mean()) ** 2))

    shared = {
        "low_j": np.mean(1 / j**2), "high_j": np.mean(j**2),
        "low_g": np.mean(1 / g**2), "high_g": np.mean(g**2),
        "low_j_low_g": np.mean(1 / (j**2 * g**2)), "low_j_high_g": np.mean(g**2 / j**2),
        "high_j_low_g": np.mean(j**2 / g**2), "high_j_high_g": np.mean(j**2 * g**2),
        "glnu": np.sum(row**2) / n, "glnun": np.sum(row**2) / n**2,
        "jnu": np.sum(col**2) / n, "jnun": np.sum(col**2) / n**2,
        "perc": n / n_pixels, "glv": variance(g), "jv": variance(j),
        "entropy": -np.sum(cells * np.log2(cells)), "energy": np.sum(cells**2),
    }
    names = {
        "NGLDM": {"LDE": "low_j", "HDE": "high_j", "LGLCE": "low_g", "HGLCE": "high_g",
                  "LDLGLE": "low_j_low_g", "LDHGLE": "low_j_high_g",
                  "HDLGLE": "high_j_low_g", "HDHGLE": "high_j_high_g",
                  "GLNU": "glnu", "GLNUN": "glnun", "DCNU": "jnu", "DCNUN": "jnun",
                  "DCP": "perc", "GLV": "glv", "DCV": "jv", "DCENT": "entropy", "DCENE": "energy"},
        "GLDZM": {"SDE": "low_j", "LDE": "high_j", "LGLZE": "low_g", "HGLZE": "high_g",
                  "SDLGLE": "low_j_low_g", "SDHGLE": "low_j_high_g",
                  "LDLGLE": "high_j_low_g", "LDHGLE": "high_j_high_g",
                  "GLNU": "glnu", "GLNUN": "glnun", "ZDNU": "jnu", "ZDNUN": "jnun",
                  "ZP": "perc", "GLV": "glv", "ZDV": "jv", "ZDE": "entropy"},
    }[family]
    return {nyxus: float(shared[key]) for nyxus, key in names.items()}


# the section of the 3D NGLDM vetting report that quotes MIRP's values over its own 64 bins
FBN64_TABLE = "## Result at `ngldm3d.mirp_fbn64` -- MIRP discretises"

# the second moment and the variance MIRP emits for each mean
MOMENTS = {"NGLDM": {"GLM": ("HGLCE", "GLV"), "DCM": ("HDE", "DCV")},
           "GLDZM": {"GLM": ("HGLZE", "GLV"), "ZDM": ("LDE", "ZDV")}}


# --- the pins ------------------------------------------------------------------------------------

def table_body(header, table):
    txt = open(os.path.join(TESTS, header), encoding="utf-8", errors="replace").read()
    txt = re.sub(r"//[^\n]*", "", txt)          # a commented-out golden is not a pin
    m = re.search(r"\b" + re.escape(table) + r"\s*\{(.*?)\};", txt, re.S)
    if not m:
        raise RuntimeError(f"table {table} not found in {header}")
    return m.group(1)


def value_pins(header, table):
    """-> {feature: value} of a table of decimal goldens."""
    body = table_body(header, table)
    pins = {n: float(v) for n, v in
            re.findall(r'\{\s*"(\w+)"\s*,\s*([-0-9.eE+]+)\s*\}', body)}
    if len(pins) != body.count('"') // 2:
        raise RuntimeError(f"{table} in {header} holds an entry that is not a decimal golden")
    return pins


def ratio_pins(header, table):
    """-> {feature: (numerator, denominator)} of a table of integer-ratio goldens, `{"F", N. / D.}` in
    a C++ header and `"F": N / D` in a pytest dict.
    """
    if header.endswith(".py"):
        txt = open(os.path.join(TESTS, header), encoding="utf-8").read()
        m = re.search(r"^" + re.escape(table) + r"\s*=\s*\{(.*?)\}", re.sub(r"#[^\n]*", "", txt),
                      re.S | re.M)
        if not m:
            raise RuntimeError(f"table {table} not found in {header}")
        body, entry = m.group(1), r'"(\w+)"\s*:\s*(\d+)\s*/\s*(\d+)'
    else:
        body = table_body(header, table)
        entry = r'\{\s*"(\w+)"\s*,\s*(\d+)\.\s*/\s*(\d+)\.\s*\}'
    pins = {n: (int(a), int(b)) for n, a, b in re.findall(entry, body)}
    if len(pins) != body.count('"') // 2:
        raise RuntimeError(f"{table} in {header} holds an entry that is not an integer ratio")
    return pins


class Tally:
    def __init__(self):
        self.ok = self.bad = 0

    def check(self, good, text):
        self.ok, self.bad = self.ok + bool(good), self.bad + (not good)
        if not good:
            print("  FAIL " + text)

    def close(self, have, want, text):
        rel = abs(have - want) / max(abs(want), 1e-300)
        self.check(rel <= RELTOL, f"{text}: computed {have!r}, pinned {want!r}, rel {rel:.3g}")
        return rel


def same_features(tally, got, pins, label, unpinned=()):
    """Every feature computed has a MIRP pin, `unpinned` aside, and every pin is computed."""
    want = set(got) - set(unpinned)
    tally.check(set(pins) == want, f"{label}: MIRP pins differ from the family's features by "
                                   f"{sorted(set(pins) ^ want)}")


def vet(tally, family, prefix, entries, n_pixels, mirp, label, unpinned=()):
    """Checks one ROI's matrix against MIRP's pins. -> {mean feature: (numerator, denominator)}.

    `mirp` is None where MIRP's values are not pinned for the ROI on its own.
    """
    g, j = entries
    got = mirp_features(g, j, n_pixels, family)
    if mirp is not None:
        same_features(tally, got, mirp, label, unpinned)
        mirp = {k: v for k, v in mirp.items() if k in got}
    if mirp:
        worst = max(tally.close(got[k], mirp[k], f"{label} {k}") for k in mirp)
        print(f"  {label}: {len(mirp)} MIRP pins reproduced, worst rel {worst:.2g}")
    ratios = {}
    for (name, (second, var)), total in zip(MOMENTS[family].items(), (int(g.sum()), int(j.sum()))):
        ratios[prefix + name] = (total, len(g))
        if mirp and second in mirp and var in mirp:
            tally.close(total / len(g), math.sqrt(mirp[second] - mirp[var]),
                        f"{label} {name} against sqrt({second} - {var}) of MIRP's pins")
    return ratios


def vet_mean(tally, per_slice, pins):
    """Checks the mean over the slices of every feature against MIRP's four-slice pins."""
    same_features(tally, per_slice[0], pins, "four-slice mean")
    pins = {k: v for k, v in pins.items() if k in per_slice[0]}
    if pins:
        worst = max(tally.close(float(np.mean([s[k] for s in per_slice])), pins[k], f"mean {k}")
                    for k in pins)
        print(f"  four-slice mean: {len(pins)} MIRP pins reproduced, worst rel {worst:.2g}")


def vet_level_zero(tally, prefix, entries, mirp, label):
    """A ROI with pixels of grey level 0. -> {mean feature: (numerator, denominator)} over every entry.

    MIRP refuses a level below 1, so `mirp` pins the three features that divide by the squared level
    over the entries of nonzero level. A dependence count reads neighbours of its own level only, so
    those entries are the same with the level-0 pixels in the ROI or out of it.
    """
    g, j = entries
    nonzero = g > 0
    tally.check(not nonzero.all(), f"{label}: no ROI pixel is at grey level 0")
    got = mirp_features(g[nonzero], j[nonzero], int(nonzero.sum()), "NGLDM")
    tally.check(set(mirp) == {"LGLCE", "LDLGLE", "HDLGLE"}, f"{label}: MIRP pins {sorted(mirp)}")
    worst = max(tally.close(got[k], mirp[k], f"{label} {k}") for k in mirp)
    print(f"  {label}: {len(mirp)} MIRP pins reproduced, worst rel {worst:.2g}")
    return {prefix + "GLM": (int(g.sum()), len(g)), prefix + "DCM": (int(j.sum()), len(g))}


def strip(pins, prefix, suffix=""):
    return {k[len(prefix):len(k) - len(suffix)]: v for k, v in pins.items()
            if k.startswith(prefix) and k.endswith(suffix)}


def cells(tally):
    """-> [(header, table, {feature: (numerator, denominator)})], every matrix vetted on the way."""
    out = []
    slices = [(lv, m > 0) for lv, m in _helper("ibsi_phantom").phantom_slices()]

    print("# gldzm.ibsi_phantom_2d")
    pins = value_pins("test_2d_gldzm_mirp.h", "gldzm_2d_mirp_slice_ref_vals")
    got, per_slice = {}, []
    for z, (lv, m) in enumerate(slices, 1):
        e = gldzm_entries(lv, m)
        per_slice.append(mirp_features(*e, int(m.sum()), "GLDZM"))
        r = vet(tally, "GLDZM", "GLDZM_", e, int(m.sum()),
                strip(pins, "GLDZM_", f"_z{z}"), f"z{z}")
        got.update({f"{k}_z{z}": v for k, v in r.items()})
    vet_mean(tally, per_slice,
             strip(value_pins("test_2d_gldzm_mirp.h", "gldzm_2d_mirp_ref_vals"), "GLDZM_"))
    out.append(("test_2d_gldzm_analytic.h", "gldzm_2d_analytic_ref_vals", got))

    print("# ngldm.ibsi_phantom_2d")
    pins = strip(value_pins("test_2d_ngldm_mirp.h", "ngldm_2d_mirp_ref_vals"), "NGLDM_")
    got, per_slice = {}, []
    for z, (lv, m) in enumerate(slices, 1):
        e = ngldm_entries(lv, m)
        per_slice.append(mirp_features(*e, int(m.sum()), "NGLDM"))
        r = vet(tally, "NGLDM", "NGLDM_", e, int(m.sum()), None, f"z{z}")
        got.update({f"{k}_z{z}": v for k, v in r.items()})
    vet_mean(tally, per_slice, pins)
    out.append(("test_2d_ngldm_analytic.h", "ngldm_2d_analytic_ref_vals", got))

    print("# ngldm.mirp_level_zero_depth4")
    img, msk = _helper("square8_inroi_zeros").square8_inroi_zeros(True)
    x = img.astype(np.int64)
    m = (msk > 0) & (x > 0)             # a ROI pixel of intensity 0 is background by default
    lv = 4 * x // int(x[m].max())       # NGLDM's own scheme for a positive GREYDEPTH
    pins = strip(value_pins("test_2d_ngldm_mirp.h", "ngldm_2d_mirp_level_zero_ref_vals"), "NGLDM_")
    got = vet_level_zero(tally, "NGLDM_", ngldm_entries(lv, m), pins, "slice")
    out.append(("test_2d_ngldm_analytic.h", "ngldm_2d_analytic_level_zero_ref_vals", got))

    print("# ngldm3d.mirp_volmin_level_zero_depth8")
    ng = _helper("gen_ngldm3d_mirp")
    volmin = _helper("volmin_phantom")
    inten, _, mask = volmin.build()
    m = mask == volmin.LABEL
    x = ng.nyxus_raw_levels(inten).astype(np.int64)
    lv = 8 * x // int(x[m].max())
    pins = strip(ng.parse_py_pins(ng.VOLMIN_TEST, "NGLDM_3D_LEVEL_ZERO_DEPTH8_MIRP"), "3NGLDM_")
    got = vet_level_zero(tally, "3NGLDM_", ngldm_entries(lv, m), pins, "volume")
    out.append((os.path.join("python", "test_3d_ngldm_analytic.py"),
                "NGLDM_3D_LEVEL_ZERO_DEPTH8_ANALYTIC", got))

    print("# gldzm3d.mirp_compat_phantom, gldzm3d.mirp_compat_phantom_radiomics")
    gz = _helper("gen_gldzm3d_mirp")
    lv = gz.read_nifti(gz.COMPAT_INTEN)[0].astype(np.int64)
    m = gz.read_nifti(gz.COMPAT_MASK)[0] == gz.LABEL
    # the radiomics cell bins at 8: over this fixture's levels 1..8 that is the identity
    lo, hi = int(lv[m].min()), int(lv[m].max())
    binned = np.minimum(8 * (lv - lo) // (hi - lo) + 1, 8)
    tally.check(np.array_equal(binned[m], lv[m]), "8 bins are not the identity on this fixture")
    pins = strip(value_pins("test_3d_gldzm_mirp.h", "gldzm_3d_mirp_ref_vals"), "3GLDZM_")
    got = vet(tally, "GLDZM", "3GLDZM_", gldzm_entries(lv, m), int(m.sum()), pins, "volume")
    out.append(("test_3d_gldzm_analytic.h", "gldzm_3d_analytic_ref_vals", got))

    inten = ng.read_nifti(ng.INTEN)[0]
    m = ng.read_nifti(ng.MASK)[0] == ng.LABEL
    for recipe, lv, mirp_table, table in (
            ("ngldm3d.mirp_samelevels", ng.nyxus_grey_levels(inten, m),
             "ngldm_3d_mirp_ref_vals", "ngldm_3d_analytic_ref_vals"),
            ("ngldm3d.mirp_ibsi_rawlevels", ng.nyxus_raw_levels(inten),
             "ngldm_3d_mirp_ibsi_ref_vals", "ngldm_3d_analytic_ibsi_ref_vals")):
        print("# " + recipe)
        pins = strip(value_pins("test_3d_ngldm_mirp.h", mirp_table), "3NGLDM_")
        # 3NGLDM_DCP is 1 by definition here, so the MIRP header leaves it out
        got = vet(tally, "NGLDM", "3NGLDM_", ngldm_entries(lv.astype(np.int64), m), int(m.sum()),
                  pins, "volume", unpinned=("DCP",))
        if recipe == "ngldm3d.mirp_samelevels":
            report = open(ng.REPORT, encoding="utf-8").read()
            binning_control(tally, ng.nyxus_raw_levels(inten).astype(np.int64), m, got,
                            ng.parse_report(report, FBN64_TABLE))
        out.append(("test_3d_ngldm_analytic.h", table, got))
    return out


def binning_control(tally, raw, m, ratios, mirp):
    """The negative control of ngldm3d.mirp_samelevels: the means over levels Nyxus' binning has no
    part in, IBSI's fixed bin number at 64 bins.

    They have to be the means inside the variances MIRP measured at ngldm3d.mirp_fbn64, `mirp`, and to
    miss the goldens: a mean that hit both could not tell the two binnings apart on this fixture.
    """
    lo, hi = int(raw[m].min()), int(raw[m].max())
    lv = np.where(m, np.minimum(64 * (raw - lo) // (hi - lo) + 1, 64), 0)
    g, j = ngldm_entries(lv, m)
    for name, total in (("3NGLDM_GLM", int(g.sum())), ("3NGLDM_DCM", int(j.sum()))):
        a, b = ratios[name]
        control, golden = total / len(g), a / b
        gap = abs(control - golden) / golden
        print(f"  negative control, 64 fixed bins: {name} {control:.6g} against {golden:.6g}, "
              f"rel {gap:.2g}")
        tally.check(gap > 1e-6, f"{name} cannot tell the two binnings apart on this fixture")
        second, var = MOMENTS["NGLDM"][name[len("3NGLDM_"):]]
        inside = math.sqrt(mirp["3NGLDM_" + second][1] - mirp["3NGLDM_" + var][1])
        # the report quotes six significant figures
        tally.check(abs(control - inside) <= 1e-5 * inside,
                    f"{name} over 64 fixed bins: computed {control!r}, inside MIRP's variance {inside!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="verify the pins without printing the paste-ready tables")
    args = ap.parse_args()

    tally = Tally()
    tables = cells(tally)
    for header, table, got in tables:
        if not args.check:
            print(f"\n# paste-ready {table}, {header}")
            for name, (a, b) in got.items():
                if header.endswith(".py"):
                    print(f'    "{name}": {a} / {b},\t# {a / b!r}')
                else:
                    print(f'\t{{"{name}", {a}. / {b}.}},\t// {a / b!r}')
        if not os.path.exists(os.path.join(TESTS, header)):
            tally.check(False, f"{header} does not exist, so {table} is pinned nowhere")
            continue
        pins = ratio_pins(header, table)
        for name in sorted(set(pins) | set(got)):
            tally.check(pins.get(name) == got.get(name),
                        f"{table} {name}: computed {got.get(name)}, pinned {pins.get(name)}")

    print(f"\n{tally.ok} verified, {tally.bad} failed")
    return 1 if tally.bad else 0


if __name__ == "__main__":
    sys.exit(main())
