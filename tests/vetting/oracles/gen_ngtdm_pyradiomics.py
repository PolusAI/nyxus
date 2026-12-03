"""OFFLINE PyRadiomics oracle for the 2D NGTDM features, on the edge ROIs.

    python tests/vetting/oracles/gen_ngtdm_pyradiomics.py        (from the repository root)

Prints the paste-ready goldens AND re-verifies every golden pinned in test_2d_ngtdm_pyradiomics.h,
exiting non-zero on any mismatch, on any pin this generator cannot produce, or on any value it
produces that the header pins nothing for.

Recipe `ngtdm.pyradiomics_edges`: the ROIs of bench_ngtdm2d_edge_rois that have no pixel without a
neighbour, read out of tests/test_2d_ngtdm_common.h by ngtdm_edge_rois.py, through RadiomicsNGTDM with
binWidth=1, distances=[1] and force2D=True (the d=1 8-neighbourhood), at the ROI's own levels and
raised by 9. PyRadiomics numbers its bins from 1 at the ROI's lowest, so the two runs must agree, which
is what lets one pin stand for Nyxus at both offsets, in IBSI mode and with no binning.

A pixel with no ROI neighbour is where PyRadiomics parts from IBSI: it keeps the pixel as a row with
s_i = 0, where IBSI, MIRP and Nyxus leave it out. The generator therefore fails on a ROI that holds
one; shape_isolated, which does, is held to MIRP by gen_ngtdm_mirp.py.

Provenance: tool=pyradiomics 3.0.1 (SimpleITK 2.3.1, Python 3.8); env=nyxus_oracle (conda, needs
Python <= 3.9); generator=tests/vetting/oracles/gen_ngtdm_pyradiomics.py. Run offline; CI never
invokes it.
"""
import importlib.util
import os
import re
import sys

import numpy
import SimpleITK as sitk
import radiomics
from radiomics import ngtdm

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
TEST_H = os.path.join(TESTS, "test_2d_ngtdm_pyradiomics.h")

TABLE = "ngtdm_2d_pyradiomics_edges_ref_vals"
ROIS = ("shape", "constant", "equal_weighted_levels")
ABSTOL = 1e-12          # several values are exactly 0 or 10^6, so the band is absolute (floored at 1)

PYRAD = {
    "NGTDM_COARSENESS": "Coarseness",
    "NGTDM_CONTRAST": "Contrast",
    "NGTDM_BUSYNESS": "Busyness",
    "NGTDM_COMPLEXITY": "Complexity",
    "NGTDM_STRENGTH": "Strength",
}


def edge_rois():
    spec = importlib.util.spec_from_file_location("ngtdm_edge_rois", os.path.join(HERE, "ngtdm_edge_rois.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def isolated_pixels(mask):
    """-> the number of ROI pixels of a (1, h, w) mask with no ROI pixel in their 8-neighbourhood."""
    m = mask[0] > 0
    h, w = m.shape
    count = 0
    for y in range(h):
        for x in range(w):
            if m[y, x] and not any(m[yy, xx] for yy in range(max(0, y - 1), min(h, y + 2))
                                   for xx in range(max(0, x - 1), min(w, x + 2)) if (yy, xx) != (y, x)):
                count += 1
    return count


def run(image, mask):
    """-> {nyxus feature: value} for one (1, h, w) ROI."""
    f = ngtdm.RadiomicsNGTDM(sitk.GetImageFromArray(image.astype(numpy.float64)),
                             sitk.GetImageFromArray(mask.astype(numpy.uint32)), label=1,
                             binWidth=1, distances=[1], force2D=True, force2Ddimension=0)
    f.enableAllFeatures()
    res = f.execute()
    return {nyx: float(res[PYRAD[nyx]]) for nyx in PYRAD}


def parse_pins(txt):
    m = re.search(re.escape(TABLE) + r"\s*\{", txt)
    if not m:
        raise RuntimeError("table %s not found in %s" % (TABLE, TEST_H))
    body = re.sub(r"//[^\n]*", "", txt[m.end():].split("};", 1)[0])
    return {n: float(v) for n, v in re.findall(r'\{\s*"(NGTDM_\w+)"\s*,\s*([-0-9.eE+]+)\s*\}', body)}


def main():
    radiomics.logger.setLevel(40)
    edges = edge_rois()
    print("# pyradiomics %s, SimpleITK %s, binWidth=1, distances=[1], force2D=True"
          % (radiomics.__version__, sitk.__version__))

    got, bad = {}, 0
    for roi in ROIS:
        image, mask = edges.roi_2d(roi)
        if isolated_pixels(mask):
            print("  FAIL %s: holds a pixel with no neighbour, which PyRadiomics keeps and IBSI drops" % roi)
            bad += 1
        at0 = run(image, mask)
        at9 = run(*edges.roi_2d(roi, 9))
        worst = max(abs(at0[k] - at9[k]) / max(1.0, abs(at0[k])) for k in PYRAD)
        print("  %s: %d pixels; own levels vs raised by 9: worst %.3g" % (roi, int(mask.sum()), worst))
        if worst > ABSTOL:
            print("  FAIL %s: raising the levels by 9 moves PyRadiomics' values" % roi)
            bad += 1
        for k in PYRAD:
            got["%s__%s" % (k, roi)] = at0[k]

    print("\n# paste-ready goldens: %s" % TABLE)
    for name in sorted(got):
        print('    {"%s", %r},' % (name, got[name]))

    if not os.path.exists(TEST_H):
        print("\n%s does not exist yet - nothing to verify" % os.path.basename(TEST_H))
        return 1 if bad else 0

    pins = parse_pins(open(TEST_H, encoding="utf-8", errors="replace").read())
    print("\n# verifying the %d pins of %s against this run" % (len(pins), TABLE))
    for name in sorted(set(pins) | set(got)):
        if name not in got or name not in pins:
            print("  FAIL %s: %s" % (name, "pinned but not produced" if name in pins else "produced but not pinned"))
            bad += 1
            continue
        d = abs(pins[name] - got[name]) / max(1.0, abs(pins[name]))
        print("  %s %s: pyradiomics=%r pinned=%r" % ("OK  " if d <= ABSTOL else "FAIL", name, got[name], pins[name]))
        bad += d > ABSTOL

    print("\nALL CHECKS PASSED" if not bad else "\n%d MISMATCH(ES)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
