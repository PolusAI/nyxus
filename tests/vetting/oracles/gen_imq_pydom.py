"""OFFLINE DOM-sharpness oracle for SHARPNESS (SPEC 4, oracle=pydom).

Runs the reference implementation of Kumar, Chen, Doermann, "Sharpness estimation for document and
scene images" (ICPR 2012) -- https://github.com/umang-singhal/pydom, DOM.get_sharpness at its defaults
width=2, sharpness_threshold=2, edge_threshold=0.0001 -- on the cells of test_imq_pydom.h and
re-verifies EVERY golden pinned there, exiting non-zero on a mismatch, on a pin it cannot produce and
on a value it produces that the header pins nothing for. The im_quality fixture and the pins are
parsed out of the checked-in files; the other cells are integer formulas, rebuilt here from the same
formulas as the imq_*_intensity() builders in test_imq_common.h and test_imq_pydom.h.

THE REFERENCE IS INVOKED, NOT VENDORED. pydom is GPL-3.0 and Nyxus is MIT, so no line of it is in this
repository: this script imports the installed package and calls its public methods. model() below is a
statement of the same definition in numpy, for the randomized comparison; it carries no upstream code.

    pip install git+https://github.com/umang-singhal/pydom.git@2554af8

TWO RUNS OF THE REFERENCE PER CELL. An edge pixel is sharp when its ratio of sums reaches 2, and a
ratio of exactly 2 is common on integer images. The package divides the median-filtered image by 255
first, so the sums are rounded and some of those ties fall just below 2. The ratio does not depend on
that scale. The second run therefore hands sharpness_measure() the same median-filtered image in grey
levels, where every sum is an exact integer; edges() and everything else are the package's own. The two
runs are the same number on every pinned cell but SHARPNESS_TIES, whose pin is the exact run;
Nyxus sums integers, and reproduces the exact run on every image.

Checks: the pins; the two runs equal on every cell but SHARPNESS_TIES and different there; every value in
[0, sqrt(2)]; model() equal to the exact run on N_RANDOM random 8- and 16-bit images; and the sharpness
falling as the docs' disk is blurred.

Provenance of the run behind the pins: pydom 0.1 at upstream commit 2554af8, numpy 2.4.6, cv2 4.13.0,
python 3.11.15, conda env nyxus_mirp. Every run prints its own installed versions.
Run offline; CI never invokes it.

Usage:  python tests/vetting/oracles/gen_imq_pydom.py
"""
import math
import os
import re
from importlib import metadata

import cv2      # the reference takes its median filter from it, so its version is part of the provenance
import numpy as np

try:
    from dom import DOM
except ImportError as exc:      # an absent reference must name its own remedy, not traceback
    raise SystemExit(
        "the reference DOM implementation is not installed: %s\n"
        "  pip install git+https://github.com/umang-singhal/pydom.git@2554af8\n"
        "It is not vendored: pydom is GPL-3.0 and this repository is MIT." % exc)

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
DATA_H = os.path.join(TESTS, "test_data.h")
TEST_H = os.path.join(TESTS, "test_imq_pydom.h")
TABLE = "imq_pydom_ref_vals"

WIDTH = 2                  # DOM.get_sharpness defaults
SHARPNESS_THRESHOLD = 2
EDGE_THRESHOLD = 0.0001

# The pins are the tool's own digits at %.17g, so they round-trip exactly
ROUND_TRIP_ABSTOL = 0.0
N_RANDOM = 1000
TIES = "SHARPNESS_TIES"


def installed(dist):
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "unknown"


# ----------------------------------------------------------------------------- fixtures and pins

def parse_pixels(txt, name):
    """The {x, y, value} array `name` from test_data.h, as (x, y, value) triples."""
    body = txt.split("const static NyxusPixel " + name + "[] = {", 1)[1].split("};", 1)[0]
    body = re.sub(r"//[^\n]*", "", body)
    trips = [(int(a), int(b), int(c)) for a, b, c in
             re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}", body)]
    if not trips:
        raise RuntimeError("fixture %s not found in %s" % (name, os.path.basename(DATA_H)))
    return trips


def im_quality():
    """The ROI image matrix Nyxus builds: the bounding box of the masked pixels, 0 where unassigned."""
    with open(DATA_H, encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    inten = parse_pixels(txt, "im_quality_intensity")
    mask = parse_pixels(txt, "im_quality_mask")
    kept = [p for p, m in zip(inten, mask) if m[2] != 0]
    x0, y0 = min(p[0] for p in kept), min(p[1] for p in kept)
    img = np.zeros((max(p[1] for p in kept) - y0 + 1, max(p[0] for p in kept) - x0 + 1), np.uint8)
    for x, y, v in kept:
        img[y - y0, x - x0] = v
    return img


def parse_pins(path, table):
    """The header's own table, {key: value}, brace-counted."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    m = re.search(re.escape(table) + r"\s*\{", txt)
    if not m:
        raise RuntimeError("table %s not found in %s" % (table, os.path.basename(path)))
    depth, j = 1, m.end()
    while j < len(txt) and depth:
        depth += {"{": 1, "}": -1}.get(txt[j], 0)
        j += 1
    body = re.sub(r"//[^\n]*", "", txt[m.end():j - 1])
    return {n: float(v) for n, v in re.findall(r'\{\s*"(\w+)"\s*,\s*([-0-9.eE+]+)\s*\}', body)}


def lcg16(w, h):
    """imq_lcg16_intensity(w, h): 16-bit values of a 31-bit LCG, row-major."""
    s, img = 12345, np.zeros((h, w), np.uint16)
    for y in range(h):
        for x in range(w):
            s = (s * 1103515245 + 12345) % (1 << 31)
            img[y, x] = (s >> 15) % 65536
    return img


def paraboloid_30x24():
    """imq_paraboloid_30x24_intensity(): (x^2 + y^2) / 8, rounded down."""
    yy, xx = np.mgrid[:24, :30]
    return ((xx * xx + yy * yy) // 8).astype(np.uint8)


def disk_96x80():
    """imq_disk_96x80_intensity(): 255 inside (2x-95)^2 + (2y-79)^2 < 50^2, 10 outside."""
    yy, xx = np.mgrid[:80, :96]
    return np.where((2 * xx - 95) ** 2 + (2 * yy - 79) ** 2 < 50 ** 2, 255, 10).astype(np.uint8)


def ellipse_box_48x40():
    """imq_lcg16_intensity(48, 40) with 0 outside imq_ellipse_mask_48x40_mask(), the box Nyxus scores."""
    yy, xx = np.mgrid[:40, :48]
    inside = (2 * xx - 47) ** 2 * 40 ** 2 + (2 * yy - 39) ** 2 * 48 ** 2 <= 48 ** 2 * 40 ** 2
    return np.where(inside, lcg16(48, 40), 0).astype(np.uint16)


def faint_steps_30x24():
    """imq_faint_steps_30x24_intensity(): a 16-bit image whose faint steps are at the edge threshold."""
    yy, xx = np.mgrid[:24, :30]
    img = 1 + 3 * ((xx // 3 + yy // 4) % 4)
    img[:, 20:] = 60000
    return img.astype(np.uint16)


CELLS = {
    "SHARPNESS": im_quality,
    "SHARPNESS_RANDOM": lambda: lcg16(70, 45),
    "SHARPNESS_DISK": disk_96x80,
    "SHARPNESS_CONSTANT": lambda: np.full((40, 40), 7, np.uint8),
    "SHARPNESS_ELLIPSE_MASK": ellipse_box_48x40,
    "SHARPNESS_FAINT_STEPS": faint_steps_30x24,
    TIES: paraboloid_30x24,
}


# --------------------------------------------------------------------- the reference, two runs

def as_shipped(img):
    return float(DOM().get_sharpness(img, width=WIDTH, sharpness_threshold=SHARPNESS_THRESHOLD,
                                     edge_threshold=EDGE_THRESHOLD))


def exact_run(img):
    """The package's own steps with the median-filtered image in grey levels instead of 1/255ths."""
    iqa = DOM()
    gray, blurred = iqa.load(img)
    iqa.edges(gray, edge_threshold=EDGE_THRESHOLD)
    levels = np.round(blurred * 255.0)
    if np.abs(levels - blurred * 255.0).max() > 1e-6:
        raise RuntimeError("load() no longer returns grey levels divided by 255")
    return float(iqa.sharpness_measure(levels, WIDTH, SHARPNESS_THRESHOLD))


# -------------------------------------------------------------------- the definition, in numpy

def shifted(a, k):
    """a[i + k] along axis 0, 0 past either end."""
    out = np.zeros_like(a)
    n = len(a)
    if abs(k) < n:
        out[max(0, -k):n - max(0, k)] = a[max(0, k):n - max(0, -k)]
    return out


def median_3x3(img):
    p = np.pad(img.astype(np.int64), 1, mode="edge")
    h, w = img.shape
    return np.median([p[r:r + h, c:c + w] for r in range(3) for c in range(3)], axis=0).astype(np.int64)


def sharp_fraction(img, med):
    grad = (shifted(img, 1) - shifted(img, -1)) / 2
    edge = np.abs(grad) / (grad.max() + 1e-8) > EDGE_THRESHOLD
    ddom = np.abs((shifted(med, WIDTH) - med) - (med - shifted(med, -WIDTH)))
    contrast = np.abs(med - shifted(med, -1)) * edge
    num = sum(shifted(ddom, k) for k in range(-WIDTH, WIDTH))
    den = sum(shifted(contrast, k) for k in range(-WIDTH, WIDTH))
    inside = np.zeros(img.shape, bool)
    inside[WIDTH:max(WIDTH, len(img) - WIDTH)] = True
    sharp = edge & inside & (den > 0) & (num >= SHARPNESS_THRESHOLD * den)
    return sharp.sum() / (edge.sum() + 1e-8)


def model(img):
    img = img.astype(np.int64)
    med = median_3x3(img)
    return math.hypot(sharp_fraction(img, med), sharp_fraction(img.T, med.T))


def blur(a, sigma):
    """The docs' separable Gaussian: truncated at 4 sigma, edges mirrored."""
    if sigma == 0:
        return a.astype(float)
    r = int(4 * sigma + 0.5)
    x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * sigma * sigma))
    k /= k.sum()
    a = np.pad(a.astype(float), r, mode="symmetric")
    a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, a)


def random_image(rng, i):
    h, w = rng.integers(3, 40, 2)
    kind = i % 5
    if kind == 0:
        a = rng.integers(0, 256, (h, w))
    elif kind == 1:
        a = blur(rng.integers(0, 256, (h, w)), rng.uniform(0.3, 0.6))
    elif kind == 2:
        a = rng.integers(0, 7, (h, w))
    elif kind == 3:
        a = np.add.outer(np.arange(h) * rng.integers(-3, 4), np.arange(w) * rng.integers(-3, 4))
        a = a - a.min()
    else:
        return np.round(rng.random((h, w)) ** (8 * rng.random() + 1) * 65535).astype(np.uint16)
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def main():
    pins = parse_pins(TEST_H, TABLE)
    failures = 0

    def report(ok, text):
        nonlocal failures
        failures += not ok
        print("  %s %s" % ("OK  " if ok else "FAIL", text))

    print("=== DOM sharpness (Kumar et al. 2012) vs the pins in %s ===" % os.path.basename(TEST_H))
    print("    pydom %s, numpy %s, cv2 %s" % (installed("pydom"), np.__version__, cv2.__version__))

    produced = {}
    for name, build in CELLS.items():
        img = build()
        shipped, exact = as_shipped(img), exact_run(img)
        produced[name] = exact
        same = abs(shipped - exact) <= 1e-12
        report(same != (name == TIES), "%s: as shipped %.17g, exact sums %.17g" % (name, shipped, exact))
        report(0 <= exact <= math.sqrt(2), "%s in [0, sqrt(2)]" % name)
        report(abs(model(img) - exact) <= 1e-12, "%s: the definition gives %.17g" % (name, model(img)))

    for name in sorted(set(pins) | set(produced)):
        if name not in produced or name not in pins:
            report(False, "%s is %s" % (name, "pinned but not produced" if name in pins
                                        else "produced (%.17g) but not pinned" % produced[name]))
            continue
        report(abs(pins[name] - produced[name]) <= ROUND_TRIP_ABSTOL,
               "%s: pinned %.17g, pydom %.17g" % (name, pins[name], produced[name]))

    rng = np.random.default_rng(35)
    images = [random_image(rng, i) for i in range(N_RANDOM)]
    differ = sum(abs(model(img) - exact_run(img)) > 1e-12 for img in images)
    report(differ == 0, "the definition equals pydom with exact sums on %d random images (%d differ)"
           % (N_RANDOM, differ))
    rounded = sum(abs(as_shipped(img) - exact_run(img)) > 1e-12 for img in images)
    print("  --   pydom's /255 rounding moves its own value on %d of them" % rounded)

    yy, xx = np.mgrid[:128, :128]
    disk = np.where((yy - 63.5) ** 2 + (xx - 63.5) ** 2 < 40 ** 2, 255, 0)
    series = [exact_run(np.round(blur(disk, s)).astype(np.uint8)) for s in (0, 1, 2, 4)]
    report(all(a > b for a, b in zip(series, series[1:])),
           "falls with blur, sigma 0, 1, 2, 4: %s" % ", ".join("%.4g" % v for v in series))

    print("\n%s" % ("ALL CHECKS PASSED" if not failures else "%d CHECKS FAILED -- do not promote" % failures))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())