"""OFFLINE CellProfiler oracle for the image-quality saturation and power spectrum features (SPEC 4,
oracle=cellprofiler).

Runs the real cellprofiler.modules.MeasureImageQuality module on the gtest fixture
`im_quality_intensity` / `im_quality_mask` and on the saturation and power-spectrum cells of
test_imq_cellprofiler.h, and re-verifies EVERY golden pinned in test_imq_cellprofiler.h against
that run, exiting non-zero on any mismatch, on any pin this generator cannot produce, and on any
value it produces that the header pins nothing for. The im_quality fixture and the pins are parsed
out of the checked-in files: a copy of either kept here would only ever compare this script against
itself. The other cells are integer formulas, rebuilt here from the same formulas as the
imq_*_intensity() builders in the header.

Vets (17):
  MIN_SATURATION, _CONSTANT_ROI, _NARROW_MASK -- CP Image_ImageQuality_PercentMinimal / 100
  MAX_SATURATION, _CONSTANT_ROI, _NARROW_MASK -- CP Image_ImageQuality_PercentMaximal / 100
                    on the im_quality fixture, a constant 4 x 4 ROI, and a 4 x 4 box with 5 pixels in
                    the mask, run with CP's own mask
  POWER_SPECTRUM_SLOPE, _ONE_RADIUS, _RANDOM, _POW2_SIDE, _DISK, _CONSTANT, _ZERO_MAD,
  _ELLIPSE_MASK, _BAND_MASK, _EXACT_MEAN_MASK, _CHECKERBOARD
                 -- CP Image_ImageQuality_PowerLogLogSlope (calculate_power_spectrum(), which calls
                    centrosome.radial_power_spectrum.rps), on the im_quality fixture (8 px wide, no
                    radius to fit), a 24 x 24 ramp (one radius), 70 x 45 and 64 x 45 pseudo-random
                    ROIs, a 96 x 80 disk, a constant 40 x 40 ROI, a 40 x 40 ROI whose median absolute
                    deviation is 0, a 48 x 40 box under an inscribed ellipse and a 64 x 64 one
                    under a diagonal band, both run with CP's own mask, and a 40 x 40
                    checkerboard. CP's input is the ROI matrix as float, whose scale the slope does not
                    depend on.

THE SLOPE PINS CARRY CP'S SINGLE-PRECISION DIGITS. cellprofiler_core.image.Image.set_image casts
every image to float32, whatever its docstring says, so calculate_power_spectrum() transforms a
float32 image and FFTPACK does it in single precision. Nyxus computes in double. The generator also
runs centrosome's rps and CP's fit on the float64 arrays and checks that this double-precision value
lies within SLOPE_BAND (the C++ band, 1e-6) of CP's run; it is the value Nyxus reproduces to ~1e-14.

Both tools use the same convention: the fraction of pixels equal to the image's OWN observed
extremum (CP: numpy.min/numpy.max of the pixel data, masked when a mask is present), not a fixed
bit-depth threshold such as 255. CP's calculate_saturation():

    number_pixels_maximal = numpy.sum(pixel_data == numpy.max(pixel_data))
    number_pixels_minimal = numpy.sum(pixel_data == numpy.min(pixel_data))
    percent_maximal = 100.0 * number_pixels_maximal / pixel_count
    percent_minimal = 100.0 * number_pixels_minimal / pixel_count

The metric is scale-invariant (it only compares pixels to the extremum), so CP's usual [0,1] float
images and Nyxus' integer PixIntens give the same fraction; this generator checks that explicitly by
running raw and max-normalized inputs.

WHY MAX_SATURATION IS PINNED AT ...669 AND NOT ...666. The two tools count the same 16 of 96 pixels.
CP reports a PERCENTAGE, so the fraction reaches this script as 100.0*16/96 divided by 100.0, which
is one ulp above the 16/96 Nyxus computes -- 2.8e-17 absolute, 1.7e-16 relative. The pin carries
CellProfiler's digits, as the pin of an oracle table should. MIN_SATURATION has no such gap because
18/96 = 0.1875 is exact in binary.

THE TWO CELLS OUTSIDE THE FIXTURE. Each extreme is counted on its own, so on a constant ROI, where
every pixel is at both, CP reports 100% twice. With a mask CP takes image.pixel_data[image.mask], so
the extremes and the pixel count are the masked pixels' own; Nyxus counts the ROI's pixels.

NOT vetted here: FOCUS_SCORE / LOCAL_FOCUS_SCORE. CellProfiler has features by those names, but they
are a different statistic -- CP's FocusScore is the *normalized variance of the raw image*,
sum((x-mean)^2)/(N*mean), and CP's LocalFocusScore is var(local_norm_var)/median(local_norm_var)
over a grid. Nyxus implements the Pech-Pacheco variance-of-Laplacian instead, which is vetted
against OpenCV in gen_imq_opencv.py. Do not point a CP oracle at those two names; this generator
fails if either appears in the header's CellProfiler table.

Environment: a dedicated CellProfiler env is required to RUN this generator (cellprofiler-core +
centrosome + the cellprofiler module package, headless -- see tests/vetting/TOOLS.md). CI never
invokes it: CellProfiler is not a runtime dependency.

Provenance of the run behind the pins: tool=cellprofiler, version=4.2.8 (module package) /
cellprofiler-core 4.2.8.1, centrosome 1.2.3, numpy 1.26.4, python 3.9, conda env
nyxus_cellprofiler. Every run prints its own installed versions, so this line describes the run
that produced the goldens rather than claiming anything about a later one; MeasureImageQuality,
calculate_saturation() and calculate_power_spectrum() on a single grayscale image, with CP's
own mask on the NARROW_MASK, ELLIPSE_MASK, BAND_MASK and EXACT_MEAN_MASK cells and none on the others, and the
EXACT_MEAN_MASK and ZERO_MAD images passed as uint16.
generator=tests/vetting/oracles/gen_imq_cellprofiler.py. Run offline.

Note: importing cellprofiler.modules.measureimagequality pulls in cellprofiler.gui.help.content,
which calls os.path.relpath() against the current working directory. Run this generator from a
directory on the same drive as the CellProfiler install, or the import dies with "path is on mount
'C:', start on mount 'D:'".
"""
import os
import re
import warnings
from importlib import metadata

warnings.filterwarnings("ignore")
import numpy as np
import scipy.linalg
from centrosome.radial_power_spectrum import rps
from scipy.fftpack import fft2
from scipy.ndimage import sum as nd_sum

import cellprofiler_core.preferences as cpprefs

cpprefs.set_headless()
import cellprofiler_core.image as cpi
import cellprofiler_core.measurement as cpmeas
import cellprofiler_core.object as cpo
import cellprofiler_core.pipeline as cpp
import cellprofiler_core.workspace as cpw
from cellprofiler.modules import measureimagequality as miq

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
DATA_H = os.path.join(TESTS, "test_data.h")
TEST_H = os.path.join(TESTS, "test_imq_cellprofiler.h")
TABLE = "imq_cellprofiler_ref_vals"

IMAGE_NAME = "imq"
# The pins in the header are the TOOL's own digits printed at %.17g, so re-verifying them against a
# fresh run must ROUND-TRIP EXACTLY: a decimal literal with 17 significant digits parses back to the
# same double. This is deliberately NOT the band the C++ test asserts at (SPEC 7's exact tier, an
# absolute 1e-9). Conflating the two -- which is what this constant used to do -- would let a
# hand-edited golden drift by up to 1e-9 and still be reported as verified. A non-zero residual here
# means the tool's own output moved, and the pin has to be regenerated rather than tolerated.
ROUND_TRIP_ABSTOL = 0.0

# CP publishes features under these names too, but they are a different statistic from Nyxus'
# (see the module docstring). A CellProfiler table that pins either is claiming an oracle CP does
# not provide, so their presence is an error rather than a warning.
NOT_A_CP_ORACLE = ("FOCUS_SCORE", "LOCAL_FOCUS_SCORE")


def installed(dist):
    """The installed version of `dist`, or "unknown". None of these expose __version__."""
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "unknown"


def parse_pixels(txt, name):
    """The {x, y, value} array `name` from test_data.h, as (x, y, value) triples.

    Read out of the checked-in fixture rather than transcribed here: a copy in this file would keep
    driving CellProfiler with the old ROI after a test_data.h edit, and the goldens it printed would
    silently stop describing what the C++ side computes.
    """
    body = txt.split("const static NyxusPixel " + name + "[] = {", 1)[1].split("};", 1)[0]
    body = re.sub(r"//[^\n]*", "", body)
    trips = [(int(a), int(b), int(c)) for a, b, c in
             re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}", body)]
    if not trips:
        raise RuntimeError("fixture %s not found in %s" % (name, os.path.basename(DATA_H)))
    return trips


def build_roi():
    """The ROI image matrix Nyxus builds: the AABB of the masked pixels, out-of-ROI left at 0."""
    txt = open(DATA_H, encoding="utf-8", errors="replace").read()
    inten = parse_pixels(txt, "im_quality_intensity")
    mask = parse_pixels(txt, "im_quality_mask")
    if len(inten) != len(mask):
        raise RuntimeError("intensity/mask fixtures differ in length: %d vs %d"
                           % (len(inten), len(mask)))
    kept = [p for p, m in zip(inten, mask) if m[2] != 0]
    x0 = min(x for x, _, _ in kept)
    y0 = min(y for _, y, _ in kept)
    w = max(x for x, _, _ in kept) - x0 + 1
    h = max(y for _, y, _ in kept) - y0 + 1
    img = np.zeros((h, w), float)
    for x, y, v in kept:
        img[y - y0, x - x0] = v
    return img


def parse_pins(path, table):
    """The header's own table, {feature: value}.

    Brace-counted rather than matched with a non-greedy regex: a regex that stops at the first "}}"
    swallows the closing brace of the last entry, which is how a header parser silently dropped a
    pin once already.
    """
    txt = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(re.escape(table) + r"\s*\{", txt)
    if not m:
        raise RuntimeError("table %s not found in %s" % (table, os.path.basename(path)))
    depth, j = 1, m.end()
    while j < len(txt) and depth:
        if txt[j] == "{":
            depth += 1
        elif txt[j] == "}":
            depth -= 1
        j += 1
    body = re.sub(r"//[^\n]*", "", txt[m.end():j - 1])   # a commented-out golden is not a pin
    pins = {n: float(v) for n, v in
            re.findall(r'\{\s*"(\w+)"\s*,\s*([-0-9.eE+]+)\s*\}', body)}
    if not pins:
        raise RuntimeError("table %s in %s holds no pins" % (table, os.path.basename(path)))
    return pins


def constant_roi_4x4():
    """imq_constant_roi_intensity()"""
    return np.full((4, 4), 7.0)


def narrow_mask_4x4():
    """imq_narrow_mask_intensity(): 10 + x + 4 y."""
    return 10.0 + np.arange(16).reshape(4, 4)


def narrow_mask_4x4_mask():
    """imq_narrow_mask_mask(): the 2 x 2 top-left block and the far corner."""
    mask = np.zeros((4, 4), bool)
    mask[:2, :2] = mask[3, 3] = True
    return mask


def one_radius_24x24():
    """imq_one_radius_24x24_intensity(): a 24 x 24 modular ramp."""
    return np.array([[1 + (x * 7 + y * 13) % 64 for x in range(24)] for y in range(24)], float)


def lcg16(w, h):
    """imq_lcg16_intensity(w, h) of test_imq_common.h: 16-bit values of a 31-bit LCG, row-major."""
    s, img = 12345, np.zeros((h, w), float)
    for y in range(h):
        for x in range(w):
            s = (s * 1103515245 + 12345) % (1 << 31)
            img[y, x] = (s >> 15) % 65536
    return img


def disk_96x80():
    """imq_disk_96x80_intensity(): 255 inside (2x-95)^2 + (2y-79)^2 < 50^2, 10 outside."""
    yy, xx = np.mgrid[:80, :96]
    return np.where((2 * xx - 95) ** 2 + (2 * yy - 79) ** 2 < 50 ** 2, 255, 10).astype(float)


def constant_40x40():
    """imq_constant_40x40_intensity()"""
    return np.full((40, 40), 7.0)


def ellipse_mask_48x40():
    """imq_ellipse_mask_48x40_mask(): (2x-47)^2 40^2 + (2y-39)^2 48^2 <= 48^2 40^2, in integers."""
    yy, xx = np.mgrid[:40, :48]
    return (2 * xx - 47) ** 2 * 40 ** 2 + (2 * yy - 39) ** 2 * 48 ** 2 <= 48 ** 2 * 40 ** 2


def band_mask_64x64():
    """imq_band_mask_64x64_mask(): |x - y| <= 9."""
    yy, xx = np.mgrid[:64, :64]
    return np.abs(xx - yy) <= 9


def exact_mean_64x64():
    """imq_exact_mean_64x64_intensity(): 1000 + 50 (x - y) on |x - y| <= 9, 1000 elsewhere."""
    yy, xx = np.mgrid[:64, :64]
    d = xx - yy
    return np.where(np.abs(d) <= 9, 1000 + 50 * d, 1000).astype(float)


def checkerboard_40x40():
    """imq_checkerboard_40x40_intensity(): 100 where x + y is odd, 0 elsewhere."""
    return (np.indices((40, 40)).sum(0) % 2) * 100.0


def zero_mad_40x40():
    """imq_zero_mad_40x40_intensity(): 1000, with 1003 at x = 0..9 of row 0 and 997 at x = 0..9 of row 1."""
    img = np.full((40, 40), 1000.0)
    img[0, :10] = 1003
    img[1, :10] = 997
    return img


def run_cp(pixel_data, saturation=True, mask=None):
    """Run MeasureImageQuality's saturation metrics and power log-log slope on one grayscale image,
    with CP's own image mask when one is given."""
    module = miq.MeasureImageQuality()
    group = module.image_groups[0]
    module.images_choice.value = miq.O_SELECT
    group.image_names.value = IMAGE_NAME  # ImageListSubscriber parses a ", "-joined string
    group.check_blur.value = True
    group.check_saturation.value = True
    group.check_intensity.value = False
    group.calculate_threshold.value = False

    isl = cpi.ImageSetList()
    image_set = isl.get_image_set(0)
    image_set.add(IMAGE_NAME, cpi.Image(pixel_data) if mask is None else cpi.Image(pixel_data, mask=mask))

    m = cpmeas.Measurements()
    ws = cpw.Workspace(cpp.Pipeline(), module, image_set, cpo.ObjectSet(), m, isl)
    module.calculate_saturation(group, ws)
    module.calculate_power_spectrum(group, ws)

    def get(f):
        return float(m.get_current_measurement(
            "Image", "{}_{}_{}".format(miq.C_IMAGE_QUALITY, f, IMAGE_NAME)))

    out = {"POWER_SPECTRUM_SLOPE": get(miq.F_POWER_SPECTRUM_SLOPE)}
    if saturation:
        out["MIN_SATURATION"] = get(miq.F_PERCENT_MINIMAL) / 100.0
        out["MAX_SATURATION"] = get(miq.F_PERCENT_MAXIMAL) / 100.0
    return out


def rps_unscaled_at_zero(img):
    """centrosome.radial_power_spectrum.rps, except that a median absolute deviation of 0 leaves the
    image unscaled where rps divides by it. The slope does not depend on the scale, and Nyxus skips
    that division. Every other line is rps's own."""
    img = np.asarray(img, float)
    if img.ptp() > 0 and np.median(abs(img - img.mean())) > 0:
        return rps(img)
    radii2 = (np.arange(img.shape[0]).reshape((img.shape[0], 1)) ** 2) + (np.arange(img.shape[1]) ** 2)
    radii2 = np.minimum(radii2, np.flipud(radii2))
    radii2 = np.minimum(radii2, np.fliplr(radii2))
    maxwidth = min(img.shape[0], img.shape[1]) / 8.0
    mag = abs(fft2(img - np.mean(img)))
    power = mag ** 2
    radii = np.floor(np.sqrt(radii2)).astype(int) + 1
    labels = np.arange(2, np.floor(maxwidth)).astype(int).tolist()
    if len(labels) > 0:
        return (np.array(labels), np.array(nd_sum(mag, radii, labels)), np.array(nd_sum(power, radii, labels)))
    return [2], [0], [0]


def empty_rounding_rings(img, radii, magnitude, power):
    """Nyxus' second rule: a ring whose coefficients average at most 1e-14 of the root mean square
    coefficient holds only rounding and counts as empty. That root mean square is the norm of the
    mean-subtracted image the transform reads (Parseval); the scale rps divides by cancels out of
    the comparison, so the unscaled image is used."""
    img = np.asarray(img, float)
    radii, magnitude, power = np.array(radii), np.array(magnitude, float), np.array(power, float)
    if img.ptp() == 0 or not len(radii):
        return magnitude, power
    x = img - img.mean()
    med = np.median(abs(x))
    scale = med if med > 0 else 1.0
    rms = np.sqrt(((x / scale) ** 2).sum())
    r2 = (np.arange(img.shape[0]).reshape((-1, 1)) ** 2) + (np.arange(img.shape[1]) ** 2)
    r2 = np.minimum(r2, np.flipud(r2))
    r2 = np.minimum(r2, np.fliplr(r2))
    ring = np.floor(np.sqrt(r2)).astype(int) + 1
    counts = np.array([(ring == r).sum() for r in radii])
    empty = magnitude <= 1e-14 * rms * counts
    magnitude[empty] = 0
    power[empty] = 0
    return magnitude, power


def slope_float64(pixel_data, mask=None):
    """calculate_power_spectrum()'s fill and fit, on centrosome's rps of the array as it is (float64),
    with Nyxus' two rules: a zero median absolute deviation leaves the image unscaled, and a ring
    of rounding counts as empty."""
    if mask is not None:
        pixel_data = np.array(pixel_data)
        pixel_data[~mask] = pixel_data[mask].mean() if mask.any() else 0
    radii, magnitude, power = rps_unscaled_at_zero(pixel_data)
    magnitude, power = empty_rounding_rings(pixel_data, radii, magnitude, power)
    if sum(magnitude) > 0 and len(np.unique(pixel_data)) > 1:
        valid = magnitude > 0
        radii = radii[valid].reshape((-1, 1))
        power = power[valid].reshape((-1, 1))
        if radii.shape[0] > 1:
            idx = np.isfinite(np.log(power))
            return float(scipy.linalg.lstsq(
                np.hstack((np.log(radii)[idx][:, np.newaxis], np.ones(radii.shape)[idx][:, np.newaxis])),
                np.log(power)[idx][:, np.newaxis])[0][0][0])
    return 0.0


# The band test_imq_cellprofiler.h asserts a computed slope at (imq_cellprofiler_slope_abs_tolerance)
SLOPE_BAND = 1e-6

# The saturation cells outside the im_quality fixture: pin suffix -> (ROI matrix, mask or None)
SATURATION_CELLS = {
    "CONSTANT_ROI": lambda: (constant_roi_4x4(), None),
    "NARROW_MASK": lambda: (narrow_mask_4x4(), narrow_mask_4x4_mask()),
}

# The power-spectrum cells outside the im_quality fixture: pin suffix -> ROI matrix. The cells in
# MASKED also carry a mask.
SLOPE_CELLS = {
    "ONE_RADIUS": one_radius_24x24,
    "RANDOM": lambda: lcg16(70, 45),
    "POW2_SIDE": lambda: lcg16(64, 45),
    "DISK": disk_96x80,
    "CONSTANT": constant_40x40,
    "ZERO_MAD": zero_mad_40x40,
    "ELLIPSE_MASK": lambda: lcg16(48, 40),
    "BAND_MASK": lambda: lcg16(64, 64),
    "CHECKERBOARD": checkerboard_40x40,
    "EXACT_MEAN_MASK": exact_mean_64x64,
}
MASKED = {"ELLIPSE_MASK": ellipse_mask_48x40, "BAND_MASK": band_mask_64x64,
          "EXACT_MEAN_MASK": band_mask_64x64}
# Cells CP reads as a 16-bit image, which its Image scales by 1/65535 in float32, as it does a
# 16-bit file. The float64 check applies the same scaling.
UINT16 = {"EXACT_MEAN_MASK", "ZERO_MAD"}


def main():
    img = build_roi()
    pins = parse_pins(TEST_H, TABLE)
    produced = run_cp(img)
    normalized = run_cp(img / img.max())   # CP's usual [0,1] float convention

    n = img.size
    n_min = int((img == img.min()).sum())
    n_max = int((img == img.max()).sum())

    all_ok = True
    print("=== CellProfiler MeasureImageQuality (saturation, power spectrum) vs the pins in "
          "test_imq_cellprofiler.h ===")
    # The INSTALLED versions, not the docstring's. A generator that labels every run with a
    # literal reports a provenance it did not produce, which is what #448 found in the mirp one.
    print("    %s, numpy %s"
          % (", ".join("%s %s" % (d, installed(d))
                       for d in ("cellprofiler", "cellprofiler-core", "centrosome")),
             np.__version__))
    print("    fixture: %dx%d ROI, min=%.0f max=%.0f, %d at min, %d at max, %d pixels"
          % (img.shape[1], img.shape[0], img.min(), img.max(), n_min, n_max, n))

    # (1) range and identity checks: a saturation fraction is a count over the pixel total
    for name, count in (("MIN_SATURATION", n_min), ("MAX_SATURATION", n_max)):
        value = produced[name]
        ok = 0.0 <= value <= 1.0 and abs(value - count / n) <= 1e-15
        all_ok &= ok
        print("  %s range: %s = %.17g in [0,1] and equals %d/%d"
              % ("OK " if ok else "FAIL", name, value, count, n))
    ok = produced["MIN_SATURATION"] + produced["MAX_SATURATION"] <= 1.0 + 1e-15
    all_ok &= ok
    print("  %s identity: MIN + MAX <= 1 (disjoint pixel sets, min != max here)"
          % ("OK " if ok else "FAIL"))

    # The saturation cells, each run raw and max-normalized. Every value is a count over the pixels CP
    # sees, taken at an extreme of those pixels.
    for suffix, build in SATURATION_CELLS.items():
        cell, mask = build()
        raw, norm = run_cp(cell, mask=mask), run_cp(cell / cell.max(), mask=mask)
        seen = cell if mask is None else cell[mask]
        for feature, extreme in (("MIN_SATURATION", seen.min()), ("MAX_SATURATION", seen.max())):
            name = feature + "_" + suffix
            produced[name], normalized[name] = raw[feature], norm[feature]
            count = int((seen == extreme).sum())
            ok = abs(raw[feature] - count / seen.size) <= 1e-15
            all_ok &= ok
            print("  %s %s = %.17g equals %d/%d of the pixels %s"
                  % ("OK " if ok else "FAIL", name, raw[feature], count, seen.size,
                     "in the ROI" if mask is None else "in the mask"))

    # The power-spectrum cells, each run raw and max-normalized like the im_quality fixture
    for suffix, build in SLOPE_CELLS.items():
        cell = build()
        name = "POWER_SPECTRUM_SLOPE_" + suffix
        mask = MASKED[suffix]() if suffix in MASKED else None
        as_read = cell.astype(np.uint16) if suffix in UINT16 else cell
        produced[name] = run_cp(as_read, saturation=False, mask=mask)["POWER_SPECTRUM_SLOPE"]
        normalized[name] = run_cp(cell / cell.max(), saturation=False, mask=mask)["POWER_SPECTRUM_SLOPE"]
        print("    %s: %dx%d ROI" % (name, cell.shape[1], cell.shape[0]))

    # (2) scale invariance, the property that lets CP's [0,1] floats vet Nyxus' integers. CP stores
    # every image as float32 (cellprofiler_core.image.Image.set_image), so a slope computed from the
    # rescaled image differs in single-precision bits; SLOPE_BAND is the C++ band. The saturations
    # are counts and must not move at all.
    for name in sorted(produced):
        if name[len("POWER_SPECTRUM_SLOPE_"):] in UINT16:
            # CP fits these only because a 16-bit image keeps a rounding residue where the median
            # absolute deviation is 0; a rescaled float image may or may not, so the check would
            # test float32 rounding rather than the statistic
            print("  --  scale-invariant: %s not checked, read as 16-bit" % name)
            continue
        band = SLOPE_BAND if name.startswith("POWER_SPECTRUM_SLOPE") else 1e-15
        ok = abs(normalized[name] - produced[name]) <= band
        all_ok &= ok
        print("  %s scale-invariant: %s unchanged on max-normalized input (%.2g)"
              % ("OK " if ok else "FAIL", name, abs(normalized[name] - produced[name])))

    # (2b) where the slope residual comes from: centrosome's rps and CP's fit, run on the float64
    # arrays CP's Image would have cast to float32. Nyxus computes in double, so this is the value
    # it reproduces to ~1e-14; its distance from CP's own run is what the C++ band has to cover.
    cells = {"POWER_SPECTRUM_SLOPE": img}
    cells.update({"POWER_SPECTRUM_SLOPE_" + s: b() for s, b in SLOPE_CELLS.items()})
    for name, cell in cells.items():
        suffix = name[len("POWER_SPECTRUM_SLOPE_"):]
        mask = MASKED[suffix]() if suffix in MASKED else None
        if suffix in UINT16:
            cell = cell / 65535.0
        d = abs(slope_float64(cell, mask) - produced[name])
        ok = d <= SLOPE_BAND
        all_ok &= ok
        print("  %s float64: %s = %.17g, %.2g from CP's float32 run"
              % ("OK " if ok else "FAIL", name, slope_float64(cell, mask), d))

    # (3) every pin re-verified against this run
    for name in sorted(pins):
        if name in NOT_A_CP_ORACLE:
            all_ok = False
            print("  FAIL %s is pinned in %s under a CellProfiler table, but CP's feature of that "
                  "name is a different statistic" % (name, os.path.basename(TEST_H)))
            continue
        if name not in produced:
            all_ok = False
            print("  FAIL %s is pinned in %s but this generator cannot produce it"
                  % (name, os.path.basename(TEST_H)))
            continue
        resid = abs(produced[name] - pins[name])
        ok = resid <= ROUND_TRIP_ABSTOL
        all_ok &= ok
        rel = resid / abs(pins[name]) if pins[name] else 0.0
        print("  %s %s: cellprofiler=%.17g pinned=%.17g  abs=%.3g rel=%.3g"
              % ("OK " if ok else "FAIL", name, produced[name], pins[name], resid, rel))

    # (4) the reverse direction: a value this oracle produces that the header pins nothing for
    for name in sorted(set(produced) - set(pins)):
        all_ok = False
        print("  FAIL %s: cellprofiler produces %.17g and %s pins nothing for it"
              % (name, produced[name], os.path.basename(TEST_H)))

    print("\n%s" % ("ALL CP-VET CHECKS PASSED" if all_ok
                    else "SOME CHECKS FAILED -- do not promote"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
