"""OFFLINE imea oracle for the 2D morphology features vetted against imea.

    python tests/vetting/oracles/gen_morphology_imea.py        (from the repository root)

Prints the paste-ready goldens AND re-verifies every golden pinned in test_2d_morphology_imea.h --
the shape2d ISO-transform table, the ellipse caliper table and the three chord tables, and checks the
ranges the maxima are held to. Any pin this generator cannot produce is reported by name and the script
exits non-zero on any mismatch.

Three groups of benchmarks, because the claims have different scopes:

SHAPE2D (the 8x8 mask from test_data.h) -- the two DIN ISO 9276-6 transforms only.
  DIAMETER_EQUAL_PERIMETER is perimeter/pi; GEODETIC_LENGTH / THICKNESS are the rectangle model
  P/4 +- sqrt(P^2/16 - A). imea implements both in imea.measure_2d.macro, and fed the NYXUS area and
  perimeter it reproduces the Nyxus values to double precision.
  SCOPE: this vets the TRANSFORM, not the area and perimeter it consumes. imea derives its own
  perimeter from cv2.arcLength (12.657 here) rather than the summed closed walks of every border,
  outer and hole (22.971), so imea's END-TO-END values on this mask do not agree with Nyxus; the
  whole gap is inherited from PERIMETER, which is vetted separately against OpenCV's border
  following on this mask and against scikit-image on the circles benchmark.
  The 19 caliper/chord statistics that used to be pinned in this file's imea table were never imea
  values at all -- imea's own numbers on this 8x8 raster differ by 12-79%, printed below as the
  `raster gap` block. They are now regression snapshots in test_2d_morphology_regression.h.

ELLIPSE (a=20, b=10, from calculate_ellipse_caliper_values) -- the caliper distributions.
  Run at dalpha=10 because that is the step Nyxus' own calipers sweep (rot_angle_increment = 10
  degrees, caliper.h), so both sample the same angles. Worst residual 4.76%.
  NOT vetted here: the three _MODE statistics. imea's own mode moves across 19..24 as dalpha goes
  5 -> 30, i.e. further than the Nyxus-imea gap, so no tolerance separates agreement from angular
  sampling noise. They are regression rows; the `mode instability` block below is the evidence.

CHORDS (a solid 81x31 rectangle, a disk joined with an oblique ellipse, and a double sector joined
  with a disk and a thin ellipse) -- the chord statistics, their angles and the angle of the
  largest Feret diameter, from the per-rotation lengths that compute_statistical_lengths returns. A step of 9 degrees gives imea ChordsFeature's 20 rotations.
  imea's rotation a is Nyxus' rotation 90 - a (mod 180): it turns the mask the other way and measures
  across Nyxus' axis (chords along rows, not columns; the Feret diameter as the vertical extent, not
  the horizontal one). The standard deviations are taken with n - 1.
  MAXCHORDS_MODE is compared on the double sector only: the rectangle's symmetry pairs its longest
  chords, and the mode of the oblique outline is also their minimum. The `mode separation` block
  measures how far the mode is from the minimum, the median and the maximum, and the run fails if one
  of them is within the tolerance plus imea's own spread, or if the mode is tied. MAXCHORDS_MIN is compared there, with its angle, and
  on the rectangle, where it does not move with the raster, and not on the oblique outline, where it
  moves by a pixel. MAXCHORDS_STDDEV is not compared on the oblique outline either: imea's own value
  moves by 1.99% with the raster, which would leave almost nothing of its 2% band.
  A chord is every run of pixels in imea and the longest run of a column in Nyxus. On the rectangle
  each line of the raster is one run, so the two sets are the same, which the run checks; on a curved
  outline they are not, and the ALLCHORDS median, mean, mode and deviation are not compared there. The `chord definition`
  block below measures that gap, and that it closes when imea's own longest run per line is taken.
  The `chord mode` block shows that the mode of all chords depends on the angular step; it is compared at
  the 9 degrees of ChordsFeature, where it leads the next length by enough to outlast the difference
  between the two rasters. At the 10 degrees the calipers share, their modes are 22, 20 and 20 in imea and
  20, 19 and 18 in Nyxus.
  The masks are cropped to their bounding box, as shape_measurements_2d crops them. The `margin
  spread` block measures how far an empty margin moves imea's values; the run fails if an assertion's
  band is narrower than that, or if a range it holds a maximum to, on the rectangle or the oblique
  outline, is not the one measured. The `wide raster` block gives imea's values on a 130x400 bar, for
  the record: no pin is compared with them, since Nyxus reads only some columns of a raster that wide.

Provenance: tool=imea 0.3.5; numpy 2.4.6; scipy 1.17.1; scikit-image 0.26.0, whose
rotate() makes the chord rasters; env=nyxus_mirp (conda);
generator=tests/vetting/oracles/gen_morphology_imea.py. Run offline; CI never invokes it.
"""
import math
import os
import re
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)     # imea 0.3.5 vs scikit-image 0.26

import imea
import skimage
from imea.measure_2d import macro, statistical_length
from skimage import transform

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
DATA_H = os.path.join(TESTS, "test_data.h")
TEST_H = os.path.join(TESTS, "test_2d_morphology_imea.h")

DALPHA = 10                # matches Nyxus' rot_angle_increment (caliper.h)
RELTOL_ISO = 1e-9          # SPEC 7 exact tier: both sides evaluate the same closed form
DALPHA_CHORDS = 9          # ChordsFeature's 20 rotations (n_angle_segments, chords.h)
RELTOL_CHORDS = 1e-9       # SPEC 7 exact tier: the pins are this generator's own values
CHORD_MARGINS = 150        # draws of the empty margins over which imea's own spread is measured
RELTOL_CALIPER = 0.06      # hull-vs-raster convention gap, matching the C++ assertion

# Nyxus inputs to the ISO transforms, from the shape2d fixture (test_2d_morphology_regression.h)
NYX_AREA = 26.0
NYX_PERIMETER = 22.970562748477146

CALIPER_KEYS = {
    "STAT_MARTIN_DIAM_MIN": "martin_min", "STAT_MARTIN_DIAM_MAX": "martin_max",
    "STAT_MARTIN_DIAM_MEAN": "martin_mean", "STAT_MARTIN_DIAM_MEDIAN": "martin_median",
    "STAT_MARTIN_DIAM_STDDEV": "martin_std",
    "STAT_NASSENSTEIN_DIAM_MIN": "nassenstein_min", "STAT_NASSENSTEIN_DIAM_MAX": "nassenstein_max",
    "STAT_NASSENSTEIN_DIAM_MEAN": "nassenstein_mean",
    "STAT_NASSENSTEIN_DIAM_MEDIAN": "nassenstein_median",
    "STAT_NASSENSTEIN_DIAM_STDDEV": "nassenstein_std",
    "STAT_FERET_DIAM_MIN": "feret_min", "STAT_FERET_DIAM_MAX": "feret_max",
    "STAT_FERET_DIAM_MEAN": "feret_mean", "STAT_FERET_DIAM_MEDIAN": "feret_median",
    "STAT_FERET_DIAM_STDDEV": "feret_std",
    "ALLCHORDS_MIN": "allchords_min",
    "DIAMETER_MIN_ENCLOSING_CIRCLE": "diameter_min_enclosing_circle",
}


def parse_fixture(txt, name):
    body = txt.split(name + "[] = {", 1)[1].split("};", 1)[0]
    tok = [(int(x), int(y), int(v)) for x, y, v in
           re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}", body)]
    w = max(t[0] for t in tok) + 1
    h = max(t[1] for t in tok) + 1
    a = np.zeros((h, w), dtype=np.int64)
    for x, y, v in tok:
        a[y, x] = v
    return a


def parse_pins(txt, table):
    body = txt.split(table + "{", 1)[1].split("};", 1)[0]
    body = re.sub(r"//[^\n]*", "", body)
    return {n: float(v) for n, v in
            re.findall(r'\{\s*"([A-Z0-9_]+)"\s*,\s*([-0-9.eE+]+)\s*\}', body)}


def ellipse_mask():
    """The fixture calculate_ellipse_caliper_values() builds in test_2d_morphology_common.h."""
    a, b, cx, cy = 20.0, 10.0, 26.0, 16.0
    yy, xx = np.mgrid[0:33, 0:53]
    return (((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2) <= 1.0


def rectangle_mask():
    """The solid 81x31 rectangle of test_2d_morphology_chords_rectangle_imea()."""
    return np.ones((31, 81), dtype=bool)


def disk_ellipse_mask():
    """disk_ellipse_roi_rows() of test_2d_morphology_common.h, cropped to its bounding box."""
    y, x = np.mgrid[0:173, 0:173] - 86.0
    u, v = (x * 0.6428 + y * 0.7660) / 80.0, (x * 0.7660 - y * 0.6428) / 10.0
    m = (x * x + y * y <= 400.0) | (u * u + v * v <= 1.0)
    if m.sum() != 3005:
        raise SystemExit(f"the oblique mask has {m.sum()} pixels, not the fixture's 3005")
    ys, xs = np.nonzero(m)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def double_sector_mask():
    """double_sector_roi_rows() of test_2d_morphology_common.h, cropped to its bounding box."""
    y, x = np.mgrid[0:125, 0:125] - 62.0
    r2, u, v = x * x + y * y, x * 0.6428 + y * 0.7660, x * 0.7660 - y * 0.6428
    m = ((r2 <= 400.0) | ((r2 <= 1632.0) & (np.abs(v) <= np.abs(u)))
         | (u * u / 4096.0 + v * v / 36.0 <= 1.0))
    if m.sum() != 3505:
        raise SystemExit(f"the double sector has {m.sum()} pixels, not the fixture's 3505")
    ys, xs = np.nonzero(m)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def nyxus_peak_angle(lengths, angles, name, smallest=False):
    """The Nyxus rotation, in degrees, of the longest or the shortest of imea's per-rotation lengths."""
    peak = lengths.min() if smallest else lengths.max()
    top = np.flatnonzero(lengths == peak)
    if len(top) != 1:
        raise SystemExit(f"{name}: imea's {'smallest' if smallest else 'largest'} length is shared by "
                         f"{len(top)} rotations")
    return float((90 - angles[top[0]]) % 180)


def unique_mode(lengths, name):
    """The most frequent of imea's lengths, how often it occurs, and how often the next one does."""
    values, counts = np.unique(lengths, return_counts=True)
    order = np.argsort(counts)[::-1]
    if counts[order[0]] == counts[order[1]]:
        raise SystemExit(f"{name}: imea's mode is tied between {values[order[0]]} and {values[order[1]]}")
    return float(values[order[0]]), int(counts[order[0]]), int(counts[order[1]])


def chord_goldens(mask, outline):
    """The chord statistics of imea's own lengths; an angle only where one rotation holds it."""
    _, _, _, longest, chords, angles = statistical_length.compute_statistical_lengths(
        mask, DALPHA_CHORDS)
    out = {}
    if outline == "sector":
        _, low, _, _, mode, _ = statistical_length.distribution_parameters(longest)
        if float(mode) != unique_mode(longest, "sector")[0]:
            raise SystemExit("sector: imea's mode is not the most frequent of its own lengths")
        low_angle = nyxus_peak_angle(longest, angles, "sector", smallest=True)
        return {"MAXCHORDS_MODE": float(mode), "MAXCHORDS_MIN": float(low),
                "MAXCHORDS_MIN_ANG": math.radians(low_angle)}
    oblique = outline == "oblique"
    for prefix, v in (("MAXCHORDS", longest), ("ALLCHORDS", chords)):
        high, low, median, mean, mode, _ = statistical_length.distribution_parameters(v)
        out[prefix + "_MAX"] = float(high)
        # there the shortest of the longest chords is 40 or 41 as the raster moves, and the shortest of
        # all is one pixel, as on the ellipse and the rectangle, where it is compared
        if not oblique:
            out[prefix + "_MIN"] = float(low)
        if oblique and prefix == "ALLCHORDS":
            continue
        out[prefix + "_MEDIAN"], out[prefix + "_MEAN"] = float(median), float(mean)
        if not oblique:  # there its move with the raster nearly fills the 2% band
            out[prefix + "_STDDEV"] = float(np.std(v, ddof=1))
        if prefix == "ALLCHORDS":  # the mode of the longest chords is compared on the double sector
            out[prefix + "_MODE"] = float(mode)
    if oblique:
        peak = math.radians(nyxus_peak_angle(longest, angles, "chords"))
        # the longest chord of all is the longest of the per-rotation longest
        out["MAXCHORDS_MAX_ANG"] = out["ALLCHORDS_MAX_ANG"] = peak
        feret, _, _, _, _, angles10 = statistical_length.compute_statistical_lengths(mask, DALPHA)
        out["MAX_FERET_ANGLE"] = nyxus_peak_angle(feret, angles10, "Feret")
    return out


def chord_band(name, value, tol_abs, tol_rel):
    """The absolute tolerance assert_chords_imea() holds a chord golden to, from the header's tables."""
    if (name in tol_abs) == (name in tol_rel):
        raise SystemExit(f"{name} needs exactly one tolerance, absolute or relative")
    return tol_abs[name] if name in tol_abs else tol_rel[name] * value


def check_public_api(mask):
    """The per-rotation lengths are the ones behind shape_measurements_2d, which crops the mask."""
    _, _, _, longest, chords, _ = statistical_length.compute_statistical_lengths(mask, DALPHA_CHORDS)
    pub = imea.shape_measurements_2d(np.pad(mask, 5), spatial_resolution_xy=1.0,
                                     dalpha=DALPHA_CHORDS).iloc[0]
    for key, have in (("maxchords", longest), ("allchords", chords)):
        if float(pub[key + "_mean"]) != have.mean() or float(pub[key + "_std"]) != np.std(have):
            raise SystemExit(f"{key}: the per-rotation lengths are not shape_measurements_2d's")


def longest_run_per_line(mask):
    """imea's longest chord of each line of its rotated masks, Nyxus' definition of a chord."""
    out = []
    for a in range(0, 180, DALPHA_CHORDS):
        turned = transform.rotate(mask, a, resize=True) > 0.5
        out += [statistical_length.find_max_chord(line[None, :])[0] for line in turned if line.any()]
    return np.array(out)


def main():
    data = open(DATA_H, encoding="utf-8", errors="replace").read()
    shape2d = (parse_fixture(data, "shape2d_morphology_mask") > 0)
    ell = ellipse_mask()

    got = {}
    got["DIAMETER_EQUAL_PERIMETER"] = float(macro.perimeter_equal_diameter(NYX_PERIMETER))
    gl, th = macro.geodeticlength_and_thickness(NYX_AREA, NYX_PERIMETER)
    got["GEODETIC_LENGTH"], got["THICKNESS"] = float(gl), float(th)

    e = imea.shape_measurements_2d(ell, spatial_resolution_xy=1.0, dalpha=DALPHA).iloc[0]
    for feat, key in CALIPER_KEYS.items():
        got[feat] = float(e[key])

    print(f"# imea {getattr(imea, '__version__', '0.3.5')}, numpy {np.__version__}, "
          f"scikit-image {skimage.__version__}, "
          f"dalpha={DALPHA}")
    print("# paste-ready goldens")
    for name in sorted(got):
        print(f'\t{{"{name}", {got[name]!r}}},')

    # Evidence block 1: why the 19 shape2d caliper statistics are regression, not imea rows.
    s = imea.shape_measurements_2d(shape2d, spatial_resolution_xy=1.0, dalpha=DALPHA).iloc[0]
    print("\n# raster gap -- imea's own caliper values on the 8x8 shape2d mask, against the "
          "Nyxus snapshots now pinned in test_2d_morphology_regression.h")
    for feat, pin in (("STAT_FERET_DIAM_MIN", 4.47301), ("STAT_FERET_DIAM_MAX", 6.3222),
                      ("STAT_MARTIN_DIAM_MIN", 4.25885), ("STAT_MARTIN_DIAM_MAX", 6.12801),
                      ("STAT_NASSENSTEIN_DIAM_MIN", 1.67316),
                      ("STAT_NASSENSTEIN_DIAM_MAX", 6.24165)):
        got_i = float(s[CALIPER_KEYS[feat]])
        print(f"    {feat:32s} nyxus={pin:8.5f} imea={got_i:8.5f} "
              f"rel={100*abs(got_i-pin)/pin:5.1f}%")

    # Evidence block 2: why the three _MODE statistics cannot be vetted at any honest tolerance.
    print("\n# mode instability -- imea's own mode on the ellipse, across its angular step")
    print(f"    {'dalpha':>6s} {'feret_mode':>11s} {'martin_mode':>12s} {'nassenstein_mode':>17s}")
    for d in (5, 9, 10, 15, 18, 30):
        ed = imea.shape_measurements_2d(ell, spatial_resolution_xy=1.0, dalpha=d).iloc[0]
        print(f"    {d:6d} {float(ed['feret_mode']):11.1f} {float(ed['martin_mode']):12.1f} "
              f"{float(ed['nassenstein_mode']):17.1f}")

    outlines = {"rectangle": rectangle_mask(), "oblique": disk_ellipse_mask(),
                "sector": double_sector_mask()}
    for mask in outlines.values():
        check_public_api(mask)
    chord_got = {f"morphology_2d_imea_chords_{label}_ref_vals": chord_goldens(mask, label)
                 for label, mask in outlines.items()}
    for table, values in chord_got.items():
        feret = f" (MAX_FERET_ANGLE: step {DALPHA})" if "MAX_FERET_ANGLE" in values else ""
        print(f"\n# {table}, step {DALPHA_CHORDS} degrees{feret}")
        for name, value in values.items():
            print(f'\t{{"{name}", {value!r}}},')

    # Evidence block 3: why ALLCHORDS is compared on the rectangle only.
    print("\n# chord definition -- mean of imea's chords, counting every run or the longest per line")
    for label, m in (("rectangle", outlines["rectangle"]), ("ellipse", ell[6:-6, 6:-6]),
                     ("oblique", outlines["oblique"])):
        every = statistical_length.compute_statistical_lengths(m, DALPHA_CHORDS)[4]
        line = longest_run_per_line(m)
        print(f"    {label:10s} every run: n={len(every):5d} mean={every.mean():8.4f}   "
              f"longest per line: n={len(line):5d} mean={line.mean():8.4f}")
        if label == "rectangle" and not np.array_equal(np.sort(every), np.sort(line)):
            raise SystemExit("a line of the rectangle's raster has several runs, so imea and Nyxus "
                             "count different chords and the ALLCHORDS goldens are not comparable")

    # Evidence block 4: the mode of all chords depends on the angular step, so it is compared at the step
    # of ChordsFeature only.
    print("\n# chord mode -- imea's most frequent chord of the rectangle, across its angular step")
    for d in (5, 9, 10, 15, 18, 20, 30):
        every = statistical_length.compute_statistical_lengths(outlines["rectangle"], d)[4]
        first, second = np.sort(np.unique(every, return_counts=True)[1])[:-3:-1]
        print(f"    {d:6d} {statistical_length.distribution_parameters(every)[4]:6.1f}   "
              f"{first} times, the next length {second}")

    # Evidence block 5: imea's own spread, which the tolerances of the C++ assertion have to cover. An
    # empty margin changes nothing but where the rotated raster falls. The four sides are drawn
    # independently, because equal ones keep the mask centred and move the raster less.
    margins = np.random.default_rng(0).integers(0, 36, (CHORD_MARGINS, 4))
    print(f"\n# margin spread -- imea's chord values over {CHORD_MARGINS} draws of 0 to 35 empty pixels "
          "on each side of the mask")
    test = open(TEST_H, encoding="utf-8", errors="replace").read()
    tol_abs = parse_pins(test, "morphology_2d_imea_chords_abs_ref_tols")
    tol_rel = parse_pins(test, "morphology_2d_imea_chords_rel_ref_tols")
    ranges = {label: [parse_pins(test, f"morphology_2d_imea_chords_{label}_{end}_ref_vals")
                      for end in ("low", "high")] for label in ("rectangle", "oblique")}
    outside = 0
    for (label, mask), values in zip(outlines.items(), chord_got.values()):
        lows, highs = ranges.get(label, ({}, {}))
        runs = [chord_goldens(np.pad(mask, ((top, bottom), (left, right))), label)
                for top, bottom, left, right in margins]
        for name, value in values.items():
            low, high = min(r[name] for r in runs), max(r[name] for r in runs)
            if name in lows:
                covered = (low, high) == (lows[name], highs[name])
                held = f"range={lows[name]:g}..{highs[name]:g}"
            else:
                band = chord_band(name, value, tol_abs, tol_rel)
                covered = max(high - value, value - low) <= band
                held = f"band=+-{band:.4g}"
            outside += not covered
            print(f"    {label:10s} {name:18s} pin={value:9.4f} "
                  f"spread={low:9.4f}..{high:9.4f} {held}{'' if covered else '  OUTSIDE'}")
    # why MAXCHORDS_STDDEV is not compared on the oblique outline: how far it moves from
    # imea's value on the cropped mask, against the 2% band it has on the rectangle
    turned = [statistical_length.compute_statistical_lengths(
        np.pad(outlines["oblique"], ((top, bottom), (left, right))), DALPHA_CHORDS)[3:5]
        for top, bottom, left, right in margins]
    devs = [np.std(v, ddof=1) for v, _ in turned]
    shortest = [float(every.min()) for _, every in turned]
    own = np.std(statistical_length.compute_statistical_lengths(
        outlines["oblique"], DALPHA_CHORDS)[3], ddof=1)
    print(f"    oblique    MAXCHORDS_STDDEV   not pinned    spread={min(devs):9.4f}..{max(devs):9.4f}, "
          f"at most {100 * max(abs(d - own) for d in devs) / own:.2f}% from {own:.4f}; "
          f"band {100 * tol_rel['MAXCHORDS_STDDEV']:g}%")
    print(f"    oblique    ALLCHORDS_MIN      not pinned    spread={min(shortest):9.4f}..{max(shortest):9.4f}")

    # Evidence block 6: a wrong statistic must not pass for the mode. The shortest, the median and the
    # longest of the longest chords have to stay further from the pin, wherever the raster falls, than the
    # assertion's tolerance plus the most that any of the three moves with the raster.
    pin = chord_got["morphology_2d_imea_chords_sector_ref_vals"]["MAXCHORDS_MODE"]
    others = {"minimum": [], "median": [], "maximum": []}
    leads = []
    for top, bottom, left, right in margins:
        v = statistical_length.compute_statistical_lengths(
            np.pad(outlines["sector"], ((top, bottom), (left, right))), DALPHA_CHORDS)[3]
        _, first, second = unique_mode(v, "sector")
        leads.append(first - second)
        for key, value in zip(others, (v.min(), np.median(v), v.max())):
            others[key].append(float(value))
    print("\n# mode separation -- the double sector's longest chords over the same draws, against the "
          f"mode's pin {pin:g}")
    _, first, second = unique_mode(statistical_length.compute_statistical_lengths(
        outlines["sector"], DALPHA_CHORDS)[3], "sector")
    print(f"    the mode occurs at {first} rotations and the next length at {second}; over the draws it is "
          f"unique, ahead by {min(leads)} to {max(leads)}")
    reach = tol_abs["MAXCHORDS_MODE"] + max(max(seen) - min(seen) for seen in others.values())
    print(f"    required distance from the pin: more than {reach:g}")
    for key, seen in others.items():
        apart = min(abs(value - pin) for value in seen)
        clear = apart > reach
        outside += not clear
        print(f"    {key:8s} {min(seen):6.1f}..{max(seen):6.1f}  at least {apart:g} from the pin"
              f"{'' if clear else '  TOO CLOSE'}")

    # Evidence block 7: imea on a raster 200 pixels wide or more, where Nyxus skips columns and imea does not.
    _, _, _, longest, chords, angles = statistical_length.compute_statistical_lengths(
        np.ones((400, 130), dtype=bool), DALPHA_CHORDS)
    print("\n# wide raster -- imea's chords on a solid 130x400 bar, reading every line; not compared")
    for key, v in (("MAXCHORDS", longest), ("ALLCHORDS", chords)):
        high, low, median, mean, mode, _ = statistical_length.distribution_parameters(v)
        print(f"    {key} max={high:g} min={low:g} median={median:g} mean={mean:.3f} mode={mode:g} "
              f"stddev={np.std(v, ddof=1):.3f}")
    peaks = sorted(int((90 - a) % 180) for a in angles[longest == longest.max()])
    print(f"    the longest chord is at {' and '.join(map(str, peaks))} degrees")

    # a feature is pinned on more than one benchmark, so a pin is identified by its table and name
    checks, unpinned = [], []
    for table, rel, values in [("morphology_2d_imea_shape2d_ref_vals", RELTOL_ISO, got),
                               ("morphology_2d_imea_ellipse_ref_vals", RELTOL_CALIPER, got)] + [
                                   (t, RELTOL_CHORDS, v) for t, v in chord_got.items()]:
        pins = parse_pins(test, table)
        checks += [(table, name, value, rel, values) for name, value in sorted(pins.items())]
        if values is not got:
            ranged = {name for label, (lows, _) in ranges.items()
                      if table == f"morphology_2d_imea_chords_{label}_ref_vals" for name in lows}
            unpinned += [(table, name) for name in sorted(set(values) - set(pins) - ranged)]

    print(f"\n# verifying {len(checks)} pinned goldens against this run")
    nok = nfail = nmiss = 0
    for table, name, want, tolerance, values in checks:
        if name not in values:
            print(f"  MISSING {table} {name}: pinned {want!r} but this generator produces "
                  "no such value")
            nmiss += 1
            continue
        have = values[name]
        rel = abs(have - want) / max(abs(want), 1e-12)
        if rel <= tolerance:
            print(f"  OK   {table} {name}: imea={have!r} pinned={want!r} rel={rel:.3g}")
            nok += 1
        else:
            print(f"  FAIL {table} {name}: imea={have!r} pinned={want!r} rel={rel:.3g} "
                  f"(tol {tolerance})")
            nfail += 1

    for table, name in unpinned:
        print(f"  UNPINNED {table} {name}: this generator produces {chord_got[table][name]!r} but no pin holds it")

    print(f"\n{nok} verified, {nfail} failed, {nmiss} unproducible")
    if outside:
        print(f"{outside} chord bands do not fit imea's own spread or reach another statistic")
    if nfail or nmiss or unpinned or outside:
        print("SOME CHECKS FAILED -- do not promote")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
