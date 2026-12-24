"""OFFLINE golden generator for tests/test_{2d,3d}_firstorder_mirp.h (SPEC 6.4).

Runs MIRP's intensity-based statistics on the two first-order fixtures, prints the golden tables and
re-verifies every pin of both headers. Exits non-zero on a pin that is not MIRP's own number, on a pin
MIRP does not produce, and on a value the header does not pin. Run offline; CI never invokes it.

    conda create -n nyxus_mirp -c conda-forge python=3.11 mirp numpy
    python tests/vetting/oracles/gen_firstorder_mirp.py

MEDIAN_ABSOLUTE_DEVIATION is MIRP's stat_medad (IBSI N72L): the mean of the absolute deviations from
the median. MATLAB's mad(x, 1), the median of those deviations, is another quantity.

ROBUST_MEAN is the mean of the samples in [P10, P90], both ends included. MIRP has no column for it but
computes it inside stat_rmad (IBSI 1128), the mean absolute deviation of those samples from their mean.
It is taken here from MIRP's public columns in two runs:

  1. on the ROI: stat_p10, stat_p90 and stat_rmad;
  2. on the ROI's samples in [stat_p10, stat_p90]: stat_mean, the robust mean, and stat_mad.

The second run's stat_mad must equal the first run's stat_rmad, which holds only if the window selected
here is the one MIRP's own robust statistic takes. As negative controls, a window without its upper end
and the whole ROI must each miss that equality.

Fixtures, read from the files the C++ tests read:
  2D  bench_irregular13x18_intensity: pixelIntensityFeaturesTestData in tests/test_data.h
  3D  bench_ut57_3d: ut_inten.nii and ut_mask57.nii, label 57. The volume holds whole values only, so
      the grey levels Nyxus computes on, mapped back to the volume's own domain, are the file's values.
"""
import logging
import os
import re
import sys
from importlib import metadata

import numpy as np

# MIRP narrates at INFO into the same stream as the golden table, and configures its own logger
# during the run, so the level has to be suppressed globally rather than set on a logger
logging.disable(logging.INFO)
import mirp   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
TEST_DATA_H = os.path.join(TESTS, "test_data.h")
PHANTOMS = os.path.join(TESTS, "data", "nifti", "phantoms")
UT_LABEL = 57

NIFTI_DTYPE = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64}


def read_2d_fixture():
    """-> (intensities, mask), each shaped (1, y, x)."""
    text = open(TEST_DATA_H, encoding="utf-8", errors="replace").read()
    body = re.search(r"pixelIntensityFeaturesTestData\s*\[\]\s*=\s*\{(.*?)\};", text, re.S)
    if body is None:
        raise RuntimeError("no pixelIntensityFeaturesTestData in test_data.h")
    px = np.array([[int(v) for v in t] for t in
                   re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}", body.group(1))])
    if len(px) != 154 or px[:, 2].sum() != 5015224:
        raise RuntimeError("pixelIntensityFeaturesTestData is not the 154-pixel ROI of benchmarks.md")
    image = np.zeros((1, px[:, 1].max() + 1, px[:, 0].max() + 1))
    mask = np.zeros(image.shape, dtype=bool)
    image[0, px[:, 1], px[:, 0]] = px[:, 2]
    mask[0, px[:, 1], px[:, 0]] = True
    return image, mask


def read_nifti(path):
    """-> the volume shaped (z, y, x). Uncompressed little-endian single-file NIfTI-1 only."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if int(np.frombuffer(raw, "<i4", 1, 0)[0]) != 348 or raw[344:347] != b"n+1":
        raise RuntimeError("%s is not an uncompressed single-file NIfTI-1" % path)
    dim = np.frombuffer(raw, "<i2", 8, 40)
    datatype = int(np.frombuffer(raw, "<i2", 1, 70)[0])
    vox_offset, slope, inter = np.frombuffer(raw, "<f4", 3, 108)
    if (slope, inter) not in ((0.0, 0.0), (1.0, 0.0)):
        raise RuntimeError("%s carries a rescale this reader does not apply" % path)
    nx, ny, nz = (int(d) for d in dim[1:4])
    return np.frombuffer(raw, NIFTI_DTYPE[datatype], nx * ny * nz, int(vox_offset)).reshape((nz, ny, nx))


def read_3d_fixture():
    """-> (intensities, mask), each shaped (z, y, x)."""
    image = read_nifti(os.path.join(PHANTOMS, "ut_inten.nii")).astype(float)
    mask = read_nifti(os.path.join(PHANTOMS, "ut_mask57.nii")) == UT_LABEL
    if not np.array_equal(image, np.floor(image)):
        raise RuntimeError("ut_inten.nii holds fractional values, which Nyxus would quantize")
    if mask.sum() != 274432:
        raise RuntimeError("the ut phantom's label 57 is not the 274432-voxel ROI of benchmarks.md")
    return image, mask


def statistics(image, mask):
    """-> {MIRP column: value} of the intensity-based statistics of one ROI."""
    res = mirp.extract_features(image=image, mask=mask, by_slice=False,
                                base_feature_families="statistics")
    row = (res[0] if isinstance(res, list) else res).iloc[0]
    return {c: float(row[c]) for c in row.index if c.startswith("stat_")}


def robust_stats(image, mask):
    """-> ({Nyxus feature, undimensioned: value}, True when the window is the one stat_rmad takes)."""
    whole = statistics(image, mask)
    p10, p90, rmad = whole["stat_p10"], whole["stat_p90"], whole["stat_rmad"]
    window = statistics(image, mask & (image >= p10) & (image <= p90))
    print("  P10 %.17g, P90 %.17g, stat_rmad %.17g" % (p10, p90, rmad))

    ok = window["stat_mad"] == rmad
    print("  [%s] stat_mad of the [P10, P90] samples is stat_rmad" % ("PASS" if ok else "FAIL"))
    for label, control in (("[P10, P90)", statistics(image, mask & (image >= p10) & (image < p90))),
                           ("the whole ROI", whole)):
        missed = control["stat_mad"] != rmad
        print("  [%s] control: over %s it is %.17g" % ("PASS" if missed else "FAIL", label,
                                                       control["stat_mad"]))
        ok = ok and missed
    return {"MEDIAN_ABSOLUTE_DEVIATION": whole["stat_medad"], "ROBUST_MEAN": window["stat_mean"]}, ok


def verify_pins(header, table, computed):
    """Compare the pins of `table` with this run, in both directions. The pins are MIRP's own digits at
    %.17g, which parse back to the same double, so they are held to equality."""
    text = re.sub(r"//[^\n]*", "", open(os.path.join(TESTS, header), encoding="utf-8").read())
    m = re.search(r"ref_vals_map<double>\s+" + re.escape(table) + r"\s*\{(.*?)\n\};", text, re.S)
    if m is None:
        print("  FAIL no table %s in %s" % (table, header))
        return False
    pins = {n: float(v) for n, v in re.findall(r'\{\s*"(\w+)"\s*,\s*([-+0-9.eE]+)\s*\}', m.group(1))}
    ok = True
    for name in sorted(set(pins) | set(computed)):
        if pins.get(name) != computed.get(name):
            print("  FAIL %s: MIRP=%r pinned=%r" % (name, computed.get(name), pins.get(name)))
            ok = False
    print("  %d pins of %s checked against this run" % (len(pins), header))
    return ok


def main():
    print("mirp %s, numpy %s" % (metadata.version("mirp"), np.__version__))
    ok = True
    for dim, prefix, fixture in (("2d", "", read_2d_fixture), ("3d", "3", read_3d_fixture)):
        print("\n=== %s ===" % dim.upper())
        values, window_ok = robust_stats(*fixture())
        values = {prefix + name: v for name, v in values.items()}
        for name in sorted(values):
            print('    {"%s", %.17g},' % (name, values[name]))
        ok = verify_pins("test_%s_firstorder_mirp.h" % dim, "firstorder_%s_mirp_ref_vals" % dim,
                         values) and window_ok and ok
    print("\n%s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- do not paste goldens"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
