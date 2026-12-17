"""ZERNIKE2D against the closed form on a ROI whose intensity centroid is a pixel centre.

The 3x3 image [[1,2,1],[2,4,2],[1,2,1]] has its intensity centroid on its middle pixel, which then
sits at r = 0 on the unit disk. R_n0(0) = (-1)^(n/2) and R_nm(0) = 0 for m > 0, so that pixel -- a
quarter of the total intensity -- belongs to every m = 0 moment and to no other. A(0,0) = 1/pi and
A(2,0) = 7/(3 pi) follow by hand; the rest come from the closed form below.

Each test reaches ZernikeFeature through a different workflow: the in-memory arrays, a segmented
file pair in RAM and out of core, a whole slide, and an anisotropic file pair, which measures
ZERNIKE2D on the pixels as acquired with the pixel size applied. The gtest counterparts in
tests/test_2d_zernike_analytic.h assert the same tables on the feature method directly.

The closed form here is the standard factorial series for R_nm, summed directly at ZernikeFeature's
geometry: the unit disk centred on the intensity centroid, of radius min(cols * sx, rows * sy).
Recipe zernike.centred_3x3 in tests/vetting/config_recipes.md.
"""
import math
import os

import numpy as np
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")

ORDER = 9  # ZernikeFeature::ZERNIKE2D_ORDER

CENTRED = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.uint32)
# one corner raised: the centroid moves off every pixel centre
OFF_CENTRE = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 3]], dtype=np.uint32)

# The same C++ evaluates the values; what separates it from the closed form is float summation order.
# The entries the fixture's symmetry makes zero land at ~1e-17 on both sides, hence the floor.
REL_TOL = 1e-12
ABS_FLOOR = 1e-15


def _indexes():
    return [(n, m) for n in range(ORDER + 1) for m in range(n + 1) if (n - m) % 2 == 0]


def _radial(n, m, r):
    return sum((-1) ** k * math.factorial(n - k) * r ** (n - 2 * k)
               / (math.factorial(k) * math.factorial((n + m) // 2 - k) * math.factorial((n - m) // 2 - k))
               for k in range((n - m) // 2 + 1))


def _closed_form(img, sx=1.0, sy=1.0):
    """|A_nm| for the 30 indexes. At r = 0 the series gives R_n0 = (-1)^(n/2) (0.0 ** 0 is 1) and
    R_nm = 0 for m > 0, so the angle atan2(0, 0) = 0 there is never weighed."""
    rows, cols = img.shape
    total = float(img.sum())
    cx = sum((i + 1) * float(img[j, i]) for j in range(rows) for i in range(cols)) / total
    cy = sum((j + 1) * float(img[j, i]) for j in range(rows) for i in range(cols)) / total
    rad = min(cols * sx, rows * sy)
    idx = _indexes()
    acc = [0j] * len(idx)
    for i in range(cols):
        for j in range(rows):
            x, y = (i + 1 - cx) * sx / rad, (j + 1 - cy) * sy / rad
            r = math.hypot(x, y)
            if r > 1.0:
                continue
            theta = math.atan2(y, x)
            w = float(img[j, i]) / total
            for k, (n, m) in enumerate(idx):
                acc[k] += w * _radial(n, m, r) * complex(math.cos(m * theta), -math.sin(m * theta))
    return [abs(a) * (n + 1) / math.pi for a, (n, m) in zip(acc, idx)]


def _zernike(df):
    cols = [c for c in df.columns if c.startswith("ZERNIKE2D")]
    assert len(cols) == 30, cols
    assert len(df) == 1, "one ROI expected"
    return df[cols].to_numpy(dtype=float)[0]


def _assert_closed_form(z, img, sx=1.0, sy=1.0):
    ref = _closed_form(img, sx, sy)
    bad = [(k, n, m, z[k], ref[k]) for k, (n, m) in enumerate(_indexes())
           if abs(z[k] - ref[k]) > abs(ref[k]) * REL_TOL + ABS_FLOOR]
    assert not bad, "ZERNIKE2D differs from the closed form at (k, n, m, nyxus, closed form): %r" % bad


def _file_pair(tmp_path, img):
    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    tifffile.imwrite(str(intdir / "a.tif"), img)
    tifffile.imwrite(str(segdir / "a.tif"), np.ones_like(img))
    return str(intdir) + os.sep, str(segdir) + os.sep


def _featurize_directory(tmp_path, img, ram_limit=None, **kw):
    intdir, segdir = _file_pair(tmp_path, img)
    nyx = nyxus.Nyxus(["ZERNIKE2D"], **kw)
    if ram_limit is not None:
        # 0 makes every ROI oversized, so it goes through the out-of-core path
        nyx.set_params(ram_limit=ram_limit)
        assert nyx.get_params("ram_limit")["ram_limit"] == ram_limit
    return _zernike(nyx.featurize_directory(intdir, segdir))


def test_2d_zernike_centred_roi_in_memory_analytic():
    z = _zernike(nyxus.Nyxus(["ZERNIKE2D"]).featurize(CENTRED, np.ones_like(CENTRED)))
    assert z[0] == pytest.approx(1.0 / math.pi, rel=1e-14)
    assert z[2] == pytest.approx(7.0 / (3.0 * math.pi), rel=1e-14)
    _assert_closed_form(z, CENTRED)


def test_2d_zernike_centred_roi_segmented_file_analytic(tmp_path):
    z = _featurize_directory(tmp_path, CENTRED)
    assert z[0] == pytest.approx(1.0 / math.pi, rel=1e-14)
    assert z[2] == pytest.approx(7.0 / (3.0 * math.pi), rel=1e-14)
    _assert_closed_form(z, CENTRED)


def test_2d_zernike_centred_roi_out_of_core_analytic(tmp_path):
    z = _featurize_directory(tmp_path, CENTRED, ram_limit=0)
    assert z[0] == pytest.approx(1.0 / math.pi, rel=1e-14)
    assert z[2] == pytest.approx(7.0 / (3.0 * math.pi), rel=1e-14)
    _assert_closed_form(z, CENTRED)


def test_2d_zernike_centred_roi_anisotropic_analytic(tmp_path):
    # pixels 2 wide and 1 high: the radius is min(3*2, 3*1) = 3 and the middle pixel is still at
    # r = 0; A(2,0) = 3/pi |-7/36 - 1/36 + 1/36 - 1/4| = 4/(3 pi)
    z = _featurize_directory(tmp_path, CENTRED, anisotropy_x=2.0, anisotropy_y=1.0)
    assert z[0] == pytest.approx(1.0 / math.pi, rel=1e-14)
    assert z[2] == pytest.approx(4.0 / (3.0 * math.pi), rel=1e-14)
    _assert_closed_form(z, CENTRED, 2.0, 1.0)


def test_2d_zernike_centred_roi_anisotropic_out_of_core_analytic(tmp_path):
    z = _featurize_directory(tmp_path, CENTRED, ram_limit=0, anisotropy_x=2.0, anisotropy_y=1.0)
    assert z[0] == pytest.approx(1.0 / math.pi, rel=1e-14)
    assert z[2] == pytest.approx(4.0 / (3.0 * math.pi), rel=1e-14)
    _assert_closed_form(z, CENTRED, 2.0, 1.0)


def test_2d_zernike_centred_roi_whole_slide_analytic(tmp_path):
    # Only A(0,0) is asserted here. Every pixel of the slide lies inside the unit disk, so A(0,0) is
    # 1/pi whatever radius the disk has -- and only if the middle pixel counts. The whole-slide
    # workflow sizes its ROI box one pixel wider and taller than the slide, which changes the radius
    # and so the higher moments; that is a separate matter from the centre pixel.
    intdir, _ = _file_pair(tmp_path, CENTRED)
    f = os.path.join(intdir, "a.tif")
    z = _zernike(nyxus.Nyxus(["ZERNIKE2D"]).featurize_files([f], [f], True))
    assert z[0] == pytest.approx(1.0 / math.pi, rel=1e-14)


def test_2d_zernike_off_centre_roi_analytic(tmp_path):
    # no pixel at r = 0: every path gives the closed form, which needs no special case here
    _assert_closed_form(_zernike(nyxus.Nyxus(["ZERNIKE2D"]).featurize(OFF_CENTRE, np.ones_like(OFF_CENTRE))),
                        OFF_CENTRE)
    _assert_closed_form(_featurize_directory(tmp_path, OFF_CENTRE, ram_limit=0), OFF_CENTRE)
