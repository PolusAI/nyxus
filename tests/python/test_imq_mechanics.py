"""Mechanics tests for the image-quality features, through the Python API.

POWER_SPECTRUM_SLOPE is the slope of log power against log frequency radius. Blur removes the high
frequencies, so on an image blurred step by step the slope is negative and falls. The series is the
one the image-quality documentation page uses: a 128 x 128 disk of grey level 255 and radius 40 on
0, blurred with a Gaussian of sigma 0, 1, 2 and 4 pixels. It is scored both as an array with a mask
of ones (128 x 128, a power of 2) and from files in whole-image mode, where the image matrix is
129 x 129: Nyxus adds a row and a column, which POWER_SPECTRUM_SLOPE sets to the image's mean.

Kind: *mechanics* per tests/vetting/SPEC.md 2. The values themselves are vetted against CellProfiler
in tests/test_imq_cellprofiler.h; this checks the direction blur moves them.
"""
import os

import numpy as np
import pytest

import nyxus

SIGMAS = (0, 1, 2, 4)


def _blur(a, sigma):
    """Separable Gaussian blur, kernel truncated at 4 sigma, edges mirrored (as the docs example)."""
    if sigma == 0:
        return a.astype(np.float64)
    r = int(4 * sigma + 0.5)
    x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * sigma * sigma))
    k /= k.sum()
    a = np.pad(a.astype(np.float64), r, mode="symmetric")
    a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, a)


def _blur_series():
    yy, xx = np.mgrid[:128, :128]
    disk = np.where((yy - 63.5) ** 2 + (xx - 63.5) ** 2 < 40 ** 2, 255, 0)
    return [np.round(_blur(disk, s)).astype(np.uint16) for s in SIGMAS]


def _assert_falls(slopes, what):
    assert all(s < 0 for s in slopes), "%s: slopes %s are not all negative" % (what, slopes)
    assert all(a > b for a, b in zip(slopes, slopes[1:])), \
        "%s: slopes %s for sigma %s do not fall with blur" % (what, slopes, SIGMAS)


def test_imq_power_spectrum_slope_falls_with_blur_array_mechanics():
    slopes = []
    for img in _blur_series():
        a = img.astype(np.uint32)
        t = nyxus.ImageQuality(["POWER_SPECTRUM_SLOPE"]).featurize(a, np.ones_like(a))
        slopes.append(float(t["POWER_SPECTRUM_SLOPE"].iloc[0]))
    _assert_falls(slopes, "mask of ones, 128 x 128")


def test_imq_power_spectrum_slope_falls_with_blur_whole_image_mechanics(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    for s, img in zip(SIGMAS, _blur_series()):
        tifffile.imwrite(os.path.join(tmp_path, "s%d.tif" % s), img)
    t = nyxus.ImageQuality(["POWER_SPECTRUM_SLOPE"]).featurize_directory(str(tmp_path), str(tmp_path))
    by_sigma = {int(os.path.basename(p.replace("\\", "/"))[1:-4]): float(v)
                for p, v in zip(t["intensity_image"], t["POWER_SPECTRUM_SLOPE"])}
    assert sorted(by_sigma) == list(SIGMAS), by_sigma
    _assert_falls([by_sigma[s] for s in SIGMAS], "whole-image mode, 129 x 129")
