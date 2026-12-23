"""Mechanics tests for the image-quality features, through the Python API.

POWER_SPECTRUM_SLOPE is the slope of log power against log frequency radius. Blur removes the high
frequencies, so on an image blurred step by step the slope is negative and falls. SHARPNESS is the
share of edge pixels that are sharp, and on this high-contrast series it falls too. The series is the
one the image-quality documentation page uses: a 128 x 128 disk of grey level 255 and radius 40 on
0, blurred with a Gaussian of sigma 0, 1, 2 and 4 pixels. It is scored both as an array with a mask
of ones (128 x 128, a power of 2) and from files in whole-image mode, where the image matrix is
129 x 129: Nyxus adds a row and a column, which POWER_SPECTRUM_SLOPE sets to the image's mean and
SHARPNESS reads as 0. The saturations count the image's own pixels, without that row and column.

Kind: *mechanics* per tests/vetting/SPEC.md 2. The values themselves are vetted against CellProfiler
in tests/test_imq_cellprofiler.h and against the reference DOM implementation in
tests/test_imq_pydom.h; this checks the direction blur moves them.

ImageQuality.featurize converts an array to uint32 as Nyxus.featurize does: each image whose
minimum is negative is shifted so its own minimum becomes 0, an integer image in int64 so an int8
or int16 image keeps its whole range, and the other images of a stack keep their values. The
image quality features are computed on the shifted grey levels and are not converted back, as for
an image read from a file. So an integer array with negative values gives the same features as the
same image shifted to start at 0, and as the same image written to a TIFF file (a floating-point
file is rescaled to 0 .. --fpimgdr instead, so that last equality holds for integer images only);
and the caller's array is left as it was.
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


def _whole_image_series(tmp_path, feature):
    """-> `feature` of each image of the blur series, read from files in whole-image mode."""
    tifffile = pytest.importorskip("tifffile")
    for s, img in zip(SIGMAS, _blur_series()):
        tifffile.imwrite(os.path.join(tmp_path, "s%d.tif" % s), img)
    t = nyxus.ImageQuality([feature]).featurize_directory(str(tmp_path), str(tmp_path))
    by_sigma = {int(os.path.basename(p.replace("\\", "/"))[1:-4]): float(v)
                for p, v in zip(t["intensity_image"], t[feature])}
    assert sorted(by_sigma) == list(SIGMAS), by_sigma
    return [by_sigma[s] for s in SIGMAS]


def test_imq_power_spectrum_slope_falls_with_blur_whole_image_mechanics(tmp_path):
    _assert_falls(_whole_image_series(tmp_path, "POWER_SPECTRUM_SLOPE"), "whole-image mode, 129 x 129")


def _assert_sharpness_falls(values, what):
    assert all(0 < v <= np.sqrt(2) for v in values), "%s: %s are not all in (0, sqrt(2)]" % (what, values)
    assert all(a > b for a, b in zip(values, values[1:])), \
        "%s: sharpness %s for sigma %s does not fall with blur" % (what, values, SIGMAS)


def test_imq_sharpness_falls_with_blur_array_mechanics():
    values = []
    for img in _blur_series():
        a = img.astype(np.uint32)
        t = nyxus.ImageQuality(["SHARPNESS"]).featurize(a, np.ones_like(a))
        values.append(float(t["SHARPNESS"].iloc[0]))
    _assert_sharpness_falls(values, "mask of ones, 128 x 128")


def test_imq_sharpness_falls_with_blur_whole_image_mechanics(tmp_path):
    _assert_sharpness_falls(_whole_image_series(tmp_path, "SHARPNESS"), "whole-image mode, 129 x 129")


def test_imq_saturation_whole_image_mechanics(tmp_path):
    # 3 of the 25 pixels are at the maximum and 4 at the minimum, as with a mask of ones: the row and
    # the column of 0 whole-image mode adds are not counted
    tifffile = pytest.importorskip("tifffile")
    img = np.array([[5, 2, 5, 4, 4], [3, 3, 3, 1, 3], [2, 1, 1, 1, 3], [4, 2, 2, 2, 3], [3, 5, 3, 3, 2]], np.uint16)
    tifffile.imwrite(os.path.join(tmp_path, "i.tif"), img)
    t = nyxus.ImageQuality(["MAX_SATURATION", "MIN_SATURATION"]).featurize_directory(str(tmp_path), str(tmp_path))
    assert t["MAX_SATURATION"].tolist() == [3 / 25]
    assert t["MIN_SATURATION"].tolist() == [4 / 25]


IMQ_FEATURES = ["FOCUS_SCORE", "LOCAL_FOCUS_SCORE", "POWER_SPECTRUM_SLOPE", "MAX_SATURATION",
                "MIN_SATURATION", "SHARPNESS"]


def _textured_image(dtype, low, high):
    """-> a 32 x 32 image of `dtype` with values spread over low .. high, both reached."""
    rng = np.random.default_rng(7)
    img = rng.integers(low, high + 1, (32, 32))
    img[0, 0], img[-1, -1] = low, high
    return img.astype(dtype)


def _negative_stack():
    """-> a 2 x 16 x 16 int16 stack holding negative values, with one square ROI per image."""
    stack = (np.arange(2 * 16 * 16).reshape(2, 16, 16) % 23 - 7).astype(np.int16)
    labels = np.zeros(stack.shape, dtype=np.uint32)
    labels[..., 2:12, 3:13] = 1
    return stack, labels


@pytest.mark.parametrize("dtype, low, high", [
    (np.int8, -100, 100),
    (np.int16, -1024, 3071),
    (np.int16, -32768, 32767),
])
def test_imq_featurize_array_negative_same_as_shifted_mechanics(dtype, low, high):
    intens = _textured_image(dtype, low, high)
    shifted = (intens.astype(np.int64) - low).astype(np.uint32)

    df = nyxus.ImageQuality(IMQ_FEATURES).featurize(intens)
    reference = nyxus.ImageQuality(IMQ_FEATURES).featurize(shifted)

    assert df[IMQ_FEATURES].values.tolist() == reference[IMQ_FEATURES].values.tolist()


def test_imq_featurize_array_negative_pixel_is_the_minimum_mechanics():
    # An int16 image of 10s with one pixel at -5: that pixel is the image's single minimum, so
    # 35 of the 36 pixels are at the maximum.
    intens = np.full((6, 6), 10, dtype=np.int16)
    intens[2, 3] = -5

    df = nyxus.ImageQuality(["MAX_SATURATION", "MIN_SATURATION"]).featurize(intens)

    assert df["MAX_SATURATION"].iloc[0] == pytest.approx(35 / 36)
    assert df["MIN_SATURATION"].iloc[0] == pytest.approx(1 / 36)


def test_imq_featurize_array_negative_stack_left_unchanged_mechanics():
    intens, labels = _negative_stack()
    before = intens.copy()

    nyxus.ImageQuality(IMQ_FEATURES).featurize(intens, labels)

    assert intens.dtype == before.dtype
    assert intens.tobytes() == before.tobytes()


def test_imq_featurize_array_same_as_file_mechanics(tmp_path):
    # The same int16 image with negative values, as an array and as a TIFF file read with a
    # label image covering it: the file loader shifts by the image's minimum too.
    tifffile = pytest.importorskip("tifffile")
    intens = _textured_image(np.int16, -1024, 3071)
    labels = np.ones(intens.shape, dtype=np.uint16)
    tifffile.imwrite(tmp_path / "i.tif", intens)
    tifffile.imwrite(tmp_path / "m.tif", labels)

    df = nyxus.ImageQuality(IMQ_FEATURES).featurize(intens, labels)
    from_file = nyxus.ImageQuality(IMQ_FEATURES).featurize_files(
        [str(tmp_path / "i.tif")], [str(tmp_path / "m.tif")], False)

    assert df[IMQ_FEATURES].values[0].tolist() == pytest.approx(from_file[IMQ_FEATURES].values[0].tolist())


def test_imq_featurize_array_stack_same_as_files_mechanics(tmp_path):
    # A stack of an image without negative values and one with them gives, per image, the
    # features of that image read from its own file: each image is shifted by its own minimum,
    # so the first is not moved by the second's negatives.
    tifffile = pytest.importorskip("tifffile")
    stack = np.stack([_textured_image(np.int16, 0, 100), _textured_image(np.int16, -1000, 500)])
    labels = np.ones(stack.shape, dtype=np.uint16)
    files = []
    for i in range(2):
        tifffile.imwrite(tmp_path / ("i%d.tif" % i), stack[i])
        tifffile.imwrite(tmp_path / ("m%d.tif" % i), labels[i])
        files.append((str(tmp_path / ("i%d.tif" % i)), str(tmp_path / ("m%d.tif" % i))))

    df = nyxus.ImageQuality(IMQ_FEATURES).featurize(stack, labels)
    for i, (image_file, mask_file) in enumerate(files):
        from_file = nyxus.ImageQuality(IMQ_FEATURES).featurize_files([image_file], [mask_file], False)
        assert df[IMQ_FEATURES].values[i].tolist() == pytest.approx(from_file[IMQ_FEATURES].values[0].tolist())


@pytest.mark.parametrize("bad", [np.nan, -np.inf, np.inf])
def test_imq_featurize_array_nonfinite_pixel_costs_one_pixel_mechanics(bad):
    # A float image spanning -40 .. 53 with one non-finite pixel gives the features of the same
    # image shifted by its finite minimum with that pixel at grey level 0, as a file loader reads
    # it: the non-finite pixel neither blocks the shift nor takes the other pixels with it.
    intens = np.tile(np.arange(32, dtype=np.float64) * 3 - 40, (32, 1))
    intens[5, 7] = bad
    reference = intens + 40
    reference[5, 7] = 0

    df = nyxus.ImageQuality(IMQ_FEATURES).featurize(intens)
    expected = nyxus.ImageQuality(IMQ_FEATURES).featurize(reference.astype(np.uint32))

    assert df[IMQ_FEATURES].values.tolist() == expected[IMQ_FEATURES].values.tolist()


@pytest.mark.parametrize("bad", [-1, -2.5, float("inf"), float("nan"), True, "2", 1e-310, 1e101,
                                 pytest.param(10**400, id="10**400")])
def test_imq_resolution_refused_mechanics(bad):
    """ImageQuality takes pixels_per_micron for parity with Nyxus, and no image quality feature reads
    it. It is validated as there: anything but None, 0 or a number from 1e-100 to 1e100 is
    refused, at construction and after it, and a resolution once given is not removed."""
    with pytest.raises(ValueError, match="pixels_per_micron"):
        nyxus.ImageQuality(["*ALL_IMQ*"], pixels_per_micron=bad)

    imq = nyxus.ImageQuality(["*ALL_IMQ*"], pixels_per_micron=2.0)
    with pytest.raises(ValueError, match="pixels_per_micron"):
        imq.set_params(neighbor_distance=9, pixels_per_micron=bad)
    with pytest.raises(ValueError, match="pixels_per_micron"):
        imq.set_environment_params(pixels_per_micron=bad)
    with pytest.raises(ValueError, match="cannot remove"):
        imq.set_params(pixels_per_micron=None)
    assert imq.get_params("pixels_per_micron", "neighbor_distance") == \
        {"pixels_per_micron": 2.0, "neighbor_distance": 5}


def test_imq_no_resolution_round_trip_mechanics():
    """With no resolution get_params() reports 0, and 0 and None go back through set_params()
    as no change."""
    imq = nyxus.ImageQuality(["*ALL_IMQ*"])
    assert imq.get_params("pixels_per_micron")["pixels_per_micron"] == 0.0
    imq.set_params(pixels_per_micron=0.0)
    imq.set_params(pixels_per_micron=None)
    imq.set_environment_params(pixels_per_micron=0)
    assert imq.get_params("pixels_per_micron")["pixels_per_micron"] == 0.0


def _pair_files(tmp_path, roi_h, roi_w):
    """A 100 x 100 random uint16 image and a mask with one roi_h x roi_w ROI, written as files."""
    tifffile = pytest.importorskip("tifffile")
    rng = np.random.default_rng(11)
    img = rng.integers(0, 4000, (100, 100)).astype(np.uint16)
    mask = np.zeros((100, 100), np.uint16)
    mask[10:10 + roi_h, 20:20 + roi_w] = 1
    dirs = []
    for name, a in (("int", img), ("seg", mask)):
        d = tmp_path / name
        d.mkdir()
        tifffile.imwrite(str(d / "a.tif"), a)
        dirs.append(str(d) + os.sep)
    return dirs


def _slopes_by_anisotropy(dirs, factors):
    out = []
    for ax in factors:
        df = nyxus.ImageQuality(["POWER_SPECTRUM_SLOPE"], anisotropy_x=ax).featurize_directory(dirs[0], dirs[1])
        out.append(float(df["POWER_SPECTRUM_SLOPE"].iloc[0]))
    return out


def test_imq_power_spectrum_slope_unchanged_by_anisotropy_mechanics(tmp_path):
    """POWER_SPECTRUM_SLOPE is computed on the pixels as acquired, as the other image quality
    features are: anisotropy_x=2 leaves it as it is, rather than giving the slope of the ROI made
    twice as wide."""
    a1, a2 = _slopes_by_anisotropy(_pair_files(tmp_path, 65, 61), (1.0, 2.0))
    assert a1 != 0.0
    assert a2 == a1


def test_imq_power_spectrum_slope_small_roi_zero_anisotropy_mechanics(tmp_path):
    """A ROI whose short side is under 32 pixels reports 0, with or without anisotropy, and one of
    32 pixels has a slope."""
    for side in (31, 32):
        root = tmp_path / str(side)
        root.mkdir()
        slopes = _slopes_by_anisotropy(_pair_files(root, side, 61), (1.0, 2.0))
        assert slopes[0] == slopes[1]
        assert (slopes[0] != 0.0) == (side == 32), (side, slopes)
