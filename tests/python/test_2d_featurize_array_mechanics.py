"""Mechanics: what Nyxus.featurize and ImageQuality.featurize do to the 2D image arrays they are
given, and how their Arrow/Parquet branch reports a backend error.

Kind: *mechanics* per tests/vetting/SPEC.md 2 -- these assert argument handling and error
plumbing, not a feature value against a reference.

Nyxus.featurize and ImageQuality.featurize convert intensities to uint32 through one helper,
shifting each image whose minimum is negative so that its own minimum becomes 0; the other images
of a stack keep their values. An integer image is shifted in int64, so an int8 or int16 image
spanning more than half its type's range keeps its whole range (int8 -100 .. 100 becomes
0 .. 200); a floating-point image is shifted in its own type and then truncated, its minimum taken
over its finite pixels and a NaN or infinite pixel stored as grey level 0. An array in non-native
byte order is converted as the same array in native order. The shifted
values go into a new array: the caller's array keeps its bytes, and a call on the array gives the
same features as a call on a copy of it. A single 2D image is wrapped into a fresh stack before
the shift, so only a stack of images can reach the caller's memory; the cases below use stacks for
that reason and a single image for completeness. An empty stack is refused before it reaches the
backend. What ImageQuality.featurize's image quality features make of the shifted array is in
test_imq_mechanics.py.

With output_type "arrowipc" or "parquet" the binding returns a one-element tuple holding the
error text, and a non-empty text is raised as RuntimeError carrying it. The binding raises on
every error it detects, so that branch is reached here through a stand-in binding.
"""
import importlib

import numpy as np
import pytest

import nyxus

nyxus_module = importlib.import_module("nyxus.nyxus")

FEATURES = ["MIN", "MAX", "MEAN"]


def square_roi_labels(shape):
    """-> a uint32 label array of `shape` with one square ROI per image."""
    labels = np.zeros(shape, dtype=np.uint32)
    labels[..., 2:12, 3:13] = 1
    return labels


def negative_stack(dtype):
    """-> a 2 x 16 x 16 stack of `dtype` with negative values; a float stack holds fractions too."""
    stack = (np.arange(2 * 16 * 16).reshape(2, 16, 16) % 23 - 7).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        stack += 0.5
    return stack


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.float64])
def test_2d_featurize_array_negative_stack_left_unchanged_mechanics(dtype):
    intens = negative_stack(dtype)
    before = intens.copy()
    labels = square_roi_labels(intens.shape)

    df = nyxus.Nyxus(FEATURES).featurize(intens, labels)

    assert intens.dtype == before.dtype
    assert intens.tobytes() == before.tobytes()

    reference = nyxus.Nyxus(FEATURES).featurize(before.copy(), labels)
    assert df[FEATURES].values.tolist() == reference[FEATURES].values.tolist()
    # both images hold the stack's minimum inside their ROI, so both start at 0; that each image is
    # shifted by its own minimum is checked by
    # test_2d_featurize_array_stack_images_shifted_by_own_minimum_mechanics
    assert (df["MIN"] == 0.0).all()


def test_2d_featurize_array_negative_image_left_unchanged_mechanics():
    intens = negative_stack(np.int32)[0]
    before = intens.copy()

    nyxus.Nyxus(FEATURES).featurize(intens, square_roi_labels(intens.shape))

    assert intens.tobytes() == before.tobytes()


def test_2d_featurize_array_uint32_passed_through_mechanics(monkeypatch):
    # A non-negative uint32 stack needs no conversion, so the binding receives the caller's
    # array itself rather than a copy of it.
    intens = np.abs(negative_stack(np.int32)).astype(np.uint32)
    labels = square_roi_labels(intens.shape)
    received = []

    def binding(instid, I, M, *rest):
        received.append(I)
        return ("",)

    monkeypatch.setattr(nyxus_module, "featurize_montage_imp", binding)
    monkeypatch.setattr(nyxus_module, "get_arrow_file_imp", lambda instid: "out.arrow")
    nyxus.Nyxus(FEATURES).featurize(intens, labels, output_type="arrowipc")

    assert received[0] is intens


# A 6 x 6 ROI holding one pixel at `low` and the rest at `high`: the shifted range is high - low,
# which for the first two rows exceeds the largest value of the array's own dtype.
@pytest.mark.parametrize("dtype, low, high", [
    (np.int8, -100, 100),
    (np.int16, -32768, 32767),
    (np.int16, -1024, 3071),
])
def test_2d_featurize_array_narrow_signed_range_kept_mechanics(dtype, low, high):
    intens = np.full((6, 6), high, dtype=dtype)
    intens[0, 0] = low

    df = nyxus.Nyxus(FEATURES).featurize(intens, np.ones((6, 6), dtype=np.uint32))

    assert df["MIN"].iloc[0] == 0.0
    assert df["MAX"].iloc[0] == float(high - low)


def test_2d_featurize_array_stack_images_shifted_by_own_minimum_mechanics():
    # Each image of a stack is shifted by its own minimum: the first image holds no negative value
    # and keeps its values, while the second, spanning -50 .. 50, becomes 0 .. 100.
    intens = np.zeros((2, 6, 6), dtype=np.int16)
    intens[0] = 100
    intens[0, 0, 0] = 3
    intens[1] = 50
    intens[1, 0, 0] = -50

    df = nyxus.Nyxus(FEATURES).featurize(intens, np.ones((2, 6, 6), dtype=np.uint32))

    assert df[["MIN", "MAX"]].values.tolist() == [[3.0, 100.0], [0.0, 100.0]]


def test_2d_featurize_array_nonnegative_signed_not_shifted_mechanics():
    # An int8 array whose minimum is not negative keeps its values: no shift is applied.
    intens = np.full((6, 6), 100, dtype=np.int8)
    intens[0, 0] = 3

    df = nyxus.Nyxus(FEATURES).featurize(intens, np.ones((6, 6), dtype=np.uint32))

    assert (df["MIN"].iloc[0], df["MAX"].iloc[0]) == (3.0, 100.0)


def test_2d_featurize_array_negative_float_shifted_then_truncated_mechanics():
    # -1.5, 0.7, 2.2 are shifted by 1.5 to 0, 2.2, 3.7 and truncated to 0, 2, 3.
    intens = np.full((6, 6), 2.2)
    intens[0, 0] = -1.5
    intens[0, 1] = 0.7

    df = nyxus.Nyxus(FEATURES).featurize(intens, np.ones((6, 6), dtype=np.uint32))

    assert (df["MIN"].iloc[0], df["MAX"].iloc[0]) == (0.0, 3.0)


@pytest.mark.parametrize("bad", [np.nan, -np.inf, np.inf])
def test_2d_featurize_array_nonfinite_pixel_costs_one_pixel_mechanics(bad):
    # A float image of 9s with one pixel at -5 and one non-finite pixel outside the ROI: the shift
    # is the minimum over the finite pixels, so the ROI reads 0 .. 14 whatever the non-finite pixel.
    intens = np.full((6, 6), 9.0)
    intens[0, 0] = bad
    intens[0, 1] = -5.0
    labels = np.ones((6, 6), dtype=np.uint32)
    labels[0, 0] = 0

    df = nyxus.Nyxus(["MIN", "MAX"]).featurize(intens, labels)

    assert (df["MIN"].iloc[0], df["MAX"].iloc[0]) == (0.0, 14.0)


@pytest.mark.parametrize("bad", [np.nan, -np.inf, np.inf])
def test_2d_featurize_array_nonfinite_pixel_reads_zero_mechanics(bad):
    # The non-finite pixel inside the ROI becomes grey level 0, which with no map recorded is also
    # the value reported: an image of 9s with that pixel reads MIN 0, MAX 9, nothing shifted.
    intens = np.full((6, 6), 9.0)
    intens[2, 3] = bad

    df = nyxus.Nyxus(["MIN", "MAX"]).featurize(intens, np.ones((6, 6), dtype=np.uint32))

    assert (df["MIN"].iloc[0], df["MAX"].iloc[0]) == (0.0, 9.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
@pytest.mark.parametrize("bad", [None, np.nan])
@pytest.mark.parametrize("cls, features", [
    (nyxus.Nyxus, FEATURES),
    (nyxus.ImageQuality, ["FOCUS_SCORE", "MIN_SATURATION", "MAX_SATURATION"]),
])
def test_2d_featurize_array_nonnative_byte_order_mechanics(cls, features, dtype, bad):
    # An image with negative values in non-native byte order, as np.load returns a .npy written on
    # a machine of the other byte order, gives the features of the same image in native order,
    # with a non-finite pixel too.
    if bad is not None and not np.issubdtype(dtype, np.floating):
        pytest.skip("only a floating-point image holds a non-finite pixel")
    native = np.tile(np.arange(16) - 5, (16, 1)).astype(dtype)
    if bad is not None:
        native[3, 4] = bad
    swapped = native.astype(native.dtype.newbyteorder())
    assert not swapped.dtype.isnative
    labels = square_roi_labels(native.shape)

    df = cls(features).featurize(swapped, labels)
    reference = cls(features).featurize(native, labels)

    assert df[features].values.tolist() == reference[features].values.tolist()


@pytest.mark.parametrize("dtype", [np.uint32, np.int16])
@pytest.mark.parametrize("cls", [nyxus.Nyxus, nyxus.ImageQuality])
def test_2d_featurize_array_empty_stack_refused_mechanics(cls, dtype):
    # A stack of no images is refused before it reaches the backend, whatever its dtype.
    intens = np.zeros((0, 4, 4), dtype=dtype)
    nyx = cls(["FOCUS_SCORE"] if cls is nyxus.ImageQuality else FEATURES)

    with pytest.raises(ValueError, match="intensity_images holds no pixels"):
        nyx.featurize(intens, np.zeros((0, 4, 4), dtype=np.uint32))


@pytest.mark.parametrize("output_type", ["arrowipc", "parquet"])
@pytest.mark.parametrize("cls", [nyxus.Nyxus, nyxus.ImageQuality])
def test_2d_featurize_array_arrow_error_raised_mechanics(monkeypatch, cls, output_type):
    intens = np.abs(negative_stack(np.int32)).astype(np.uint32)
    labels = square_roi_labels(intens.shape)

    monkeypatch.setattr(nyxus_module, "featurize_montage_imp",
                        lambda *args: ("backend refused the output file",))
    nyx = cls(["FOCUS_SCORE"] if cls is nyxus.ImageQuality else FEATURES)

    with pytest.raises(RuntimeError, match="Error calculating features: backend refused the output file"):
        nyx.featurize(intens, labels, output_type=output_type)
    assert nyx.error_message == "backend refused the output file"
