"""2D first-order features against their closed form, read end to end through the file loaders and
the in-memory API, in RAM and out of core.

COVERED_IMAGE_INTENSITY_RANGE is the ROI's intensity range over the slide's, so it lies in [0, 1].
The slide's range is every pixel's, masked or not: the fixtures put an off-mask pixel darker and
another brighter than the ROI, so the ROI covers half of the slide. The values are fractional with a
negative minimum, so the loader shifts and quantizes them before the ROI's range is measured; both
ranges are taken on that one map.

* The half-unit slide lies on the grid of both load-time maps a real-valued slide can take: the
  quantized map (10000 levels over the masked pixels' range, each 0.005 wide, or over the whole
  slide's, each 0.01 wide) and the offset map under ``preserve_hu`` (shift by the floored minimum,
  round to whole units). Its ROI spans [24.5, 74.5] of the slide's [-0.5, 99.5], exactly 0.5 on
  either map, and a whole-slide run covers all of it, 1.
* The quarter-unit slide is off the offset map's grid: rounding stores its ends at grey levels 0 and
  101, 101 levels for a span of 100.5. A whole-slide run covers the whole slide, so the value is
  exactly 1.

ENERGY and ROOT_MEAN_SQUARED are the sum of squares and its root mean, checked exactly on uint32
grey levels above 65535, whose squares need more than 32 bits, and on 16-bit ones.

Kind: *analytic* per tests/vetting/SPEC.md 4: the reference is the definition evaluated by numpy.
"""
import numpy as np
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")

RAM_LIMIT_LARGE_MB = 64     # the in-RAM side; Nyxus refuses a limit above the RAM available
RAM_LIMIT_OOC_MB = 0        # every ROI footprint is >= 0, so every ROI streams out of core
SIDES = [("in RAM", RAM_LIMIT_LARGE_MB), ("out of core", RAM_LIMIT_OOC_MB)]

H = W = 40
ROI = (slice(5, 35), slice(5, 35))


def _set_ram_limit_mb(nyx, mb):
    """ram_limit is a process-global; read it back so a refused setting fails here."""
    nyx.set_params(ram_limit=mb)
    assert nyx.get_params("ram_limit")["ram_limit"] == mb


@pytest.fixture(autouse=True)
def _restore_ram_limit():
    """ram_limit is a process-global and the tests here set it; hand the next test the value found."""
    found = nyxus.Nyxus(["MEAN"]).get_params("ram_limit")["ram_limit"]
    yield
    _set_ram_limit_mb(nyxus.Nyxus(["MEAN"]), found)


def _mask():
    m = np.zeros((H, W), np.uint32)
    m[ROI] = 1
    return m


def _half_unit_slide():
    """ROI 24.5 .. 74.5 in steps of 0.5; off-mask 50, one pixel at -0.5 and one at 99.5."""
    img = np.full((H, W), 50.0, np.float32)
    k = np.arange(30 * 30).reshape(30, 30) % 101
    img[ROI] = 24.5 + 0.5 * k
    img[0, 0] = -0.5
    img[H - 1, W - 1] = 99.5
    return img


def _quarter_unit_slide():
    """-0.75 .. 99.75: the offset map rounds the ends to grey levels 0 and 101."""
    img = np.full((H, W), 50.25, np.float32)
    img[0, 0] = -0.75
    img[H - 1, W - 1] = 99.75
    return img


def _write_pair(tmp_path, inten, mask):
    ip, mp = tmp_path / "i.tif", tmp_path / "m.tif"
    tifffile.imwrite(str(ip), inten)
    tifffile.imwrite(str(mp), mask)
    return str(ip), str(mp)


def _covered(ip, mp, preserve_hu, ram_limit, wholeslide):
    nyx = nyxus.Nyxus(["COVERED_IMAGE_INTENSITY_RANGE"], preserve_hu=preserve_hu)
    _set_ram_limit_mb(nyx, ram_limit)
    df = nyx.featurize_files([ip], [mp], wholeslide)
    assert len(df) == 1
    return float(df["COVERED_IMAGE_INTENSITY_RANGE"].iloc[0])


@pytest.mark.parametrize("preserve_hu", [False, True])
def test_2d_firstorder_covered_image_intensity_range_segmented_analytic(tmp_path, preserve_hu):
    # the ROI's 50 units of the slide's 100, on either load-time map
    ip, mp = _write_pair(tmp_path, _half_unit_slide(), _mask())
    for side, limit in SIDES:
        got = _covered(ip, mp, preserve_hu, limit, False)
        assert got == pytest.approx(0.5, abs=1e-12), "COVERED_IMAGE_INTENSITY_RANGE, %s: %r" % (side, got)


@pytest.mark.parametrize("preserve_hu", [False, True])
def test_2d_firstorder_covered_image_intensity_range_wholeslide_analytic(tmp_path, preserve_hu):
    # A whole slide too large for the RAM limit is refused rather than streamed, so this runs in RAM.
    for name, slide in (("half-unit", _half_unit_slide()), ("quarter-unit", _quarter_unit_slide())):
        ip, mp = _write_pair(tmp_path, slide, _mask())
        got = _covered(ip, mp, preserve_hu, RAM_LIMIT_LARGE_MB, True)
        assert got == pytest.approx(1.0, abs=1e-12), "COVERED_IMAGE_INTENSITY_RANGE, %s: %r" % (name, got)


def test_2d_firstorder_covered_image_intensity_range_in_memory_analytic():
    # Integer intensities straight from numpy: off-mask 10 and 210 around a ROI spanning 60 .. 160.
    inten = np.full((H, W), 100, np.uint32)
    inten[ROI] = 60 + (np.arange(30 * 30).reshape(30, 30) % 101)
    inten[0, 0] = 10
    inten[H - 1, W - 1] = 210
    df = nyxus.Nyxus(["COVERED_IMAGE_INTENSITY_RANGE"]).featurize(inten, _mask())
    assert float(df["COVERED_IMAGE_INTENSITY_RANGE"].iloc[0]) == pytest.approx(0.5, abs=1e-12)


def _wide_roi(top):
    """A ROI of uint32 grey levels reaching 'top', with off-mask pixels at 1."""
    inten = np.ones((H, W), np.uint32)
    k = np.arange(30 * 30).reshape(30, 30)
    inten[ROI] = top - (k * 37) % 30000
    return inten


@pytest.mark.parametrize("top", [100000, 65535])
def test_2d_firstorder_energy_wide_analytic(tmp_path, top):
    """ENERGY == sum x^2 and ROOT_MEAN_SQUARED == its root mean, exactly. top=100000 squares levels
    above 65535, whose squares need more than 32 bits; top=65535 is the negative case, whose squares fit."""
    inten = _wide_roi(top)
    x = inten[ROI].astype(np.float64)
    energy = float((x * x).sum())
    rms = float(np.sqrt(energy / x.size))
    feats = ["ENERGY", "ROOT_MEAN_SQUARED"]

    df = nyxus.Nyxus(feats).featurize(inten, _mask())
    runs = [("in memory", df)]
    ip, mp = _write_pair(tmp_path, inten, _mask())
    for side, limit in SIDES:
        nyx = nyxus.Nyxus(feats)
        _set_ram_limit_mb(nyx, limit)
        runs.append((side, nyx.featurize_files([ip], [mp], False)))

    for side, df in runs:
        assert float(df["ENERGY"].iloc[0]) == energy, side
        assert float(df["ROOT_MEAN_SQUARED"].iloc[0]) == pytest.approx(rms, rel=1e-15), side

# {10, 38, 39, 110} at coarse_gray_depth=100 spans 100 units, one per bin: 39 lies exactly on the edge
# that opens bin 29 (0-based) and 38 is alone in bin 28. Four samples in four bins give ENTROPY = 2 and
# UNIFORMITY = 1/4. The negative case spans 103 units, where no level but the ends lies on an edge: 38
# and 39 fall in bins 27 and 28. The bins themselves are HISTOGRAM's, asserted in
# test_2d_intensity_histogram_analytic.py.
BIN_EDGE_CASES = [(10, 38, 39, 110), (10, 38, 39, 113)]


def _four_pixel_roi(levels):
    inten = np.zeros((H, W), np.uint32)
    mask = np.zeros((H, W), np.uint32)
    for k, v in enumerate(levels):
        inten[5, 5 + k] = v
        mask[5, 5 + k] = 1
    return inten, mask


@pytest.mark.parametrize("levels", BIN_EDGE_CASES)
def test_2d_firstorder_histogram_bin_edge_analytic(tmp_path, levels):
    inten, mask = _four_pixel_roi(levels)
    feats = ["ENTROPY", "UNIFORMITY"]
    runs = [("in memory", nyxus.Nyxus(feats, coarse_gray_depth=100).featurize(inten, mask))]
    ip, mp = _write_pair(tmp_path, inten, mask)
    for side, limit in SIDES:
        nyx = nyxus.Nyxus(feats, coarse_gray_depth=100)
        _set_ram_limit_mb(nyx, limit)
        runs.append((side, nyx.featurize_files([ip], [mp], False)))

    for side, df in runs:
        row = df.iloc[0]
        assert float(row["ENTROPY"]) == pytest.approx(2.0, abs=1e-12), side
        assert float(row["UNIFORMITY"]) == pytest.approx(0.25, abs=1e-12), side

