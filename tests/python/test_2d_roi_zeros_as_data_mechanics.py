"""Mechanics of the roi_zeros_as_data setting of the 2D texture families, through the Python API.

roi_zeros_as_data=True makes GLCM, GLRLM, GLSZM, GLDM, NGTDM, GLDZM and NGLDM read ROI membership from
the mask, so a pixel of intensity 0 inside it is a grey level, as in PyRadiomics and MIRP. These tests
check the plumbing, not the values (the values are vetted in the families' oracle files):

- test_2d_roi_zeros_default_binning_mechanics: without the setting, under the default (MATLAB-style)
  grey depth, the pixels of intensity 0, the mask holes and the off-mask cells of the bounding box are
  background.
- test_2d_roi_zeros_default_constant_mechanics: without it, a ROI of one nonzero intensity with
  pixels of intensity 0 reports what the ROI without them, a constant ROI, reports.
- test_2d_roi_zeros_default_one_level_mechanics: without it, a ROI whose nonzero intensities share
  one MATLAB-style level reports, with pixels of intensity 0, what it reports without them.
- test_2d_roi_zeros_default_pyradiomics_one_level_mechanics: under PyRadiomics-style binning, where
  such pixels still start the ROI's range, GLCM gives the substitute to a constant ROI only.
- test_2d_roi_zeros_as_data_two_level_mechanics: with it, the same ROI has two grey levels and is
  computed.
- test_2d_roi_zeros_default_constant_out_of_core_mechanics: without it, out of core too, that ROI
  reports what the constant ROI reports.
- test_2d_roi_zeros_as_data_zero_free_mechanics: on a ROI with no pixel of intensity 0 the setting
  changes no feature.
- test_2d_roi_zeros_as_data_out_of_core_mechanics: an oversized ROI processed out of core gives the
  values of the in-RAM path with the setting on.
- test_2d_roi_zeros_as_data_refusal_mechanics: raw grey levels refuse the setting, and it can only be
  set at construction.
- test_2d_roi_zeros_as_data_ibsi_mechanics: while the setting is on, IBSI mode cannot be turned on
  afterwards either.
- test_2d_roi_zeros_as_data_type_mechanics: the setting takes a bool; a string such as 'false' is
  refused rather than read as True.
"""
import os

import numpy as np
import pytest

import nyxus

FAMILIES = ["*ALL_GLCM*", "*ALL_GLRLM*", "*ALL_GLSZM*", "*ALL_GLDM*", "*ALL_NGTDM*", "*ALL_GLDZM*", "*ALL_NGLDM*"]
PREFIXES = ("GLCM_", "GLRLM_", "GLSZM_", "GLDM_", "NGTDM_", "GLDZM_", "NGLDM_")

# The "large" ram_limit for the in-RAM side, as in test_ooc_mechanics.py: above any fixture footprint
# here and below the RAM a CI runner has free
RAM_LIMIT_LARGE_MB = 1000


def _roi(side=14):
    """-> (intensity, mask): a (side-2)^2 ROI in a side x side frame at levels 0..7, a ninth of them 0,
    with one hole of nonzero intensity."""
    y, x = np.mgrid[0:side, 0:side]
    inten = ((7 * x + 11 * y + x * y) % 8).astype(np.uint16)
    mask = np.zeros((side, side), np.uint16)
    mask[1:-1, 1:-1] = 1
    hole = (side // 2, side // 2)
    hole_intensity = inten[hole] or 3
    mask[hole] = 0
    inten[mask == 0] = 0
    inten[hole] = hole_intensity      # only the mask leaves the hole out of the ROI
    return inten, mask


def _texture(df):
    cols = sorted(c for c in df.columns if c.startswith(PREFIXES))
    return cols, df[cols].to_numpy(dtype=float).ravel()


def _featurize(inten, mask, **kw):
    return _texture(nyxus.Nyxus(FAMILIES, n_feature_calc_threads=1, **kw).featurize(inten, mask))


@pytest.mark.parametrize("depth", [64, -8, 0])
def test_2d_roi_zeros_default_constant_mechanics(depth):
    # A ROI of one nonzero intensity with pixels of intensity 0 is, by default, the constant ROI
    # without them: every family reports what it reports for a ROI of one intensity
    inten = np.full((8, 8), 5, np.uint16)
    inten[2:4, 3:5] = 0
    inten[6, 1] = 0
    mask = np.ones((8, 8), np.uint16)
    cols, with_zeros = _featurize(inten, mask, coarse_gray_depth=depth)
    _, without = _featurize(inten, (inten != 0).astype(np.uint16), coarse_gray_depth=depth)
    assert len(cols) > 200
    np.testing.assert_allclose(with_zeros, without, rtol=1e-12, atol=1e-12, err_msg=str(cols))
    # and they are values, not the substitute twice, in every family but GLCM
    for name in ("GLRLM_SRE_AVE", "GLSZM_SAE", "GLDM_SDE", "NGTDM_COARSENESS", "GLDZM_SDE", "NGLDM_LDE"):
        assert without[cols.index(name)] > 0, name


@pytest.mark.parametrize("depth", [64, 8])
def test_2d_roi_zeros_default_one_level_mechanics(depth):
    # MATLAB-style binning counts from 0, so intensities 100 and 101 share the top level at depths 64
    # and 8, and the ROI has one grey level. By default its pixels of intensity 0 are background, so
    # with them every family reports what it reports without them: GLCM's one-level check bins the
    # lowest nonzero intensity, not the minimum 0.
    inten = np.array([[100, 101, 100, 0], [101, 100, 0, 101],
                      [100, 0, 101, 100], [101, 100, 101, 100]], np.uint16)
    mask = np.ones_like(inten)
    cols, with_zeros = _featurize(inten, mask, coarse_gray_depth=depth)
    _, without = _featurize(inten, (inten != 0).astype(np.uint16), coarse_gray_depth=depth)
    assert len(cols) > 200
    np.testing.assert_allclose(with_zeros, without, rtol=1e-12, atol=1e-12, err_msg=str(cols))
    # and on ROIs drawn at random, each with pixels of intensity 0 inside its mask
    rng = np.random.default_rng(569)
    for _ in range(20):
        inten = rng.integers(1, 256, (6, 6)).astype(np.uint16)
        inten[rng.random((6, 6)) < 0.2] = 0
        inten[0, 0] = 0
        cols, with_zeros = _featurize(inten, np.ones_like(inten), coarse_gray_depth=depth)
        _, without = _featurize(inten, (inten != 0).astype(np.uint16), coarse_gray_depth=depth)
        np.testing.assert_allclose(with_zeros, without, rtol=1e-12, atol=1e-12, err_msg=str(inten))


@pytest.mark.parametrize("depth", [-8, -16])
def test_2d_roi_zeros_default_pyradiomics_one_level_mechanics(depth):
    # PyRadiomics-style binning spans the ROI's range, which by default a pixel of intensity 0 still
    # starts at 0, so nonzero intensities near the maximum can share the top bin. Only a constant ROI
    # takes the substitute there (0 from Python): a ROI of more than one nonzero intensity is computed,
    # a one-level matrix included, whose GLCM_ASM_AVE is 1.
    nyx = nyxus.Nyxus(["*ALL_GLCM*"], n_feature_calc_threads=1, coarse_gray_depth=depth)
    inten = np.array([[100, 101, 100, 0], [101, 100, 0, 101],
                      [100, 0, 101, 100], [101, 100, 101, 100]], np.uint16)
    assert nyx.featurize(inten, np.ones_like(inten))["GLCM_ASM_AVE"][0] == 1.0
    # and on ROIs drawn at random, each with pixels of intensity 0 and more than one nonzero
    # intensity in the top quarter of its range
    rng = np.random.default_rng(569)
    for _ in range(20):
        inten = rng.integers(192, 256, (6, 6)).astype(np.uint16)
        inten[rng.random((6, 6)) < 0.2] = 0
        inten[0, 0], inten[0, 1], inten[0, 2] = 0, 254, 255
        asm = nyx.featurize(inten, np.ones_like(inten))["GLCM_ASM_AVE"][0]
        assert asm > 0.0, inten

def _l_roi():
    """-> (intensity, mask): an L-shaped ROI, so its bounding box holds off-mask cells, at levels 1..7
    with two pixels of intensity 0 inside it and one hole of nonzero intensity."""
    side = 16
    y, x = np.mgrid[0:side, 0:side]
    inten = ((5 * x + 3 * y + x * y) % 7 + 1).astype(np.uint16)
    mask = np.zeros((side, side), np.uint16)
    mask[2:14, 2:7] = 1
    mask[9:14, 2:14] = 1
    inten[4, 4] = inten[11, 10] = 0
    mask[11, 4] = 0
    inten[mask == 0] = 0
    inten[11, 4] = 5                  # only the mask leaves the hole out of the ROI
    return inten, mask


@pytest.mark.parametrize("depth", [64, -8])
def test_2d_roi_zeros_as_data_zero_free_mechanics(depth):
    # The setting decides only what a ROI pixel of intensity 0 is. On an L-shaped ROI with a hole and
    # no pixel of intensity 0, the off-mask cells are background either way, so it changes nothing.
    inten, mask = _l_roi()
    inten[mask > 0] += 1
    assert not ((inten == 0) & (mask > 0)).any()
    cols, off = _featurize(inten, mask, coarse_gray_depth=depth)
    _, on = _featurize(inten, mask, coarse_gray_depth=depth, roi_zeros_as_data=True)
    assert len(cols) > 200
    np.testing.assert_allclose(off, on, rtol=1e-12, atol=1e-12, err_msg=str(cols))


# NGLDM's 11 features that read only the dependence counts, not the grey-level values
NGLDM_COUNT_ONLY = ("NGLDM_LDE", "NGLDM_HDE", "NGLDM_GLNU", "NGLDM_GLNUN", "NGLDM_DCNU", "NGLDM_DCNUN",
                    "NGLDM_DCM", "NGLDM_DCP", "NGLDM_DCV", "NGLDM_DCENT", "NGLDM_DCENE")


@pytest.mark.parametrize("roi", [_roi, _l_roi], ids=["square_with_hole", "l_shape"])
def test_2d_roi_zeros_default_binning_mechanics(roi):
    # The default grey depth is MATLAB-style, which bins intensity 0 to level 1. A ROI with a pixel of
    # intensity 0 has a minimum of 0, so MATLAB-style binning to n levels and PyRadiomics-style binning
    # to n bins give every NONZERO pixel the same level, and the two runs differ only in what happens to
    # the cells of intensity 0: the ROI's zeros, its hole and the off-mask corner of its bounding box.
    # PyRadiomics-style binning keeps them at level 0, the background, so the default must give the same
    # features at 64 as at -64. GLCM is left out: its matrix spans the binned range of the ROI's
    # extremes, which starts at level 1 under MATLAB-style binning and at 0 under PyRadiomics-style.
    # NGLDM bins by its own scheme under a positive depth, so only its count-only features compare.
    inten, mask = roi()
    assert ((inten == 0) & (mask > 0)).sum() > 0
    fams = ["*ALL_GLRLM*", "*ALL_GLSZM*", "*ALL_GLDM*", "*ALL_NGTDM*", "*ALL_GLDZM*", "*ALL_NGLDM*"]
    keep = ("GLRLM_", "GLSZM_", "GLDM_", "NGTDM_", "GLDZM_") + NGLDM_COUNT_ONLY
    runs = []
    for kw in ({}, {"coarse_gray_depth": -64}):       # the default, 64, then -64
        df = nyxus.Nyxus(fams, n_feature_calc_threads=1, **kw).featurize(inten, mask)
        cols = sorted(c for c in df.columns if c.startswith(keep))
        runs.append((cols, df[cols].to_numpy(dtype=float).ravel()))
    (cols, default), (_, pyradiomics_style) = runs
    assert len(cols) > 100
    np.testing.assert_allclose(default, pyradiomics_style, rtol=1e-12, atol=1e-12,
                               err_msg=str(cols))
    # the ROI's zeros, hole and off-mask cells are no ROI pixels: a run or zone percentage never
    # passes 1
    for c in ("GLRLM_RP_AVE", "GLSZM_ZP", "GLDZM_ZP"):
        assert default[cols.index(c)] <= 1.0


def test_2d_roi_zeros_as_data_out_of_core_mechanics(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    tile, tmask = _roi(10)
    inten = np.tile(tile[1:-1, 1:-1], (75, 75)).astype(np.uint16)       # 600 x 600, well above 1 MB
    mask = np.tile(tmask[1:-1, 1:-1], (75, 75)).astype(np.uint16)
    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    tifffile.imwrite(str(intdir / "img.tif"), inten)
    tifffile.imwrite(str(segdir / "img.tif"), mask)
    out = []
    for ram_limit in (RAM_LIMIT_LARGE_MB, 1):     # in RAM, then out of core
        nyx = nyxus.Nyxus(FAMILIES, coarse_gray_depth=-8, roi_zeros_as_data=True, n_feature_calc_threads=1)
        nyx.set_params(ram_limit=ram_limit)
        out.append(_texture(nyx.featurize_directory(str(intdir) + os.sep, str(segdir) + os.sep)))
    (cols, ram), (_, ooc) = out
    assert len(cols) > 200
    np.testing.assert_array_equal(ram, ooc)


def test_2d_roi_zeros_as_data_two_level_mechanics():
    # With the setting on, the pixels of intensity 0 of that ROI are a second grey level, so the ROI
    # is not the constant ROI without them: every family but NGTDM, whose constant-ROI values are
    # the values of a ROI with one grey level of nonzero probability, computes something else
    inten = np.full((8, 8), 5, np.uint16)
    inten[2:4, 3:5] = 0
    inten[6, 1] = 0
    mask = np.ones((8, 8), np.uint16)
    cols, on = _featurize(inten, mask, coarse_gray_depth=-8, roi_zeros_as_data=True)
    _, constant = _featurize(inten, (inten != 0).astype(np.uint16), coarse_gray_depth=-8, roi_zeros_as_data=True)
    for prefix in PREFIXES:
        if prefix == "NGTDM_":
            continue
        sel = [i for i, c in enumerate(cols) if c.startswith(prefix)]
        assert not np.allclose(on[sel], constant[sel], rtol=1e-9, atol=0), prefix


def test_2d_roi_zeros_default_constant_out_of_core_mechanics(tmp_path):
    # Out of core too, a ROI of one nonzero intensity with pixels of intensity 0 is by default the
    # constant ROI without them
    tifffile = pytest.importorskip("tifffile")
    inten = np.full((600, 600), 5, np.uint16)                            # well above 1 MB
    inten[::7, ::11] = 0
    out = []
    for name, mask in (("with", np.ones_like(inten)), ("without", (inten != 0).astype(np.uint16))):
        intdir, segdir = tmp_path / name / "int", tmp_path / name / "seg"
        intdir.mkdir(parents=True)
        segdir.mkdir(parents=True)
        tifffile.imwrite(str(intdir / "img.tif"), inten)
        tifffile.imwrite(str(segdir / "img.tif"), mask)
        for ram_limit in (RAM_LIMIT_LARGE_MB, 1):     # in RAM, then out of core
            nyx = nyxus.Nyxus(FAMILIES, n_feature_calc_threads=1)
            nyx.set_params(ram_limit=ram_limit)
            out.append(_texture(nyx.featurize_directory(str(intdir) + os.sep, str(segdir) + os.sep)))
    cols, ram = out[0]
    assert len(cols) > 200
    for _, other in out[1:]:
        np.testing.assert_array_equal(ram, other)


def test_2d_roi_zeros_as_data_refusal_mechanics():
    with pytest.raises(ValueError, match="coarse_gray_depth=0"):
        nyxus.Nyxus(FAMILIES, coarse_gray_depth=0, roi_zeros_as_data=True)
    with pytest.raises(ValueError, match="ibsi"):
        nyxus.Nyxus(FAMILIES, ibsi=True, roi_zeros_as_data=True)

    on = nyxus.Nyxus(FAMILIES, coarse_gray_depth=-8, roi_zeros_as_data=True)
    assert on.get_params("roi_zeros_as_data") == {"roi_zeros_as_data": 1}
    with pytest.raises(ValueError, match="glcm/greydepth=0"):
        on.set_metaparam("glcm/greydepth=0")
    on.set_params(**on.get_params())          # the current value is accepted
    with pytest.raises(ValueError, match="constructor"):
        on.set_params(roi_zeros_as_data=False)

    off = nyxus.Nyxus(FAMILIES)
    assert off.get_params("roi_zeros_as_data") == {"roi_zeros_as_data": 0}
    off.set_metaparam("glcm/greydepth=0")      # raw levels are refused only with the setting on
    with pytest.raises(ValueError, match="constructor"):
        off.set_params(roi_zeros_as_data=True)


def test_2d_roi_zeros_as_data_ibsi_mechanics():
    # IBSI mode reads raw grey levels, so it cannot be turned on after construction either, and the
    # object keeps settings its constructor would accept
    on = nyxus.Nyxus(FAMILIES, coarse_gray_depth=-8, roi_zeros_as_data=True)
    with pytest.raises(ValueError, match="ibsi"):
        on.set_params(ibsi=True)
    with pytest.raises(ValueError, match="ibsi"):
        nyxus.backend.set_if_ibsi_imp(id(on), True)
    assert on.get_params("ibsi") == {"ibsi": 0}
    on.set_metaparam("glcm/greydepth=16")      # a binned depth is still accepted
    on.set_params(**on.get_params())
    on.set_params(ibsi=False)

    off = nyxus.Nyxus(FAMILIES, coarse_gray_depth=-8)
    off.set_params(ibsi=True)                  # without the setting IBSI mode stays available
    assert off.get_params("ibsi") == {"ibsi": 1}


def test_2d_roi_zeros_as_data_type_mechanics():
    # The setting is a bool: a string such as 'false' is refused rather than read as True
    for value in ("false", "true", "0", 2, None, 1.0):
        with pytest.raises(TypeError, match="roi_zeros_as_data"):
            nyxus.Nyxus(FAMILIES, coarse_gray_depth=-8, roi_zeros_as_data=value)
    for value, expected in ((True, 1), (np.bool_(True), 1), (1, 1), (False, 0), (np.bool_(False), 0), (0, 0)):
        nyx = nyxus.Nyxus(FAMILIES, coarse_gray_depth=-8, roi_zeros_as_data=value)
        assert nyx.get_params("roi_zeros_as_data") == {"roi_zeros_as_data": expected}

    off = nyxus.Nyxus(FAMILIES, coarse_gray_depth=-8)
    with pytest.raises(TypeError, match="roi_zeros_as_data"):
        off.set_params(roi_zeros_as_data="false")
