"""Mechanics of the roi_zeros_as_data setting of the 2D texture families, through the Python API.

roi_zeros_as_data=True makes GLCM, GLRLM, GLSZM, GLDM, NGTDM, GLDZM and NGLDM read ROI membership from
the mask, so a pixel of intensity 0 inside it is a grey level, as in PyRadiomics and MIRP. These tests
check the plumbing, not the values (the values are vetted in the families' oracle files):

- test_2d_roi_zeros_as_data_shift_invariance_mechanics: with the setting on and PyRadiomics-style
  binning, adding 1 to every ROI pixel changes no texture feature.
- test_2d_roi_zeros_as_data_default_mechanics: without it, the pixels of intensity 0 are background,
  so the setting changes the features of a ROI that holds some.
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


def test_2d_roi_zeros_as_data_shift_invariance_mechanics():
    inten, mask = _roi()
    assert ((inten == 0) & (mask > 0)).sum() > 0
    shifted = inten.copy()
    shifted[mask > 0] += 1
    cols, a = _featurize(inten, mask, coarse_gray_depth=-8, roi_zeros_as_data=True)
    _, b = _featurize(shifted, mask, coarse_gray_depth=-8, roi_zeros_as_data=True)
    assert len(cols) > 200
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_2d_roi_zeros_as_data_default_mechanics():
    inten, mask = _roi()
    no_zeros = mask.copy()
    no_zeros[(inten == 0) & (mask > 0)] = 0
    # Raw levels, so that leaving the zeros out of the mask, which raises the ROI's minimum, moves no
    # bin: by default the ROI with its zeros is the ROI without them. NGLDM reads its ROI from the
    # mask either way, and GLDZM's zone percentage divides by the pixels of the mask, zeros included;
    # every other family drops the zeros by default.
    cols, with_zeros = _featurize(inten, mask, coarse_gray_depth=0)
    _, without = _featurize(inten, no_zeros, coarse_gray_depth=0)
    keep = np.array([not c.startswith(("NGLDM_", "GLDZM_")) for c in cols])
    np.testing.assert_allclose(with_zeros[keep], without[keep], rtol=1e-12, atol=1e-12)
    # and the setting is what changes it
    _, off = _featurize(inten, mask, coarse_gray_depth=-8)
    _, on = _featurize(inten, mask, coarse_gray_depth=-8, roi_zeros_as_data=True)
    assert not np.allclose(off, on, rtol=1e-9, atol=0)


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
