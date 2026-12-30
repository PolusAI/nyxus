"""set_params() and set_environment_params(): a setting changed on an object reaches its features.

An object whose settings are changed computes what an object constructed with those settings computes,
column for column and value for value, whether or not it has featurized before the change. A call that
is refused changes nothing.

Kind: *mechanics* per tests/vetting/SPEC.md 2. Each case compares two routes to one configuration and
claims no oracle; the values themselves are vetted by the families' oracle tests.
"""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import nyxus

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "nifti"
COMPAT_INT = str(DATA / "compat_int" / "compat_int_mri.nii")
COMPAT_SEG = str(DATA / "compat_seg" / "compat_seg_liver.nii")

TEXTURE_2D = ["*ALL_GLCM*", "*ALL_GLRLM*", "*ALL_GLSZM*", "*ALL_GLDM*", "*ALL_GLDZM*", "*ALL_NGLDM*",
              "*ALL_NGTDM*"]
TEXTURE_3D = ["*3D_GLCM*", "*3D_GLRLM*", "*3D_GLSZM*", "*3D_GLDM*", "*3D_GLDZM*", "*3D_NGLDM*",
              "*3D_NGTDM*"]


def _grid():
    """A 3 x 3 grid of 10 x 10 ROIs 3 pixels apart, with intensities from 1 to 199."""
    rng = np.random.default_rng(11)
    img = rng.integers(1, 200, (42, 42)).astype(np.uint32)
    seg = np.zeros((42, 42), np.uint32)
    for k in range(9):
        y, x = 2 + 13 * (k // 3), 2 + 13 * (k % 3)
        seg[y:y + 10, x:x + 10] = k + 1
    return img, seg


def _run_2d(nyx):
    return nyx.featurize(*_grid())


def _run_3d(nyx):
    return nyx.featurize_files([COMPAT_INT], [COMPAT_SEG], False)


def _numbers(df):
    return df.select_dtypes("number").to_numpy(dtype=float)


def _assert_same(a, b):
    assert list(a.columns) == list(b.columns)
    np.testing.assert_array_equal(_numbers(a), _numbers(b))


def _differ(a, b):
    return list(a.columns) != list(b.columns) or not np.array_equal(_numbers(a), _numbers(b), equal_nan=True)


def _assert_change_reaches(cls, run, initial, change):
    """An object built with 'initial', featurized, then given 'change' equals one built with both."""
    target = {**initial, **change}
    expected = run(cls(target.pop("features"), n_feature_calc_threads=1, **target))

    first = dict(initial)
    nyx = cls(first.pop("features"), n_feature_calc_threads=1, **first)
    before = run(nyx)
    assert _differ(before, expected), "the change moves nothing, so this case shows nothing"
    nyx.set_params(**change)
    _assert_same(run(nyx), expected)


@pytest.mark.parametrize("initial, change", [
    ({"features": TEXTURE_2D + ["HISTOGRAM", "ENTROPY"]}, {"coarse_gray_depth": 8}),
    ({"features": TEXTURE_2D + ["HISTOGRAM", "ENTROPY"]}, {"coarse_gray_depth": -20}),
    ({"features": TEXTURE_2D + ["HISTOGRAM", "ENTROPY"]}, {"coarse_gray_depth": 0}),
    ({"features": ["MEAN"]}, {"features": ["MAX", "*ALL_GLCM*", "PERIMETER"]}),
    ({"features": ["*ALL_INTENSITY*", "*ALL_GLRLM*"]}, {"features": ["*ALL_INTENSITY*", "-MEAN"]}),
    ({"features": ["*ALL_INTENSITY*"]}, {"features": []}),
    ({"features": TEXTURE_2D + ["*ALL_IH*"]}, {"ibsi": True}),
    ({"features": TEXTURE_2D + ["*ALL_IH*"], "ibsi": True}, {"ibsi": False}),
    ({"features": ["*ALL_NEIGHBOR*"]}, {"neighbor_distance": 1}),
    ({"features": ["MEAN"]}, {"features": ["*ALL_IH*", "*ALL_GLCM*", "*ALL_NEIGHBOR*"], "ibsi": True,
                              "coarse_gray_depth": 12, "neighbor_distance": 1}),
])
def test_set_params_reaches_2d_features_mechanics(initial, change):
    _assert_change_reaches(nyxus.Nyxus, _run_2d, initial, change)


@pytest.mark.skipif(not pathlib.Path(COMPAT_INT).exists(), reason="compat phantom not present")
@pytest.mark.parametrize("initial, change", [
    ({"features": TEXTURE_3D + ["3ENTROPY"]}, {"coarse_gray_depth": -20}),
    ({"features": ["3MEAN"]}, {"features": ["3MAX", "*3D_GLDM*"]}),
    ({"features": ["*3D_GLSZM*", "*3D_NGTDM*"], "coarse_gray_depth": 16}, {"ibsi": True}),
])
def test_set_params_reaches_3d_features_mechanics(initial, change):
    _assert_change_reaches(nyxus.Nyxus3D, _run_3d, initial, change)


def test_set_params_reaches_out_of_core_features_mechanics(tmp_path):
    """Out of core one set of feature instances serves every run of an object, and it takes the change too."""
    tifffile = pytest.importorskip("tifffile")
    img, seg = _grid()
    for d, a in (("int", img), ("seg", seg)):
        (tmp_path / d).mkdir()
        tifffile.imwrite(str(tmp_path / d / "a.tif"), a.astype(np.uint16), tile=(32, 32))

    def run(nyx):
        return nyx.featurize_directory(str(tmp_path / "int"), str(tmp_path / "seg"))

    initial = {"features": TEXTURE_2D + ["HISTOGRAM", "ENTROPY"], "ram_limit": 0}
    _assert_change_reaches(nyxus.Nyxus, run, initial, {"coarse_gray_depth": -20})
    _assert_change_reaches(nyxus.Nyxus, run, initial, {"features": ["MAX", "*ALL_GLRLM*"], "ibsi": True})


def test_set_params_reaches_image_quality_features_mechanics():
    _assert_change_reaches(nyxus.ImageQuality, lambda imq: imq.featurize(_grid()[0]),
                           {"features": ["*ALL_IMQ*"]}, {"features": ["FOCUS_SCORE"]})


def test_set_environment_params_reaches_features_mechanics():
    """set_environment_params() applies the settings it shares with set_params() the same way."""
    nyx = nyxus.Nyxus(["MEAN"])
    nyx.set_environment_params(features=["*ALL_GLCM*", "*ALL_NEIGHBOR*"], coarse_gray_depth=8, neighbor_distance=1)
    _assert_same(_run_2d(nyx), _run_2d(nyxus.Nyxus(["*ALL_GLCM*", "*ALL_NEIGHBOR*"], coarse_gray_depth=8,
                                                   neighbor_distance=1)))


def test_set_params_dynamic_range_reaches_features_mechanics(tmp_path):
    """A floating-point image is rescaled to the dynamic range the object has when it is loaded."""
    tifffile = pytest.importorskip("tifffile")
    img, seg = _grid()
    for d, a in (("int", (img / 7.0).astype(np.float32)), ("seg", seg.astype(np.uint16))):
        (tmp_path / d).mkdir()
        tifffile.imwrite(str(tmp_path / d / "a.tif"), a)

    def run(nyx):
        return nyx.featurize_directory(str(tmp_path / "int"), str(tmp_path / "seg"))

    _assert_change_reaches(nyxus.Nyxus, run, {"features": ["*ALL_INTENSITY*"]}, {"dynamic_range": 500})


def test_set_params_keeps_metaparams_mechanics():
    """A new coarse grey depth moves every family except one whose own grey depth was set, and the
    other metaparameters stay."""
    img, seg = _grid()
    kept = nyxus.Nyxus(TEXTURE_2D)
    kept.set_metaparam("glcm/greydepth=64")     # the coarse grey depth of the object, set on purpose
    kept.set_metaparam("glcm/offset=2")
    kept.set_params(coarse_gray_depth=8, neighbor_distance=3, ibsi=False)
    assert kept.get_metaparam("glcm/greydepth") == 64
    assert kept.get_metaparam("glcm/offset") == 2

    fresh = nyxus.Nyxus(TEXTURE_2D, coarse_gray_depth=8)
    fresh.set_metaparam("glcm/greydepth=64")
    fresh.set_metaparam("glcm/offset=2")
    _assert_same(kept.featurize(img, seg), fresh.featurize(img, seg))


@pytest.mark.parametrize("cls, features, bad", [
    (nyxus.Nyxus, ["MEAN"], ["MAX", "NO_SUCH_FEATURE"]),
    (nyxus.Nyxus, ["MEAN"], ["3MEAN"]),
    (nyxus.Nyxus3D, ["3MEAN"], ["3MAX", "MEAN"]),
    (nyxus.ImageQuality, ["FOCUS_SCORE"], ["MEAN"]),
])
def test_set_params_unknown_feature_refused_mechanics(cls, features, bad):
    """A feature name the constructor refuses is refused here too, and none of the call is applied."""
    nyx = cls(features)
    before = nyx.get_params()
    with pytest.raises(ValueError, match="is not a valid"):
        nyx.set_params(ibsi=True, neighbor_distance=9, coarse_gray_depth=8, features=bad)
    with pytest.raises(ValueError, match="is not a valid"):
        nyx.set_environment_params(neighbor_distance=9, features=bad)
    assert nyx.get_params() == before
    if cls is nyxus.Nyxus:
        _assert_same(_run_2d(nyx), _run_2d(nyxus.Nyxus(features)))


@pytest.mark.parametrize("bad, error", [
    ({"no_such_parameter": 1}, "Invalid parameter"),
    ({"features": ["NO_SUCH_FEATURE"]}, "is not a valid"),
    ({"neighbor_distance": 0}, "Neighbor distance must be greater than zero"),
    ({"neighbor_distance": -3}, "Neighbor distance must be greater than zero"),
    ({"coarse_gray_depth": 2.5}, "coarse_gray_depth must be a 32-bit integer"),
    ({"n_feature_calc_threads": 0}, "at least one feature calculation thread"),
    ({"verbose": -1}, "verbosity must be non-negative"),
    ({"pixels_per_micron": -2.0}, "pixels_per_micron"),
    ({"gabor_thetas": [0, 90, 45], "gabor_freqs": [4]}, "GABOR"),
])
def test_set_params_refused_call_changes_nothing_mechanics(bad, error):
    """Whatever is refused, the valid settings of the same call, ibsi and Gabor included, stay as they were."""
    nyx = nyxus.Nyxus(["MEAN"])
    before = nyx.get_params()
    valid = {"ibsi": True, "gabor_f0": 0.3, "n_feature_calc_threads": 2, "dynamic_range": 77}
    with pytest.raises(ValueError, match=error):
        nyx.set_params(**{**valid, **bad})
    assert nyx.get_params() == before


@pytest.mark.parametrize("bad", [
    {"features": None}, {"features": "MAX"}, {"neighbor_distance": 2.5}, {"n_feature_calc_threads": 1.5},
    {"use_gpu_device": "0"}, {"dynamic_range": "wide"}, {"min_intensity": None}, {"max_intensity": "1"},
    {"ram_limit": 1.5}, {"verbose": 0.5}, {"ibsi": "yes"},
])
def test_set_params_wrong_type_changes_nothing_mechanics(bad):
    """A value of a wrong type is refused before the valid settings of the same call are applied."""
    nyx = nyxus.Nyxus(["MEAN"])
    before = nyx.get_params()
    with pytest.raises(TypeError):
        nyx.set_params(**{"ibsi": True, "gabor_f0": 0.3, "neighbor_distance": 9, **bad})
    assert nyx.get_params() == before


@pytest.mark.parametrize("initial, change, warns", [
    ("['MEAN']", "features=['*ALL_IH*'], verbose=1", True),
    ("['*ALL_IH*'], ibsi=True, verbose=1", "ibsi=False, verbose=1", True),
    ("['*ALL_IH*'], ibsi=True, verbose=1", "ibsi=False, features=['MEAN'], verbose=1", False),
    ("['*ALL_IH*'], ibsi=True, verbose=1", "ibsi=False, verbose=0", False),
    ("['MEAN']", "ibsi=True, features=['*ALL_IH*'], verbose=1", False),
])
def test_set_params_ih_warning_mechanics(initial, change, warns):
    """The warning that IH_* features need IBSI mode follows the features, mode and verbosity of the call."""
    # a process of its own: the backend writes to the C++ standard output, complete once it exits
    code = f"import nyxus; nyxus.Nyxus({initial}).set_params({change})"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert ("require IBSI mode" in out) == warns, out


def test_set_params_features_one_pass_iterable_mechanics():
    """A generator or a map of feature names is read once, so the names checked are the names computed."""
    for cls, names in ((nyxus.Nyxus, ["MAX", "MIN"]), (nyxus.Nyxus3D, ["3MAX", "3MIN"]),
                       (nyxus.ImageQuality, ["FOCUS_SCORE", "SHARPNESS"])):
        for method in (cls.set_params, cls.set_environment_params):
            for features in ((n for n in names), map(str, names)):
                nyx = cls(names[:1])
                method(nyx, features=features)
                assert nyx.get_params("features") == {"features": names}


def test_set_params_ibsi_none_is_off_mechanics():
    """ibsi=None switches IBSI mode off, as the constructor reads it."""
    assert not nyxus.Nyxus(["MEAN"], ibsi=None).get_params("ibsi")["ibsi"]
    for cls, feature in ((nyxus.Nyxus, "MEAN"), (nyxus.Nyxus3D, "3MEAN"), (nyxus.ImageQuality, "FOCUS_SCORE")):
        nyx = cls([feature], ibsi=True)
        nyx.set_params(ibsi=None)
        assert not nyx.get_params("ibsi")["ibsi"]


def test_set_params_raw_levels_refused_with_roi_zeros_as_data_mechanics():
    """roi_zeros_as_data needs binned grey levels, at construction and in set_params() alike."""
    nyx = nyxus.Nyxus(TEXTURE_2D, coarse_gray_depth=-8, roi_zeros_as_data=True)
    before = nyx.get_params()
    for change in ({"coarse_gray_depth": 0}, {"ibsi": True}):
        with pytest.raises(ValueError, match="roi_zeros_as_data"):
            nyx.set_params(neighbor_distance=9, **change)
    with pytest.raises(ValueError, match="coarse_gray_depth=0"):
        nyx.set_environment_params(coarse_gray_depth=0)
    assert nyx.get_params() == before
    nyx.set_params(coarse_gray_depth=-16)
    _assert_same(_run_2d(nyx), _run_2d(nyxus.Nyxus(TEXTURE_2D, coarse_gray_depth=-16, roi_zeros_as_data=True)))
