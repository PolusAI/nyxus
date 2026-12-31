"""Mechanics: the Gabor settings belong to the Nyxus instance that was given them.

Kind: *mechanics* per tests/vetting/SPEC.md 2 -- this asserts plumbing (which settings an instance
computes with), not a feature value. Each instance is compared with the same settings run on their
own, so no golden is involved.
"""
import numpy as np
import pytest

import nyxus
from test_data import intens, seg

# Two settings that differ in every Gabor parameter, the number of filters included, so that a
# shared setting shows in the column count as well as in the values.
SETTINGS_A = dict(gabor_freqs=[0.5, 1.0], gabor_thetas=[0, 90], gabor_kersize=7,
                  gabor_gamma=0.5, gabor_sig2lam=0.6, gabor_f0=0.2, gabor_thold=0.3)
SETTINGS_B = dict(gabor_freqs=[1.5, 2.0, 2.5], gabor_thetas=[30, 60, 120], gabor_kersize=12,
                  gabor_gamma=0.2, gabor_sig2lam=0.9, gabor_f0=0.4, gabor_thold=0.1)


def _gabor(nyx):
    frame = nyx.featurize(intens, seg)
    return frame[[c for c in frame.columns if c.startswith("GABOR")]].to_numpy()


def _alone(settings):
    return _gabor(nyxus.Nyxus(["GABOR"], **settings))


def _get_gabor_params(nyx):
    return {k: v for k, v in nyx.get_params().items() if k.startswith("gabor_")}


@pytest.mark.parametrize("first, second", [(SETTINGS_A, SETTINGS_B), (SETTINGS_B, SETTINGS_A)],
                         ids=["a_then_b", "b_then_a"])
def test_2d_gabor_settings_per_instance_mechanics(first, second):
    expected_first, expected_second = _alone(first), _alone(second)
    assert expected_first.shape[1] != expected_second.shape[1]

    one = nyxus.Nyxus(["GABOR"], **first)
    params_one = _get_gabor_params(one)
    two = nyxus.Nyxus(["GABOR"], **second)

    np.testing.assert_array_equal(_gabor(one), expected_first)
    np.testing.assert_array_equal(_gabor(two), expected_second)
    assert _get_gabor_params(one) == params_one
    assert _get_gabor_params(two) != params_one


@pytest.mark.parametrize("change", ["set_gabor_feature_params", "set_params"])
def test_2d_gabor_setter_changes_only_its_instance_mechanics(change):
    untouched = nyxus.Nyxus(["GABOR"])
    changed = nyxus.Nyxus(["GABOR"])
    values, params = _gabor(untouched), _get_gabor_params(untouched)

    if change == "set_params":
        changed.set_params(**SETTINGS_A)
    else:
        changed.set_gabor_feature_params(**{k[len("gabor_"):]: v for k, v in SETTINGS_A.items()})

    np.testing.assert_array_equal(_gabor(changed), _alone(SETTINGS_A))
    np.testing.assert_array_equal(_gabor(untouched), values)
    assert _get_gabor_params(untouched) == params


def test_2d_gabor_refused_setting_leaves_other_instance_mechanics():
    other = nyxus.Nyxus(["GABOR"], **SETTINGS_A)
    values, params = _gabor(other), _get_gabor_params(other)

    with pytest.raises(ValueError):
        nyxus.Nyxus(["GABOR"]).set_gabor_feature_params(kersize=0)

    np.testing.assert_array_equal(_gabor(other), values)
    assert _get_gabor_params(other) == params


def test_2d_gabor_out_of_core_uses_instance_settings_mechanics(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    yy, xx = np.mgrid[0:64, 0:64]
    image = ((xx * 7 + yy * 13) % 251 + 1).astype(np.uint16)
    mask = np.zeros_like(image)
    mask[8:56, 8:56] = 1
    for folder, data in (("int", image), ("seg", mask)):
        (tmp_path / folder).mkdir()
        tifffile.imwrite(tmp_path / folder / "roi.tif", data)

    def run(nyx):
        frame = nyx.featurize_directory(str(tmp_path / "int"), str(tmp_path / "seg"))
        return frame[[c for c in frame.columns if c.startswith("GABOR")]].to_numpy()

    in_ram = run(nyxus.Nyxus(["GABOR"], **SETTINGS_A))

    # ram_limit=0 makes every ROI oversized, so it is computed out of core
    out_of_core = nyxus.Nyxus(["GABOR"], ram_limit=0, **SETTINGS_A)
    nyxus.Nyxus(["GABOR"], **SETTINGS_B)    # constructed after, with other settings
    np.testing.assert_array_equal(run(out_of_core), in_ram)
