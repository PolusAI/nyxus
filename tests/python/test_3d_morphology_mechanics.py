"""The image resolution keyword of Nyxus3D and the 3D morphology features.

Kind: *mechanics* per tests/vetting/SPEC.md 2 -- this asserts parameter handling, not a value against
an oracle. Nyxus3D takes pixels_per_micron for parity with Nyxus; no 3D morphology feature reads it,
so a resolution changes none of their values. It is validated as in Nyxus: None or 0 is no
resolution (the default, reported by get_params as 0), and any other value must be a number from
1e-100 to 1e100.
"""
import numpy as np
import pytest

import nyxus

FEATURES = ["*3D_ALL_MORPHOLOGY*"]


@pytest.mark.parametrize("bad", [-1, -2.5, float("inf"), float("nan"), True, "2", 1e-310, 1e101,
                                 pytest.param(10**400, id="10**400")])
def test_3d_morphology_resolution_refused_mechanics(bad):
    with pytest.raises(ValueError, match="pixels_per_micron"):
        nyxus.Nyxus3D(FEATURES, pixels_per_micron=bad)

    nyx = nyxus.Nyxus3D(FEATURES, pixels_per_micron=2.0)
    with pytest.raises(ValueError, match="pixels_per_micron"):
        nyx.set_params(neighbor_distance=9, pixels_per_micron=bad)
    with pytest.raises(ValueError, match="pixels_per_micron"):
        nyx.set_environment_params(pixels_per_micron=bad)
    with pytest.raises(ValueError, match="cannot remove"):
        nyx.set_params(pixels_per_micron=None)
    assert nyx.get_params("pixels_per_micron", "neighbor_distance") == \
        {"pixels_per_micron": 2.0, "neighbor_distance": 5}


def test_3d_morphology_no_resolution_round_trip_mechanics():
    nyx = nyxus.Nyxus3D(FEATURES)
    assert nyx.get_params("pixels_per_micron")["pixels_per_micron"] == 0.0
    nyx.set_params(pixels_per_micron=0.0)
    nyx.set_params(pixels_per_micron=None)
    nyx.set_environment_params(pixels_per_micron=0)
    assert nyx.get_params("pixels_per_micron")["pixels_per_micron"] == 0.0
    nyx.set_params(pixels_per_micron=0.25)
    assert nyx.get_params("pixels_per_micron")["pixels_per_micron"] == 0.25


def test_3d_morphology_resolution_changes_no_value_mechanics(tmp_path):
    """Every 3D morphology value of a 6x7x8 box with a notch is the same with and without a
    resolution: the 3D features measure in voxels."""
    tifffile = pytest.importorskip("tifffile")
    mask = np.zeros((10, 12, 14), np.uint16)
    mask[2:8, 3:10, 3:11] = 1
    mask[2:4, 3:5, 3:5] = 0
    inten = np.where(mask > 0, 40 + np.arange(mask.size).reshape(mask.shape) % 17, 0).astype(np.uint16)
    ip, sp = tmp_path / "i.ome.tif", tmp_path / "m.ome.tif"
    tifffile.imwrite(str(ip), inten, photometric="minisblack", metadata={"axes": "ZYX"})
    tifffile.imwrite(str(sp), mask, photometric="minisblack", metadata={"axes": "ZYX"})

    none = nyxus.Nyxus3D(FEATURES).featurize_files([str(ip)], [str(sp)], False)
    some = nyxus.Nyxus3D(FEATURES, pixels_per_micron=0.25).featurize_files([str(ip)], [str(sp)], False)
    codes = list(none.columns[list(none.columns).index("phys_z") + 1:])
    assert len(codes) > 10 and np.count_nonzero(none[codes].to_numpy(float)) > 10
    assert np.array_equal(none[codes].to_numpy(float), some[codes].to_numpy(float), equal_nan=True)
