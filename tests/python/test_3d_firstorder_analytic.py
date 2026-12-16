"""3D first-order features against their closed form, read end to end through the NIfTI and OME-TIFF
loaders, in RAM and out of core.

3COVERED_IMAGE_INTENSITY_RANGE is the ROI's intensity range over the volume's, so it lies in [0, 1].
The volume's range is every voxel's, masked or not: the fixtures put an off-mask voxel darker and
another brighter than the ROI, so the ROI covers half of the volume. The values are fractional with a
negative minimum, so the loader shifts and quantizes them before the ROI's range is measured; both
ranges are taken on that one map.

* The half-unit volume lies on the grid of both load-time maps a real-valued NIfTI can take: the
  quantized map (10000 levels over the masked voxels' range, each 0.005 wide, or over the whole
  volume's, each 0.01 wide) and the Hounsfield offset map under ``preserve_hu`` (shift by the
  floored minimum, round to whole units). Its ROI spans [24.5, 74.5] of the volume's [-0.5, 99.5],
  exactly 0.5 with the shift and without it, and a whole-volume run covers all of it, 1.
* The quarter-unit volume is off the offset map's grid: rounding stores its ends at grey levels 0
  and 101, 101 levels for a span of 100.5. A whole-volume run covers the whole volume, so the value
  is exactly 1.

3ENERGY and 3ROOT_MEAN_SQUARED are the sum of squares and its root mean, checked exactly on uint32
grey levels above 65535, whose squares need more than 32 bits, and on 16-bit ones.

The NIfTI volumes are written at test time with the header of ``ct3d_int16.nii`` patched to the
fixture's size and datatype, as tests/data/hounsfield/README.md describes for the committed fixtures.

Kind: *analytic* per tests/vetting/SPEC.md 4: the reference is the definition evaluated by numpy.
"""
import pathlib
import struct

import numpy as np
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "hounsfield"
HEADER_SOURCE = DATA / "ct3d_int16.nii"

RAM_LIMIT_LARGE_MB = 1000   # the in-RAM side, as in test_ooc_mechanics.py
RAM_LIMIT_OOC_MB = 0        # every ROI footprint is >= 0, so every ROI streams out of core
SIDES = [("in RAM", RAM_LIMIT_LARGE_MB), ("out of core", RAM_LIMIT_OOC_MB)]

Z, Y, X = 6, 20, 20
ROI = (slice(1, 5), slice(3, 17), slice(3, 17))     # 4 x 14 x 14 = 784 voxels

# NIfTI-1 datatype codes and the numpy dtype each stores
NIFTI_TYPES = {4: np.int16, 16: np.float32}


@pytest.fixture(autouse=True)
def _restore_ram_limit():
    """ram_limit is a process-global and the tests here set it; hand the next test the value found."""
    found = nyxus.Nyxus3D(["3MEAN"]).get_params("ram_limit")["ram_limit"]
    yield
    nyx = nyxus.Nyxus3D(["3MEAN"], ram_limit=found)     # Nyxus3D takes ram_limit only at construction
    assert nyx.get_params("ram_limit")["ram_limit"] == found


def _write_nifti(path, vol, datatype):
    """Writes a ZYX array as an X-fastest NIfTI-1 volume with no header rescale."""
    h = bytearray(HEADER_SOURCE.read_bytes()[:352])  # 348 header + 4 extender
    dtype = NIFTI_TYPES[datatype]
    struct.pack_into("<8h", h, 40, 3, X, Y, Z, 1, 1, 1, 1)
    struct.pack_into("<h", h, 70, datatype)
    struct.pack_into("<h", h, 72, np.dtype(dtype).itemsize * 8)
    struct.pack_into("<f", h, 112, 0.0)  # scl_slope 0: no rescale
    struct.pack_into("<f", h, 116, 0.0)
    path.write_bytes(bytes(h) + np.ascontiguousarray(vol, dtype="<" + np.dtype(dtype).char).tobytes())


def _mask():
    m = np.zeros((Z, Y, X), np.int16)
    m[ROI] = 1
    return m


def _half_unit_volume():
    """ROI 24.5 .. 74.5 in steps of 0.5; off-mask 50, one voxel at -0.5 and one at 99.5."""
    vol = np.full((Z, Y, X), 50.0, np.float32)
    k = np.arange(4 * 14 * 14).reshape(4, 14, 14) % 101
    vol[ROI] = 24.5 + 0.5 * k
    vol[0, 0, 0] = -0.5
    vol[Z - 1, Y - 1, X - 1] = 99.5
    return vol


def _quarter_unit_volume():
    """-0.75 .. 99.75: the offset map rounds the ends to grey levels 0 and 101."""
    vol = np.full((Z, Y, X), 50.25, np.float32)
    vol[0, 0, 0] = -0.75
    vol[Z - 1, Y - 1, X - 1] = 99.75
    return vol


def _write_runs(tmp_path, vol):
    """-> [(description, intensity path, mask path, ram limit)]. A NIfTI file is read whole, so it
    cannot stream out of core and runs in RAM; an OME-TIFF Z-stack is read plane by plane and runs
    both ways."""
    # one directory per file, so a whole-volume run of a directory reads that volume alone
    for d in ("ni", "nm", "ti", "tm"):
        (tmp_path / d).mkdir(exist_ok=True)
    ni, nm = tmp_path / "ni" / "v.nii", tmp_path / "nm" / "v.nii"
    _write_nifti(ni, vol, 16)
    _write_nifti(nm, _mask(), 4)
    ti, tm = tmp_path / "ti" / "v.ome.tif", tmp_path / "tm" / "v.ome.tif"
    tifffile.imwrite(str(ti), vol, metadata={"axes": "ZYX"})
    tifffile.imwrite(str(tm), _mask().astype(np.uint32), metadata={"axes": "ZYX"})
    runs = [("NIfTI in RAM", str(ni), str(nm), RAM_LIMIT_LARGE_MB)]
    runs += [("OME-TIFF " + side, str(ti), str(tm), limit) for side, limit in SIDES]
    return runs


def _covered(ip, mp, preserve_hu, ram_limit):
    """A segmented run of one volume; mp None runs it whole, from its directory with no label one."""
    nyx = nyxus.Nyxus3D(["3COVERED_IMAGE_INTENSITY_RANGE"], preserve_hu=preserve_hu, ram_limit=ram_limit)
    if mp is None:
        df = nyx.featurize_directory(str(pathlib.Path(ip).parent), None, ".*")
    else:
        df = nyx.featurize_files([ip], [mp], False)
    assert len(df) == 1
    return float(df["3COVERED_IMAGE_INTENSITY_RANGE"].iloc[0])


def test_3d_firstorder_covered_image_intensity_range_segmented_analytic(tmp_path):
    # the ROI's 50 units of the volume's 100, with the Hounsfield shift and without it
    for preserve_hu in (False, True):
        for run, ip, mp, limit in _write_runs(tmp_path, _half_unit_volume()):
            got = _covered(ip, mp, preserve_hu, limit)
            assert got == pytest.approx(0.5, abs=1e-12), "3COVERED_IMAGE_INTENSITY_RANGE, preserve_hu=%s, %s: %r" % (preserve_hu, run, got)


@pytest.mark.parametrize("preserve_hu", [False, True])
def test_3d_firstorder_covered_image_intensity_range_wholevolume_analytic(tmp_path, preserve_hu):
    for name, vol in (("half-unit", _half_unit_volume()), ("quarter-unit", _quarter_unit_volume())):
        d = tmp_path / name
        d.mkdir()
        for run, ip, _, limit in _write_runs(d, vol):
            got = _covered(ip, None, preserve_hu, limit)
            assert got == pytest.approx(1.0, abs=1e-12), "3COVERED_IMAGE_INTENSITY_RANGE, %s, %s: %r" % (name, run, got)


@pytest.mark.parametrize("top", [100000, 65535])
def test_3d_firstorder_energy_wide_analytic(tmp_path, top):
    """3ENERGY == sum x^2 and 3ROOT_MEAN_SQUARED == its root mean, exactly. top=100000 squares levels
    above 65535, whose squares need more than 32 bits; top=65535 is the negative case, whose squares fit."""
    vol = np.ones((Z, Y, X), np.uint32)
    k = np.arange(4 * 14 * 14).reshape(4, 14, 14)
    vol[ROI] = top - (k * 37) % 30000
    x = vol[ROI].astype(np.float64)
    energy = float((x * x).sum())
    rms = float(np.sqrt(energy / x.size))

    ip, mp = tmp_path / "i.ome.tif", tmp_path / "m.ome.tif"
    tifffile.imwrite(str(ip), vol, metadata={"axes": "ZYX"})
    tifffile.imwrite(str(mp), _mask().astype(np.uint32), metadata={"axes": "ZYX"})
    feats = ["3ENERGY", "3ROOT_MEAN_SQUARED"]
    for side, limit in SIDES:
        df = nyxus.Nyxus3D(feats, ram_limit=limit).featurize_files([str(ip)], [str(mp)], False)
        assert float(df["3ENERGY"].iloc[0]) == energy, side
        assert float(df["3ROOT_MEAN_SQUARED"].iloc[0]) == pytest.approx(rms, rel=1e-15), side

@pytest.mark.parametrize("levels", [(10, 38, 39, 110), (10, 38, 39, 113)])
def test_3d_firstorder_histogram_bin_edge_analytic(tmp_path, levels):
    """{10, 38, 39, 110} at coarse_gray_depth=100 spans 100 units, one per bin: 39 lies exactly on the
    edge that opens bin 29 and 38 is alone in bin 28, so four voxels in four bins give 3ENTROPY = 2 and
    3UNIFORMITY = 1/4. The negative case spans 103 units, where no level but the ends lies on an edge."""
    vol = np.zeros((Z, Y, X), np.uint32)
    mask = np.zeros((Z, Y, X), np.uint32)
    for k, v in enumerate(levels):
        vol[1 + k, 5, 5] = v
        mask[1 + k, 5, 5] = 1
    ip, mp = tmp_path / "i.ome.tif", tmp_path / "m.ome.tif"
    tifffile.imwrite(str(ip), vol, metadata={"axes": "ZYX"})
    tifffile.imwrite(str(mp), mask, metadata={"axes": "ZYX"})
    feats = ["3ENTROPY", "3UNIFORMITY"]
    for side, limit in SIDES:
        df = nyxus.Nyxus3D(feats, coarse_gray_depth=100, ram_limit=limit).featurize_files([str(ip)], [str(mp)], False)
        assert float(df["3ENTROPY"].iloc[0]) == pytest.approx(2.0, abs=1e-12), side
        assert float(df["3UNIFORMITY"].iloc[0]) == pytest.approx(0.25, abs=1e-12), side
