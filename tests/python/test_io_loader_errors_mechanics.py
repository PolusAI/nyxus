"""Loader errors as the Python API reports them.

- A NIfTI header's extents past dim[0], which the standard leaves unused and writers fill with 0 or
  1, read as 1, so a 3D volume whose dim[4] is 0 featurizes as the same volume with dim[4] = 1.
- A compressed NIfTI (.nii.gz) featurizes as its uncompressed twin.
- A tiled real-valued mask is refused with the loader's own message, in 2D and in 3D.
- A striped real-valued mask is refused with the same message, and a real-valued intensity image is
  read in either layout.
- A TIFF tile that does not decode, or that the file stores no data for, stops the run; it is not
  read as a tile of zeros.
- The montage entry point compares the label stack's shape with the intensity stack's, and refuses
  a label stack of another frame count or frame size before reading it.
"""
import gzip
import os
import struct
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

import nyxus
from nyxus.backend import featurize_montage_imp

tifffile = pytest.importorskip("tifffile")


# --- NIfTI extents ------------------------------------------------------------------------------

def _write_nifti1_u16(path, vol_zyx, dims):
    """Write a single-file NIfTI-1 holding `vol_zyx` (uint16) with header dim[] = `dims` as given.

    Written byte by byte rather than through a NIfTI library, because what is under test is a
    header a library would normalise: dims past dim[0] stored as 0.
    """
    hdr = bytearray(348)
    struct.pack_into("<i", hdr, 0, 348)                   # sizeof_hdr
    struct.pack_into("<8h", hdr, 40, *dims)               # dim[8]
    struct.pack_into("<h", hdr, 70, 512)                  # datatype NIFTI_TYPE_UINT16
    struct.pack_into("<h", hdr, 72, 16)                   # bitpix
    struct.pack_into("<8f", hdr, 76, 1, 1, 1, 1, 1, 1, 1, 1)   # pixdim
    struct.pack_into("<f", hdr, 108, 352.0)               # vox_offset
    struct.pack_into("<f", hdr, 112, 1.0)                 # scl_slope
    hdr[344:348] = b"n+1\0"                               # magic: single file
    data = np.ascontiguousarray(vol_zyx, dtype="<u2").tobytes()   # x fastest, then y, then z
    with open(path, "wb") as f:
        f.write(bytes(hdr) + b"\0\0\0\0" + data)


def _nifti_pair(tmp_path, dim4):
    Z, Y, X = 4, 16, 16
    inten = (1 + np.arange(Z * Y * X) % 97).astype(np.uint16).reshape(Z, Y, X)
    mask = np.zeros((Z, Y, X), np.uint16)
    mask[1:3, 4:12, 3:13] = 1
    ip, mp = tmp_path / ("i_t%d.nii" % dim4), tmp_path / ("m_t%d.nii" % dim4)
    _write_nifti1_u16(ip, inten, (3, X, Y, Z, dim4, 0, 0, 0))
    _write_nifti1_u16(mp, mask, (3, X, Y, Z, dim4, 0, 0, 0))
    return ip, mp, float(inten[mask == 1].mean())


_MEAN_3D = textwrap.dedent("""
    import sys, nyxus
    df = nyxus.Nyxus3D(["3MEAN"]).featurize_files([sys.argv[1]], [sys.argv[2]], False)
    print(len(df), repr(float(df["3MEAN"].iloc[0])))
""")


def _mean_3d_in_child(ip, mp):
    """3MEAN of the pair, featurized in a child process: a read that faults kills the child only."""
    return subprocess.run([sys.executable, "-c", _MEAN_3D, str(ip), str(mp)],
                          capture_output=True, text=True, timeout=300, env=os.environ.copy())


def test_io_nifti_dim4_zero_reads_as_one_frame_mechanics(tmp_path):
    """A 3D volume whose dim[4] is 0 featurizes exactly as the same volume with dim[4] = 1.

    What this discriminates: taking dim[4] as the time-frame count as stored. With 0 frames the
    prescan divides by zero and the feature pass writes the volume into an empty buffer, and the
    process dies with no exception. The control (dim[4] = 1, as nibabel writes it) pins the value.
    """
    results = {}
    for dim4 in (1, 0):
        ip, mp, want = _nifti_pair(tmp_path, dim4)
        r = _mean_3d_in_child(ip, mp)
        assert r.returncode == 0, "dim[4]=%d: the child exited %s\n%s\n%s" % (
            dim4, r.returncode, r.stdout[-1500:], r.stderr[-1500:])
        rows, mean = r.stdout.strip().splitlines()[-1].split()
        assert int(rows) == 1, "dim[4]=%d: %s rows" % (dim4, rows)
        results[dim4] = float(mean)
        assert results[dim4] == pytest.approx(want, rel=1e-12), "dim[4]=%d" % dim4
    assert results[0] == results[1]


@pytest.mark.zlib
def test_io_nifti_gz_featurizes_as_uncompressed_mechanics(tmp_path):
    """Every 3D feature of a .nii.gz pair equals the .nii pair's; the files are compressed by
    Python's gzip, not by the library that reads them."""
    ip, mp, want = _nifti_pair(tmp_path, 1)
    # in a directory of their own: the NIfTI library reads the voxels of x.nii.gz from an x.nii
    # that stands next to it
    (tmp_path / "gz").mkdir()
    packed = []
    for p in (ip, mp):
        packed.append(tmp_path / "gz" / (p.name + ".gz"))
        packed[-1].write_bytes(gzip.compress(p.read_bytes()))

    features = ["*3D_ALL_INTENSITY*", "*3D_ALL_MORPHOLOGY*", "*3D_GLSZM*"]
    nyx = nyxus.Nyxus3D(features)
    plain = nyx.featurize_files([str(ip)], [str(mp)], False)
    gz = nyx.featurize_files([str(packed[0])], [str(packed[1])], False)
    assert float(plain["3MEAN"].iloc[0]) == pytest.approx(want, rel=1e-12)
    names = [c for c in plain.columns if c not in ("intensity_image", "mask_image")]
    pd.testing.assert_frame_equal(plain[names], gz[names], check_exact=True)


# --- a tiled real-valued mask -------------------------------------------------------------------

@pytest.mark.parametrize("dim", [2, 3])
def test_io_tiled_float_mask_refusal_reports_its_text_mechanics(tmp_path, dim):
    """A tiled float32 mask is refused with the loader's text, not "Caught an unknown exception!".

    What this discriminates: a loader that throws its refusal as anything other than a
    std::exception fails it, because pybind11 reports such an exception without its text.
    """
    Z, Y, X = 4, 32, 32
    inten = (1 + np.arange(Z * Y * X) % 4000).astype(np.uint16).reshape(Z, Y, X)
    mask = np.zeros((Z, Y, X), np.float32)
    mask[:, 8:24, 8:24] = 1.0
    if dim == 2:
        inten, mask = inten[0], mask[0]
    ip, mp = tmp_path / "i.ome.tif", tmp_path / "m.ome.tif"
    axes = "ZYX" if dim == 3 else "YX"
    tifffile.imwrite(str(ip), inten, tile=(16, 16), photometric="minisblack", metadata={"axes": axes})
    tifffile.imwrite(str(mp), mask, tile=(16, 16), photometric="minisblack", metadata={"axes": axes})

    nyx = nyxus.Nyxus3D(["3MEAN"]) if dim == 3 else nyxus.Nyxus(["MEAN"])
    with pytest.raises(RuntimeError, match=r"not permitted to have TIFF sample format \(3\)"):
        nyx.featurize_files([str(ip)], [str(mp)], False)


# --- TIFF tiles, label domains and layouts --------------------------------------------------------

_LAYOUTS = {"tiled": {"tile": (16, 16)}, "striped": {"rowsperstrip": 4}}


def _pair(tmp_path, layout, mask_dtype=np.uint16, inten_dtype=np.uint16, **inten_kw):
    """A 32 x 32 intensity image and an all-ones mask, written in one layout."""
    inten = (100 + np.arange(32 * 32) % 50).astype(inten_dtype).reshape(32, 32)
    mask = np.ones((32, 32), mask_dtype)
    ip, mp = tmp_path / "i.tif", tmp_path / "m.tif"
    tifffile.imwrite(str(ip), inten, photometric="minisblack", **_LAYOUTS[layout], **inten_kw)
    tifffile.imwrite(str(mp), mask, photometric="minisblack", **_LAYOUTS[layout])
    return ip, mp, inten


def _featurize(ip, mp):
    return nyxus.Nyxus(["MEAN", "MIN"]).featurize_files([str(ip)], [str(mp)], False)


def _corrupt_first_tile(path):
    """Overwrite the compressed bytes of the first tile of the first page."""
    with tifffile.TiffFile(str(path)) as tf:
        page = tf.pages[0]
        offset, size = page.dataoffsets[0], page.databytecounts[0]
    with open(path, "r+b") as f:
        f.seek(offset)
        f.write(b"\xff" * size)


def test_io_corrupt_tiff_tile_refused_mechanics(tmp_path):
    """A zlib tile that does not decode raises, naming the tile.

    What this discriminates: a loader that fills a tile it cannot read with zeros reports MIN = 0
    and a lowered MEAN, and raises nothing. The intact file pins the values.
    """
    ip, mp, inten = _pair(tmp_path, "tiled", compression="zlib")
    df = _featurize(ip, mp)
    assert float(df["MEAN"].iloc[0]) == pytest.approx(inten.mean(), rel=1e-12)
    assert float(df["MIN"].iloc[0]) == inten.min()

    _corrupt_first_tile(ip)
    with pytest.raises(RuntimeError, match=r"error reading the tile at \(x,y\)=\(0,0\)"):
        _featurize(ip, mp)


def _drop_second_tile(path):
    """Zero the offset and byte count of the second tile of the first page, as a sparse file has them."""
    with tifffile.TiffFile(str(path)) as tf:
        tags = [tf.pages[0].tags[name] for name in ("TileOffsets", "TileByteCounts")]
        entries = [(t.valueoffset, t.valuebytecount // t.count) for t in tags]
    with open(path, "r+b") as f:
        for start, width in entries:
            f.seek(start + width)
            f.write(bytes(width))


def test_io_sparse_tiff_tile_refused_mechanics(tmp_path):
    """A tile the file stores no data for raises, naming the tile.

    What this discriminates: a loader that reads an absent tile as zeros reports MIN = 0 and raises
    nothing. The intact file pins the values.
    """
    ip, mp, inten = _pair(tmp_path, "tiled")
    df = _featurize(ip, mp)
    assert float(df["MIN"].iloc[0]) == inten.min()

    _drop_second_tile(ip)
    with pytest.raises(RuntimeError, match=r"error reading the tile at \(x,y\)=\(16,0\)"):
        _featurize(ip, mp)


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_io_float_mask_refused_in_both_layouts_mechanics(tmp_path, layout):
    """What this discriminates: a layout whose loader truncates a real-valued label image into
    labels returns a table instead of raising, and a refusal that does not name the mask reads as the
    intensity image's."""
    ip, mp, _ = _pair(tmp_path, layout, mask_dtype=np.float32)
    with pytest.raises(RuntimeError, match=r"m\.tif is not permitted to have TIFF sample format \(3\)"):
        _featurize(ip, mp)


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_io_float_intensity_read_in_both_layouts_mechanics(tmp_path, layout):
    """The control of the refusal above: it concerns label images, not the sample format."""
    ip, mp, inten = _pair(tmp_path, layout, inten_dtype=np.float32)
    df = _featurize(ip, mp)
    assert len(df) == 1
    assert float(df["MIN"].iloc[0]) == pytest.approx(inten.min(), rel=1e-3)


def test_io_nested_unreadable_mask_reports_its_text_mechanics(tmp_path):
    """Nested.find_relations on a mask that is not a readable TIFF raises with the file named.

    What this discriminates: a refusal thrown as anything other than a std::exception fails it,
    because pybind11 reports such an exception as "Caught an unknown exception!" without the text.
    """
    for stem in ("a_c1.tif", "a_c0.tif"):
        (tmp_path / stem).write_bytes(b"this is not a TIFF file")
    with pytest.raises(RuntimeError, match=r"Error opening file .*a_c[01]\.tif"):
        nyxus.Nested().find_relations(str(tmp_path), r".*_c1\.tif", r".*_c0\.tif")


# --- montage shapes -----------------------------------------------------------------------------

def _montage(nyx, I, M):
    names_i = ["i%d" % k for k in range(I.shape[0])]
    names_m = ["m%d" % k for k in range(M.shape[0])]
    return featurize_montage_imp(id(nyx), I, M, names_i, names_m, "", "")


def _stack(nf, h, w):
    I = (1 + np.arange(nf * h * w) % 200).astype(np.uint32).reshape(nf, h, w)
    M = np.zeros((nf, h, w), np.uint32)
    M[:, h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 1
    return I, M


def test_io_montage_matching_shapes_featurize_mechanics():
    """The control: an intensity and a label stack of one shape featurize, one row per frame."""
    nyx = nyxus.Nyxus(["MEAN"])
    I, M = _stack(2, 64, 48)
    header, strings, numbers, err = _montage(nyx, I, M)
    assert err == ""
    assert numbers.shape[0] == 2


@pytest.mark.parametrize("label_shape, what", [
    ((1, 32, 32), r"label \(width 32, height 32\) image size mismatch"),   # a smaller frame
    ((1, 64, 32), r"label \(width 32, height 64\) image size mismatch"),   # narrower only
    ((1, 32, 64), r"label \(width 64, height 32\) image size mismatch"),   # shorter only
    ((2, 64, 64), r"number of intensity \(1\) and label \(2\) images"),    # more label frames
])
def test_io_montage_label_stack_of_another_shape_refused_mechanics(label_shape, what):
    """The backend refuses a label stack whose frame count or frame size is not the intensity's.

    What this discriminates: taking the label dimensions from the intensity array, which makes both
    checks compare the intensity stack with itself; the label array is then read with the
    intensity's extents, out of bounds when it is smaller. Called on the backend directly, because
    Nyxus.featurize checks the shapes in Python first.
    """
    nyx = nyxus.Nyxus(["MEAN"])
    I, _ = _stack(1, 64, 64)
    _, M = _stack(*label_shape)
    with pytest.raises(ValueError, match=what):
        _montage(nyx, I, M)


def test_io_montage_stack_that_is_not_3d_refused_mechanics():
    """The backend refuses a single 2D frame in place of a stack, naming the dimensions it got.

    Both shape checks index the frame axes of a (frame, height, width) stack, so an array of
    another rank is refused before they read its shape.
    """
    nyx = nyxus.Nyxus(["MEAN"])
    I, M = _stack(1, 64, 64)
    with pytest.raises(ValueError, match=r"must be 3D stacks .* not of 3 and 2 dimensions"):
        featurize_montage_imp(id(nyx), I, M[0], ["i0"], ["m0"], "", "")
