"""Mechanics test for which file a NIfTI volume's voxels come from.

A single-file NIfTI volume is read from the file that was named, so ``x.nii.gz`` and an ``x.nii``
of other voxels in the same folder each give their own features. The volumes are written at test
time with the header of ``ct3d_int16.nii`` (8x8x8) patched to uint16, and paired with ``mask3d.nii``
(all ones). The reference is numpy over the same values.

Kind: *mechanics* per tests/vetting/SPEC.md 2 -- this pins the loader's file selection rather than
feature values against an independent reference, and establishes no vetting.
"""
import gzip
import pathlib
import struct

import numpy as np
import pytest
import nyxus

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "hounsfield"
HEADER_SOURCE = DATA / "ct3d_int16.nii"
MASK = str(DATA / "mask3d.nii")


def _nifti_bytes(values):
    """An 8x8x8 uint16 single-file NIfTI-1 volume with no header rescale."""
    h = bytearray(HEADER_SOURCE.read_bytes()[:352])  # 348 header + 4 extender
    struct.pack_into("<h", h, 70, 512)  # datatype: uint16
    struct.pack_into("<h", h, 72, 16)  # bitpix
    struct.pack_into("<f", h, 112, 0.0)  # scl_slope 0: no rescale
    struct.pack_into("<f", h, 116, 0.0)
    return bytes(h) + values.astype("<u2").tobytes()


@pytest.mark.zlib
def test_3d_nifti_named_file_read_beside_sibling_mechanics(tmp_path):
    """3MEAN of x.nii.gz and of x.nii is the mean of each file's own voxels."""
    values = np.arange(512, dtype=np.uint16)
    gz = tmp_path / "x.nii.gz"
    gz.write_bytes(gzip.compress(_nifti_bytes(values)))
    plain = tmp_path / "x.nii"
    plain.write_bytes(_nifti_bytes(values * 2))

    for path, ref in ((gz, values), (plain, values * 2)):
        df = nyxus.Nyxus3D(["3MEAN"]).featurize_files([str(path)], [MASK], False)
        assert float(df["3MEAN"].iloc[0]) == pytest.approx(ref.mean(), abs=1e-9), path.name
