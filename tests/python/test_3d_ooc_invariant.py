"""Invariant tests for the 3D texture families on the out-of-core (oversized-ROI) path.

An ROI whose memory footprint reaches ram_limit is streamed through the disk-backed voxel cloud,
and its features are computed by osized_calculate() rather than calculate(). Each test featurizes
one volume both ways and requires every column of its family to agree.

Kind: *invariant* per tests/vetting/SPEC.md 2 -- a required relation between two Nyxus code paths,
not agreement with an external tool, so these establish no vetting. The plumbing and edge-volume
checks of this path live in test_ooc_mechanics.py, which shares the helpers defined here.

ram_limit is a process-global in Nyxus, so each test sets it explicitly on both sides to stay
order-independent.
"""
import numpy as np
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")

# The "large" ram_limit for the in-RAM side of these comparisons. It has to clear the biggest
# fixture footprint here (a few MB) while staying under the RAM the host actually has free:
# Nyxus rejects a limit above available RAM and keeps the previous value, and since ram_limit is
# a process-global, a rejected setting silently leaves an earlier test's 0/1 MB limit in place
# and the in-RAM side then comes back oversized. A limit near a machine's total RAM therefore
# passes on a workstation and fails on a CI runner.
RAM_LIMIT_LARGE_MB = 1000


def _feature_cols(df):
    cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in ("ROI_label", "t_index", "c_index")
    ]
    return cols, df[cols].to_numpy(dtype=float).ravel()


def _make_volume_pair(tmp_path):
    # A 3D OME-TIFF volume (one IFD per Z) + a whole-volume mask. Z*Y*X = 8*90*90 = 64800
    # voxels; the in-memory 3D footprint is well over 1 MB, so ram_limit=1 forces the oversized
    # (out-of-core) volumetric path. Intensity is a deterministic, non-degenerate function of
    # (x,y,z) so every 3D intensity feature is meaningful.
    Z, Y, X = 8, 90, 90
    z = np.arange(Z)[:, None, None]
    y = np.arange(Y)[None, :, None]
    x = np.arange(X)[None, None, :]
    inten = (1 + (x % 256) + (y % 200) * 256 + z * 10000).astype(np.uint32)
    inten = np.broadcast_to(inten, (Z, Y, X)).astype(np.uint32)
    mask = np.ones((Z, Y, X), np.uint32)  # a single ROI covering the whole volume
    intp = tmp_path / "vol_int.ome.tif"
    segp = tmp_path / "vol_seg.ome.tif"
    tifffile.imwrite(str(intp), inten, metadata={"axes": "ZYX"})
    tifffile.imwrite(str(segp), mask, metadata={"axes": "ZYX"})
    return str(intp), str(segp)


def _ooc_vs_ram_3d(tmp_path, feats, pair_fn=_make_volume_pair):
    intp, segp = pair_fn(tmp_path)
    n_ram = nyxus.Nyxus3D(feats, ram_limit=RAM_LIMIT_LARGE_MB)
    df_ram = n_ram.featurize_files([intp], [segp], False)
    n_ooc = nyxus.Nyxus3D(feats, ram_limit=1)
    df_ooc = n_ooc.featurize_files([intp], [segp], False)
    cols, a = _feature_cols(df_ram)
    _, b = _feature_cols(df_ooc)
    assert a.size > 0 and a.shape == b.shape
    bad = [
        (c, p, q)
        for c, p, q in zip(cols, a, b)
        if abs(p - q) > 1e-6 * max(abs(p), abs(q), 1.0) + 1e-9
    ]
    assert not bad, "3D out-of-core features diverge from in-RAM: %r" % (bad[:8],)


def test_3d_glcm_ooc_matches_in_ram_invariant(tmp_path):
    """3D GLCM out-of-core (13 co-occurrence matrices built over a streaming 2-plane window)
    must match the in-RAM path."""
    _ooc_vs_ram_3d(tmp_path, ["*3D_GLCM*"])


def test_3d_gldm_ooc_matches_in_ram_invariant(tmp_path):
    """3D GLDM out-of-core (dependence matrix built over a streaming 3-plane window) must match
    the in-RAM path."""
    _ooc_vs_ram_3d(tmp_path, ["*3D_GLDM*"])


def test_3d_ngldm_ooc_matches_in_ram_invariant(tmp_path):
    """3D NGLDM out-of-core (3-plane window, interior scan) must match the in-RAM path."""
    _ooc_vs_ram_3d(tmp_path, ["*3D_NGLDM*"])


def test_3d_ngtdm_ooc_matches_in_ram_invariant(tmp_path):
    """3D NGTDM out-of-core (radius-window neighbourhood averages) must match the in-RAM path."""
    _ooc_vs_ram_3d(tmp_path, ["*3D_NGTDM*"])


def test_3d_glrlm_ooc_matches_in_ram_invariant(tmp_path):
    """3D GLRLM out-of-core (in-plane runs reuse gather_rl_zones on a per-plane depth-1 cube;
    cross-plane runs use a 2-plane carry) must match the in-RAM path."""
    _ooc_vs_ram_3d(tmp_path, ["*3D_GLRLM*"])


def test_3d_glszm_ooc_matches_in_ram_invariant(tmp_path):
    """3D GLSZM out-of-core (streaming 26-connectivity connected-component labeling via a
    growable union-find over a 2-plane window) must match the in-RAM path."""
    _ooc_vs_ram_3d(tmp_path, ["*3D_GLSZM*"])


def test_3d_gldzm_ooc_matches_in_ram_invariant(tmp_path):
    """3D GLDZM out-of-core (streaming 6-connectivity connected-component labeling with a
    min-distance-to-border metric per zone) must match the in-RAM path."""
    _ooc_vs_ram_3d(tmp_path, ["*3D_GLDZM*"])
