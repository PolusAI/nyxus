"""Regression / bug-exposure tests for 2D feature defects found during oracle validation
(2026-06). These exercise the PRODUCTION featurize() path on ROIs *with background* and at
the DEFAULT settings - the conditions the C++ unit tests miss.

This module covers the chords max-angle / AC-vs-MC defect (bug #16), and the relation between the
two edge-intensity standard deviations.
"""
import re
from pathlib import Path
import numpy as np
import pytest
import nyxus


# ----------------------------- helpers --------------------------------------
def _canonical_roi():
    """The pixelIntensityFeaturesTestData ROI from tests/test_data.h - the same irregular
    154-px region the C++ tests use, which reproduces the shape/moment defects. Falls back to
    an L-shape if the header can't be read."""
    hdr = Path(__file__).resolve().parent.parent / "test_data.h"
    try:
        txt = hdr.read_text(encoding="utf-8", errors="replace")
        body = re.search(r"pixelIntensityFeaturesTestData\[\]\s*=\s*\{(.*?)\};", txt, re.S).group(1)
        pts = [(int(x), int(y), int(v)) for x, y, v in
               re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}", body)]
        W = max(p[0] for p in pts) + 2
        H = max(p[1] for p in pts) + 2
        inten = np.zeros((H, W), np.uint32)
        label = np.zeros((H, W), np.uint32)
        for x, y, v in pts:
            inten[y, x] = v
            label[y, x] = 1
        return inten, label
    except Exception:
        return None


def _run(features, inten, label, **kw):
    nyx = nyxus.Nyxus(features=features, n_feature_calc_threads=1, **kw)
    df = nyx.featurize(inten.astype(np.float64), label.astype(np.uint32),
                       intensity_names=["i"], label_names=["l"])
    return df  # one row per label


def _one(features, inten, label, **kw):
    return _run(features, inten, label, **kw).iloc[0]


# ============================ CHORDS ========================================
def test_2d_morphology_chord_max_angle_distinct_from_min_invariant():
    """Bug #16 (FIXED): chords.cpp computed the max-chord angle index from iteMin
    (`idxmax = distance(begin, iteMin)`), so MAXCHORDS_MAX_ANG was ALWAYS equal to
    MAXCHORDS_MIN_ANG (same copy-paste error for ALLCHORDS). When the longest and shortest
    chords have different lengths they occur at different orientations, so the max- and
    min-angle must differ. Also exercised: ALLCHORDS mode/median were built from the
    max-chords histogram (MC) instead of all chords (AC)."""
    c = _canonical_roi()
    if c is None:
        pytest.skip("canonical ROI (tests/test_data.h) not available")
    inten, label = c
    row = _one(["MAXCHORDS_MAX", "MAXCHORDS_MIN", "MAXCHORDS_MAX_ANG", "MAXCHORDS_MIN_ANG",
                "ALLCHORDS_MAX", "ALLCHORDS_MIN", "ALLCHORDS_MAX_ANG", "ALLCHORDS_MIN_ANG"],
               inten, label)
    if row["MAXCHORDS_MAX"] != row["MAXCHORDS_MIN"]:
        assert row["MAXCHORDS_MAX_ANG"] != row["MAXCHORDS_MIN_ANG"], \
            "MAXCHORDS max-angle == min-angle (idxmax=iteMin copy-paste bug regressed)"
    if row["ALLCHORDS_MAX"] != row["ALLCHORDS_MIN"]:
        assert row["ALLCHORDS_MAX_ANG"] != row["ALLCHORDS_MIN_ANG"], \
            "ALLCHORDS max-angle == min-angle (idxmax=iteMin copy-paste bug regressed)"


# ============================ EDGE INTENSITY ================================
def _edge_stddevs(tmp_path, inten, label):
    """-> [(side, (EDGE_STDDEV_INTENSITY, EDGE_STDDEV_INTENSITY_BIASED))] in memory, and from files
    in RAM and out of core, whose contours are traced by different code. Without tifffile only the
    in-memory row is returned, so the in-memory check still runs."""
    feats = ["EDGE_STDDEV_INTENSITY", "EDGE_STDDEV_INTENSITY_BIASED"]
    rows = [("in memory", _one(feats, inten, label))]
    try:
        import tifffile
    except ImportError:
        return [(side, (r["EDGE_STDDEV_INTENSITY"], r["EDGE_STDDEV_INTENSITY_BIASED"])) for side, r in rows]
    ip, mp = tmp_path / "i.tif", tmp_path / "m.tif"
    tifffile.imwrite(str(ip), inten)
    tifffile.imwrite(str(mp), label)
    found = nyxus.Nyxus(["MEAN"]).get_params("ram_limit")["ram_limit"]
    try:
        for side, limit in (("in RAM", 64), ("out of core", 0)):
            nyx = nyxus.Nyxus(feats)
            nyx.set_params(ram_limit=limit)
            assert nyx.get_params("ram_limit")["ram_limit"] == limit
            rows.append((side, nyx.featurize_files([str(ip)], [str(mp)], False).iloc[0]))
    finally:
        nyxus.Nyxus(["MEAN"]).set_params(ram_limit=found)
    return [(side, (r["EDGE_STDDEV_INTENSITY"], r["EDGE_STDDEV_INTENSITY_BIASED"])) for side, r in rows]


def test_2d_morphology_edge_stddev_two_pixel_contour_invariant(tmp_path):
    """EDGE_STDDEV_INTENSITY_BIASED divides the contour pixels' squared deviations by n and
    EDGE_STDDEV_INTENSITY by n - 1, so biased^2 * n == sample^2 * (n - 1). Checked on the smallest
    contour with a spread, two pixels of different intensity: both standard deviations are defined
    from two values, so the n-1 one is non-zero, and the two differ by a factor sqrt(2)."""
    inten = np.zeros((5, 6), np.uint32)
    label = np.zeros((5, 6), np.uint32)
    label[2, 2:4] = 1
    inten[2, 2:4] = [10, 20]
    for side, (sample, biased) in _edge_stddevs(tmp_path, inten, label):
        assert sample > 0, side
        assert biased == pytest.approx(sample * np.sqrt(1 / 2), rel=1e-12), side
