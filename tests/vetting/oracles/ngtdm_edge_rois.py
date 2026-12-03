"""The NGTDM edge ROIs (bench_ngtdm2d_edge_rois, bench_ngtdm3d_edge_rois), read out of the C++ test
fixtures.

Each ROI is drawn there as rows of characters: '.' is outside the ROI, a digit is the intensity. The
2D ROIs are `ngtdm_2d_edge_roi_<name>` in tests/test_2d_ngtdm_common.h, the 3D volumes
`ngtdm_3d_edge_roi_<name>` (a list of planes, z = 0 first) in tests/test_3d_ngtdm_common.h. Every
generator that runs on them reads them from here rather than embedding a copy, so the C++ tests and
the reference tools are fed the same pixels. numpy is the only dependency, so this imports cleanly in
each tool's own environment.
"""
import re
from pathlib import Path

import numpy as np

TESTS = Path(__file__).resolve().parents[2]
COMMON_2D = TESTS / "test_2d_ngtdm_common.h"
COMMON_3D = TESTS / "test_3d_ngtdm_common.h"


def _body(text, name, path):
    m = re.search(rf"\b{name}\s*=\s*\{{(.*?)\}};", text, re.S)
    if m is None:
        raise LookupError("%s not found in %s" % (name, path))
    return re.sub(r"//[^\n]*", "", m.group(1))


def _to_arrays(planes, offset):
    d = len(planes)
    h = max(len(p) for p in planes)
    w = max(len(r) for p in planes for r in p)
    image = np.zeros((d, h, w), np.int64)
    mask = np.zeros((d, h, w), np.int64)
    for z, plane in enumerate(planes):
        for y, row in enumerate(plane):
            for x, c in enumerate(row):
                if c != ".":
                    image[z, y, x] = int(c) + offset
                    mask[z, y, x] = 1
    return image, mask


def roi_2d(name, offset=0):
    """-> (image, mask), each (1, h, w): ROI ngtdm_2d_edge_roi_<name>, intensities raised by offset."""
    text = COMMON_2D.read_text(encoding="utf-8", errors="replace")
    rows = re.findall(r'"([^"]*)"', _body(text, "ngtdm_2d_edge_roi_" + name, COMMON_2D))
    return _to_arrays([rows], offset)


def roi_3d(name, offset=0):
    """-> (image, mask), each (d, h, w): volume ngtdm_3d_edge_roi_<name>, intensities raised by offset."""
    text = COMMON_3D.read_text(encoding="utf-8", errors="replace")
    body = _body(text, "ngtdm_3d_edge_roi_" + name, COMMON_3D)
    planes = [re.findall(r'"([^"]*)"', p) for p in re.findall(r"\{([^{}]*)\}", body)]
    return _to_arrays(planes, offset)


def level_span(image, mask):
    """The number of integer levels from the ROI's lowest to its highest, at least 2 (MIRP's minimum
    bin count): fixed_bin_number with this many bins puts every level in its own bin, numbered from
    1 at the lowest."""
    levels = image[mask > 0]
    return max(2, int(levels.max() - levels.min() + 1))


if __name__ == "__main__":
    for nm in ("shape_isolated", "shape", "constant", "single_active_level", "equal_weighted_levels",
               "no_neighbours"):
        im, mk = roi_2d(nm)
        print("2D", nm, im.shape, int(mk.sum()), sorted(set(im[mk > 0].tolist())))
    for nm in ("shape", "constant", "single_active_level", "equal_weighted_levels"):
        im, mk = roi_3d(nm)
        print("3D", nm, im.shape, int(mk.sum()), sorted(set(im[mk > 0].tolist())))
