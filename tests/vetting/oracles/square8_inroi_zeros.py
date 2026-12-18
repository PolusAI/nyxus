"""bench_square8_inroi_zeros and bench_square8_inroi_zeros_holed, the 2D fixtures of roi_zeros_as_data.

An 8x8 ROI in a 10x10 frame at levels 0..7 in which 8 pixels inside the mask have intensity 0; the
holed variant also leaves three pixels of nonzero intensity out of the mask. tests/test_main_nyxus.h
builds both for the C++ tests (`make_2d_square8_inroi_zeros_phantom`). This module reads the level
table and the hole list from that header, so the arrays the oracles are run on are the ones Nyxus is
run on and live in one place. gen_texture_roi_zeros_pyradiomics.py and gen_texture_roi_zeros_mirp.py
load them from here.

numpy is the only dependency.
"""
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
MAIN_H = os.path.join(TESTS, "test_main_nyxus.h")

SIDE, LO, N = 10, 1, 8


def _literal(text, name):
    """-> the integers of the C array `name` in `text`."""
    body = text.split(name, 1)[1].split("=", 1)[1].split(";", 1)[0]
    return [int(v) for v in re.findall(r"-?\d+", body)]


def square8_inroi_zeros(holed):
    """-> (intensity, mask) as tests/test_main_nyxus.h builds them, (row, column) indexed."""
    text = re.sub(r"//[^\n]*", "", open(MAIN_H, encoding="utf-8").read())
    if "make_2d_square8_inroi_zeros_phantom" not in text:
        raise RuntimeError("no make_2d_square8_inroi_zeros_phantom in test_main_nyxus.h")
    levels = _literal(text, "square8_inroi_zeros_levels[8][8]")
    holes = _literal(text, "square8_inroi_zeros_holes[3][2]")
    if len(levels) != N * N or len(holes) != 6:
        raise RuntimeError(f"unexpected fixture tables: {len(levels)} levels, {len(holes)} hole coordinates")

    img = np.zeros((SIDE, SIDE), np.float64)
    msk = np.zeros((SIDE, SIDE), np.int32)
    img[LO:LO + N, LO:LO + N] = np.array(levels, np.float64).reshape(N, N)
    msk[LO:LO + N, LO:LO + N] = 1
    if holed:
        for r, c in zip(holes[0::2], holes[1::2]):
            msk[LO + r, LO + c] = 0
    return img, msk


if __name__ == "__main__":
    for holed in (False, True):
        img, msk = square8_inroi_zeros(holed)
        roi = img[msk > 0]
        print(f"holed={holed}: {int(msk.sum())} ROI pixels, {int((roi == 0).sum())} of intensity 0, "
              f"levels {sorted(set(int(v) for v in roi))}")
