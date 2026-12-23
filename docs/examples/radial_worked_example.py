# Example for docs/source/Math/f_radial_distribution.rst: radial distribution features of the
# page's 47-pixel ROI. The page shows the lines between the "example" markers. The assertions below
# pin every value the page quotes, so the page cannot drift from the code.
import json
import math
import os
from pathlib import Path

# example-start
import numpy as np
from nyxus import Nyxus

mask = np.array([[0, 0, 1, 1, 1, 1, 0, 0, 0],
                 [0, 1, 1, 1, 1, 1, 1, 1, 0],
                 [1, 1, 1, 1, 1, 1, 1, 1, 0],
                 [1, 1, 1, 1, 1, 1, 1, 1, 1],
                 [1, 1, 1, 1, 1, 1, 1, 1, 1],
                 [0, 1, 1, 1, 1, 1, 1, 1, 0],
                 [0, 0, 1, 1, 1, 0, 0, 0, 0]], dtype=np.uint32)
img = np.array([[0, 0, 3, 4, 4, 3, 0, 0, 0],
                [0, 3, 5, 6, 6, 5, 3, 2, 0],
                [2, 4, 6, 8, 9, 7, 5, 3, 0],
                [3, 5, 7, 9, 9, 8, 6, 4, 2],
                [2, 4, 6, 8, 8, 7, 5, 3, 2],
                [0, 3, 4, 6, 6, 5, 4, 2, 0],
                [0, 0, 2, 3, 3, 0, 0, 0, 0]], dtype=np.uint32)

nyx = Nyxus(["FRAC_AT_D", "MEAN_FRAC", "RADIAL_CV"])
features = nyx.featurize(img, mask)
for code in ("FRAC_AT_D", "MEAN_FRAC", "RADIAL_CV"):
    print(code, features[[f"{code}_{k}" for k in range(8)]].to_numpy().round(4))
# example-end

CODES = ("FRAC_AT_D", "MEAN_FRAC", "RADIAL_CV")


def vec(table, code):
    return np.array([table[f"{code}_{k}"][0] for k in range(8)])


# Every value in the page's feature index, as recorded in docs/feature_extras.toml; the example of
# a multi-column code is its first column, ring 0
extras = json.loads(Path(os.environ["NYXUS_DOCS_EXTRAS"]).read_text(encoding="utf-8"))["radial"]
for code, facts in extras.items():
    got = features[f"{code}_0"][0]
    assert math.isclose(got, facts["example"], rel_tol=5e-4, abs_tol=1e-12), \
        f"{code}_0 = {got}, page says {facts['example']}"

# The 24 values of the worked-example table
quoted = {"FRAC_AT_D": [0.04018, 0.04018, 0.1429, 0.2009, 0.1161, 0.2812, 0.1786, 0],
          "MEAN_FRAC": [1.888, 1.888, 1.679, 1.349, 1.364, 0.8812, 0.5595, 0],
          "RADIAL_CV": [0, 0, 0.08839, 0.1545, 0.06281, 0.2079, 0.2041, 0]}
for code, values in quoted.items():
    for k, (got, want) in enumerate(zip(vec(features, code), values)):
        assert math.isclose(got, want, rel_tol=5e-4, abs_tol=1e-12), f"{code}_{k} = {got}, page says {want}"


def formulas(img, mask):
    """The page's formulas by exhaustive scans. Returns the three vectors, the centre (x, y), the
    distances to the edge and the ring and octant of every pixel, -1 where a pixel is in no ring."""
    m = np.pad(mask > 0, 1)
    inten = np.pad(img, 1).astype(float)
    ys, xs = np.nonzero(m)                         # row by row, so the first maximum is the tie rule's
    by, bx = np.nonzero(~m)
    e = np.sqrt(((xs[:, None] - bx) ** 2 + (ys[:, None] - by) ** 2).min(1))
    o = int(np.argmax(e))
    step = np.hypot(xs[:, None] - xs, ys[:, None] - ys)
    step[step > 1.5] = np.inf                      # steps to a neighbour only
    c = np.full(len(xs), np.inf)
    c[o] = 0
    while True:
        shorter = np.minimum(c, (c + step).min(1))
        if np.array_equal(shorter, c):
            break
        c = shorter
    ok = np.isfinite(c)
    rho = np.zeros(len(xs))
    rho[ok] = c[ok] / (c[ok] + e[ok] + 0.001)
    dx, dy = xs - xs[o], ys - ys[o]
    ring = np.where(ok, (8 * rho).astype(int), -1)
    octant = np.where(ok, (dy > 0) + 2 * (dx > 0) + 4 * (abs(dy) > abs(dx)), -1)
    v = inten[ys, xs]
    out = {code: np.zeros(8) for code in CODES}
    for k in range(8):
        r = ring == k
        if r.any():
            means = np.array([v[r & (octant == j)].mean() for j in range(8) if (r & (octant == j)).any()])
            out["FRAC_AT_D"][k] = v[r].sum() / v[ok].sum()
            out["MEAN_FRAC"][k] = out["FRAC_AT_D"][k] / (r.sum() / ok.sum())
            out["RADIAL_CV"][k] = means.std() / means.mean() if means.any() else 0
    maps = []
    for a in (e, ring, octant):
        t = np.full(m.shape, -1.0)
        t[ys, xs] = a
        maps.append(t[1:-1, 1:-1])
    return out, (int(xs[o]) - 1, int(ys[o]) - 1), maps[0], maps[1].astype(int), maps[2].astype(int)


# The formulas reproduce Nyxus on the worked example, with the centre and the maps the page prints
mine, centre, edge, ring, octant = formulas(img, mask)
for code in CODES:
    assert np.allclose(mine[code], vec(features, code), rtol=1e-12, atol=1e-12), code
assert centre == (3, 3) and img[3, 3] == 9 and img.sum() == 224
assert math.isclose(edge[3, 3], math.sqrt(13)) and (edge > 3.5).sum() == 1
assert math.isclose(edge[3, 4], math.sqrt(10)) and math.isclose(edge[3, 2], math.sqrt(8))
assert ring.tolist() == [[-1, -1, 6, 5, 6, 6, -1, -1, -1],
                         [-1, 5, 5, 3, 4, 5, 6, 6, -1],
                         [6, 5, 3, 2, 2, 4, 5, 6, -1],
                         [5, 3, 2, 0, 1, 3, 4, 5, 6],
                         [6, 5, 3, 2, 3, 4, 5, 6, 6],
                         [-1, 5, 5, 3, 5, 5, 6, 6, -1],
                         [-1, -1, 6, 5, 6, -1, -1, -1, -1]]
assert octant.tolist() == [[-1, -1, 4, 4, 6, 6, -1, -1, -1],
                           [-1, 0, 4, 4, 6, 2, 2, 2, -1],
                           [0, 0, 0, 4, 2, 2, 2, 2, -1],
                           [0, 0, 0, 0, 2, 2, 2, 2, 2],
                           [1, 1, 1, 5, 3, 3, 3, 3, 3],
                           [-1, 1, 5, 5, 7, 3, 3, 3, -1],
                           [-1, -1, 5, 5, 7, -1, -1, -1, -1]]
assert [int((ring == k).sum()) for k in range(8)] == [1, 1, 4, 7, 4, 15, 15, 0]
assert [int(img[ring == k].sum()) for k in range(8)] == [9, 9, 32, 45, 26, 63, 40, 0]
octant_means = [{0: 9}, {2: 9}, {0: 7, 2: 9, 4: 8, 5: 8}, {0: 5.5, 1: 6, 2: 8, 3: 8, 4: 6, 5: 6},
                {2: 6.5, 3: 7, 6: 6}, {0: 3.333, 1: 3.5, 2: 4.667, 3: 5, 4: 4.5, 5: 3.5, 7: 6},
                {0: 2, 1: 2, 2: 2.5, 3: 2.75, 4: 3, 5: 2, 6: 3.5, 7: 3}, {}]
for k, means in enumerate(octant_means):
    got = {j: img[(ring == k) & (octant == j)].mean() for j in range(8) if ((ring == k) & (octant == j)).any()}
    assert got.keys() == means.keys() and all(math.isclose(got[j], means[j], rel_tol=5e-4) for j in got), (k, got)
assert math.isclose(vec(features, "FRAC_AT_D").sum(), 1.0, rel_tol=1e-12)
assert math.isclose(vec(features, "RADIAL_CV")[2], math.sqrt(0.5) / 8, rel_tol=1e-12)

# A pixel of intensity 0 inside the mask counts as a pixel: the centre set to 0
zero = img.copy()
zero[3, 3] = 0
z = nyx.featurize(zero, mask)
for code in CODES:
    assert np.allclose(vec(z, code), formulas(zero, mask)[0][code], rtol=1e-12, atol=1e-12), code
assert z["FRAC_AT_D_0"][0] == 0 and math.isclose(z["FRAC_AT_D_1"][0], 9 / 215) and z["RADIAL_CV_0"][0] == 0

# A ROI of one intensity: MEAN_FRAC is 1 in every ring with pixels, RADIAL_CV is 0
flat = nyx.featurize(4 * mask, mask)
assert np.allclose(vec(flat, "MEAN_FRAC"), [1, 1, 1, 1, 1, 1, 1, 0], rtol=1e-12)
assert np.allclose(vec(flat, "RADIAL_CV"), 0, atol=1e-12)

# A ROI of 1 pixel is its own centre; a ROI of 2 pixels side by side has one in ring 0 and one in ring 3
for m, frac in ((np.array([[1]]), [1, 0, 0, 0, 0, 0, 0, 0]), (np.array([[1, 1]]), [0.5, 0, 0, 0.5, 0, 0, 0, 0])):
    tiny = nyx.featurize(np.pad(5 * m, 2).astype(np.uint32), np.pad(m, 2).astype(np.uint32))
    assert np.allclose(vec(tiny, "FRAC_AT_D"), frac, atol=1e-12)
    assert np.allclose(vec(tiny, "MEAN_FRAC"), np.array(frac) > 0, atol=1e-12)
    assert np.allclose(vec(tiny, "RADIAL_CV"), 0, atol=1e-12)

# A second fragment changes nothing
wide, wide_mask = np.pad(img, ((0, 0), (0, 4))), np.pad(mask, ((0, 0), (0, 4)))
wide[2:4, 11:13], wide_mask[2:4, 11:13] = 50, 1
two = nyx.featurize(wide, wide_mask)
for code in CODES:
    assert np.array_equal(vec(two, code), vec(features, code)), code

# File input. A tie for the centre: an array is read column by column, a file row by row, and the
# topmost of the two tied pixels is the centre for both
import tifffile


def from_files(intensity, roi, **kw):
    tifffile.imwrite("rd_int.tif", intensity.astype(np.uint32))
    tifffile.imwrite("rd_seg.tif", roi.astype(np.uint32))
    return Nyxus(list(CODES), **kw).featurize_files(
        [os.path.abspath("rd_int.tif")], [os.path.abspath("rd_seg.tif")], False)


tie = np.pad(np.array([[1, 1, 1, 0], [0, 1, 1, 1], [1, 1, 1, 0], [0, 1, 1, 0]], dtype=np.uint32), 2)
tie_img = (tie * (1 + np.arange(tie.size).reshape(tie.shape) % 9)).astype(np.uint32)
tie_want, tie_centre, tie_edge = formulas(tie_img, tie)[:3]
assert tie_centre == (4, 3) and np.isclose(tie_edge, math.sqrt(2)).sum() == 2
for t in (nyx.featurize(tie_img, tie), from_files(tie_img, tie), from_files(tie_img, tie, ram_limit=0)):
    for code in CODES:
        assert np.allclose(vec(t, code), tie_want[code], rtol=1e-12, atol=1e-12), code

# In memory and out of core (ram_limit=0) from files, at the image origin and moved 2 pixels right
# and 3 down: the worked example's values
at_origin = np.zeros((20, 20), np.uint32)
at_origin_mask = np.zeros((20, 20), np.uint32)
at_origin[:7, :9], at_origin_mask[:7, :9] = img, mask
moved = np.roll(at_origin, (3, 2), axis=(0, 1)), np.roll(at_origin_mask, (3, 2), axis=(0, 1))
for pair in ((at_origin, at_origin_mask), moved):
    for t in (from_files(*pair), from_files(*pair, ram_limit=0)):
        for code in CODES:
            assert np.array_equal(vec(t, code), vec(features, code)), code

# Whole-slide mode: the ROI is the image and the background begins outside it
for h, w in ((20, 20), (18, 24)):
    slide = 1 + np.arange(h * w, dtype=np.uint32).reshape(h, w) % 13
    tifffile.imwrite("rd_whole.tif", slide)
    t = Nyxus(list(CODES)).featurize_files([os.path.abspath("rd_whole.tif")],
                                           [os.path.abspath("rd_whole.tif")], True)
    want, whole_centre = formulas(slide, np.ones((h, w)))[:2]
    assert whole_centre == ((9, 9) if h == 20 else (8, 8))
    for code in CODES:
        assert np.allclose(vec(t, code), want[code], rtol=1e-12, atol=1e-12), (h, w, code)
