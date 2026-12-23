# Example for docs/source/Math/f_image_quality.rst: image quality features of the page's 5x5 worked
# example, read from a file in whole-image mode. The page shows the lines between the "example"
# markers. The assertions below pin every value the page quotes, so the page cannot drift from the
# code.
import json
import math
import os
from pathlib import Path

# example-start
import tempfile

import numpy as np
import tifffile
from nyxus import ImageQuality

img = np.array([[5, 2, 5, 4, 4],
                [3, 3, 3, 1, 3],
                [2, 1, 1, 1, 3],
                [4, 2, 2, 2, 3],
                [3, 5, 3, 3, 2]], dtype=np.uint16)
folder = tempfile.mkdtemp()
tifffile.imwrite(os.path.join(folder, "example.tif"), img)

# Whole-image mode: the intensity directory doubles as the label directory
imq = ImageQuality(["*ALL_IMQ*"])
features = imq.featurize_directory(folder, folder)
print(features[["FOCUS_SCORE", "LOCAL_FOCUS_SCORE", "MAX_SATURATION", "MIN_SATURATION", "SHARPNESS"]])
# example-end

# Every value in the page's feature index, as recorded in docs/feature_extras.toml
extras = json.loads(Path(os.environ["NYXUS_DOCS_EXTRAS"]).read_text(encoding="utf-8"))["image_quality"]
for code, facts in extras.items():
    got = features[code][0]
    assert math.isclose(got, facts["example"], rel_tol=5e-4, abs_tol=1e-12), \
        f"{code} = {got}, page says {facts['example']}"


def check(table, quoted, label, row=0):
    for name, expected in quoted.items():
        got = table[name].iloc[row]
        assert math.isclose(got, expected, rel_tol=5e-4, abs_tol=1e-12), \
            f"{label} {name} = {got}, page says {expected}"


def whole_image(images):
    """ImageQuality in whole-image mode on {name: array}; returns {name: row}."""
    d = tempfile.mkdtemp()
    for name, a in images.items():
        tifffile.imwrite(os.path.join(d, name + ".tif"), a)
    table = ImageQuality(["*ALL_IMQ*"]).featurize_directory(d, d)
    return {os.path.basename(p.replace("\\", "/"))[:-4]: table.iloc[[k]]
            for k, p in enumerate(table["intensity_image"])}


# The saturations count the image's own 25 pixels
check(features, {"MAX_SATURATION": 3 / 25, "MIN_SATURATION": 4 / 25}, "whole image")

# Whole-image mode scores the image plus a row and a column of 0
# pins known defect https://github.com/PolusAI/nyxus/issues/493
# LOCAL_FOCUS_SCORE: the four 3x3 tiles of the 6x6 image matrix, each filtered with 0 outside it
matrix = np.zeros((6, 6))
matrix[:5, :5] = img


def laplacian_var(t):
    p = np.pad(t, 1)
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * t
    return lap.var()


tiles = [laplacian_var(matrix[r:r + 3, c:c + 3]) for r in (0, 3) for c in (0, 3)]
for got, expected in zip(tiles, (42.32, 32.89, 35.06, 16.77)):
    assert math.isclose(got, expected, rel_tol=5e-4), f"tile score {got}, page says {expected}"
check(features, {"LOCAL_FOCUS_SCORE": sum(tiles) / 4, "FOCUS_SCORE": laplacian_var(matrix)}, "tiles")


# SHARPNESS, step by step as the page lists it: the sharp and the edge pixels of each axis
def sharp_and_edge(a):
    """The number of sharp and of edge pixels of `a` along its columns."""
    p = np.pad(a, 1, mode="edge")
    h, w = a.shape
    b = np.median([p[r:r + h, c:c + w] for r in range(3) for c in range(3)], axis=0)
    i, b = np.pad(a, ((2, 2), (0, 0))), np.pad(b, ((2, 2), (0, 0)))
    g = (i[3:-1] - i[1:-3]) / 2
    edge = np.abs(g) / (g.max() + 1e-8) > 1e-4
    d = np.abs(b[4:] - 2 * b[2:-2] + b[:-4])
    contrast = edge * np.abs(b[2:-2] - b[1:-3])
    sharp = 0
    for r in range(2, h - 2):
        num, den = d[r - 2:r + 2].sum(axis=0), contrast[r - 2:r + 2].sum(axis=0)
        sharp += int((edge[r] & (den > 0) & (num >= 2 * den)).sum())
    return sharp, int(edge.sum())


columns, rows = sharp_and_edge(matrix), sharp_and_edge(matrix.T)
assert (columns, rows) == ((7, 29), (7, 24)), (columns, rows)
check(features, {"SHARPNESS": math.hypot(columns[0] / columns[1], rows[0] / rows[1])}, "sharpness steps")

# The same 5x5 image as an array, or with a mask of ones: no extra row and column
array = ImageQuality(["*ALL_IMQ*"]).featurize(img.astype(np.uint32), np.ones((5, 5), dtype=np.uint32))
check(array, {"FOCUS_SCORE": 30.12, "LOCAL_FOCUS_SCORE": 22.69, "POWER_SPECTRUM_SLOPE": 0.0,
              "MAX_SATURATION": 0.12, "MIN_SATURATION": 0.16, "SHARPNESS": 0.2296}, "array")
seg = tempfile.mkdtemp()
os.makedirs(os.path.join(seg, "int"))
os.makedirs(os.path.join(seg, "seg"))
tifffile.imwrite(os.path.join(seg, "int", "example.tif"), img)
tifffile.imwrite(os.path.join(seg, "seg", "example.tif"), np.ones_like(img))
check(ImageQuality(["*ALL_IMQ*"]).featurize_directory(os.path.join(seg, "int"), os.path.join(seg, "seg")),
      {"FOCUS_SCORE": 30.12, "MAX_SATURATION": 0.12, "MIN_SATURATION": 0.16}, "mask of ones")

# A mask narrower than its bounding box: the saturations count its 10 pixels, not the 12 of the 4x3 box
plus = np.zeros((5, 5), dtype=np.uint16)
plus[1:4, 1:4] = 1
plus[0, 2] = 1
tifffile.imwrite(os.path.join(seg, "seg", "example.tif"), plus)
check(ImageQuality(["*ALL_IMQ*"]).featurize_directory(os.path.join(seg, "int"), os.path.join(seg, "seg")),
      {"MIN_SATURATION": 4 / 10, "MAX_SATURATION": 1 / 10, "FOCUS_SCORE": 41.02}, "plus mask")


# A 128x128 disk blurred step by step
def blur(a, sigma):
    """Separable Gaussian blur, kernel truncated at 4 sigma, edges mirrored."""
    if sigma == 0:
        return a.astype(np.float64)
    r = int(4 * sigma + 0.5)
    x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * sigma * sigma))
    k /= k.sum()
    a = np.pad(a.astype(np.float64), r, mode="symmetric")
    a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, a)


yy, xx = np.mgrid[:128, :128]
disk = np.where((yy - 63.5) ** 2 + (xx - 63.5) ** 2 < 40 ** 2, 255, 0)
sigmas = (0, 1, 2, 4)
series = whole_image({f"s{s}": np.round(blur(disk, s)).astype(np.uint16) for s in sigmas})
quoted = {"FOCUS_SCORE": (3970.0, 124.0, 17.04, 2.828),
          "POWER_SPECTRUM_SLOPE": (-2.362, -2.598, -3.257, -4.341),
          "SHARPNESS": (1.414, 0.8110, 0.5760, 0.2746)}
for code, values in quoted.items():
    for s, v in zip(sigmas, values):
        check(series[f"s{s}"], {code: v}, f"disk sigma={s}")
check(series["s1"], {"LOCAL_FOCUS_SCORE": 1404.0}, "disk sigma=1")

# The same disk at grey level 30: SHARPNESS rises with blur once the edge is a staircase of single levels
dim = np.where(disk > 0, 30, 0)
for s, v in ((4, 0.2627), (8, 0.3722), (16, 0.5188)):
    check(ImageQuality(["*ALL_IMQ*"]).featurize(np.round(blur(dim, s)).astype(np.uint32), np.ones((128, 128), np.uint32)),
          {"SHARPNESS": v}, f"dim disk sigma={s}")

# The blur series with no extra row and column (a mask of ones): the slope is not -2.362 and -4.341
ones = np.ones((128, 128), dtype=np.uint32)
check(ImageQuality(["*ALL_IMQ*"]).featurize(disk.astype(np.uint32), ones),
      {"POWER_SPECTRUM_SLOPE": -2.394}, "disk mask of ones")
check(ImageQuality(["*ALL_IMQ*"]).featurize(np.round(blur(disk, 4)).astype(np.uint32), ones),
      {"POWER_SPECTRUM_SLOPE": -6.400}, "sigma=4 mask of ones")

# White noise: 70 x 45 pseudo-random 16-bit grey levels, the ROI of the CellProfiler test
s, noise = 12345, np.zeros((45, 70), dtype=np.uint32)
for y in range(45):
    for x in range(70):
        s = (s * 1103515245 + 12345) % (1 << 31)
        noise[y, x] = (s >> 15) % 65536
check(ImageQuality(["*ALL_IMQ*"]).featurize(noise, np.ones_like(noise)),
      {"POWER_SPECTRUM_SLOPE": 1.087, "SHARPNESS": 0.9104}, "white noise")

# The same generator on a 48 x 40 box under an inscribed ellipse: the corners take the ROI's mean
s, box = 12345, np.zeros((40, 48), dtype=np.uint32)
for y in range(40):
    for x in range(48):
        s = (s * 1103515245 + 12345) % (1 << 31)
        box[y, x] = (s >> 15) % 65536
yy, xx = np.mgrid[:40, :48]
ellipse = ((2 * xx - 47) ** 2 * 40 ** 2 + (2 * yy - 39) ** 2 * 48 ** 2 <= 48 ** 2 * 40 ** 2).astype(np.uint32)
check(ImageQuality(["*ALL_IMQ*"]).featurize(box * ellipse, ellipse),
      {"POWER_SPECTRUM_SLOPE": 1.164}, "ellipse mask")

# A 40 x 40 checkerboard: all its power is at the highest frequency, none on the fitted radii
checker = (np.indices((40, 40)).sum(0) % 2 * 100).astype(np.uint32)
check(ImageQuality(["*ALL_IMQ*"]).featurize(checker, np.ones_like(checker)),
      {"POWER_SPECTRUM_SLOPE": 0.0}, "checkerboard")

# A constant image (as an array, so without the extra row and column)
const = np.full((30, 30), 7, dtype=np.uint32)
check(ImageQuality(["*ALL_IMQ*"]).featurize(const, np.ones_like(const)),
      {"FOCUS_SCORE": 6.098, "LOCAL_FOCUS_SCORE": 11.32, "POWER_SPECTRUM_SLOPE": 0.0,
       "MAX_SATURATION": 1.0, "MIN_SATURATION": 1.0, "SHARPNESS": 0.0}, "constant")

# A 30 x 24 paraboloid: many of its pixels are exactly at the threshold of step 4
yy, xx = np.mgrid[:24, :30]
paraboloid = ((xx * xx + yy * yy) // 8).astype(np.uint32)
check(ImageQuality(["*ALL_IMQ*"]).featurize(paraboloid, np.ones_like(paraboloid)), {"SHARPNESS": 0.1544}, "paraboloid")

# SHARPNESS does not depend on the contrast, and needs a side of 5 pixels
check(ImageQuality(["*ALL_IMQ*"]).featurize(noise * 100, np.ones_like(noise)), {"SHARPNESS": 0.9104}, "white noise x 100")
small = noise[:4, :4]
check(ImageQuality(["*ALL_IMQ*"]).featurize(small, np.ones_like(small)), {"SHARPNESS": 0.0}, "4x4")
assert ImageQuality(["*ALL_IMQ*"]).featurize(noise[:4], np.ones_like(noise[:4]))["SHARPNESS"][0] > 0, "4x70"

# Too small: LOCAL_FOCUS_SCORE needs both sides >= 2, POWER_SPECTRUM_SLOPE the shorter side >= 32
row = np.array([[3, 7, 1]], dtype=np.uint32)
check(ImageQuality(["*ALL_IMQ*"]).featurize(row, np.ones_like(row)),
      {"FOCUS_SCORE": 128.2, "LOCAL_FOCUS_SCORE": 0.0}, "1x3")
g = np.random.default_rng(1).integers(0, 50, (32, 40)).astype(np.uint32)
assert ImageQuality(["*ALL_IMQ*"]).featurize(g, np.ones_like(g))["POWER_SPECTRUM_SLOPE"][0] != 0, "32x40"
check(ImageQuality(["*ALL_IMQ*"]).featurize(g[:31], np.ones_like(g[:31])), {"POWER_SPECTRUM_SLOPE": 0.0}, "31x40")

# Whole-image mode names the image by the path it was found under, relative if the directory is
here = os.getcwd()
os.chdir(folder)
try:
    name = ImageQuality(["*ALL_IMQ*"]).featurize_directory(".", ".")["intensity_image"][0]
finally:
    os.chdir(here)
assert not os.path.isabs(name) and name.replace("\\", "/").endswith("example.tif"), name
