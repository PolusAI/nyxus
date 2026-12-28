# Example for docs/source/Math/f_glrlm.rst: GLRLM features of the page's 5x5 worked example.
# The page shows the lines between the "example" markers. The assertions below pin every value the
# page quotes, in IBSI mode and with the default settings, so the page cannot drift from the code.
import json
import math
import os
from pathlib import Path

# example-start
import numpy as np
from nyxus import Nyxus

img = np.array([[5, 2, 5, 4, 4],
                [3, 3, 3, 1, 3],
                [2, 1, 1, 1, 3],
                [4, 2, 2, 2, 3],
                [3, 5, 3, 3, 2]], dtype=np.uint32)
mask = np.ones_like(img)

nyx = Nyxus(["*ALL_GLRLM*"], ibsi=True)
features = nyx.featurize(img, mask)
print(features[["GLRLM_SRE_0", "GLRLM_LRE_0", "GLRLM_RP_0", "GLRLM_SRE_AVE"]])
# example-end

# Every 0-degree value in the page's feature index (IBSI mode), as recorded in docs/feature_extras.toml
extras = json.loads(Path(os.environ["NYXUS_DOCS_EXTRAS"]).read_text(encoding="utf-8"))["glrlm"]
for code, facts in extras.items():
    got = features[f"{code}_0"][0]
    assert math.isclose(got, facts["example"], rel_tol=5e-4), f"{code}_0 = {got}, page says {facts['example']}"

# Values the page quotes for the default settings (64-level binning)
default = Nyxus(["*ALL_GLRLM*"]).featurize(img, mask)
quoted = {"SRE": 0.7549, "RP": 0.68, "GLV": 249.44, "HGLRE": 1756.7, "LGLRE": 0.001363}
for name, expected in quoted.items():
    got = default[f"GLRLM_{name}_0"][0]
    assert math.isclose(got, expected, rel_tol=5e-4), f"default GLRLM_{name}_0 = {got}, page says {expected}"

# Values the page quotes for a mask that leaves three pixels of the bounding box out of the ROI
holes = np.ones_like(img)
holes[0, 0] = holes[0, 1] = holes[4, 4] = 0
masked_default = Nyxus(["*ALL_GLRLM*"]).featurize(img, holes)
masked_ibsi = Nyxus(["*ALL_GLRLM*"], ibsi=True).featurize(img, holes)
quoted = [(masked_default, "RP", 0.6364), (masked_default, "LGLRE", 0.001426),
          (masked_ibsi, "RP", 0.6364)]
for table, name, expected in quoted:
    got = table[f"GLRLM_{name}_0"][0]
    assert math.isclose(got, expected, rel_tol=5e-4), f"masked GLRLM_{name}_0 = {got}, page says {expected}"

# The same values by hand: 0-degree runs of the binned ROI pixels only
binned = np.minimum(np.floor(64 * img.astype(int) / 5 + 1), 64).astype(int)
runs = []
for r in range(5):
    c = 0
    while c < 5:
        if not holes[r, c]:
            c += 1
            continue
        length = 1
        while c + length < 5 and holes[r, c + length] and binned[r, c + length] == binned[r, c]:
            length += 1
        runs.append(binned[r, c])
        c += length
assert math.isclose(len(runs) / 22, 0.6364, rel_tol=5e-4), "excluded run percentage"
assert math.isclose(sum(1 / g**2 for g in runs) / len(runs), 0.001426, rel_tol=5e-4), "excluded LGLRE"

# Run entropy: the approximate logarithm against an exact one on the page's matrix P
P = np.array([[1, 0, 1], [3, 0, 1], [4, 1, 1], [1, 1, 0], [3, 0, 0]], dtype=float)
p = P[P > 0] / P.sum()
exact = float(-(p * np.log2(p)).sum())
assert math.isclose(exact, 3.0575, rel_tol=5e-5), f"exact run entropy = {exact}, page says 3.0575"
assert math.isclose(features["GLRLM_RE_0"][0], 3.0582, rel_tol=5e-5), "GLRLM_RE_0 differs from the page"


def glrlm(image, **kw):
    image = np.asarray(image, dtype=np.uint32)
    return Nyxus(["*ALL_GLRLM*"], **kw).featurize(image, np.ones_like(image))


# Constant ROI: one grey level, 64 (default), 1 (PyRadiomics-style) or 7 (no binning); a ROI of
# intensity 0 alone gives the missing-value substitute
for kw, level in (({}, 64), ({"coarse_gray_depth": -8}, 1), ({"ibsi": True}, 7)):
    f = glrlm(np.full((4, 4), 7), **kw)
    for name, expected in {"SRE": 0.2302, "LRE": 11.14, "HGLRE": level**2}.items():
        assert math.isclose(f[f"GLRLM_{name}_AVE"][0], expected, rel_tol=5e-4), f"constant ROI {kw} {name}"
    f = glrlm(np.zeros((4, 4)), **kw)
    assert all(f[c][0] == 0 for c in f.columns if c.startswith("GLRLM_")), f"ROI of zeros {kw}"

# Run entropy over the four directions: rows for 0, down-right for 45, columns for 90, down-left for 135
def exact_run_entropy(dy, dx):
    seen, runs = np.zeros(img.shape, bool), []
    for r in range(5):
        for c in range(5):
            if seen[r, c]:
                continue
            length, rr, cc = 0, r, c
            while 0 <= rr < 5 and 0 <= cc < 5 and img[rr, cc] == img[r, c] and not seen[rr, cc]:
                seen[rr, cc] = True
                length, rr, cc = length + 1, rr + dy, cc + dx
            runs.append((img[r, c], length))
    _, counts = np.unique(np.array(runs), axis=0, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())

rel = [abs(features[f"GLRLM_RE_{a}"][0] / exact_run_entropy(dy, dx) - 1)
       for a, (dy, dx) in zip((0, 45, 90, 135), ((0, 1), (1, 1), (1, 0), (1, -1)))]
assert 2e-4 <= min(rel) and max(rel) <= 1.2e-3, f"run entropy relative differences {rel}"

# A ROI one pixel tall, row 2 of the page (3 3 3 1 3): 45, 90 and 135 degrees hold runs of length 1
# only and enter the average. The page quotes PyRadiomics' values, measured offline with PyRadiomics
# 3.0.1 (binWidth=1, minimumROIDimensions=1); they equal the 0-degree values checked here, because
# PyRadiomics drops the other three directions. PyRadiomics is not a dependency of this script.
row = np.zeros_like(img)
row[1, :] = 1
thin = Nyxus(["*ALL_GLRLM*"], ibsi=True).featurize(img, row)
for name, ave, along in (("SRE", 0.9259, 0.7037), ("RV", 0.2222, 0.8889)):
    assert math.isclose(thin[f"GLRLM_{name}_AVE"][0], ave, rel_tol=5e-4), f"one-row GLRLM_{name}_AVE"
    assert math.isclose(thin[f"GLRLM_{name}_0"][0], along, rel_tol=5e-4), f"one-row GLRLM_{name}_0"
    for a in (45, 90, 135):
        assert math.isclose(thin[f"GLRLM_{name}_{a}"][0], 1.0 if name == "SRE" else 0.0, abs_tol=1e-12), \
            f"one-row GLRLM_{name}_{a}"
