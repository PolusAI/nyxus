"""OFFLINE golden generator for tests/test_3d_glcm_mirp.h (SPEC 6.4).

    conda create -n nyxus_mirp -c conda-forge python=3.11 mirp
    python tests/vetting/oracles/gen_glcm3d_mirp.py

Runs MIRP's 3D GLCM on bench_plane9x8_thin, the one-plane ROI test_3d_glcm_mirp.h holds as a literal
array (read from the header, so the array lives in one place), and on its three-plane control: the
plane, the plane with every level moved one up (6 wrapping to 1), and the plane again, so every one of
the 13 directions has pairs and none pairs only equal levels. (On three identical planes the z direction
pairs only equal levels; MIRP then leaves that direction out of inverse variance, where the definition,
PyRadiomics and Nyxus give it 0.) Prints the two golden tables to paste into the header and re-verifies every
golden already pinned there. CI never invokes it: the reference tool is not a runtime dependency.

Recipe glcm3d.mirp_ibsi_3d_average: by_slice=False, base_discretisation_method="none",
glcm_distance=1, glcm_spatial_method="3d_average". On the Nyxus side that is IBSI=true (the image's
own grey levels, a symmetric matrix), GLCM_OFFSET=1.

`3d_average` computes every feature per direction and averages them, the aggregation the Nyxus _AVE
codes implement. On one plane the nine directions that leave it have no voxel pairs; MIRP leaves them
out of the average (IBSI does too, and PyRadiomics drops them as empty angles), which is what the
one-plane table checks.
"""
import logging
import os
import re
import sys
from importlib import metadata

import numpy as np
import mirp

# MIRP narrates its progress at INFO into the same stream as the golden table
logging.disable(logging.INFO)

HERE = os.path.dirname(os.path.abspath(__file__))
HEADER = os.path.join(HERE, "..", "..", "test_3d_glcm_mirp.h")
SUFFIX = "_d1_3d_avg"   # distance 1, features averaged over the 13 directions

# MIRP feature column -> the Nyxus 3D _AVE codes that quantity covers
MIRP_TO_NYXUS = {
    "cm_auto_corr":           ["3GLCM_ACOR_AVE"],
    "cm_clust_prom":          ["3GLCM_CLUPROM_AVE"],
    "cm_clust_shade":         ["3GLCM_CLUSHADE_AVE"],
    "cm_clust_tend":          ["3GLCM_CLUTEND_AVE"],
    "cm_contrast":            ["3GLCM_CONTRAST_AVE"],
    "cm_corr":                ["3GLCM_CORRELATION_AVE"],
    "cm_diff_avg":            ["3GLCM_DIFAVE_AVE"],
    "cm_diff_entr":           ["3GLCM_DIFENTRO_AVE"],
    "cm_diff_var":            ["3GLCM_DIFVAR_AVE"],
    "cm_dissimilarity":       ["3GLCM_DIS_AVE"],
    "cm_energy":              ["3GLCM_ASM_AVE", "3GLCM_ENERGY_AVE"],
    "cm_info_corr1":          ["3GLCM_INFOMEAS1_AVE"],
    "cm_info_corr2":          ["3GLCM_INFOMEAS2_AVE"],
    "cm_inv_diff":            ["3GLCM_ID_AVE", "3GLCM_HOM1_AVE"],
    "cm_inv_diff_mom":        ["3GLCM_IDM_AVE", "3GLCM_HOM2_AVE"],
    "cm_inv_diff_mom_norm":   ["3GLCM_IDMN_AVE"],
    "cm_inv_diff_norm":       ["3GLCM_IDN_AVE"],
    "cm_inv_var":             ["3GLCM_IV_AVE"],
    "cm_joint_avg":           ["3GLCM_JAVE_AVE"],
    "cm_joint_entr":          ["3GLCM_JE_AVE", "3GLCM_ENTROPY_AVE"],
    "cm_joint_max":           ["3GLCM_JMAX_AVE"],
    "cm_joint_var":           ["3GLCM_JVAR_AVE", "3GLCM_VARIANCE_AVE"],
    "cm_sum_avg":             ["3GLCM_SUMAVERAGE_AVE"],
    "cm_sum_entr":            ["3GLCM_SUMENTROPY_AVE"],
    "cm_sum_var":             ["3GLCM_SUMVARIANCE_AVE"],
}

TABLES = {1: "glcm_3d_mirp_one_plane_ref_vals", 3: "glcm_3d_mirp_three_plane_ref_vals"}


def read_plane():
    """-> the literal array glcm_3d_one_plane_voxels of the header, as an (h, w) int array."""
    text = re.sub(r"//[^\n]*", "", open(HEADER, encoding="utf-8").read())
    w = int(re.search(r"glcm_3d_one_plane_w\s*=\s*(\d+)", text).group(1))
    h = int(re.search(r"glcm_3d_one_plane_h\s*=\s*(\d+)", text).group(1))
    body = text.split("glcm_3d_one_plane_voxels", 1)[1].split("{", 1)[1].split("};", 1)[0]
    vals = [int(v) for v in re.findall(r"\d+", body)]
    assert len(vals) == w * h, "array holds %d values, expected %d" % (len(vals), w * h)
    return np.array(vals, dtype=int).reshape(h, w)


def stack(plane, depth):
    """`depth` planes; odd planes carry each level moved one up, 6 wrapping to 1, as the header does."""
    shifted = np.where(plane > 0, plane % 6 + 1, 0)
    return np.stack([plane if z % 2 == 0 else shifted for z in range(depth)])


def run(plane, depth):
    image = stack(plane, depth).astype(float)
    mask = (image > 0).astype(int)
    res = mirp.extract_features(image=image, mask=mask, by_slice=False,
                                base_discretisation_method="none",
                                glcm_distance=1.0, glcm_spatial_method="3d_average")
    df = res[0] if isinstance(res, list) else res
    values = {c: float(df.iloc[0][c]) for c in df.columns if c.endswith(SUFFIX)}
    out = {}
    for column, names in MIRP_TO_NYXUS.items():
        key = column + SUFFIX
        if key not in values:
            raise SystemExit("MISSING from this mirp build: %s" % key)
        for n in names:
            out[n] = (values[key], column)
    return out


def verify_pins(table, computed, tol=1e-12):
    """Compare every golden pinned in `table` against this run; report anything it cannot produce."""
    text = re.sub(r"//[^\n]*", "", open(HEADER, encoding="utf-8").read())
    if table not in text.split("assert_3d_glcm_ave_mirp", 1)[0]:
        print("  %s: not pinned yet" % table)
        return True
    body = text.split(table, 1)[1].split("{", 1)[1].split("};", 1)[0]
    ok, checked = True, 0
    for name, pinned in re.findall(r'\{\s*"(\w+)"\s*,\s*([-0-9.e+]+)\s*\}', body):
        if name not in computed:
            print("  not produced by this generator: %s" % name)
            ok = False
            continue
        got, want = computed[name][0], float(pinned)
        if abs(got - want) > tol * max(1.0, abs(want), abs(got)):
            print("  FAIL %s: oracle=%r pinned=%s" % (name, got, pinned))
            ok = False
        checked += 1
    missing = sorted(set(computed) - set(n for n, _ in re.findall(r'\{\s*"(\w+)"\s*,\s*([-0-9.e+]+)\s*\}', body)))
    if missing:
        print("  produced but not pinned: %s" % ", ".join(missing))
        ok = False
    print("  %s: verified %d pinned goldens against this run" % (table, checked))
    return ok


def main():
    plane = read_plane()
    ok = True
    for depth, table in TABLES.items():
        computed = run(plane, depth)
        what = "one plane" if depth == 1 else "%d planes, the middle one level-shifted" % depth
        print("// mirp %s, recipe glcm3d.mirp_ibsi_3d_average, bench_plane9x8_thin, %s"
              % (metadata.version("mirp"), what))
        print("// generated by tests/vetting/oracles/gen_glcm3d_mirp.py")
        print("static const ref_vals_map<double> %s" % table)
        print("{")
        for name in sorted(computed):
            value, column = computed[name]
            print('    {"%s", %.17g},   // %s' % (name, value, column))
        print("};\n")
        ok = verify_pins(table, computed) and ok
    print("\n%s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- do not paste goldens"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
