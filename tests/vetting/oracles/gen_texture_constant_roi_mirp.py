"""OFFLINE MIRP oracle for GLDZM and NGLDM, 2D and 3D, on a ROI of one grey level.

    python tests/vetting/oracles/gen_texture_constant_roi_mirp.py     (from the repository root)

Prints the paste-ready goldens of the `<family>_<dim>_mirp_constant_roi_ref_vals` tables of
test_2d_{gldzm,ngldm}_mirp.h and test_3d_{gldzm,ngldm}_mirp.h, and verifies every table in both
directions: every pin reproduces, and every feature the mapping covers is pinned. Exits non-zero on any
mismatch.

Recipes `<family>.mirp_constant_roi` (2D) and `<family>3d.mirp_constant_roi` (3D) (config_recipes.md):
fixtures bench_constant_roi_2d, 6 columns x 5 rows, and bench_constant_roi_3d, 4 x 4 x 3, every pixel of
both a ROI pixel of intensity 7. base_discretisation_method="none" keeps the raw intensity as the grey
level, 7; by_slice=True for the 2D fixture only, NGLDM distance 1 and difference level 0. On the Nyxus
side: a grey depth of 0, no binning.

Provenance: tool=mirp 2.6.0 (version printed); env=nyxus_mirp (conda). Run offline; CI never invokes it.
"""
import logging
import os
import re
import sys
from importlib import metadata

import mirp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from gen_texture_roi_zeros_mirp import GLDZM, NGLDM, verify  # noqa: E402

INTENSITY = 7
SHAPES = {"2d": (1, 5, 6), "3d": (3, 4, 4)}   # z, y, x


def run(dim, family, name_map):
    logging.disable(logging.INFO)
    voxels = np.full(SHAPES[dim], INTENSITY, dtype=np.float32)
    res = mirp.extract_features(
        image=voxels, mask=np.ones(SHAPES[dim], dtype=np.uint8), image_spacing=(1.0, 1.0, 1.0),
        by_slice=dim == "2d", base_feature_families=family, base_discretisation_method="none",
        ngldm_distance=1.0, ngldm_difference_level=0.0)
    row = (res[0] if isinstance(res, list) else res).iloc[0]
    out = {}
    for nyx, stem in name_map.items():
        pat = re.compile(re.escape(stem) + r"_(d1_a0\.0_)?" + dim + r"(_|$)")
        cols = [c for c in row.index if pat.match(c)]
        if len(cols) != 1:
            raise RuntimeError(f"{nyx}: expected one MIRP column for {stem}, found {cols} in {list(row.index)}")
        out[nyx] = float(row[cols[0]])
    return out


def main():
    ok = True
    for dim, prefix in (("2d", ""), ("3d", "3")):
        for fam, name_map in (("gldzm", GLDZM), ("ngldm", NGLDM)):
            computed = {prefix + k: v for k, v in run(dim, fam, name_map).items()}
            # 1 in both tools on any input whose voxels all have a same-level neighbour, so the 3D family
            # claims no oracle for it (scan_ngldm3d_coverage.py)
            computed.pop("3NGLDM_DCP", None)
            tname = f"{fam}_{dim}_mirp_constant_roi_ref_vals"
            recipe = f"{fam}{'3d' if dim == '3d' else ''}.mirp_constant_roi"
            print(f"\n// {tname}: mirp {metadata.version('mirp')}, recipe {recipe}")
            for name in sorted(computed):
                print('\t{"%s", %.17g},' % (name, computed[name]))
            print(f"=== verify {tname} ===")
            ok = verify(os.path.join(TESTS, f"test_{dim}_{fam}_mirp.h"), tname, computed) and ok
    print("\n%s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- do not paste goldens"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
