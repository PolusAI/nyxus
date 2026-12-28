"""OFFLINE PyRadiomics oracle for GLRLM, GLSZM and GLDM, 2D and 3D, on a ROI of one grey level.

    python tests/vetting/oracles/gen_texture_constant_roi_pyradiomics.py     (from the repository root)

Prints the paste-ready goldens of the `<family>_<dim>_pyradiomics_constant_roi_ref_vals` tables of
test_2d_{glrlm,glszm,gldm}_pyradiomics.h and test_3d_{glrlm,glszm,gldm}_pyradiomics.h, and verifies
every table in both directions: every pin reproduces, and every feature the mapping covers is pinned.
Exits non-zero on any mismatch.

Recipes `<family>.pyradiomics_constant_roi` (2D) and `<family>3d.pyradiomics_constant_roi` (3D)
(config_recipes.md): fixtures bench_constant_roi_2d, 6 columns x 5 rows, and bench_constant_roi_3d,
4 x 4 x 3, every pixel of both a ROI pixel of intensity 7. binWidth=1 puts the ROI's one intensity in
grey level 1, the level Nyxus' PyRadiomics-style binning gives a ROI whose range has zero width. A
binCount would not compare: PyRadiomics hands it to numpy.histogram, which widens a zero range to
[6.5, 7.5] and puts the intensity in its middle bin. distances=[1], no resampling, force2D for the 2D
fixture only; GLRLM weightingNorm=None, GLDM gldm_a=0. On the Nyxus side: a grey depth of -8,
IBSI=false.

PyRadiomics averages its directions for GLRLM, 4 in 2D and 13 in 3D; Nyxus' `_AVE` is what is pinned.

Provenance: tool=pyradiomics 3.0.1 (SimpleITK 2.3.1, Python 3.8); env=nyxus_oracle (conda, needs
Python <= 3.9). Run offline; CI never invokes it.
"""
import os
import sys

import numpy as np
import radiomics
import SimpleITK as sitk

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from gen_texture_roi_zeros_pyradiomics import FAMILIES, table, verify  # noqa: E402

INTENSITY = 7
SHAPES = {"2d": (1, 5, 6), "3d": (3, 4, 4)}   # z, y, x


def run(dim, cls, own):
    voxels = np.full(SHAPES[dim], INTENSITY, dtype=np.int32)
    settings = dict(binWidth=1, distances=[1], label=1, interpolator=None, resampledPixelSpacing=None)
    if dim == "2d":
        settings.update(force2D=True, force2Ddimension=0)
    f = cls(sitk.GetImageFromArray(voxels), sitk.GetImageFromArray(np.ones_like(voxels)), **settings, **own)
    f.enableAllFeatures()
    values = {k: float(v) for k, v in f.execute().items()}
    if list(f.coefficients["grayLevels"]) != [1]:
        raise RuntimeError(f"{cls.__name__}: expected the one grey level 1, got {f.coefficients['grayLevels']}")
    return values


def main():
    ok = True
    for dim, prefix in (("2d", ""), ("3d", "3")):
        for fam in ("glrlm", "glszm", "gldm"):
            cls, own, name_map, suffix = FAMILIES[fam]
            computed = {prefix + k: v for k, v in table(run(dim, cls, own), name_map, suffix).items()}
            tname = f"{fam}_{dim}_pyradiomics_constant_roi_ref_vals"
            recipe = f"{fam}{'3d' if dim == '3d' else ''}.pyradiomics_constant_roi"
            print(f"\n// {tname}: pyradiomics {radiomics.__version__}, recipe {recipe}")
            for name in sorted(computed):
                print('\t{"%s", %.17g},' % (name, computed[name]))
            print(f"=== verify {tname} ===")
            ok = verify(os.path.join(TESTS, f"test_{dim}_{fam}_pyradiomics.h"), tname, computed) and ok
    print("\n%s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- do not paste goldens"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
