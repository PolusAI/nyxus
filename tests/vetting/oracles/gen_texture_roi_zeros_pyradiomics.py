"""OFFLINE PyRadiomics oracle for the 2D texture families under roi_zeros_as_data.

    python tests/vetting/oracles/gen_texture_roi_zeros_pyradiomics.py     (from the repository root)

Prints the paste-ready goldens of the `<family>_2d_pyradiomics_roi_zeros_ref_vals` tables of
test_2d_glcm_pyradiomics.h, test_2d_glrlm_pyradiomics.h, test_2d_glszm_pyradiomics.h,
test_2d_gldm_pyradiomics.h and test_2d_ngtdm_pyradiomics.h, and verifies every table in both
directions: every pin reproduces, and every feature the mapping covers is pinned. Exits non-zero on
any mismatch.

Recipe `<family>.pyradiomics_roi_zeros_bincount8` (config_recipes.md): fixture
bench_square8_inroi_zeros_holed (oracles/square8_inroi_zeros.py reads it from test_main_nyxus.h), an
8x8 ROI with 8 pixels of intensity 0 inside the mask and 3 holes. PyRadiomics reads ROI membership
from the mask, so the zeros are ROI pixels and the holes are not; binCount=8 over the ROI's own
[min, max], which includes 0. distances=[1], force2D=True, no resampling; GLCM symmetricalGLCM=True
and weightingNorm=None, GLRLM weightingNorm=None, GLDM gldm_a=0. On the Nyxus side that is
roi_zeros_as_data=true with GREYDEPTH=-8 (GLCM_GREYDEPTH=-8 for GLCM), IBSI=false.

PyRadiomics averages its 4 directions for GLCM and GLRLM; Nyxus' own `_AVE` aggregate is what is
pinned. Nyxus keeps several names for one GLCM quantity (see gen_glcm_pyradiomics.py), each pinned to
the same PyRadiomics value.

Provenance: tool=pyradiomics 3.0.1 (SimpleITK 2.3.1, Python 3.8); env=nyxus_oracle (conda, needs
Python <= 3.9). Run offline; CI never invokes it.
"""
import os
import re
import sys

import numpy as np
import SimpleITK as sitk
import radiomics
from radiomics import glcm, gldm, glrlm, glszm, ngtdm

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from square8_inroi_zeros import square8_inroi_zeros  # noqa: E402

TOL = 1e-12   # pins are PyRadiomics' own output at %.17g; the bands against Nyxus live in the headers
COMMON = dict(binCount=8, distances=[1], force2D=True, force2Ddimension=0, label=1,
              interpolator=None, resampledPixelSpacing=None)

GLCM = {
    "Autocorrelation": ["GLCM_ACOR"], "ClusterProminence": ["GLCM_CLUPROM"],
    "ClusterShade": ["GLCM_CLUSHADE"], "ClusterTendency": ["GLCM_CLUTEND", "GLCM_SUMVARIANCE"],
    "Contrast": ["GLCM_CONTRAST"], "Correlation": ["GLCM_CORRELATION"],
    "DifferenceAverage": ["GLCM_DIFAVE", "GLCM_DIS"], "DifferenceEntropy": ["GLCM_DIFENTRO"],
    "DifferenceVariance": ["GLCM_DIFVAR"], "Id": ["GLCM_ID", "GLCM_HOM1"],
    "Idm": ["GLCM_IDM", "GLCM_HOM2"], "Idmn": ["GLCM_IDMN"], "Idn": ["GLCM_IDN"],
    "Imc1": ["GLCM_INFOMEAS1"], "Imc2": ["GLCM_INFOMEAS2"], "InverseVariance": ["GLCM_IV"],
    "JointAverage": ["GLCM_JAVE"], "JointEnergy": ["GLCM_ASM", "GLCM_ENERGY"],
    "JointEntropy": ["GLCM_JE", "GLCM_ENTROPY"], "MaximumProbability": ["GLCM_JMAX"],
    "SumAverage": ["GLCM_SUMAVERAGE"], "SumEntropy": ["GLCM_SUMENTROPY"],
    "SumSquares": ["GLCM_JVAR", "GLCM_VARIANCE"],
}
GLRLM = {
    "ShortRunEmphasis": "GLRLM_SRE", "LongRunEmphasis": "GLRLM_LRE",
    "LowGrayLevelRunEmphasis": "GLRLM_LGLRE", "HighGrayLevelRunEmphasis": "GLRLM_HGLRE",
    "ShortRunLowGrayLevelEmphasis": "GLRLM_SRLGLE", "ShortRunHighGrayLevelEmphasis": "GLRLM_SRHGLE",
    "LongRunLowGrayLevelEmphasis": "GLRLM_LRLGLE", "LongRunHighGrayLevelEmphasis": "GLRLM_LRHGLE",
    "GrayLevelNonUniformity": "GLRLM_GLN", "GrayLevelNonUniformityNormalized": "GLRLM_GLNN",
    "RunLengthNonUniformity": "GLRLM_RLN", "RunLengthNonUniformityNormalized": "GLRLM_RLNN",
    "RunPercentage": "GLRLM_RP", "GrayLevelVariance": "GLRLM_GLV", "RunVariance": "GLRLM_RV",
    "RunEntropy": "GLRLM_RE",
}
GLSZM = {
    "SmallAreaEmphasis": "GLSZM_SAE", "LargeAreaEmphasis": "GLSZM_LAE",
    "GrayLevelNonUniformity": "GLSZM_GLN", "GrayLevelNonUniformityNormalized": "GLSZM_GLNN",
    "SizeZoneNonUniformity": "GLSZM_SZN", "SizeZoneNonUniformityNormalized": "GLSZM_SZNN",
    "ZonePercentage": "GLSZM_ZP", "GrayLevelVariance": "GLSZM_GLV", "ZoneVariance": "GLSZM_ZV",
    "ZoneEntropy": "GLSZM_ZE", "LowGrayLevelZoneEmphasis": "GLSZM_LGLZE",
    "HighGrayLevelZoneEmphasis": "GLSZM_HGLZE", "SmallAreaLowGrayLevelEmphasis": "GLSZM_SALGLE",
    "SmallAreaHighGrayLevelEmphasis": "GLSZM_SAHGLE", "LargeAreaLowGrayLevelEmphasis": "GLSZM_LALGLE",
    "LargeAreaHighGrayLevelEmphasis": "GLSZM_LAHGLE",
}
GLDM = {
    "SmallDependenceEmphasis": "GLDM_SDE", "LargeDependenceEmphasis": "GLDM_LDE",
    "GrayLevelNonUniformity": "GLDM_GLN", "DependenceNonUniformity": "GLDM_DN",
    "DependenceNonUniformityNormalized": "GLDM_DNN", "GrayLevelVariance": "GLDM_GLV",
    "DependenceVariance": "GLDM_DV", "DependenceEntropy": "GLDM_DE",
    "LowGrayLevelEmphasis": "GLDM_LGLE", "HighGrayLevelEmphasis": "GLDM_HGLE",
    "SmallDependenceLowGrayLevelEmphasis": "GLDM_SDLGLE",
    "SmallDependenceHighGrayLevelEmphasis": "GLDM_SDHGLE",
    "LargeDependenceLowGrayLevelEmphasis": "GLDM_LDLGLE",
    "LargeDependenceHighGrayLevelEmphasis": "GLDM_LDHGLE",
}
NGTDM = {"Coarseness": "NGTDM_COARSENESS", "Contrast": "NGTDM_CONTRAST", "Busyness": "NGTDM_BUSYNESS",
         "Complexity": "NGTDM_COMPLEXITY", "Strength": "NGTDM_STRENGTH"}

# family -> (PyRadiomics class, its own settings, name map, suffix of the Nyxus name)
FAMILIES = {
    "glcm": (glcm.RadiomicsGLCM, dict(symmetricalGLCM=True, weightingNorm=None), GLCM, "_AVE"),
    "glrlm": (glrlm.RadiomicsGLRLM, dict(weightingNorm=None), GLRLM, "_AVE"),
    "glszm": (glszm.RadiomicsGLSZM, {}, GLSZM, ""),
    "gldm": (gldm.RadiomicsGLDM, dict(gldm_a=0), GLDM, ""),
    "ngtdm": (ngtdm.RadiomicsNGTDM, {}, NGTDM, ""),
}


def run(cls, own):
    img, msk = square8_inroi_zeros(holed=True)
    image = sitk.GetImageFromArray(img[np.newaxis].astype(np.int32))
    mask = sitk.GetImageFromArray(msk[np.newaxis].astype(np.int32))
    f = cls(image, mask, **COMMON, **own)
    f.enableAllFeatures()
    return {k: float(v) for k, v in f.execute().items()}


def table(values, name_map, suffix):
    out = {}
    for oracle_name, nyx in name_map.items():
        for feature in (nyx if isinstance(nyx, list) else [nyx]):
            out[feature + suffix] = values[oracle_name]
    return out


def verify(header, table_name, computed):
    """Both directions: every pin reproduces, and every computed feature is pinned."""
    text = re.sub(r"//[^\n]*", "", open(header, encoding="utf-8").read())
    if table_name not in text:
        print(f"  {table_name} is not in {os.path.basename(header)} yet")
        return False
    body = text.split(table_name, 1)[1].split("{", 1)[1].split("};", 1)[0]
    pins = {n: float(v) for n, v in re.findall(r'\{\s*"(\w+)"\s*,\s*([-0-9.e+]+)\s*\}', body)}
    ok = True
    for name in sorted(set(pins) | set(computed)):
        if name not in computed:
            print(f"  FAIL {name}: pinned but not produced by this generator"); ok = False
        elif name not in pins:
            print(f"  FAIL {name}: produced but not pinned"); ok = False
        elif abs(computed[name] - pins[name]) > TOL * max(abs(pins[name]), 1e-300):
            print(f"  FAIL {name}: oracle={computed[name]!r} pinned={pins[name]!r}"); ok = False
    print(f"  {len(pins)} pins checked against {len(computed)} computed values")
    return ok


def main():
    ok = True
    for fam, (cls, own, name_map, suffix) in FAMILIES.items():
        computed = table(run(cls, own), name_map, suffix)
        tname = f"{fam}_2d_pyradiomics_roi_zeros_ref_vals"
        header = os.path.join(TESTS, f"test_2d_{fam}_pyradiomics.h")
        print(f"\n// {fam}: pyradiomics {radiomics.__version__}, recipe {fam}.pyradiomics_roi_zeros_bincount8")
        for name in sorted(computed):
            print('    {"%s", %.17g},' % (name, computed[name]))
        print(f"=== verify {tname} ===")
        ok = verify(header, tname, computed) and ok
    print("\n%s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- do not paste goldens"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
