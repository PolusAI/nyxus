"""OFFLINE MIRP oracle for 2D NGLDM and 2D GLDZM under roi_zeros_as_data.

    python tests/vetting/oracles/gen_texture_roi_zeros_mirp.py     (from the repository root)

Prints the paste-ready goldens of ngldm_2d_mirp_roi_zeros_ref_vals (test_2d_ngldm_mirp.h) and
gldzm_2d_mirp_roi_zeros_ref_vals (test_2d_gldzm_mirp.h), and verifies both tables in both directions:
every pin reproduces, and every feature the mapping covers is pinned. Exits non-zero on any mismatch.

Recipes `ngldm.mirp_roi_zeros_fbn8` and `gldzm.mirp_roi_zeros_fbn8` (config_recipes.md): MIRP reads
ROI membership from the mask, so the 8 pixels of intensity 0 inside it are ROI pixels, and bins them
itself with base_discretisation_method="fixed_bin_number", base_discretisation_n_bins=8 over the
ROI's own [min, max], which includes 0; by_slice=True, NGLDM distance 1 and difference level 0. On the
Nyxus side that is roi_zeros_as_data=true with GREYDEPTH=-8, IBSI=false.

NGLDM runs on bench_square8_inroi_zeros_holed, GLDZM on bench_square8_inroi_zeros (no holes): Nyxus'
2D GLDZM measures a pixel's distance to the ROI border along its row and column only, which a hole off
those lines does not shorten, while MIRP measures it in every direction. The holed fixture
would compare that, not the handling of zeros. Both fixtures come from oracles/square8_inroi_zeros.py,
which reads them from test_main_nyxus.h.

Provenance: tool=mirp 2.6.0 (version printed); env=nyxus_mirp (conda). Run offline; CI never invokes it.
"""
import logging
import os
import re
import sys
from importlib import metadata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from square8_inroi_zeros import square8_inroi_zeros  # noqa: E402

import mirp  # noqa: E402

TOL = 1e-12   # pins are MIRP's own output at %.17g; the bands against Nyxus live in the headers
NBINS = 8

NGLDM = {
    "NGLDM_LDE": "ngl_lde", "NGLDM_HDE": "ngl_hde",
    "NGLDM_LGLCE": "ngl_lgce", "NGLDM_HGLCE": "ngl_hgce",
    "NGLDM_LDLGLE": "ngl_ldlge", "NGLDM_LDHGLE": "ngl_ldhge",
    "NGLDM_HDLGLE": "ngl_hdlge", "NGLDM_HDHGLE": "ngl_hdhge",
    "NGLDM_GLNU": "ngl_glnu", "NGLDM_GLNUN": "ngl_glnu_norm",
    "NGLDM_DCNU": "ngl_dcnu", "NGLDM_DCNUN": "ngl_dcnu_norm",
    "NGLDM_GLV": "ngl_gl_var", "NGLDM_DCP": "ngl_dc_perc",
    "NGLDM_DCV": "ngl_dc_var", "NGLDM_DCENT": "ngl_dc_entr",
    "NGLDM_DCENE": "ngl_dc_energy",
}
GLDZM = {
    "GLDZM_SDE": "dzm_sde", "GLDZM_LDE": "dzm_lde", "GLDZM_LGLZE": "dzm_lgze", "GLDZM_HGLZE": "dzm_hgze",
    "GLDZM_SDLGLE": "dzm_sdlge", "GLDZM_SDHGLE": "dzm_sdhge", "GLDZM_LDLGLE": "dzm_ldlge",
    "GLDZM_LDHGLE": "dzm_ldhge", "GLDZM_GLNU": "dzm_glnu", "GLDZM_GLNUN": "dzm_glnu_norm",
    "GLDZM_ZDNU": "dzm_zdnu", "GLDZM_ZDNUN": "dzm_zdnu_norm", "GLDZM_ZP": "dzm_z_perc",
    "GLDZM_GLV": "dzm_gl_var", "GLDZM_ZDV": "dzm_zd_var", "GLDZM_ZDE": "dzm_zd_entr",
}

# family -> (MIRP family, name map, holed fixture)
FAMILIES = {
    "ngldm": ("ngldm", NGLDM, True),
    "gldzm": ("gldzm", GLDZM, False),
}


def run(mirp_family, name_map, holed):
    logging.disable(logging.INFO)
    img, msk = square8_inroi_zeros(holed)
    res = mirp.extract_features(
        image=img[np.newaxis], mask=msk[np.newaxis], image_spacing=(1.0, 1.0, 1.0), by_slice=True,
        base_feature_families=mirp_family, base_discretisation_method="fixed_bin_number",
        base_discretisation_n_bins=NBINS, ngldm_distance=1.0, ngldm_difference_level=0.0)
    row = (res[0] if isinstance(res, list) else res).iloc[0]
    out = {}
    for nyx, stem in name_map.items():
        pat = re.compile(re.escape(stem) + r"_(d1_a0\.0_)?2d_" + f"fbn_n{NBINS}$")
        cols = [c for c in row.index if pat.match(c)]
        if len(cols) != 1:
            raise RuntimeError(f"{nyx}: expected one MIRP column for {stem}, found {cols}")
        out[nyx] = float(row[cols[0]])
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
    for fam, (mirp_family, name_map, holed) in FAMILIES.items():
        computed = run(mirp_family, name_map, holed)
        tname = f"{fam}_2d_mirp_roi_zeros_ref_vals"
        header = os.path.join(TESTS, f"test_2d_{fam}_mirp.h")
        print(f"\n// {fam}: mirp {metadata.version('mirp')}, recipe {fam}.mirp_roi_zeros_fbn8, "
              f"{'holed' if holed else 'hole-free'} fixture")
        for name in sorted(computed):
            print('    {"%s", %.17g},' % (name, computed[name]))
        print(f"=== verify {tname} ===")
        ok = verify(header, tname, computed) and ok
    print("\n%s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED -- do not paste goldens"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
