"""3D GLDM against PyRadiomics 3.0.1 on ROIs that hold voxels stored as 0, in RAM and out of core: with
PyRadiomics-style binning on bench_volmin_3d and its control bench_volmin_ctrl_3d, and with no binning
on the ball ROI of bench_compat_ngtdm_3d_ball.

Nyxus stores a volume offset by its lowest intensity, so the darkest voxels of this ROI are stored as
0, the value the background cells of its bounding box hold. Under PyRadiomics-style binning they are
the ROI's bin 1 like any other voxel at its lowest level. The control moves the volume's minimum to a
voxel outside the ROI's bounding box, so the same ROI is stored without a 0. PyRadiomics reads the ROI's
own intensities and gives both phantoms the same values, so one table pins both. What this
discriminates: a family that bins a stored 0 to level 0 reads those voxels as background, or shifts
every level by one, and parts from the table on bench_volmin_3d while it still holds on the control.

The out-of-core side streams the same stored intensities from an OME-TIFF Z-stack at ram_limit=0; the
NIfTI loader delivers the whole volume in one read and so cannot stream (see test_data.featurize_volmin).

The logarithmic features (3GLDM_DE) carry Nyxus' fast_log10 approximation, a residual
of the order of 1e-3 that the family's other PyRadiomics tests band; they are left out of the volmin
table so every pin in it holds at rel 1e-9.

With no binning (coarse_gray_depth=0, or IBSI mode) a grey level is the intensity, and in a ROI that
holds intensity 0 every level is one more than the intensity, so the voxels at 0 are level 1 and level 0
stays the background's. The ball has the intensities 0..5, 18 of its 123 voxels are at 0, and its
bounding box has background in it. PyRadiomics at binWidth=1 numbers a ROI's levels from 1 at its lowest
intensity, so the levels are 1..6 on both sides. The control is the same ROI with every intensity raised
by one: its levels are the intensities themselves and it holds the same table. What this discriminates:
a family that reads a ROI voxel of intensity 0 as background parts from the table on the ball while it
still holds on the control, and one that raises the levels of every ROI parts from it on the control.

Goldens: tests/vetting/oracles/gen_gldm3d_pyradiomics.py, no resampling, weightingNorm=None; binCount=8
for the volmin table and binWidth=1 for the ball table. It re-verifies both on every run.

Kind: *pyradiomics* per tests/vetting/SPEC.md 4.
"""

import numpy as np
import pytest

from test_data import VOLMIN_DIR, VOLMIN_NBINS, _read_nifti_volume, assert_volmin_matches, featurize_volmin

# PyRadiomics 3.0.1 on bench_volmin_3d at 8 bins: the same values on bench_volmin_ctrl_3d, whose ROI is the same.
GLDM_3D_VOLMIN_PYRADIOMICS = {
    "3GLDM_DN": 95.43214285714286,
    "3GLDM_DNN": 0.17041454081632654,
    "3GLDM_DV": 3.170599489795918,
    "3GLDM_GLN": 73.86785714285715,
    "3GLDM_GLV": 5.647755102040816,
    "3GLDM_HGLE": 28.414285714285715,
    "3GLDM_LDE": 16.053571428571427,
    "3GLDM_LDHGLE": 571.8785714285714,
    "3GLDM_LDLGLE": 1.8839352147108843,
    "3GLDM_LGLE": 0.16519536311548427,
    "3GLDM_SDE": 0.19885432544311835,
    "3GLDM_SDHGLE": 4.976939775800455,
    "3GLDM_SDLGLE": 0.03671006037664267,
}


@pytest.mark.parametrize("side", ["in_ram", "out_of_core"])
@pytest.mark.parametrize("phantom", ["volmin", "ctrl"])
def test_3d_gldm_volmin_pyradiomics(tmp_path, phantom, side):
    assert VOLMIN_NBINS == 8
    row = featurize_volmin(["*3D_GLDM*"], phantom, side, tmp_path)
    assert_volmin_matches(row, GLDM_3D_VOLMIN_PYRADIOMICS, 1e-9, "3D GLDM on %s, %s" % (phantom, side))


# PyRadiomics 3.0.1 on the ball ROI at binWidth=1: the same values with every intensity raised by one.
GLDM_3D_BALL_PYRADIOMICS = {
    "3GLDM_DE": 4.735299929682729,
    "3GLDM_DN": 23.89430894308943,
    "3GLDM_DNN": 0.19426267433406041,
    "3GLDM_DV": 2.4411395333465533,
    "3GLDM_GLN": 21.0,
    "3GLDM_GLV": 2.88399762046401,
    "3GLDM_HGLE": 15.048780487804878,
    "3GLDM_LDE": 13.390243902439025,
    "3GLDM_LDHGLE": 200.0569105691057,
    "3GLDM_LDLGLE": 2.853832429990966,
    "3GLDM_LGLE": 0.2359959349593496,
    "3GLDM_SDE": 0.20681219235661744,
    "3GLDM_SDHGLE": 3.6098836024924874,
    "3GLDM_SDLGLE": 0.042291696368399814,
}

# 3GLDM_DE's band, absolute, the one test_3d_gldm_pyradiomics.h derives for fast_log10; every other
# feature is held at rel 1e-9
BALL_DE_ABSTOL = 4e-3
BALL_LABEL = 57


@pytest.mark.parametrize("side", ["in_ram", "out_of_core"])
@pytest.mark.parametrize("setting", [{"coarse_gray_depth": 0}, {"ibsi": True}], ids=["depth0", "ibsi"])
@pytest.mark.parametrize("raised", [0, 1], ids=["ball", "ctrl"])
def test_3d_gldm_zerolevel_ball_pyradiomics(tmp_path, raised, setting, side):
    import nyxus
    import tifffile
    nifti = VOLMIN_DIR.parent
    inten = _read_nifti_volume(nifti / "compat_int" / "compat_int_ngtdm_3d_ball.nii").astype(np.uint16)
    roi = _read_nifti_volume(nifti / "compat_seg" / "compat_seg_ngtdm_3d_ball.nii") == BALL_LABEL
    assert (inten[roi] == 0).sum() == 18
    ip, mp = str(tmp_path / "i.ome.tif"), str(tmp_path / "m.ome.tif")
    tifffile.imwrite(ip, inten + np.uint16(raised), metadata={"axes": "ZYX"})
    tifffile.imwrite(mp, roi.astype(np.uint16), metadata={"axes": "ZYX"})

    nyx = nyxus.Nyxus3D(["*3D_GLDM*"], ram_limit=0 if side == "out_of_core" else 1000, **setting)
    df = nyx.featurize_files([ip], [mp], False)
    assert len(df) == 1, len(df)
    row = df.iloc[0]

    what = "3D GLDM on the ball raised by %d, %s, %s" % (raised, setting, side)
    exact = {f: v for f, v in GLDM_3D_BALL_PYRADIOMICS.items() if f != "3GLDM_DE"}
    assert len(exact) == 13
    assert_volmin_matches(row, exact, 1e-9, what)
    assert float(row["3GLDM_DE"]) == pytest.approx(GLDM_3D_BALL_PYRADIOMICS["3GLDM_DE"], rel=0, abs=BALL_DE_ABSTOL), what
