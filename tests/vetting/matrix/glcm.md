# GLCM config matrix

Axes = the settings GLCM reads; verdicts (VALID/INVALID) are measured empirically per SPEC 5.2.

`calculate()` also reads `STNGS_ROI_ZEROS_AS_DATA`, the `roi_zeros_as_data` setting: off, ROI
membership is the intensity, so a ROI pixel of intensity 0 is background under every binning, as in CellProfiler;
on, it is the mask, so that pixel is a grey level, as in PyRadiomics and MIRP. The cells of the bounding box
outside the mask are left out either way, so it changes nothing on a ROI with no pixel of intensity 0. The rows that name it are its points; every other row is measured with it off.

| ibsi | symmetric | binning | verdict | recipe / oracle |
|---|---|---|---|---|
| True | True | identity (levels=distinct) | VALID | glcm.ibsi_identity — ibsi/mirp |
| False | True | fixed bin count | VALID | glcm.pyradiomics_symmetric — pyradiomics |
| False, `roi_zeros_as_data` on | True | fixed bin count, 8 bins | VALID, every `_AVE` PyRadiomics has (logarithms at `rel=5e-3`) | `glcm.pyradiomics_roi_zeros_bincount8` — pyradiomics on `bench_square8_inroi_zeros_holed` |
| True, or `GLCM_GREYDEPTH = 0`, with `roi_zeros_as_data` | any | none (raw levels) | INVALID | refused: raw levels keep a ROI pixel of intensity 0 at level 0, the level of the background -- `test_2d_roi_zeros_as_data_refusal_mechanics` |
| False | False | MATLAB-style, 64 levels (default) | VALID for CLUPROM, CLUSHADE, CLUTEND, SUMVARIANCE, JVAR, VARIANCE, INFOMEAS1, ASM, CONTRAST, CORRELATION, ENERGY, HOM1; the rest prod-only | glcm.analytic_default_asymmetric — analytic (IBSI definitions and `graycoprops` formulas on the asymmetric matrix) |
| any | any | offset/distance = 0 | INVALID | degenerate self-cooccurrence — mechanics guard, not an oracle |

3D: same axes; a tool recipe MUST force symmetric + 13-direction (Nyxus 3D GT default is asymmetric/1-offset). The default asymmetric cell is vetted for CLUPROM, CLUSHADE, CLUTEND, SUMVARIANCE, JVAR, VARIANCE and INFOMEAS1 by glcm3d.analytic_default_asymmetric. The IBSI cell (True, True, identity) is VALID against MIRP's `3d_average` on the `_AVE` codes, recipe glcm3d.mirp_ibsi_3d_average, on a ROI one plane deep and a three-plane control.
