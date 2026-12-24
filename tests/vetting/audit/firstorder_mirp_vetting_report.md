# First-order robust statistics vs MIRP — vetting report

`MEDIAN_ABSOLUTE_DEVIATION`, `ROBUST_MEAN` and their 3D twins against MIRP's intensity-based
statistics. MATLAB has functions of similar names, `mad(x,1)` and `trimmean`, that compute other
quantities, so it is no oracle for them.

## Tool and configuration

| | |
|---|---|
| Tool | MIRP 2.6.0, numpy 2.4.6 |
| Generator | `tests/vetting/oracles/gen_firstorder_mirp.py` |
| MIRP config | `base_feature_families="statistics"`, `by_slice=False`, no resampling or discretisation |
| Nyxus config | default first-order settings |
| 2D | recipe `firstorder2d.mirp_statistics`, `bench_irregular13x18_intensity` (154 pixels), `test_2d_firstorder_mirp.h` |
| 3D | recipe `firstorder3d.mirp_statistics`, `bench_ut57_3d` label 57 (274432 voxels), `test_3d_firstorder_mirp.h` |
| Tolerance | `rel=1e-9` |

## Definitions

**Median absolute deviation** is MIRP `stat_medad`, IBSI N72L: the mean of the absolute deviations
from the median.

**Robust mean** is the mean of the samples in [P10, P90], both ends included. IBSI defines that set
for the robust mean absolute deviation (1128) and does not list its mean as a feature, so MIRP has no
column for it. The generator takes it from MIRP's public columns in two runs: `stat_p10`, `stat_p90`
and `stat_rmad` on the ROI, then `stat_mean` and `stat_mad` on the samples in [`stat_p10`,
`stat_p90`]. The second `stat_mad` has to equal the first `stat_rmad`, and it does, exactly, on both
fixtures; it does not over the window without its upper end, or over the whole ROI.

## Results

| Feature | MIRP (= pinned golden) | Nyxus | rel |
|---|---:|---:|---:|
| `MEDIAN_ABSOLUTE_DEVIATION` | 12693.844155844155 | 12693.844155844155 | 0 |
| `ROBUST_MEAN` | 31421.367999999999 | 31421.367999999999 | 0 |
| `3MEDIAN_ABSOLUTE_DEVIATION` | 507.12380480410445 | 507.12380480410445 | 0 |
| `3ROBUST_MEAN` | 952.57039303536953 | 952.57039303536953 | 0 |

## What the band separates

| Quantity | 2D | 3D |
|---|---:|---:|
| `MEDIAN_ABSOLUTE_DEVIATION` golden | 12693.8 | 507.1238 |
| median of the absolute deviations (`mad(x,1)`) | 12109 | 507.5 |
| mean absolute deviation about the mean | 12833.1 | 507.2895 |
| `ROBUST_MEAN` golden | 31421.4 | 952.5704 |
| window without its upper end | 31065.7 | 952.2371 |
| window without either end | 31690.1 | 952.8120 |
| a tenth of the samples dropped at each end by rank | 31543.1 | 952.5923 |
| mean of the whole ROI | 32566.4 | 959.3191 |

On the 3D ROI the rank-trimmed mean is 2.3e-5 from the golden and would pass a `rel=1e-3` band.

## Other oracles

- **IBSI**: the digital phantom's published median absolute deviation, 1.15 at three significant
  figures; Nyxus gives 1.14865 (`test_2d_firstorder_ibsi.h`).
- **Analytic**: hand-worked samples at `rel=1e-12`, in RAM and out of core and on a quantized slide
  (`test_{2d,3d}_firstorder_analytic.h`).
