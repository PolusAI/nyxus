# Regenerating the 2D radial goldens

`FRAC_AT_D`, `MEAN_FRAC`, `RADIAL_CV` — 8 radial bins each. Two tables:

| table | ROI | what it is |
|---|---|---|
| `radial_2d_cellprofiler_ref_vals` (`test_2d_radial_cellprofiler.h`) | `radial_2d_cp_{mask,intensity}`, 234 pixels | CellProfiler's own output |
| `radial_2d_regression_ref_vals` (`test_2d_radial_regression.h`) | `shape2d_morphology_{mask,intensity}`, 26 pixels, tied centre | Nyxus' output, which the generator's rebuild reproduces |

## 1. Run the generator

```
conda create -n nyxus_cellprofiler -c conda-forge python=3.9 cellprofiler=4.2.8
conda run -n nyxus_cellprofiler python tests/vetting/oracles/gen_radial_cellprofiler.py
```

Without options it compares the module, and the numpy/scipy rebuild of it, with the pins, and exits
non-zero on any cell outside its band, on a tied centre and on an empty bin of the oracle fixture.
`--print` writes both tables as C++ initializers at `%.17g`. `--skip-cellprofiler` runs the rebuild alone
and needs numpy and scipy only.

The script reads `cellprofiler`, `cellprofiler-core`, `centrosome`, `numpy` and `scipy` back from the
installed distributions and exits 2 rather than present another environment's numbers as the recorded
provenance. To re-probe on a newer CellProfiler deliberately, pass `--allow-version-drift`, then update
`RECORDED_VERSIONS` in the generator and the version line of `radial_2d_cellprofiler_vetting_report.md`.

Two things will stop you before the module imports:

- **`JDK_HOME` / `JAVA_HOME` must point at `<env>\Library\lib\jvm`**, or the process dies with a bare
  exit 127 and no traceback.
- **On Windows the working directory must be on the same drive as the installed package**, or the
  import raises `ValueError: path is on mount 'C:', start on mount 'D:'`. The script finds the headers
  from its own path and does not care where it runs from.

## 2. Changing the fixture

The oracle ROI needs a single pixel farthest from the background, pixels in all 8 bins, background on
every side of the label and intensities below 1024. `radial_2d_cellprofiler_vetting_report.md` §2 lists
what else each part of it is for.
