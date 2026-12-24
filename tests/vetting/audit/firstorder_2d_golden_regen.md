# Regenerating 2D first-order goldens

## MATLAB

The licensed MATLAB R2026a generator is checked in at
`tests/vetting/oracles/gen_firstorder2d_matlab.m`:

```text
matlab -batch "run('tests/vetting/oracles/gen_firstorder2d_matlab.m')"
```

It reads `pixelIntensityFeaturesTestData` and `test_2d_firstorder_matlab.h` from the checkout it
runs in, computes 31 values from native MATLAB built-ins, checks the generated and pinned feature
sets in both directions, fails if a value leaves its declared band, and prints paste-ready
literals. The percentiles take `prctile(..., Method="inclusive")`, numpy's default `'linear'`
rule. The exact functions, config, tolerances and three unsupported semantics are recorded in
`firstorder_2d_matlab_vetting_report.md`.

Do not reconstruct `UNIFORMITY`, `MEDIAN_ABSOLUTE_DEVIATION`, or `ROBUST_MEAN` in this generator.
Their dispositions are intentional: PyRadiomics for `UNIFORMITY`, MIRP for the two whose MATLAB
namesakes are different quantities.

## MIRP

`tests/vetting/oracles/gen_firstorder_mirp.py`, run in the `nyxus_mirp` environment of `TOOLS.md`,
computes `MEDIAN_ABSOLUTE_DEVIATION` and `ROBUST_MEAN` for both dimensions, checks every pin of
`test_{2d,3d}_firstorder_mirp.h` for equality and exits non-zero on a mismatch. The recipe and the
window check are in `firstorder_mirp_vetting_report.md`.

## PyRadiomics

The existing PyRadiomics provenance and reproduction procedure remain in
`firstorder_2d_pyradiomics_vetting_report.md`. Its 64-bin recipe is distinct from the MATLAB/default
recipe and from the 20-bin entropy regression point.
