# Not covered — tests the registry does not reference, and tests that never run

Baseline for the family-by-family reorg (SPEC §9 rollout). Two questions, answered mechanically
against the tree at the head of this branch:

- **A.** which test files does `oracle_coverage.csv` not reference at all?
- **B.** which tests never execute — because nothing includes them, nothing registers them, or a
  build flag excludes them?

Both are exact: A is a set difference over the `current_test` / `target_test` columns, B reads
`test_all.cc`'s `#include` closure and its `TEST()` registrations. Neither relies on matching feature
names into files — that was tried and it produces false results in both directions (GT tables key
their goldens inconsistently, e.g. the IBSI intensity-histogram table uses `"VARIANCE_IDX"` with the
`IH_` prefix dropped, while oracle helpers reach features indirectly).

Regenerate by re-deriving both sets; keep this file in step with each reorg wave.

---

## A. Test files no registry row references — 43 files, 178 test functions

Both totals are the sum of the two tables below, counting each distinct file once,
so they can be recomputed from the tables. A.2 is complete, `check_coverage.py` sees to that. A.1 is
not: a `mechanics` or `common` file has no row by construction (SPEC §2), and only those whose reason
needs stating are listed.

### A.1 Correctly absent — plumbing, fixtures and framework self-tests (31 files)

These assert no feature value, so they have no `(feature × config × oracle)` row by construction
(SPEC §1). Recording them here so their absence is a documented decision, not an oversight.

| file | functions | why it has no row |
|---|---:|---|
| `test_3d_nifti_mechanics.h` | 8 | NIfTI loader geometry / data access, and the load-time map of a float volume: quantized when its values carry a fraction, one grey level per unit when they are whole, the offset map under `--preserve-hu` |
| `test_arrow_mechanics.h` | 4 | Arrow + Parquet writer plumbing, including an output path that cannot be opened |
| `test_arrow_file_name_mechanics.h` | 1 | output-file naming rules |
| `test_2d_glcm_mechanics.py` | 3 | a ROI whose IBSI matrix cannot be held is refused on its own, in RAM and out of core |
| `test_initialization_mechanics.h` | 1 | environment init |
| `test_2d_omezarr_mechanics.h` | 14 | OME-Zarr tile/raw loader, including the load-time intensity map on signed and real-valued stores, and the unsigned accessor on every sample class it cannot convert |
| `test_2d_intensity_degenerate_roi_mechanics.h` | 4 | the intensity ratios — `QCOD`, `UNIFORMITY_PIU`, `COV` and `COV_BIASED` — on a populated ROI of one grey level, read before the output NaN substitution, the empty-ROI guard, and an empty ROI after an ordinary one on the shared out-of-core instance reporting no `HISTOGRAM` bins |
| `test_3d_intensity_degenerate_roi_mechanics.h` | 2 | the 3D twin: the same four ratios on a populated ROI of one grey level, read before the output NaN substitution |
| `test_2d_nonfinite_pixels_mechanics.py` | 4 | a real-valued slide holding NaN or an infinity, segmented and whole-slide; spans the scan and every load-time map, so per-feature rows would be meaningless |
| `test_2d_intensity_constant_roi_mechanics.py` | 4 | an ROI of one intensity end to end, on a mapped and on an identity-map slide, through the in-RAM and the out-of-core paths; pins the reported values, not an oracle |
| `test_3d_nifti_offset_map_mechanics.py` | 3 | the NIfTI load-time maps on a fractional `scl_slope` — rounded on the offset map under `--preserve-hu`, exact on the stored map without it — and a non-finite voxel taking grey level 0 either way; loader plumbing, no oracle |
| `test_3d_nifti_float_mechanics.py` | 1 | random float32 and float64 NIfTI volumes over [0, 1) and [0, 1000) read back to within one quantization step of numpy; loader plumbing, no oracle |
| `test_roi_blacklist_mechanics.h` | 1 | ROI blacklisting |
| `test_2d_moments_mechanics.h` | 21 | the weighted moments of ROIs and slides all of whose pixels lie on the contour or the edge and weigh 0, degenerate inputs; whole-slide mode against a mask that covers the slide; the planned size of the GPU cache and a GPU batch's weights computed one group of ROIs at a time, in every build; and, in a GPU build, the moments' GPU cache (its reuse, clearing, freeing and errors), the batch upload, the batch's weights on several threads, and the GPU moments against the CPU's or a closed form, which compare implementations and not a reference |
| `test_2d_contour_mechanics.h` | 1 | the merge of a ROI's borders skipping one whose pixels an earlier border holds |
| `test_2d_tiff_loader_mechanics.h` | 1 | uint32 strip loader |
| `test_2d_ooc_disk_mechanics.h` | 6 | the disk-backed temp files of the 2D out-of-core path: the 64-bit seek helper, a cloud record and a matrix cell past 2 GB, a cell index past `INT_MAX`, and ordinary sizes, in sparse temp files |
| `test_2d_radial_mechanics.py` | 6 | the radial features of one ROI are the same from an array, a striped and a tiled file, in memory and out of core, and beside shape moments computed on a GPU, and the memory an out-of-core ROI takes does not follow its pixels, one in memory needs no temporary directory, and an out-of-core failure names the feature and the ROI; spans all three |
| `test_2d_ooc_mechanics.py` | 1 | oversized-montage failure path |
| `test_vetting_mechanics.py` | 18 | self-test of `check_coverage.py` and `check_test_names.py` |
| `test_3d_coverage_common.h`, `test_3d_morphology_common.h`, `test_2d_moments_common.h`, `test_2d_morphology_common.h`, `test_2d_radial_common.h`, `test_2d_zernike_common.h` | 0 | shared fixtures; the kind belongs to the files that include them |
| `test_feature_calculation_common.h` | 0 | shared `test_feature` template helper |
| `test_2d_ooc_disk_common.cc` | 0 | the sparse-file helper of `test_2d_ooc_disk_mechanics.h`, compiled on its own |
| `test_2d_hu_mechanics.h` | 11 | loader-level HU preservation (TIFF / DICOM / float), the loader's rescale-then-shift narrowing both ways on a fractional DICOM `RescaleSlope`, and that slide's whole load path on the stored and offset maps |
| `test_2d_signed_int16_loader_mechanics.py` | 2 | MIN/MAX/MEAN do not wrap for signed int16; guards a wrap bug that silently corrupted values |
| `test_2d_tiff_loader_mechanics.py` | 2 | pixel values and feature equality for uint32 strip TIFFs; guards a heap over-read that corrupted values |

`test_2d_moments_invariant.h` is credited on the weighted-moment rows, and one of its functions sits
outside them: `test_2d_moments_site_distance_exact_invariant`, which asserts the distances of
`Nyxus::exact_sqdists_to_sites()` against a scan over every site rather than a feature value, and so has
no row for the reason this table gives.

### A.2 Assert feature values but no row lists them — real gaps (13 files)

These make a claim about a value, so a row is missing. `check_coverage.py --check` keeps this table
exact: an oracle, regression or invariant test file is some row's `current_test` or it is listed here,
and a file listed here that a row cites, or that is gone, fails the check too.

| file | functions | what it asserts | why it has no row |
|---|---:|---|---|
| `test_2d_gldm_regression.h` | 14 | the 14 GLDM features of the `cat2500` fixture at the production settings, `GREYDEPTH=128` and `IBSI=false` | the regression rows of the family are not written; see A.4 |
| `test_2d_ngldm_regression.h` | 1 | the 2D NGLD-matrix with IBSI mode off, cell for cell, against a published worked answer | a matrix assertion, so no feature row names it |
| `test_2d_radial_regression.py` | 1 | `FRAC_AT_D`, all 8 bins, of a uniform 20 x 20 whole slide through the file pipeline | a second config for the radial regression row (SPEC §1) - no row records it, as `scan_radial_coverage.py` takes the rows of the C++ files alone |
| `test_2d_hu_regression.py` | 4 | first-order MIN/MAX/MEAN/INTEGRATED on a CT slide in Hounsfield units | a second config for existing firstorder rows (SPEC §1 "vetted on config A") — no row records it |
| `test_3d_hu_nifti_regression.py` | 3 | the same on a 3D NIfTI volume with `scl_slope`/`scl_inter` | a second config for existing 3D firstorder rows — no row records it |
| `test_2d_hu_ct_small_pydicom.py` | 3 | first-order MIN/MAX/MEAN/INTEGRATED_INTENSITY of a real CT slice in Hounsfield units, against pydicom | an oracle assertion with no `pydicom` row and no recipe |
| `test_hu_analytic.h` | 24 | closed form of the load-time intensity map and its inverse — the stored map's shift, slope and fallbacks included — the range the scan records, the `--fpimg*` rejections, and the shared grey-level narrowing including its saturation at both maps' upper ends | analytic assertion with no row |
| `test_3d_ngtdm_pyradiomics.py` | 1 | the five 3D NGTDM features on an ellipsoid ROI, in RAM and out of core, against PyRadiomics | an oracle assertion at a config of its own, with no recipe |
| `test_3d_ngtdm_mirp.py` | 1 | the same on an ellipsoid with one isolated voxel, against MIRP | ditto |
| `test_3d_glrlm_invariant.h` | 1 | bounds on run percentage, run-length emphases and the normalised non-uniformities, per direction, over the binning schemes | an invariant with no row |
| `test_3d_morphology_invariant.h` | 5 | the 3D surface paths agree, a translated ROI keeps its features, and the mesh volume of a sphere | an invariant with no row |
| `test_imq_ooc_invariant.py` | 1 | the focus scores and saturations equal in RAM and out of core, through files | `test_imq_invariant.h` carries the rows of `imq.saturation_ooc_parity`; this file is not in their `current_test` |
| `test_physical_calibration_regression.py` | 1 | the `phys_x`/`phys_y`/`phys_z` columns of a store calibrated in nanometres equal one in micrometres | the columns are metadata, not features, so no row can name them |

### A.3 The mirror image — registry references to files that do not exist

`target_test` is the reorg destination, so a dangling entry is **backlog, not error**: it names where
an assertion is to be written or moved. **107 refs across 9 filenames** (was 204 across 14, itself
down from 256 across 17). The table below is recomputed from the registry rather than carried
forward, because the previous one had gone stale in both directions: it listed files that meanwhile
came into existence (`test_3d_glcm_regression.h`, `test_2d_intensity_histogram_analytic.h`,
`test_3d_gldzm_regression.h`, `test_2d_morphology_cellprofiler.h`) and counted `.py` targets as
missing because it looked only in `tests/`, not `tests/python/`. `test_2d_glcm_matlab.h` left the
list a third way — the ten rows that named it were demoted to `regression` and repointed at
`test_2d_glcm_regression.h` (see section C).

| target file named by the registry | rows waiting | family |
|---|---:|---|
| `test_2d_glcm_pyradiomics.h` | 28 | glcm |
| `test_2d_glrlm_pyradiomics.h` | 20 | glrlm |
| `test_2d_ngldm_mirp.h` | 19 | ngldm |
| `test_2d_gldzm_mirp.h` | 17 | gldzm |
| `test_2d_glszm_pyradiomics.h` | 10 | glszm |
| `test_2d_ngtdm_pyradiomics.h` | 5 | ngtdm |
| `test_3d_glcm_mirp.h` | 5 | glcm (3D) |
| `test_3d_glrlm_mirp.h` | 2 | glrlm (3D) |
| `test_3d_ngldm_mirp.h` | 1 | ngldm (3D) |

One genuine error, separate from the backlog: **`test_glcm.h` appeared in `current_test` on 3 rows**
although Wave 2 renamed it to `test_2d_glcm_regression.h`. **CLOSED in the glcm wave — but not by
repointing it.** The three rows are the *first-order* `ENERGY`, `ENTROPY` and `VARIANCE`, and
`test_2d_glcm_regression.h` asserts only `Feature2D::GLCM_ENERGY`/`GLCM_ENTROPY`/`GLCM_VARIANCE`, never
the bare first-order features. The reference was a name-collision artifact of the original audit scan,
so it was removed rather than renamed; each row already lists the first-order files that do assert it.
`current_test` must track renames — but a reference has to be checked for meaning before it is
carried forward, or a rename wave will preserve a claim that was never true.

Per family, how much of the destination map is already in place:

| family | rows | target exists | dangling | no target set |
|---|---:|---:|---:|---:|
| gldm ✅ | 28 | **28** | 0 | 0 |
| moments | 180 | **180** | 0 | 0 |
| neighbor | 9 | **9** | 0 | 0 |
| imq | 6 | **6** | 0 | 0 |
| radial / zernike / gabor | 3 / 1 / 1 | all | 0 | 0 |
| morphology | 113 | 107 | 6 | 0 |
| glrlm | 64 | 42 | 22 | 0 |
| glszm | 32 | 22 | 10 | 0 |
| ngldm | 38 | 18 | 20 | 0 |
| firstorder ✅ | 72 | **72** | 0 | 0 |
| glcm | 118 | 38 | 80 | 0 |
| ngtdm | 10 | 5 | 5 | 0 |
| gldzm | 36 | 1 | 35 | 0 |
| intensity_histogram | 47 | 1 | 26 | 20 |

**Done so far:** `gldm` (Wave 11, pure rename — all targets already existed) and `firstorder`
(Wave 12, which had to *create* `test_2d_firstorder_matlab.h` and move 26 assertions into it, because
column J named a file that did not exist).

### A.4 Kinds of assertion no row records

A file can back a row of one kind and assert at another as well, so A.2 alone does not show every gap.
`audit/run_scanners.py` fails when a test asserts a feature under an oracle, as a regression or as an
invariant and the feature has no row of that kind. The gaps it knows of are declared as `unclaimed` in
the family's `audit/scan_*_coverage.py`, and an entry whose gap is closed fails as well:

| family | features with no row, by kind |
|---|---|
| 2D firstorder | pydicom 4 |
| 2D glcm | ibsi 34, mirp 22, regression 60 |
| 2D glrlm | ibsi 32, mirp 32, regression 32 |
| 2D glszm, gldm | regression 16 and 14 |
| 2D moments | regression 32 |
| 2D morphology | analytic 2, regression 36, invariant 8 |
| 2D intensity_histogram | analytic 4, regression 26, invariant 6 |
| 2D neighbor | regression 2, invariant 3 |
| 2D radial, zernike | invariant 3; regression 1 and invariant 1 |
| 3D glcm | regression 60 |
| 3D morphology | regression 2 |
| IMQ | invariant 2 |

The intensity histogram also declares four `_VAL` deviation features under `ibsi`, and that entry is
not a gap: IBSI publishes no value for them, and `test_2d_intensity_histogram_ibsi.h` holds them to the
published `_IDX` values, which have rows.

---

## B. Tests that never run — 15 functions plus 13 config-gated cases

### B.1 In files `test_all.cc` never includes — 14 functions, zero execution

Seven 3D snapshot files were written but never wired in (MIGRATION §5.10 "systemic orphan
finding"). Six have since been wired in by their families' waves; one remains. An orphaned file
compiles nowhere, so it cannot even fail.

| file | dead functions |
|---|---:|
| `test_3d_gldm_regression.h` | 14 |

Closed so far:

| file | functions | closed by |
|---|---:|---|
| `test_3d_firstorder_matlab.h` | 35 | the 3D first-order wave — wired in, and four pins failed or were wrong on first execution |
| `test_3d_firstorder_regression.h` | 1 | the same wave |
| `test_3d_glcm_regression.h` | 25 | the 3D GLCM wave |
| `test_3d_glrlm_regression.h` | 16 | the 3D GLRLM wave |
| `test_3d_glszm_regression.h` | 16 | the 3D GLSZM wave, which had to re-pin all sixteen of its goldens first |
| `test_3d_ngtdm_regression.h` | 5 | the 3D NGTDM wave, which also had to give the file an `NGTDM_RADIUS` |

The NGTDM and GLSZM ones say what the risk here actually is. The settings vector the NGTDM file
carried left `NGTDM_RADIUS` at 0, so every one of its five assertions would have compared against
NaN on its first run; the GLSZM file set `GREYDEPTH=64` and left `GLSZM_GREYDEPTH` at 0, and at
those settings every one of its sixteen pins is wrong by between 1.6x and 1.5e6x
(`audit/glszm_3d_pyradiomics_vetting_report.md`). An orphan is not merely untested, it is untested
*at settings nobody has ever executed*.

The remaining one is listed in `current_test` for its family's rows — so the registry still credits
coverage to assertions that have never executed. Whether to wire it in or delete it is a behavioural
decision (it may fail on first run) and belongs to that family's wave, not to a rename.

### B.1.1 Wired, registered, and asserting nothing — CLOSED for gldm

A fourth way a test can fail to test: it runs, it is registered, and it compares nothing.
`test_2d_gldm_regression.h` held 14 cases and a 14-entry golden table, and
`assert_gldm_feature_regression()` computed the feature, called `save_value()` and returned — no
comparison. All 14 passed as long as `calculate()` did not throw, and the table was referenced
exactly once, by its own declaration. **Closed:** the comparison was added and the table renamed
`gldm_2d_regression_ref_vals` per §6.3.1.

The pinned numbers did not survive contact: all 14 failed on first run. They dated from 01/18/23
and matched neither current output nor the IBSI table next door, and two different features
(`GLDM_SDE`, `GLDM_LGLE`) carried the identical value `0.419444` — a table nothing reads is a table
nothing corrects. They were re-derived from current output at full precision, so the file is now an
honest drift guard on the `cat2500` fixture, which no other GLDM test covers.

Worth a sweep rather than a spot fix: any `assert_*` helper whose body ends without an
`ASSERT_`/`EXPECT_` on a value has this shape.

### B.2 In wired files but never registered — 1 function

| file | function |
|---|---|
| `test_3d_glcm_pyradiomics.h` | `test_3d_glcm_jvar_pyradiomics` |

A complete assertion with no `TEST()` entry — a missing registration, most likely an oversight
when the surrounding cases were added. Enabling it may fail, so treat as triage.

Not dead, listed to avoid double-counting: `assert_gldzm_matrix_ibsi`,
`assert_ngldm_matrix_ibsi_mode`, `assert_ngldm_matrix_nonibsi_mode` take no arguments and have no `TEST()`
of their own, but each is called by a registered case — they are helpers wearing a `test_` prefix.

### B.3 Registered but excluded by a build flag — 75 cases

Not dead; they run only where the feature is compiled in. A CPU/tiff-only build silently omits them,
so a green local run is not a green matrix.

| flag | cases |
|---|---|
| `USE_ARROW` | `TEST_ARROW_IPC_MECHANICS`, `TEST_ARROW_PARQUET_MECHANICS`, `TEST_ARROW_FILE_NAMING_MECHANICS`, `TEST_ARROW_IPC_UNOPENABLE_PATH_MECHANICS`, `TEST_ARROW_PARQUET_UNOPENABLE_PATH_MECHANICS` |
| `OMEZARR_SUPPORT` | the 61 `TEST_*OMEZARR*_MECHANICS` cases in `test_all.cc`; `TEST_OMEZARR_V3_ZSTD_MECHANICS` also needs `WITH_ZSTD` |
| `DICOM_SUPPORT` | `TEST_2D_HU_LOADER_DICOM_{U16,I16}_PRESERVE_MECHANICS`, `TEST_2D_HU_LOADER_DICOM_CT_SMALL_{PRESERVE,BASELINE}_MECHANICS`, `TEST_2D_HU_LOADER_DICOM_FRACTIONAL_SLOPE_{ROUNDS_UNDER_PRESERVE_HU,TRUNCATES_WITHOUT_ROUND_OFFSET}_MECHANICS`, `TEST_2D_HU_DICOM_FRACTIONAL_SLOPE_LOAD_PATH_MECHANICS` |
| `HAVE_ZLIB` | `TEST_IO_NIFTI_GZ_{READS_AS_UNCOMPRESSED,DAMAGED_REFUSED}_MECHANICS`; without zlib both are reported as skipped |

### B.4 Python tests skipped at runtime

- `test_2d_hu_regression.py`, `test_3d_hu_nifti_regression.py`, `test_2d_hu_ct_small_pydicom.py` — module-level
  `skipif` when their committed fixtures are absent.
- `test_2d_morphology_invariant.py`, `test_2d_glcm_pyradiomics.py`, `test_2d_gldm_pyradiomics.py` — skip when the
  canonical ROI cannot be parsed out of `test_data.h`. **A skip here silently removes an oracle
  assertion**; these should fail rather than skip, since the fixture is committed.
- `test_nyxus.py` — one case is skipped on Python 3.12, one is `skip_ci`, and `test_arrow_ipc_mapped_file_raises`
  runs on Windows only, the one platform that refuses to truncate a memory-mapped file.

---

## C. Oracle assertions with no recorded provenance

SPEC §6.4 requires tool + version + exact config + generator path at every pinned oracle golden.
Surfaced by Wave 12 and not yet satisfied:

| site | assertions | what is missing |
|---|---:|---|
| `test_2d_firstorder_matlab.h` | 34 | all 34 are MATLAB values (`oracle_3p_matlab_*` named the tool, `oracle_3p_builtin_*` meant MATLAB's built-ins). Missing: MATLAB version, exact config, generator path — the numbers are here, the reproduction recipe is not |

Closing these means writing tool + version + config + generator down at each assertion site, ideally
by regenerating through the harness so the values become reproducible.

The 3D first-order provenance gap is closed: its 29 MATLAB goldens now have an R2026a generator.
`3MEDIAN_ABSOLUTE_DEVIATION` and `3ROBUST_MEAN`, which MATLAB defines differently, are vetted against
MIRP (`firstorder3d.mirp_statistics`). `3COVERED_IMAGE_INTENSITY_RANGE` has no MATLAB counterpart; it
is vetted against its closed form (`firstorder3d.covered_range_analytic`), and the ut phantom pin is
kept as a regression.

**`test_2d_morphology_cellprofiler.h`'s six assertions are closed by running the tool, and one of
them did not survive it.** Two grades of gap sat in this section and they were never equally
serious: for the MATLAB rows the values *are* the oracle's and only the reproduction recipe is
absent, whereas here even that much was unestablished — nothing in the tree showed the numbers had
ever come from CellProfiler, so the entry recorded an unproven claim rather than an unreproducible
one. That is what made it worth running first. `gen_morphology_cellprofiler.py` drives CellProfiler
4.2.8 `MeasureObjectIntensity` on the shape2d fixture; five of the six reproduce to 5.2e-8 relative
(the residual is CellProfiler's float32 image storage, nothing else) and now carry tool, version,
module, config recipe and generator. The sixth, `EDGE_STDDEV_INTENSITY`, does **not** reproduce and
is demoted to `regression`. What is left in the table above is the MATLAB kind of gap only.

**`EDGE_STDDEV_INTENSITY`: the one that did not survive.** Both tools take the same 18 edge pixels —
that much is exact, and the integrated sum agrees to the digit. They then use different estimators:
Nyxus divides the variance by n-1 (`Moments4::std()` returns `sqrt(M2/(n-1))`), CellProfiler by n. So
the two answers differ by exactly `sqrt(n/(n-1))` = 1.0289915 at n=18 — 16.769194 against
16.296728. That is a definitional gap, not a tolerance one, and no band that admits it would be
honest. The row is now `regression` with `candidate_oracle=cellprofiler (MeasureObjectIntensity)`
and `flag=estimator-divergence`.

Worth being exact about why the old assertion passed, because the obvious answer is wrong: it was
**not** that the inherited 0.1% band was loose enough to swallow the gap. The gap is 2.9% relative,
29 times that band, so 0.1% would have caught CellProfiler's value comfortably. It passed because
the golden it compared against was the *Nyxus* number — the assertion was labelled `cellprofiler`
while judging Nyxus against itself, which is exactly the condition §C exists to surface. Tightening
the band was still right, but it fixes a different problem from the one that hid this.

The estimator is a decision Nyxus has since taken: the default dispersion names keep the
sample (n-1) estimator, and each one a reference tool defines also has a `_BIASED` code with n.
`EDGE_STDDEV_INTENSITY_BIASED` is CellProfiler's `StdIntensityEdge`, and it is vetted against it on
this fixture at the same 1e-6 band as its siblings. `EDGE_STDDEV_INTENSITY` stays `regression`, and
the generator still checks the n vs n-1 ratio as an identity, so neither side can drift unnoticed.

**`test_2d_glcm_matlab.h` was a different case, and is now closed by demotion.** Its own header
declared its provenance gap tracked here, but this section never listed it, and the gap was not the
missing kind. The other entries hold MATLAB values with no recipe; that file held **no MATLAB values
at all**. Its ten functions called `assert_glcm_feature_regression` on the regression file's fixture,
against the regression file's snapshot table, at the regression file's 1% tolerance — nothing but the
names separated them from a regression assertion. The table cannot be MATLAB's, because it pins Nyxus
output and was refreshed in 2026-06 to follow a Nyxus bug fix; and three of the five features
(`ASM`, `ENERGY`, `CORRELATION`) sit in the transpose-sensitive group measured to diverge from a
symmetric-matrix tool by 3.7% and more. The rows read `source=tracker` with no recipe and no
tolerance, so the claim was inherited from a spreadsheet, never executed. The ten assertions moved
into `test_2d_glcm_regression.h` as `_regression` (no coverage lost — no other file asserted them)
and the ten rows now read `status=regression`, `candidate_oracle=matlab (graycoprops)`,
`flag=unproven-reference`.

Re-vetting them needs goldens from `graycoprops` itself — the five map onto its four properties
(Contrast, Correlation, Energy, Homogeneity). Note for whoever picks it up: the Octave harness cannot
do it as it stands. Octave's `image` package ships `graycomatrix` but **not** `graycoprops`, so this
one needs real MATLAB, or a checked-in reimplementation of the four published formulas recorded
honestly as `oracle=analytic` rather than as `matlab`.

**`tests/python/test_2d_gldm_pyradiomics.py` was a third variant, and is now closed by renaming.**
Unlike the two above, its three pinned numbers *are* PyRadiomics output and reproduce exactly. What
it lacked was a matching configuration: it ran Nyxus at the production default (`ibsi=false`, MATLAB
grey binning at `coarse_gray_depth=64`) against a PyRadiomics run binning at `binWidth=1`, so the two
built their dependence matrices over different level assignments. Measured disagreement runs from
1.3% to **108%** (`GLDM_SDLGLE`), and the file's `rel=0.15`/`rel=0.20` bands were wide enough to pass
all three assertions anyway. Per SPEC 5 a tolerance cannot absorb a configuration mismatch, so the
file is not an oracle test at any band. Its real subject — the bug #14b background-pollution guard on
the production path, which the IBSI-mode oracle tests cannot reach — is a SPEC 2 mechanics test, and
it is renamed `test_2d_gldm_mechanics.py` and re-pinned against Nyxus' own values at `rel=1e-9`. The
family's oracle assertions live on the IBSI phantom in IBSI mode, where the two tools agree to
9.8e-16 (`audit/gldm_2d_pyradiomics_vetting_report.md`).

**The shape to look for:** an oracle-named test whose *values* are genuinely the tool's, asserted at a
band far wider than the tool's own precision. The width is the tell — a band sized to the
disagreement rather than to the measurement is recording a config mismatch nobody chased down.

**`test_2d_gldzm_ibsi.h` held four Nyxus snapshots under an `_ibsi` name, and is now split.** The
table mixed fourteen 3-significant-figure published values with four numbers carried to sixteen
digits -- `GLDZM_SDLGLE`, `GLDZM_GLM`, `GLDZM_ZDM`, `GLDZM_ZDV` -- each matching Nyxus' own output
exactly. The IBSI reference manual does not publish at that precision, which is what identifies
them; two were also simply wrong, by 5.3% and 60% against mirp. `SDLGLE` and `ZDV` are now vetted
against mirp at the exact tier, and `GLM`/`ZDM` against their closed form in
`test_2d_gldzm_analytic.h` -- neither is an IBSI GLDZM feature and mirp exposes no column for either.

**The digit count is the cheap tell.** A published consensus value has three significant figures. An
entry in an `_ibsi` table carrying sixteen was pasted from a run, not transcribed from the manual,
and the only question left is whose run. Worth grepping every `*_ibsi.h` table for long literals
before trusting it; here it took a 60% error and a family-wide ±50% tolerance to surface one. See
`audit/gldzm_2d_ibsi_vetting_report.md`.

**The ten 2D GLSZM rows waiting on `test_2d_glszm_pyradiomics.h` are closed, pinned against mirp
with PyRadiomics corroborating.** That target file never existed; the ten rows had claimed
`oracle=pyradiomics` against it since the tracker was imported, while the six other rows in the
family claimed `ibsi` against a file that does exist. Both tools were run: mirp 2.6.0 and
PyRadiomics 3.0.1 agree with each other to **7.0e-16** on all 80 quantities and agree with Nyxus to
within 2.0e-16 relative on fifteen of the sixteen features, so all sixteen rows are now
`oracle=mirp` -- fifteen at SPEC §7's exact tier, an absolute 1e-9 band -- asserted per slice as
well as on the four-slice mean, with the published-consensus file staying alongside at `rel=1e-2`. `GLSZM_ZE` is the sixteenth: it asserts at `rel=4e-3`, the measured cost of
taking its logarithm through `fast_log10` rather than a double `log2`, and it misses both tools by
the same amount so it is not a convention difference. Only mirp's values are pinned — a second table
identical to the first to 7e-16 would be redundancy, not coverage. See
`audit/glszm_2d_mirp_vetting_report.md`.

**Do not close a dangling `target_test` by swapping the oracle without running the one that was
claimed.** Had mirp alone been run here, the row would have moved from an unbacked `pyradiomics`
claim to a backed `mirp` one with the question of whether the two agree never asked — and on this
family that question is what proves the one disagreement is Nyxus' logarithm rather than a mirp
convention.

**Two further errors in the same sixteen rows, both corrected.** `current_test` listed
`test_3d_glszm_regression.h` and `test_3d_glszm_pyradiomics.h` — **3D files on 2D rows**, neither of
which asserts a single 2D feature. And the note recording that `test_3d_glszm_regression.h` is
orphaned (no `#include` in `test_all.cc`, so none of it ever runs) was carried on the **2D** rows,
where correcting them would have silently erased it; it is a 3D GLSZM problem, the 3D rows still
carry it, and it is restated in `audit/glszm_2d_mirp_vetting_report.md` so the 3D re-vet inherits
it.

**A drift guard at ±1% had stopped guarding.** `test_2d_glszm_regression.h` pins Nyxus' default-mode
output on the same fixture -- a config nothing vets, so a snapshot is the right kind of test for it
-- and it asserted at ±1%. Under that band `GLSZM_SALGLE` had drifted 1.6e-3 from its pin without
failing. The pins are re-recorded at full precision at `agrees_gt`'s `rel=1e-3` default. A
self-recorded snapshot asserted at ±1% is not a drift guard; it is a shape check that happens to
carry numbers.

**An oracle-suffixed test asserted a feature the registry says has no oracle (2D neighbour).**
`test_2d_neighbor_percent_touching_enclosed_analytic` lived in `test_2d_neighbor_analytic.h` and
asserted `PERCENT_TOUCHING`, whose registry row then read `status=regression` with an empty
oracle. Every coverage scanner in this tree -- `check_test_names.py`, `report_feature_tests.py`, the
per-family `scan_*` scripts -- attributes an oracle from the test function's **name suffix**, so a
scan would have credited the feature with `oracle=analytic`. What the function actually asserts are
bounds (`0 <= PT <= 100`, and exactly 100 for a fully enclosed ROI), which SPEC 4.4 classes as
invariants, not oracle comparisons. Moved to `test_2d_neighbor_invariant.h` under `_invariant` names.
**The name is the claim** -- when a bound assertion needs a home, an oracle file is the wrong one.

**Both 2D neighbour generators validated themselves rather than the headers they feed.** Each carried
a hardcoded copy of the goldens (`PINNED` / `CP_VETS`) and compared its fresh run against that copy,
so editing a golden in either header would not have been caught by anything. `gen_neighbor_analytic.py`
also named the wrong file: its comment and banner both said `test_2d_neighbor_regression.h`, which
those goldens had already been moved out of. Both now parse the header they feed, verify every pin,
report any feature they produce that the header fails to pin, and exit non-zero. See
`audit/neighbor_2d_analytic_vetting_report.md`.

**And both kept their own transcription of the fixture they run on.** The `neighborhood2d_scene_labels`
scene was pasted into each generator as a `SCENE` list, so a `test_data.h` edit would have left both
oracles happily reproducing the old scene and the headers still "verifying" against it. Both now read
the array out of `test_data.h`, the way `gen_morphology_skimage.py` and the IBSI-phantom generators
already do. **A generator that does not read the fixture is not running the same experiment as the
test it feeds.** The two `gen_imq_*` generators this paragraph named as still carrying the same
shape - a transcribed `IMG` matrix *and* a hardcoded `NYXUS` golden dict - now read both the fixture
and the pins out of the tree, and one of the two things that hid behind the self-comparison was a
real mispin: `MAX_SATURATION` was pinned at Nyxus' `16/96` under a comment crediting CellProfiler,
whose own double is one ulp higher. At the generator's `TOL=1e-6` that was three orders below
anything it looked at. Each family should still check its own `gen_*` for pasted pixel data as it is
revisited.

**The `config_recipe` column was a pointer nobody resolved.** `check_coverage.py` validated
`benchmark` (`validate_benchmarks`) and `test_name` (`validate_test_names`) and had no validator for
the third pointer column at all, so a row could name a SPEC 5 recipe that had never been written and
every checker stayed green. Turning the check on found four dangling ids across three families: the
two `imq.*` ids (4 rows), `glrlm.ibsi_ng128` (32 rows - the id `test_2d_glrlm_common.h` has named in
a comment since the family was vetted, whose `config_recipes.md` section was never added), and a
**prose sentence** sitting in the column on 38 firstorder/radial/zernike rows ("Not mode-specific.
Any disagreement is a definition, coordinate-frame, ..."). All four are closed: the three real
recipes are written, and the prose moved to `notes`, where it was always a note. `validate_config_recipes`
now fails on a fifth.

**A helper-block boundary bug over-credited coverage in the per-family scanners.** The shared
`helper_features()` logic bounded a python helper's body at the next *helper* rather than the next
top-level `def`, so the last helper in a file swallowed every test function below it, absorbed every
feature name in the file, and passed the lot to each test that called it. In the 2D neighbour family
that credited a `PERCENT_TOUCHING`-only test with `NUM_NEIGHBORS` and `CLOSEST_NEIGHBOR1_DIST`. Fixed
in `audit/scan_neighbor_coverage.py`; **the same logic is copied in the other per-family `scan_*`
scripts and should be corrected there as each family is re-vetted.**

**The five 2D NGTDM rows waiting on `test_2d_ngtdm_pyradiomics.h` are closed, pinned against mirp
with PyRadiomics corroborating.** That target file never existed; the five rows had claimed
`oracle=pyradiomics` against it since the tracker was imported, with an **empty tolerance column**
and a prose sentence where the `config_recipe` id belongs. Both tools were run: mirp 2.6.0 and
PyRadiomics 3.0.1 agree with each other to 1.6e-16 and reproduce Nyxus to 3.6e-15 absolute /
3.2e-16 relative on all five features across all four slices. All five rows are now `oracle=mirp` at
SPEC §7's exact tier -- an absolute 1e-9 band -- asserted per slice as well as on the four-slice
mean, with the published-consensus file alongside at `rel=1e-2`. `current_test` also listed two **3D**
files on every 2D row, neither of which asserts a 2D feature. See
`audit/ngtdm_2d_mirp_vetting_report.md`.

**One row cannot describe two configurations.** The same five rows also listed
`test_2d_ngtdm_regression.h` -- `IBSI=false` at `NGTDMFeature::n_levels=100`, a different quantity on
the same fixture -- and `test_2d_ngtdm_mechanics.h`, which pins no reference value at all, under a
`config_recipe` that names only the IBSI point. Splitting them is what the registry's rule of one row
per assertion asks for: the default-mode snapshots get their own recipe, `ngtdm.default_fbn100`, and
their own five `status=regression` rows, and the mechanics file is cited by neither. **The same shape
is worth grepping for elsewhere:** a `current_test` listing a `_regression.h` beside an oracle file on
a row whose recipe names one config is describing two.

**A static feature setting was being assigned and left, and nothing said so.**
`NGTDMFeature::n_levels` is a `static int` shared by every test in the binary.
`test_2d_ngtdm_regression.h` set it to 100 and never restored it, and no other NGTDM test set it at
all. That is not a live defect -- in IBSI mode `ngtdm.cpp` forces the grey-binning info to 0, so the
IBSI and mirp assertions are immune, which `test_2d_ngtdm_mechanics.h` now asserts bit-exactly rather
than leaving to inspection. But outside IBSI mode the static is decisive: the same fixture gives
`NGTDM_CONTRAST` 4256.76 at 100 levels and 8889.93 at the default 0, so any future non-IBSI NGTDM
test placed after the regression one would silently inherit a grey count nobody chose for it. The
shared fixture now takes the value as a parameter and restores whatever it found.
**`GLRLMFeature::n_levels` is assigned the same way in `test_2d_glrlm_regression.h`** and should get
the same treatment when that family is next touched.


### IMQ paths no assertion reaches

Recorded from reading the source, not from measurement - nothing in the tree exercises them, which
is the point. Full detail in `matrix/imq.md`. The cells that used to sit here moved out of this
table once an assertion reached them: `POWER_SPECTRUM_SLOPE` past the size guard is vetted against
CellProfiler in `test_imq_cellprofiler.h`, and so is `SaturationFeature` on a constant ROI and on a
narrow mask; its out-of-core path is held equal to the in-RAM one.

**The out-of-core row below stays open on purpose.** It is a source defect, carried by the follow-up
scoped at the end of `matrix/imq.md`. The focus scores and the saturations are not in it: their
out-of-core path shares its code with `calculate()` and is held bit-equal to it by `test_imq_invariant.h` and
`tests/python/test_imq_ooc_invariant.py`, the harnesses the follow-up can reuse.

| site | what is uncovered | why it matters |
|---|---|---|
| `PowerSpectrumFeature::osized_calculate()`, `SharpnessFeature::osized_calculate()` | the whole out-of-core path | both are empty `{}` bodies overriding the base's pure virtual, and `FeatureMethod::osized_scan_whole_image()` calls the no-op and then `save_value()` regardless. Neither class gives its member a default initializer or assigns one in a constructor, so an oversized ROI publishes `POWER_SPECTRUM_SLOPE` and `SHARPNESS` from indeterminate doubles |

## D. Registry rows that contradict themselves

Found while placing assertions by column J. Each needs a registry decision, not a code change:

| row | `oracle` (E) | `target_test` (J) | what the tree actually holds |
|---|---|---|---|
| 2D `UNIFORMITY` | pyradiomics | `test_2d_firstorder_regression.h` | **RESOLVED.** A pyradiomics assertion already exists in `test_2d_firstorder_pyradiomics.h`, so column J was stale: repointed there, no code moved. The MATLAB-valued assertion in `test_2d_firstorder_matlab.h` is a *second* assertion at the MATLAB config and needs its own row per SPEC §3. |
| 2D `ENTROPY` | pyradiomics | `test_2d_firstorder_regression.h` | **RESOLVED.** Also already asserted in `test_2d_firstorder_pyradiomics.h`; column J repointed, no code moved. The snapshot in the regression file is the drift guard on the default config. |
| 2D `moments` ×40 | skimage | `test_2d_moments_regression.h` | **RESOLVED in Wave 13.** All 40 were already asserted in `test_2d_moments_skimage.h`; only the registry was stale, so `target_test` was repointed there and no code moved. This is the common case of the class: the assertion was migrated in an earlier wave and column J was never updated. |
| 2D `ngldm` x19 | mirp | `test_2d_ngldm_mirp.h` | **RESOLVED.** 17 of the 19 are asserted against MIRP in `test_2d_ngldm_mirp.h` and against the IBSI consensus values in `test_2d_ngldm_ibsi.h`. The other two, `NGLDM_GLM` and `NGLDM_DCM`, are not IBSI features; their rows read `analytic` and they are asserted against their closed form in `test_2d_ngldm_analytic.h`. |
| 3D firstorder x18 | matlab | `test_3d_firstorder_regression.h` | **RESOLVED.** MATLAB R2026a produces 29 feature goldens, now generated by `gen_firstorder3d_matlab.m` and asserted from the wired MATLAB header. `3MEDIAN_ABSOLUTE_DEVIATION` and `3ROBUST_MEAN`, which MATLAB defines differently, are vetted against MIRP (`firstorder3d.mirp_statistics`). `3COVERED_IMAGE_INTENSITY_RANGE` has no MATLAB counterpart; it is vetted against its closed form (`firstorder3d.covered_range_analytic`) and its ut phantom pin is kept as a regression. Thirteen features already covered by PyRadiomics have separate MATLAB rows. |

The general form: **a `vetted` row whose `target_test` names a `_regression` file** is asserting that
its oracle evidence lives outside the tree. That is legitimate but should be explicit — a `source` or
`notes` entry saying "external harness" — rather than inferable only by opening the file.

## E. Vetted, but not against a second implementation of the feature

A `vetted` row means an external tool was run and agreed. It does not always mean the tool computes
the *whole* feature — sometimes it supplies one stage and the rest of the pipeline is Nyxus' own
definition, reproduced in the generator. That is a weaker claim than the token suggests, and it is
worth listing separately so nobody reads the coverage percentage as more than it is.

| family | what the oracle actually supplies | what would close it |
|---|---|---|
| 2D `gabor` (`GABOR`, both recipes) | scikit-image supplies the **kernel**, cross-checked against the canonical closed form at ≤1.1e-16. The WND-CHARM count-ratio **score** has no scikit-image equivalent and is reproduced from Nyxus' own definition; the `f0=0` kernel is analytic, since `gabor_kernel` cannot express frequency 0. Measured: scoring off skimage's own filtering instead moves values by up to 1.005 (`audit/gabor_2d_skimage_vetting_report.md` §4.1) | `wndcharm` — SPEC §4 names it and `feature2djava` as the highest-value oracles for the Nyxus-original features (Gabor, Zernike, Tamura, radial, chords), because Nyxus descends from WND-CHARM. Neither is built in this tree |
| `imq` (`LOCAL_FOCUS_SCORE`) | OpenCV supplies the **Laplacian and the population variance** of each tile — the filtered image is checked cell for cell, residual exactly 0 — but the **tile grid** is Nyxus': `get_local_focus_score()` cuts the ROI into a `scale × scale` grid of `(height/scale) × (width/scale)` tiles, leaves any leftover row or column in no tile, and averages the tile scores. The generator reproduces that grid rather than taking it from a tool, so the oracle vets `mean(var(Laplacian(tile)))` *conditional on* the grid. Which tiles take part is pinned analytically in `test_imq_analytic.h`: a single spike's tile score is `20v²/P` in closed form, and the spike is placed in each tile in turn. The leftover row and column, and an ROI too thin for any tile, are Nyxus conventions rather than closed forms, pinned as mechanics in `test_imq_mechanics.h`. `FOCUS_SCORE` is not in this position — cv2 computes the whole of it | nothing external: no tool implements Nyxus' tile grid, because it is not a published convention. The analytic tests are what pins it |
| 2D and 3D `firstorder` (`ROBUST_MEAN`, `3ROBUST_MEAN`; recipes `firstorder2d.mirp_statistics`, `firstorder3d.mirp_statistics`) | MIRP supplies the **percentiles** and the **mean**, but has no robust-mean column: the generator selects the samples in MIRP's [P10, P90] and runs MIRP again on them. MIRP confirms the selection, since `stat_mad` over it equals the ROI's `stat_rmad` exactly. `MEDIAN_ABSOLUTE_DEVIATION` is not in this position — `stat_medad` is the whole of it | a tool that reports the mean of the [P10, P90] samples. The hand-worked closed form (`firstorder2d.robust_stats_analytic`, `firstorder3d.robust_stats_analytic`) covers the whole feature |
| 2D `morphology` (`ALLCHORDS_MEDIAN`, `ALLCHORDS_MEAN`, `ALLCHORDS_MODE`, `ALLCHORDS_STDDEV`) | imea computes the whole feature, but from **every run** of a line where Nyxus takes the **longest run** of each column. The two are the same set only on a ROI whose every line is one run at every rotation, so the oracle vets the four on a solid rectangle (`morphology.chord_rectangle`) and not on a curved outline: on a disk joined with an oblique ellipse imea's mean chord is 25.1 against Nyxus' 27.7, and 27.7 when imea's own longest run per line is taken | an oracle that takes one chord per line |
| 2D `morphology` (every `MAXCHORDS_*` and `ALLCHORDS_*` code) | imea is compared on rasters **under 200 pixels wide** only. On a wider one Nyxus reads every `floor(width/100)`-th column and imea every line, so no oracle covers the chords of a large ROI, apart from the closed forms on a 130 × 400 bar: `MAXCHORDS_MIN` and `MAXCHORDS_MIN_ANG`, and a bound of [400, 421] on `MAXCHORDS_MAX`. On that bar imea's `ALLCHORDS_MEAN` is 154.594 against Nyxus' 180.795, 17% apart. Every code but those two minima is pinned there, and all 16 on a whole slide of that size, as regression rows that endorse nothing (`morphology.chord_wide_raster`, `morphology.chord_wholeslide`) | a decision on the column step |
| 3D `ngldm` at `ngldm3d.mirp_samelevels` (16 features vs MIRP, `3NGLDM_GLM` and `3NGLDM_DCM` vs their closed form) | The references supply the **dependence matrix and the features**. The **grey levels** at `GREYDEPTH=64` are Nyxus' own binning, reproduced in numpy by the generators, so no reference judges that binning (`audit/ngldm_3d_mirp_vetting_report.md`). `ngldm3d.mirp_ibsi_rawlevels` is not in this position: there the raw intensity is the level | Nyxus binning over the ROI's own intensity range, which would put it and MIRP on one ladder (`matrix/ngldm3d.md`, *What is left*) |

The registry records the split where it can: `scan_gabor_coverage.py`'s GABOR note in
`report_output.csv` names the analytic half, and both `oracle_coverage.csv` rows spell it out in
`notes`. `imq`'s split lives in the `scan_notes` column `scan_imq_coverage.py` contributes to
`report_output.csv`, and in the `LOCAL_FOCUS_SCORE` registry row's `notes`. The `oracle`
column itself holds one SPEC §4 token by construction, so `notes` is where the narrowing has to live
— the same arrangement SPEC §4 documents for `matlab`.

Add a row here whenever a family is promoted on a partial-pipeline oracle, rather than letting the
distinction live only in a vetting report.

## F. Features whose pinned value violates a bound their definition forces

A drift guard pins what the code produces. When that value is outside the range the feature's own
definition allows, the pin is still the right thing to assert — it detects change — but the row is
not merely "unvetted", it is known-wrong, and the registry says so in `flag`.

No feature is in this section today.

`COVERED_IMAGE_INTENSITY_RANGE` and `3COVERED_IMAGE_INTENSITY_RANGE` are bounded by 1 by
construction: `SlideProps::covered_intensity_range` divides the ROI's grey-level range by the
slide's, the slide's ends put through the same forward map the loader stored the ROI with, and that
map is monotone. The slide's range is every pixel's, masked or not. The closed form, which lies within
the bound, is asserted by `test_2d_firstorder_analytic.{h,py}` and `test_3d_firstorder_analytic.{h,py}` on
fractional slides off the offset map's grid. On `ut_inten.nii` ROI 57 spans `[0, 2000]` of the
volume's `[-1024, 2000]`, and `test_3d_firstorder_regression.h` pins 2000/3024.

---

## G. Code paths whose two implementations are required to agree

`CLAUDE.md` states the rule these rows are measured against: "the in-RAM path and the out-of-core
path must produce identical values." Where they do not, the gap is a defect rather than a
convention, and the registry says so in `flag=impl-defect`. No 2D contour row carries that flag:
the out-of-core contour is the in-RAM one, and every contour-based feature agrees across the two
paths.

| feature | in-RAM | out-of-core |
|---|---:|---:|
| 2D `PERIMETER` | 131.88225099390849 | 131.88225099390849 |
| 2D `DIAMETER_EQUAL_PERIMETER` | 41.97942430353313 | 41.97942430353313 |
| 2D `ROI_RADIUS_MEAN` | 6.047026418093836 | 6.047026418093836 |
| 2D `ROI_RADIUS_MEDIAN` | 5.0 | 5.0 |

Measured on `bench_disk64_diagonal_boundary`. `ContourFeature::calculate()` and
`ContourFeature::osized_calculate()` trace the same borders, the second on the padded image held on
disk, and measure them with the same `measure_contour()`; `RoiRadiusFeature` takes
`sqrt(exact_min_sqdist(K))` over every ROI pixel on both paths, against that contour in absolute
image coordinates. `tests/python/test_2d_ooc_invariant.py` asserts the agreement on this disk and,
for every column but the neighbour features, on eight further fixtures; the gtest
`TEST_2D_CONTOUR_OUT_OF_CORE_TRACES_THE_SAME_BORDERS_INVARIANT` requires the two contour builders to
return identical borders.

**What the disk discriminates.** On it the contour has 112 pixels and a length of 131.882, so a path
that counted contour pixels for `PERIMETER` reads 112.0; its bounding box starts at (12, 12), so a
contour left relative to the bounding box reads `ROI_RADIUS_MEAN` 7.4236 and `ROI_RADIUS_MEDIAN` 7.0.
Either fails the invariant.

**The general lesson for path-equality tests.** `test_2d_ooc_invariant.py` also asserts
`*ALL_MORPHOLOGY*` equality on a full-image **rectangle**. Around a rectangle every contour step is an
axis-aligned unit step, so the pixel count and the Euclidean sum are the same number, and its
bounding box starts where the image does: that shape cannot tell a pixel count from a length, nor a
relative contour from an absolute one. A fixture that is symmetric in the axis under test proves
nothing about it. Cell table: `matrix/morphology.md`.

---

## H. Changes covered by something other than a test assertion

Recorded here so they are a documented decision rather than an apparent oversight. Both came out
of the #397-#400 IO stack's review rounds.

| change | why no test asserts it | what does cover it |
|---|---|---|
| `OocBinnedVolume` takes its binner as a template parameter rather than a `std::function` (`3d_ooc_volume.h`) | behaviour-neutral by construction: the same binning function is called on the same voxels in the same order, so no observable value, count or ordering differs. A test could only assert that the call inlines, which is a property of the build, not of the code | the seven out-of-core texture families' value-parity tests, which compare out-of-core against in-RAM voxel for voxel. They pin that the change altered nothing, which is the whole claim |
| the in-RAM 2D whole-slide pass reporting a failed scan to its caller (`featurize_wholeslide` -> `featurize_triv_wholeslide`) | the pass fails only on a tile the loader cannot read. The grid overrun that used to produce one is fixed, so reaching it now needs a fixture whose tiles are corrupt in a way that survives `open()` | nothing asserts this link directly. The links on either side of it are covered: `TEST_2D_WSI_THREAD_UNOPENABLE_SLIDE_MECHANICS` pins the one above it (a slide whose loader will not open is refused, with no row written), and `test_cli_wholeslide_exits_nonzero_when_the_slide_cannot_be_featurized_mechanics` pins everything below it, from the oversized refusal through `worst_rv` to the process exit code. The scan the link carries is covered for both its grid walk and its resampling by `TEST_3D_LAYOUTA_ANISOTROPIC_TILE_INDEX_MECHANICS` and `TEST_3D_LAYOUTA_ANISOTROPIC_RESAMPLING_MECHANICS` on the 2.5D twin of the same loop |
| the loader-release fixes: `close()` on a refusal, before the interrupt `throw`, and per ROI in the oversized loop (`phase1.cpp`, `phase2_3d.cpp`, `phase2_25d.cpp`, `phase3_3d.cpp`) | a leak changes no value and throws nothing, so no assertion in the suite can fail on one. Only a leak checker can see it | the `AddressSanitizer` CI job (`.github/workflows/asan.yml`) runs the gtest suite with `detect_leaks=1`, so a regression fails CI. Before that job existed these were covered only by the pre-commit ASan gate on the ubtest fleet, which guards what lands but not what happens afterwards |

---

## Summary

| | count |
|---|---:|
| test files no registry row references | 43 (12 of them assert feature values → A.2) |
| functions in those files | 178 |
| registry rows whose `target_test` is not yet written (backlog) | 256 refs / 17 files |
| stale `current_test` refs (rename drift, must fix) | 3 |
| functions that never execute (unwired) | 14 |
| functions that never execute (unregistered) | 1 |
| cases gated by a build flag | 13 |

The reorg waves should close A.2 and A.4 (add the missing rows) and decide B.1/B.2 per
family; A.3 shrinks as each family's target files get written.
