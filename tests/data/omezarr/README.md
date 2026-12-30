# OME-Zarr test datasets

These datasets are consumed by `tests/test_2d_omezarr_mechanics.h` (the stores in the table
below except `dim5.ome.zarr`) and `tests/test_omezarr_mechanics.h` (the 3D/5D stores), and by the
OME-Zarr cases in `tests/test_all.cc`, which exercise the two z5-based OME-Zarr readers:

- `NyxusOmeZarrLoader` (`src/nyx/omezarr.h`)  — the `AbstractTileLoader` tile loader
- `RawOmezarrLoader`   (`src/nyx/raw_omezarr.h`) — the raw-format loader

Both readers open an OME-NGFF image group (zarr v2 or v3) whose attributes carry
`multiscales[0].datasets[0].path`, pointing at a 2D to 5D array. Both resolve the array's
layout through `resolve_zarr_layout` (`src/nyx/ome/ome_zarr_layout.h`): each axis role
(X, Y, Z, C, T) is looked up in the multiscale's `axes` block, and the width, height, depth,
channel and timeframe extents -- and the tile width, height and depth -- are the `shape` and
`chunks` entries at that role's storage index. The on-disk order is therefore whatever `axes`
declares: `dim5_ztcyx.ome.zarr` is shape `[4, 2, 3, 6, 8]` and reports depth 4, not `shape[2]`.
Only when `axes` is absent (or is not a list) is the order taken positionally, as `(T, C, Z, Y, X)` right-aligned
to the array's rank (X last, Y before it, then Z, C, T).

## Datasets

| Store              | Size (HxW) | dtype   | Chunk     | Tile grid | Pixel value                 |
|--------------------|-----------:|---------|-----------|-----------|-----------------------------|
| `test.ome.zarr`    |   512x512  | uint16  | 1024x1024 | 1x1       | `(row + col) % 65536`       |
| `multi.ome.zarr`   | 1500x1200  | uint16  | 1024x1024 | 2x2*      | `(row*7 + col*3) % 65536`   |
| `signed.ome.zarr`  |     32x32  | int16   | 32x32     | 1x1       | `-1013 + (row + col)`       |
| `float.ome.zarr`   |     32x32  | float32 | 32x32     | 1x1       | `-10.5 + 0.25*(row + col)`  |
| `nonfinite.ome.zarr` |   32x32  | float32 | 32x32     | 1x1       | see below                   |
| `dim5.ome.zarr`    |     6x8    | uint16  | 2x3x1x6x8 | 1x1       | 5D coordinate encoding (below) |

\* `multi.ome.zarr` has partial edge tiles (1500 = 1024 + 476, 1200 = 1024 + 176),
so it also exercises the loaders' partial-tile clipping path.

`signed.ome.zarr` and `float.ome.zarr` cover the load-time intensity map: every sample of
the signed store is negative (range `[-1013, -951]`, a CT-like air value at the minimum) and
every sample of the real-valued store is fractional and straddles zero (range `[-10.5, 5.0]`),
so a loader that narrows either into the unsigned pipeline type is caught rather than
silently returning wrapped or truncated grey levels. They are uncompressed and 32x32, which
keeps each store a few kB.

`nonfinite.ome.zarr` covers the classes the unsigned accessor cannot convert at all. Row 0
opens with `NaN`, `+Inf`, `-Inf`, `5e9` (exact in float32, and above `UINT32_MAX`), `-7.5`
and `3.75`; every other sample is `1.0`. A real-valued store is free to hold any of them, and
`RawOmezarrLoader::get_uint32_pixel` is what a float32 *mask* is read through -- converting a
non-finite or an out-of-range double to an unsigned integer is undefined, not merely lossy.

The table above covers the stores written by hand or by bfio, plus `dim5.ome.zarr` (described
below). Everything else in this directory comes from `gen_dim5.py`, whose module docstring,
per-writer docstrings and `main()` are the inventory for those; the four described under
"Converter-shaped and diagnostic stores" below are called out here because what they cover is a
property of the *container*, not of the pixels. Two exceptions: `main()` does not call
`write_v3_sharded` or `write_v3_badcodec`, and calls `write_label_mask` only for
`dim3_mask_xyz.ome.zarr`, so `python gen_dim5.py` leaves `dim3_mask.ome.zarr`,
`dim5_v3_sharded.ome.zarr` and `dim5_v3_badcodec.ome.zarr` as they are; and
`dim5_v3_zstd.ome.zarr` (zarr v3, `bytes` + `zstd` codecs, one chunk per `(t, c, z)` plane, read
only by a build with zstd) has no writer in the script.

### Converter-shaped and diagnostic stores

These cover what converter output has and the other fixtures lack: nested chunk keys, big-endian
samples and the `bioformats2raw` root layout.

| Store | What is unusual about it | Expected |
|-------|--------------------------|----------|
| `dim3_nested.ome.zarr` | `dimension_separator: "/"` (chunk `(1,0,0)` is the file `0/1/0/0`) plus a blosc/lz4 codec. Nesting is the NGFF 0.4 default and what the converter emits; `--no-nested` downgrades the declared version to 0.1. | reads identically to `dim3_zyx.ome.zarr` |
| `bigendian.ome.zarr` | `dtype: ">u2"`, payload byte-swapped. z5 maps only the `<` and `\|` spellings, so the loaders open the little-endian twin and swap each stored sample. | reads identically to `dim3_zyx.ome.zarr` |
| `bigendian_v3.ome.zarr`, `bigendian_v3_sharded.ome.zarr` | zarr v3 with `"endian": "big"` in the `bytes` codec, unsharded and as the inner codec of a shard. z5 does not apply it. | read the encoded volume |
| `bigendian_i2.ome.zarr`, `bigendian_f4.ome.zarr` | `>i2` and `>f4`. | the values of `signed.ome.zarr` and `float.ome.zarr` |
| `bigendian_sparse.ome.zarr`, `bigendian_sparse_sharded.ome.zarr` | big-endian `uint16`, `fill_value` 7, one of four chunks stored: a v2 chunk file, and one inner chunk of a v3 shard. The fill value is a number in the metadata, not stored bytes. | 1..16 in the stored chunk, 7 elsewhere |
| `b2r_layout.ome.zarr`, `b2r_layout_v3.ome.zarr` | `bioformats2raw` layout in zarr v2 and v3 / NGFF 0.5: the root carries only `{"bioformats2raw.layout": 3}` (under `"ome"` in 0.5) and the image is the child group `0`. | the root reads as series `0` |
| `b2r_converter.ome.zarr` | the default output of `bioformats2raw` 0.9: that layout with a companion `OME` group, `>u2`, nested chunk keys, blosc/lz4. | reads the encoded volume |
| `b2r_two_series.ome.zarr`, `b2r_no_series.ome.zarr` | `bioformats2raw` roots with two image series, and with none. | refused; the message lists the series, or says there is none |
| `no_multiscales.ome.zarr` | a group with neither `multiscales` nor the layout key. | refused |
| `bigendian_v3_index.ome.zarr` | a sharded zarr v3 array whose shard index states `"endian": "big"`. | refused |

`tests/test_omezarr_mechanics.h` asserts these through `test_omezarr_nested_chunk_keys_mechanics()`,
`test_omezarr_big_endian_mechanics()`, `test_omezarr_big_endian_fill_value_mechanics()`,
`test_omezarr_bioformats2raw_root_mechanics()` and `test_omezarr_diagnosed_refusals_mechanics()`;
the last checks the message text and that it names the store.

### Spatial axes out of z, y, x order

OME-NGFF requires Z, Y and X in that order, but the `axes` block names the storage dimension of
each, and both readers place every sample by it. These stores hold the same encoded voxels as
their z, y, x counterparts with the spatial axes stored in another order:

| Store | `axes` | Chunk | Same voxels as |
|-------|--------|-------|----------------|
| `dim2_xy.ome.zarr` | x, y | whole array | `dim2_yx.ome.zarr` |
| `dim3_xyz.ome.zarr` | x, y, z | one Z-plane | `dim3_zyx.ome.zarr` |
| `dim3_xyz_chunked.ome.zarr` | x, y, z | (5, 4, 3): a Z chunk 3 planes deep, partial last chunk on every axis | `dim3_zyx.ome.zarr` |
| `dim5_xtzcy.ome.zarr` | x, t, z, c, y | one Z-plane | `dim5.ome.zarr` |
| `dim3_v3_zxy.ome.zarr` | z, x, y (Zarr v3) | one Z-plane | `dim3_zyx.ome.zarr` |
| `dim3_mask_xyz.ome.zarr` | x, y, z | one Z-plane | `dim3_mask.ome.zarr` |

`test_omezarr_spatial_axis_order_mechanics()` reads them voxel by voxel through both loaders and
the facade, and `TEST_OMEZARR_SPATIAL_AXIS_ORDER_FEATURES_MECHANICS` checks that `dim3_xyz` and
`dim3_mask_xyz`, each swapped in for its z, y, x counterpart, give the same feature row.

### `dim5.ome.zarr` — 5D channel/timeframe addressability

A genuinely 5D store, shape `(T=2, C=3, Z=4, Y=6, X=8)`, chunked `(T,C,1,Y,X)` —
one chunk per z-slice (4 chunk files) — and written **uncompressed** (so it reads
with header-only z5). Z gets its own chunk because the loader maps the layer index
as `layer*tileDepth`, where `tileDepth` is the `chunks` entry at the Z axis's storage index
(here `chunks[2] = 1`, since `axes` declares TCZYX); C and T are addressed directly by the read
offset, so they don't need separate chunks. The `dim5_<order>.ome.zarr` siblings hold the same
voxels in the other five axis orders, and `dim5_noaxes.ome.zarr` omits `axes` to exercise the
positional fallback. Every voxel encodes its own
coordinate:

```
value(x,y,z,c,t) = 1 + ((((t*C + c)*Z + z)*Y + y)*X + x)    # C=3, Z=4, Y=6, X=8
```

`TEST_OMEZARR_5D_CHANNEL_TIME_ADDRESSING_MECHANICS` / `TEST_RAW_OMEZARR_5D_CHANNEL_TIME_ADDRESSING_MECHANICS`
(through `assert_omezarr_addressing` / `assert_raw_omezarr_addressing` in `tests/test_omezarr_mechanics.h`)
read plane `(z,c,t)` via `loadTileFromFile(..., layer=z, channel=c, timeframe=t, ...)`
and assert every value matches the encoding — so a loader that ignored C/T (offset
pinned to `{0,0,...}`) returns the wrong plane and fails. Generated by `gen_dim5.py`
(zarr 3.x). Regenerate: `python gen_dim5.py`.

Deterministic checksums asserted by `tests/test_2d_omezarr_mechanics.h`:

- `test.ome.zarr`   sum of all pixels = `133955584`
- `multi.ome.zarr`  sum of all pixels = `12681000000`
- `signed.ome.zarr` sum of all pixels = `-1005568`

## Regeneration

The datasets were generated with [bfio](https://pypi.org/project/bfio/) (writes
zarr v2 OME-Zarr by default):

```python
import numpy as np
from bfio import BioWriter

# test.ome.zarr
H, W = 512, 512
Y, X = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
img = ((Y.astype(np.uint32) + X.astype(np.uint32)) % 65536).astype(np.uint16)
with BioWriter("test.ome.zarr", X=W, Y=H, Z=1, C=1, T=1, dtype=np.uint16) as bw:
    bw[:] = img[..., np.newaxis, np.newaxis, np.newaxis]

# multi.ome.zarr
H, W = 1500, 1200
Y, X = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
img = ((Y.astype(np.uint32) * 7 + X.astype(np.uint32) * 3) % 65536).astype(np.uint16)
with BioWriter("multi.ome.zarr", X=W, Y=H, Z=1, C=1, T=1, dtype=np.uint16) as bw:
    bw[:] = img[..., np.newaxis, np.newaxis, np.newaxis]
```

bfio's default tile size (1024) determines the chunk size; the image dimensions
above were chosen so `multi.ome.zarr` produces a 2x2 grid with partial edges.

`signed.ome.zarr`, `float.ome.zarr` and `nonfinite.ome.zarr` are written directly rather than
through bfio, so they stay uncompressed and depend on no codec. Each is a root group whose `.zattrs` names
one 5D `(T, C, Z, Y, X)` dataset, plus a single full-size chunk `0/0.0.0.0.0` holding the
raw little-endian samples:

```python
import json, os
import numpy as np

def write_store(name, arr, dtype_str):
    h, w = arr.shape
    os.makedirs(os.path.join(name, "0"), exist_ok=True)
    json.dump({"zarr_format": 2}, open(os.path.join(name, ".zgroup"), "w"), indent=4)
    json.dump({"multiscales": [{"version": "0.1", "name": name,
                                "datasets": [{"path": "0"}],
                                "metadata": {"method": "mean"}}]},
              open(os.path.join(name, ".zattrs"), "w"), indent=2)
    json.dump({"shape": [1, 1, 1, h, w], "chunks": [1, 1, 1, h, w], "dtype": dtype_str,
               "fill_value": 0, "order": "C", "filters": None,
               "dimension_separator": ".", "compressor": None, "zarr_format": 2},
              open(os.path.join(name, "0", ".zarray"), "w"), indent=4)
    open(os.path.join(name, "0", "0.0.0.0.0"), "wb").write(arr.tobytes(order="C"))

H = W = 32
r, c = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
write_store("signed.ome.zarr", (-1013 + (r + c)).astype("<i2"), "<i2")
write_store("float.ome.zarr", (-10.5 + 0.25 * (r + c)).astype("<f4"), "<f4")

nonfinite = np.full((H, W), 1.0, dtype="<f4")
nonfinite[0, :6] = [np.nan, np.inf, -np.inf, 5.0e9, -7.5, 3.75]
write_store("nonfinite.ome.zarr", nonfinite, "<f4")
```
