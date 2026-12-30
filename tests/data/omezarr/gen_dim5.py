"""Generate OME-Zarr fixtures, Zarr v2 unless a writer says v3, most of them holding
voxels that encode their own (x,y,z,c,t) coordinate, so a reader that mis-orders or
fails to address an axis reads a provably wrong value.

    value(x,y,z,c,t) = 1 + ((((t*C + c)*Z + z)*Y + y)*X + x)     # C=3,Z=4,Y=6,X=8

The label masks (write_label_mask) and the illegal stores at the end of main() hold other
values; each writer's docstring says what.

Stores with the coordinate encoding (absent axes are pinned to index 0):

  dim5.ome.zarr        axes t,c,z,y,x   default TCZYX
  dim5_ctzyx.ome.zarr  axes c,t,z,y,x   non-default (C/T swapped) -> proves 'axes' is honored
  dim3_zyx.ome.zarr    axes z,y,x       3D -> proves rank-3 axis mapping
  dim2_yx.ome.zarr     axes y,x         2D -> proves rank-2 axis mapping
  dim5_noaxes.ome.zarr (no 'axes' key)  5D TCZYX -> proves the legacy fallback
  dim3_chunked.ome.zarr axes z,y,x      3D, chunk (3,4,5) -> uneven chunk grid in Z, Y and X
  dim5_zwholechunk.ome.zarr axes t,c,z,y,x  Z chunk = whole Z, T=2 -> one read is a whole frame
  dim2_xy.ome.zarr     axes x,y         2D stored X before Y -> proves the spatial order is honored
  dim3_xyz.ome.zarr    axes x,y,z       3D with the spatial axes reversed
  dim3_xyz_chunked.ome.zarr axes x,y,z  the same, chunk (5,4,3) -> Z chunk 3 deep, uneven grid
  dim5_xtzcy.ome.zarr  axes x,t,z,c,y   5D with Z, Y, X interleaved among T and C
  dim3_v3_zxy.ome.zarr axes z,x,y       Zarr v3 with X before Y

Label mask:

  dim3_mask_xyz.ome.zarr axes x,y,z     dim3_mask.ome.zarr (label 1 over z=all, y 1..4, x 1..6)
                                        stored x,y,z

Unless its writer below says otherwise, a store is chunked one z-slice per chunk and written
UNCOMPRESSED (compressor=None) so it reads with header-only z5 (no blosc/zlib link).

Run with a python that has zarr 3.x (e.g. the conda build env):
    $CONDA_PREFIX/python.exe gen_dim5.py
"""
import os
import shutil
import json
import numcodecs
import numpy as np
import zarr
from zarr.codecs import BloscCodec, BytesCodec

T, C, Z, Y, X = 2, 3, 4, 6, 8
HERE = os.path.dirname(os.path.abspath(__file__))

_AX = {
    "t": {"name": "t", "type": "time"},
    "c": {"name": "c", "type": "channel"},
    "z": {"name": "z", "type": "space"},
    "y": {"name": "y", "type": "space"},
    "x": {"name": "x", "type": "space"},
}


def encoded_tczyx():
    """Logical volume indexed [t,c,z,y,x]."""
    t, c, z, y, x = np.meshgrid(
        np.arange(T), np.arange(C), np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
    return (1 + ((((t * C + c) * Z + z) * Y + y) * X + x)).astype("uint16")


def _data_for(order):
    """Array laid out in `order` (a subset/permutation of 'tczyx'); axes absent
    from `order` are pinned to index 0."""
    base = encoded_tczyx()                                        # [t,c,z,y,x]
    sel = tuple(slice(None) if a in order else 0 for a in "tczyx")
    sub = base[sel]                                               # absent axes dropped
    remaining = [a for a in "tczyx" if a in order]               # kept axes, tczyx order
    perm = tuple(remaining.index(a) for a in order)              # -> requested order
    return np.transpose(sub, perm).copy()


def write_store(name, order, include_axes=True):
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for(order)
    chunks = tuple(1 if a == "z" else s for a, s in zip(order, data.shape))

    g = zarr.open_group(path, mode="w", zarr_format=2)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks, compressors=None)
    a[:] = data

    ms = {"version": "0.4",
          "datasets": [{"path": "0",
                        "coordinateTransformations": [{"type": "scale", "scale": [1.0] * len(order)}]}]}
    if include_axes:
        ms["axes"] = [_AX[a] for a in order]
    g.attrs.put({"multiscales": [ms]})

    meta = json.load(open(os.path.join(path, "0", ".zarray")))
    print("wrote %-22s axes=%-6s shape=%s chunks=%s%s"
          % (name, order if include_axes else "(none)", meta["shape"], meta["chunks"],
             "" if include_axes else "  [no axes -> legacy fallback]"))


def write_chunked(name, order, chunks):
    """Same coordinate encoding as write_store, but chunked by `chunks` (one extent per axis
    of `order`) instead of one z-slice per chunk. Real OME-Zarr chunks span several Z-planes
    and split each plane across a grid; a chunk extent that does not divide its axis leaves a
    PARTIAL last chunk. A reader that fetches only chunk (0,0) of a plane, or only the first
    Z-plane of a chunk, returns wrong data for the rest."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for(order)

    g = zarr.open_group(path, mode="w", zarr_format=2)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks, compressors=None)
    a[:] = data

    ms = {"version": "0.4", "axes": [_AX[ax] for ax in order],
          "datasets": [{"path": "0",
                        "coordinateTransformations": [{"type": "scale", "scale": [1.0] * len(order)}]}]}
    g.attrs.put({"multiscales": [ms]})
    print("wrote %-24s axes=%-6s shape=%s chunks=%s" % (name, order, list(data.shape), list(chunks)))


def write_calibrated(name, order, scale, unit):
    """A physically calibrated store: coordinateTransformations 'scale' != 1 and the
    space axes carry a unit, so the loader must surface physicalSize*/unit. Drives the
    --use-physical-spacing calibration path. Same coordinate encoding as write_store."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for(order)
    chunks = tuple(1 if a == "z" else s for a, s in zip(order, data.shape))

    g = zarr.open_group(path, mode="w", zarr_format=2)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks, compressors=None)
    a[:] = data

    axes = []
    for ax in order:
        e = dict(_AX[ax])
        if e["type"] == "space":
            e["unit"] = unit
        axes.append(e)
    ms = {"version": "0.4", "axes": axes,
          "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": scale}]}]}
    g.attrs.put({"multiscales": [ms]})
    print("wrote %-22s (calibrated scale=%s unit=%s)" % (name, scale, unit))


def write_multichunk(name, order, chunk_y, chunk_x):
    """Same coordinate encoding as write_store, but each Y/X plane is split across a GRID of
    chunks instead of being one chunk. This is what real OME-Zarr looks like (chunks are
    typically 512x512), and it exercises the multi-tile volumetric assembly: a reader that
    fetches only chunk (0,0) returns wrong data for everything past the first chunk."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for(order)
    chunks = tuple((chunk_y if a == "y" else chunk_x if a == "x" else 1) for a in order)

    g = zarr.open_group(path, mode="w", zarr_format=2)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks, compressors=None)
    a[:] = data

    ms = {"version": "0.4", "axes": [_AX[ax] for ax in order],
          "datasets": [{"path": "0",
                        "coordinateTransformations": [{"type": "scale", "scale": [1.0] * len(order)}]}]}
    g.attrs.put({"multiscales": [ms]})
    print("wrote %-24s (chunk grid %dx%d over the %dx%d plane)"
          % (name, -(-Y // chunk_y), -(-X // chunk_x), Y, X))


def write_v3(name, order, compressors=None):
    """OME-Zarr 0.5 = Zarr **v3** store: metadata in zarr.json (not .zarray/.zattrs), the
    NGFF block nested under an 'ome' key, chunks under 0/c/<idx>/... The nyxus loader reads
    v3 via the z5 Dataset API (z5 3.x auto-detects v2 vs v3). Uncompressed by default so it
    reads with the current blosc+zlib z5 build (zstd-compressed v3 would need -DWITH_ZSTD)."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for(order)
    chunks = tuple(1 if a == "z" else s for a, s in zip(order, data.shape))

    g = zarr.open_group(path, mode="w", zarr_format=3)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks, compressors=compressors)
    a[:] = data
    g.attrs["ome"] = {"version": "0.5",
                      "multiscales": [{"axes": [_AX[ax] for ax in order],
                                       "datasets": [{"path": "0",
                                                     "coordinateTransformations": [{"type": "scale", "scale": [1.0] * len(order)}]}]}]}
    print("wrote %-24s (Zarr v3, axes=%s, compressors=%s)" % (name, order, compressors))


def write_v3_sharded(name, order):
    """Zarr v3 store using the ``sharding_indexed`` codec: several INNER chunks are packed
    into one shard object on disk (one file per shard, not per chunk). This is how large v3
    stores (incl. Axle's) actually lay out data. z5 3.x reads it transparently via
    ShardedDataset -- the nyxus loader is unchanged, it just calls readSubarray.

    Same TCZYX coordinate encoding as write_v3. Inner chunk (z,y,x)=(1,3,4) -> each 6x8 plane
    is a 2x2 grid of inner chunks; shard (1,6,8) packs all 4 inner chunks of a plane into one
    shard, so the read must unpack multiple inner chunks from a single shard file."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for(order)                                           # [t,c,z,y,x], order tczyx
    inner = tuple((1 if a == "z" else 3 if a == "y" else 4 if a == "x" else 1) for a in order)
    shards = tuple((s if a in ("y", "x", "z") else 1) for a, s in zip(order, data.shape))

    g = zarr.open_group(path, mode="w", zarr_format=3)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype,
                       chunks=inner, shards=shards, compressors=None)
    a[:] = data
    g.attrs["ome"] = {"version": "0.5",
                      "multiscales": [{"axes": [_AX[ax] for ax in order],
                                       "datasets": [{"path": "0",
                                                     "coordinateTransformations": [{"type": "scale", "scale": [1.0] * len(order)}]}]}]}
    print("wrote %-24s (Zarr v3 SHARDED, inner=%s shard=%s)" % (name, inner, shards))


def write_v3_multishard(name):
    """A LARGER Zarr v3 sharded store exercising MULTIPLE SPATIAL SHARDS per (c,t) plane-volume --
    the existing dim5_v3_sharded fixture has exactly one shard per (t,c) (the shard's y/x extent
    equals the full plane), so it only ever proves multiple INNER CHUNKS packed into one shard
    file. This fixture instead splits each (t,c) volume into a 2x2 grid of shards across Y and X,
    so the volumetric assembly must cross shard-FILE boundaries mid-plane (not just inner-chunk
    boundaries within one shard) -- closer to how a real, larger Axle v3 store is laid out.

    Own local dims (not the module T/C/Z/Y/X): C=2, T=1, Z=8, Y=24, X=32.
    Inner chunk (z,y,x)=(1,6,8) -- z-chunk MUST stay 1: this codebase's OME-Zarr readers
    (raw_omezarr.h/omezarr.h) read exactly one Z-plane per tile regardless of what
    tileDepth() reports (see this file's module docstring: "chunked one z-slice per
    chunk"); a z-chunk>1 silently under-reads (proven while building this fixture --
    a z=2 inner chunk read only its first z-plane and left the rest zero). That is a
    separate, real chunking-granularity gap from the shard-FILE-crossing behavior this
    fixture targets, so it's dodged here rather than fixed as a drive-by.
    Shard (z,y,x)=(8,12,16) -> covers the full Z depth (all 8 inner z-chunks) but HALF of
    Y and HALF of X -> a 2x2 shard grid per (c,t), each shard packing 8*(12/6)*(16/8)=32
    inner chunks. Total: C*T*2*2 = 8 shard FILES, and the volumetric assembly must cross
    shard-FILE boundaries mid-plane (not just inner-chunk boundaries within one shard).
    Same coordinate encoding as the rest of this file: value(x,y,z,c,t) = 1 + ((((t*C+c)*Z+z)*Y+y)*X+x).
    """
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)

    C, T, Z, Y, X = 2, 1, 8, 24, 32
    t, c, z, y, x = np.meshgrid(
        np.arange(T), np.arange(C), np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
    data = (1 + ((((t * C + c) * Z + z) * Y + y) * X + x)).astype("uint16")   # [t,c,z,y,x]

    inner = (1, 1, 1, 6, 8)
    shards = (1, 1, 8, 12, 16)

    g = zarr.open_group(path, mode="w", zarr_format=3)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype,
                       chunks=inner, shards=shards, compressors=None)
    a[:] = data
    g.attrs["ome"] = {"version": "0.5",
                      "multiscales": [{"axes": [_AX[ax] for ax in "tczyx"],
                                       "datasets": [{"path": "0",
                                                     "coordinateTransformations": [{"type": "scale", "scale": [1.0] * 5}]}]}]}
    print("wrote %-24s (Zarr v3 MULTI-SHARD: C=%d T=%d Z=%d Y=%d X=%d, inner=%s shard=%s, %dx%d shard grid per c,t)"
          % (name, C, T, Z, Y, X, inner, shards, -(-Y // shards[3]), -(-X // shards[4])))


def write_v3_zchunked(name):
    """A Zarr v3 store with a MULTI-PLANE Z chunk (chunk z-extent > 1), unsharded -- isolates the
    Z-chunking behavior from shard-file addressing (see write_v3_multishard for that). Every other
    fixture in this file chunks exactly one Z-slice per chunk (see the module docstring); this one
    deliberately doesn't, to catch readers that silently under-read past the first Z-plane of a
    multi-plane chunk.

    Own local dims: C=2, T=1, Z=7, Y=6, X=8. Chunk (z,y,x)=(3,6,8) -> 3 Z-chunks of depth 3,3,1 --
    the UNEVEN split (Z=7 not a multiple of 3) also exercises the partial last-chunk clamp.
    Same coordinate encoding as the rest of this file: value(x,y,z,c,t) = 1 + ((((t*C+c)*Z+z)*Y+y)*X+x).
    """
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)

    C, T, Z, Y, X = 2, 1, 7, 6, 8
    t, c, z, y, x = np.meshgrid(
        np.arange(T), np.arange(C), np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
    data = (1 + ((((t * C + c) * Z + z) * Y + y) * X + x)).astype("uint16")   # [t,c,z,y,x]

    chunks = (1, 1, 3, 6, 8)

    g = zarr.open_group(path, mode="w", zarr_format=3)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks, compressors=None)
    a[:] = data
    g.attrs["ome"] = {"version": "0.5",
                      "multiscales": [{"axes": [_AX[ax] for ax in "tczyx"],
                                       "datasets": [{"path": "0",
                                                     "coordinateTransformations": [{"type": "scale", "scale": [1.0] * 5}]}]}]}
    print("wrote %-24s (Zarr v3 Z-CHUNKED: C=%d T=%d Z=%d Y=%d X=%d, chunk=%s -> Z-chunk depths 3,3,1)"
          % (name, C, T, Z, Y, X, chunks))


def write_label_mask(name, order="zyx"):
    """P4/N3: a single-channel label mask (mostly background, a few small ROIs), the
    OME-Zarr twin of dim3_mask.ome.tif. Pairs with a T>1 Zarr intensity to exercise the
    1-mask : N-timeframe reuse on the Zarr path (the crash's positive twin). `order` is a
    permutation of 'zyx'; the mask is stored in it, one z-slice per chunk."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    m = np.zeros((Z, Y, X), "uint32")
    m[:, 1:5, 1:7] = 1                                  # one ROI (label 1), interior bbox
    m = np.transpose(m, tuple("zyx".index(a) for a in order)).copy()
    chunks = tuple(1 if a == "z" else s for a, s in zip(order, m.shape))
    g = zarr.open_group(path, mode="w", zarr_format=2)
    a = g.create_array("0", shape=m.shape, dtype=m.dtype, chunks=chunks, compressors=None)
    a[:] = m
    g.attrs.put({"multiscales": [{"version": "0.4", "axes": [_AX[c] for c in order],
        "datasets": [{"path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [1.0, 1.0, 1.0]}]}]}]})
    print("wrote %-24s (%s label mask, ROI voxels=%d)" % (name, order.upper(), int(m.sum())))


def write_v3_badcodec(name):
    """N1: a Zarr v3 store whose zarr.json declares a codec z5 does not support. z5's
    readV3CodecsFromJson throws 'unsupported zarr v3 codec' at openDataset (metadata parse,
    before any data read), so the loader must surface a clean error, not crash. Written
    uncompressed, then the codec list is patched to an unknown name."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for("tczyx")
    chunks = tuple(1 if a == "z" else s for a, s in zip("tczyx", data.shape))
    g = zarr.open_group(path, mode="w", zarr_format=3)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks, compressors=None)
    a[:] = data
    g.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": [_AX[c] for c in "tczyx"],
        "datasets": [{"path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [1.0] * 5}]}]}]}
    # patch the array's zarr.json to reference an unsupported codec
    zj_path = os.path.join(path, "0", "zarr.json")
    zj = json.load(open(zj_path))
    zj["codecs"] = [{"name": "bytes", "configuration": {"endian": "little"}},
                    {"name": "bogus_codec_xyz", "configuration": {}}]
    json.dump(zj, open(zj_path, "w"))
    print("wrote %-24s (v3 with unsupported codec 'bogus_codec_xyz')" % name)


def write_nested(name, order):
    """A v2 store whose chunk keys are NESTED -- `dimension_separator: "/"`, so chunk (1,0,0)
    is the file `0/1/0/0` rather than `0/1.0.0` -- and blosc-compressed. Every other v2
    fixture here is flat-separator, yet nesting is what bioformats2raw writes by DEFAULT
    (0.4 mandates it; only `--no-nested` turns it off, and that downgrades the declared NGFF
    version to 0.1), so the layout of real converter output was untested. Same coordinate
    encoding and same shape/chunking as dim3_zyx.ome.zarr, so the two must read alike: a
    reader that assembles chunk keys itself instead of honoring the separator finds no chunk
    and returns fill_value."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for(order)
    chunks = tuple(1 if a == "z" else s for a, s in zip(order, data.shape))

    g = zarr.open_group(path, mode="w", zarr_format=2)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks,
                       compressors=numcodecs.Blosc(cname="lz4", clevel=5, shuffle=1),
                       chunk_key_encoding={"name": "v2", "configuration": {"separator": "/"}})
    a[:] = data

    g.attrs.put({"multiscales": [{"version": "0.4", "axes": [_AX[ax] for ax in order],
        "datasets": [{"path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [1.0] * len(order)}]}]}]})
    meta = json.load(open(os.path.join(path, "0", ".zarray")))
    print("wrote %-24s (v2 NESTED sep='%s', compressor=%s)"
          % (name, meta.get("dimension_separator"), meta["compressor"]["id"]))


def write_bigendian(name, order):
    """A v2 store holding BIG-ENDIAN samples (`dtype: ">u2"`). Every other fixture is
    little-endian, but bioformats2raw through 0.9.x writes big-endian and has no switch to
    change it, so this is the shape of every 16-bit store that converter produced.

    z5's `types::Datatypes::zarrToDtype()` maps only the '<' and '|' spellings, so the loaders
    open the array as its little-endian twin and swap each stored sample.

    Written little-endian and uncompressed, then byte-swapped in place and the dtype patched,
    so the payload stays genuinely big-endian rather than merely mislabelled."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for(order)
    chunks = tuple(1 if a == "z" else s for a, s in zip(order, data.shape))

    g = zarr.open_group(path, mode="w", zarr_format=2)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks, compressors=None)
    a[:] = data
    g.attrs.put({"multiscales": [{"version": "0.4", "axes": [_AX[ax] for ax in order],
        "datasets": [{"path": "0", "coordinateTransformations": [
            {"type": "scale", "scale": [1.0] * len(order)}]}]}]})

    arr_dir = os.path.join(path, "0")
    for fn in sorted(os.listdir(arr_dir)):
        if fn.startswith("."):
            continue
        fp = os.path.join(arr_dir, fn)
        with open(fp, "rb") as fh:
            raw = fh.read()
        with open(fp, "wb") as fh:
            fh.write(np.frombuffer(raw, dtype="<u2").astype(">u2").tobytes())
    meta_path = os.path.join(arr_dir, ".zarray")
    meta = json.load(open(meta_path))
    meta["dtype"] = ">u2"
    # newline="\n": the repo is LF-only (.gitattributes), and a text-mode write on Windows
    # translates "\n" to "\r\n", which an indented dump would then commit into the fixture.
    with open(meta_path, "w", newline="\n") as fh:
        json.dump(meta, fh, indent=4)
    print("wrote %-24s (BIG-ENDIAN '>u2', payload byte-swapped)" % name)


def write_b2r_layout(name, zarr_format):
    """A store in `bioformats2raw` layout: the ROOT is not an image group. It carries only
    {"bioformats2raw.layout": 3} (nested under "ome" in NGFF 0.5) and the image sits in the
    child group named by its series index -- here `0`, itself a normal multiscales group whose
    array is `0/0`.

    This is what bioformats2raw writes by default. A root with one image series reads as that
    series."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for("zyx")
    chunks = (1, data.shape[1], data.shape[2])

    root = zarr.open_group(path, mode="w", zarr_format=zarr_format)
    series = root.create_group("0")
    a = series.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks, compressors=None)
    a[:] = data

    ms = [{"axes": [_AX[ax] for ax in "zyx"],
           "datasets": [{"path": "0", "coordinateTransformations": [
               {"type": "scale", "scale": [1.0, 1.0, 1.0]}]}]}]
    if zarr_format == 2:
        ms[0]["version"] = "0.4"
        series.attrs.put({"multiscales": ms})
        root.attrs.put({"bioformats2raw.layout": 3})
    else:
        series.attrs["ome"] = {"version": "0.5", "multiscales": ms}
        root.attrs["ome"] = {"version": "0.5", "bioformats2raw.layout": 3}
    print("wrote %-24s (bioformats2raw layout, zarr v%d: image at <store>/0)" % (name, zarr_format))


def write_bigendian_typed(name, data, **kw):
    """A v2 2D store of big-endian samples of data's type, one chunk (`dtype: ">i2"`, ">f4")."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    g = zarr.open_group(path, mode="w", zarr_format=2)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype.newbyteorder(">"),
                       chunks=data.shape, compressors=None, **kw)
    a[:] = data
    g.attrs.put({"multiscales": [{"version": "0.4", "axes": [_AX["y"], _AX["x"]],
        "datasets": [{"path": "0"}]}]})
    print("wrote %-24s (big-endian %s)" % (name, data.dtype.name))


def write_bigendian_sparse(name):
    """A big-endian 8x8 store in 4x4 chunks with fill_value 7, of which only the top-left chunk
    is on disk, holding 1..16. The other three read as the fill value, which the metadata states
    as a number and so is not byte-swapped with the stored samples."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    g = zarr.open_group(path, mode="w", zarr_format=2)
    a = g.create_array("0", shape=(8, 8), dtype=">u2", chunks=(4, 4), compressors=None, fill_value=7)
    a[:4, :4] = np.arange(1, 17, dtype="uint16").reshape(4, 4)
    g.attrs.put({"multiscales": [{"version": "0.4", "axes": [_AX["y"], _AX["x"]],
        "datasets": [{"path": "0"}]}]})
    print("wrote %-24s (big-endian, 3 of 4 chunks absent, fill 7)" % name)


def write_bigendian_sparse_sharded(name):
    """The v3 twin of bigendian_sparse: one 8x8 shard holding 4x4 inner chunks, of which only the
    top-left one has a slot in the shard index. The shard file exists, so a reader has to look at
    the inner chunk, not the file, to tell stored samples from the fill value."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    g = zarr.open_group(path, mode="w", zarr_format=3)
    a = g.create_array("0", shape=(8, 8), dtype="uint16", chunks=(4, 4), shards=(8, 8),
                       serializer=BytesCodec(endian="big"), compressors=None, fill_value=7)
    a[:4, :4] = np.arange(1, 17, dtype="uint16").reshape(4, 4)
    g.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": [_AX["y"], _AX["x"]],
        "datasets": [{"path": "0"}]}]}
    print("wrote %-24s (zarr v3, big-endian, 3 of 4 inner chunks absent, fill 7)" % name)


def write_bigendian_v3(name, order, sharded=False):
    """A v3 store whose `bytes` codec says big-endian, unsharded or as the inner codec of a
    `sharding_indexed` shard. The v3 data_type names no byte order: the codec is where it is."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for(order)
    chunks = tuple(1 if a == "z" else s for a, s in zip(order, data.shape))
    shards = data.shape if sharded else None
    g = zarr.open_group(path, mode="w", zarr_format=3)
    a = g.create_array("0", shape=data.shape, dtype=data.dtype, chunks=chunks, shards=shards,
                       serializer=BytesCodec(endian="big"), compressors=None)
    a[:] = data
    g.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": [_AX[ax] for ax in order],
        "datasets": [{"path": "0"}]}]}
    print("wrote %-24s (zarr v3, big-endian bytes codec%s)" % (name, ", sharded" if sharded else ""))


def write_bigendian_shard_index(name):
    """A sharded v3 store whose shard index states big-endian, which the loaders refuse. Only the
    metadata says so: the refusal comes before any shard is read."""
    write_bigendian_v3(name, "zyx", sharded=True)
    meta_path = os.path.join(HERE, name, "0", "zarr.json")
    meta = json.load(open(meta_path))
    meta["codecs"][0]["configuration"]["index_codecs"][0]["configuration"]["endian"] = "big"
    with open(meta_path, "w", newline="\n") as fh:
        json.dump(meta, fh, indent=2)


def write_b2r_converter(name):
    """What bioformats2raw 0.9 writes by default: the bioformats2raw layout with a companion
    `OME` group beside series `0`, big-endian samples, nested chunk keys and blosc/lz4."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    data = _data_for("zyx")
    root = zarr.open_group(path, mode="w", zarr_format=2)
    root.attrs.put({"bioformats2raw.layout": 3})
    root.create_group("OME").attrs.put({"series": ["0"]})
    series = root.create_group("0")
    a = series.create_array("0", shape=data.shape, dtype=">u2", chunks=(1,) + data.shape[1:],
                            compressors=numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE),
                            chunk_key_encoding={"name": "v2", "separator": "/"})
    a[:] = data
    series.attrs.put({"multiscales": [{"version": "0.4", "axes": [_AX[ax] for ax in "zyx"],
        "datasets": [{"path": "0"}]}]})
    print("wrote %-24s (bioformats2raw converter shape)" % name)


def write_b2r_without_one_image(name, n_series):
    """A bioformats2raw root holding no image series, or more than one: there is no single image
    for the root path to mean."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    root = zarr.open_group(path, mode="w", zarr_format=2)
    root.attrs.put({"bioformats2raw.layout": 3})
    for i in range(n_series):
        series = root.create_group(str(i))
        a = series.create_array("0", shape=(4, 4), dtype="uint16", chunks=(4, 4), compressors=None)
        a[:] = i + 1
        series.attrs.put({"multiscales": [{"version": "0.4", "axes": [_AX["y"], _AX["x"]],
            "datasets": [{"path": "0"}]}]})
    print("wrote %-24s (bioformats2raw layout, %d image series)" % (name, n_series))


def write_no_multiscales(name):
    """A plain group: no multiscales and no bioformats2raw layout key."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    zarr.open_group(path, mode="w", zarr_format=2)
    print("wrote %-24s (no multiscales)" % name)


def write_endian_and_layout_fixtures():
    r, c = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    write_bigendian_typed("bigendian_i2.ome.zarr", (-1013 + (r + c)).astype("int16"))
    write_bigendian_typed("bigendian_f4.ome.zarr", (-10.5 + 0.25 * (r + c)).astype("float32"))
    write_bigendian_sparse("bigendian_sparse.ome.zarr")
    write_bigendian_sparse_sharded("bigendian_sparse_sharded.ome.zarr")
    write_bigendian_v3("bigendian_v3.ome.zarr", "tczyx")
    write_bigendian_v3("bigendian_v3_sharded.ome.zarr", "zyx", sharded=True)
    write_bigendian_shard_index("bigendian_v3_index.ome.zarr")
    write_b2r_converter("b2r_converter.ome.zarr")
    write_b2r_without_one_image("b2r_two_series.ome.zarr", 2)
    write_b2r_without_one_image("b2r_no_series.ome.zarr", 0)
    write_no_multiscales("no_multiscales.ome.zarr")


def write_bad(name, shape, axes):
    """Write a deliberately malformed store (its 'axes' disagrees with the array)
    so the loader must reject it cleanly, not crash."""
    path = os.path.join(HERE, name)
    shutil.rmtree(path, ignore_errors=True)
    g = zarr.open_group(path, mode="w", zarr_format=2)
    chunks = tuple(1 if i == len(shape) - 3 else s for i, s in enumerate(shape))
    a = g.create_array("0", shape=shape, dtype="uint16", chunks=chunks, compressors=None)
    a[:] = 0
    g.attrs.put({"multiscales": [{"version": "0.4", "axes": axes,
        "datasets": [{"path": "0",
                      "coordinateTransformations": [{"type": "scale", "scale": [1.0] * len(axes)}]}]}]})
    print("wrote %-24s shape=%s axes=%d  (MALFORMED)" % (name, list(shape), len(axes)))


def main():
    # All 6 orderings of {t,c,z} before y,x -- the complete legal OME axis-order set.
    for o in ["tczyx", "tzcyx", "ctzyx", "cztyx", "ztcyx", "zctyx"]:
        write_store("dim5.ome.zarr" if o == "tczyx" else "dim5_%s.ome.zarr" % o, o)
    # 4D (rank-4 coverage): one time-only, one channel-only.
    write_store("dim4_tzyx.ome.zarr", "tzyx")
    write_store("dim4_czyx.ome.zarr", "czyx")
    # lower rank + fallback
    write_store("dim3_zyx.ome.zarr", "zyx")
    write_store("dim2_yx.ome.zarr", "yx")
    write_store("dim5_noaxes.ome.zarr", "tczyx", include_axes=False)
    # chunk (3,4,5) over the 4x6x8 volume: Z-chunk depths 3,1, row-chunks 4,2, col-chunks 5,3
    write_chunked("dim3_chunked.ome.zarr", "zyx", (3, 4, 5))
    # physically calibrated: anisotropic voxels (z 4x thicker than x/y after normalization).
    # order tczyx -> scale [t,c,z,y,x] = [1,1,2.0,0.5,0.5] -> physX=0.5 physY=0.5 physZ=2.0 um.
    write_calibrated("dim5_calibrated.ome.zarr", "tczyx", [1.0, 1.0, 2.0, 0.5, 0.5], "micrometer")
    # same physical spacing as dim5_calibrated, declared in NANOMETER instead of micrometer
    # (2.0um=2000nm, 0.5um=500nm) -> the loader must canonicalize to the SAME physX/Y/Z/unit
    # as dim5_calibrated, proving unit conversion (not just passthrough) actually happens.
    write_calibrated("dim5_calibrated_nm.ome.zarr", "tczyx", [1.0, 1.0, 2000.0, 500.0, 500.0], "nanometer")
    # OME-Zarr 0.5 (Zarr v3): same 5D TCZYX encoding, but zarr.json metadata + 'ome'-wrapped NGFF
    write_v3("dim5_v3.ome.zarr", "tczyx")
    # Zarr v3 with the BLOSC codec (common alongside zstd in real v3 stores). z5 decodes the
    # bytes+blosc v3 pipeline when built WITH_BLOSC (already required for OME-Zarr).
    write_v3("dim5_v3_blosc.ome.zarr", "tczyx",
             compressors=[BloscCodec(cname="lz4", clevel=5, shuffle="shuffle")])
    # Larger multi-shard store: a 2x2 grid of SHARD FILES per (c,t), not just multiple inner
    # chunks within one shard -- exercises crossing shard-file boundaries mid-plane.
    write_v3_multishard("dim5_v3_multishard.ome.zarr")
    # multi-plane Z chunk (chunk z-extent 3, uneven split 3+3+1) -- isolated Z-chunking check
    write_v3_zchunked("dim5_v3_zchunked.ome.zarr")
    # Z chunk spanning the whole volume, with T=2: one read of this store is every Z-plane
    # of a frame, the case an out-of-core pass has nothing smaller to stream. T>1 is what
    # makes it discriminating -- the store reports its time extent through fullTimestamps
    # while its tile carries a single frame, so the two extents must be read separately.
    write_chunked("dim5_zwholechunk.ome.zarr", "tczyx", (1, 1, Z, Y, X))
    # plane split across a 2x2 chunk grid (3x4 chunks over the 6x8 plane) -> multi-tile assembly
    write_multichunk("dim5_multichunk.ome.zarr", "tczyx", 3, 4)
    # PARTIAL edge chunks: chunk (4,5) does NOT divide the 6x8 plane, so the last row-chunk is
    # 2 tall and the last col-chunk is 3 wide. Exercises the validH/validW seam clamp in the
    # volumetric assembly, which every exact-multiple fixture (above) leaves untested.
    write_multichunk("dim5_oddchunk.ome.zarr", "tczyx", 4, 5)
    # nested v2 chunk keys ('/' separator) + blosc -- the layout bioformats2raw writes by
    # default, and the one v2 trait no other fixture here has. Must read like dim3_zyx.
    write_nested("dim3_nested.ome.zarr", "zyx")
    # --- spatial axes stored out of z,y,x order (OME-NGFF requires z,y,x; the reader follows
    # whatever 'axes' declares). Same voxels as the z,y,x stores above.
    write_store("dim2_xy.ome.zarr", "xy")                         # the 2D array transposed
    write_store("dim3_xyz.ome.zarr", "xyz")                       # tiled like dim3_mask
    write_label_mask("dim3_mask_xyz.ome.zarr", "xyz")             # dim3_mask, stored x,y,z
    # chunk (5,4,3) along (x,y,z): a Z chunk 3 planes deep and an uneven grid on every axis
    write_chunked("dim3_xyz_chunked.ome.zarr", "xyz", (5, 4, 3))
    write_store("dim5_xtzcy.ome.zarr", "xtzcy")                   # Z, Y, X among T and C
    write_v3("dim3_v3_zxy.ome.zarr", "zxy")                       # Zarr v3, X before Y
    # --- big-endian samples and bioformats2raw roots ---
    write_bigendian("bigendian.ome.zarr", "zyx")
    write_b2r_layout("b2r_layout.ome.zarr", 2)
    write_b2r_layout("b2r_layout_v3.ome.zarr", 3)
    write_endian_and_layout_fixtures()
    # --- illegal / adversarial: must be rejected cleanly, not crash ---
    # 3D array but 'axes' declares 5 entries -> indexing the shape by axis role OOBs
    write_bad("bad_axes_count.ome.zarr", (Z, Y, X), [_AX[k] for k in ("t", "c", "z", "y", "x")])
    # axes present but none labeled x/y -> X/Y unresolvable
    write_bad("bad_no_xy.ome.zarr", (Z, Y, X),
              [{"name": "z", "type": "space"}, {"name": "a", "type": "space"}, {"name": "b", "type": "space"}])


if __name__ == "__main__":
    main()
