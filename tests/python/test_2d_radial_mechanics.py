"""The radial distribution of one ROI through every way in: an array, a striped file, a tiled file,
in memory and out of core; the memory an out-of-core ROI takes and how its failure is reported; and
the shape moments a GPU run computes beside it.

Kind: *mechanics* per tests/vetting/SPEC.md 2 -- it asserts that the ways in agree, bit for bit, and
establishes no vetting. They hand the pixels over in different orders: an array column by column, a
file tile by tile and row by row within a tile. The radial features take the ROI pixel farthest from
the background as the centre, and where several are equally far the smallest (y, x) of them, whatever
order they come in.
"""
import os
import subprocess
import sys
import tempfile
import threading

import numpy as np
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")

FEATURES = ("FRAC_AT_D", "MEAN_FRAC", "RADIAL_CV")
COLUMNS = [f"{f}_{k}" for f in FEATURES for k in range(8)]


def _tied_roi():
    """11 pixels, 2 of them, (x, y) = (4, 3) and (3, 4), at the largest distance from the background,
    sqrt(2). A file hands over (4, 3) first and an array (3, 4)."""
    m = np.zeros((40, 40), np.uint32)
    m[2:6, 2:6] = [[1, 1, 1, 0], [0, 1, 1, 1], [1, 1, 1, 0], [0, 1, 1, 0]]
    return m


def _long_roi():
    """Two rows of 30 pixels, all 60 tied, over four 16 x 16 tiles."""
    m = np.zeros((40, 40), np.uint32)
    m[15:17, 5:35] = 1
    return m


def _single_centre_roi():
    """A disk with an odd diameter: one pixel is farther from the background than any other."""
    yy, xx = np.mgrid[0:40, 0:40]
    return ((xx - 19) ** 2 + (yy - 18) ** 2 <= 144).astype(np.uint32)


def _every_way_in(tmp_path, mask, intensity):
    out = {"array": nyxus.Nyxus(list(FEATURES)).featurize(intensity, mask)}
    for layout, kw in (("striped", {}), ("tiled", {"tile": (16, 16)})):
        ip, sp = os.path.join(tmp_path, f"int_{layout}.tif"), os.path.join(tmp_path, f"seg_{layout}.tif")
        tifffile.imwrite(ip, intensity, **kw)
        tifffile.imwrite(sp, mask, **kw)
        # the limit is set on both sides, so that each way is sure to run; 0 sends every ROI out of core
        for where, mb in (("in memory", 64), ("out of core", 0)):
            nyx = nyxus.Nyxus(list(FEATURES))
            nyx.set_params(ram_limit=mb)
            assert nyx.get_params("ram_limit")["ram_limit"] == mb
            out[f"{layout} file, {where}"] = nyx.featurize_files([ip], [sp], False)
    return {k: df[COLUMNS].iloc[0].to_numpy(float) for k, df in out.items()}


@pytest.mark.parametrize("roi", [_tied_roi, _long_roi, _single_centre_roi])
@pytest.mark.parametrize("turned", [False, True])
def test_2d_radial_same_values_every_way_in_mechanics(tmp_path, roi, turned):
    """All 24 values are the same through every way in, with ties for the centre and without."""
    mask = np.ascontiguousarray(roi().T) if turned else roi()
    intensity = np.random.default_rng(23).integers(1, 1000, mask.shape).astype(np.uint32)
    got = _every_way_in(tmp_path, mask, intensity)
    for way, values in got.items():
        assert np.array_equal(values, got["array"]), (way, values, got["array"])


def test_2d_radial_tied_centre_is_the_topmost_leftmost_mechanics(tmp_path):
    """Every pixel of a ROI of two rows is 1 from the background. The upper row starts further right
    than the lower one, so its first pixel, the centre, is the first a file hands over but not the
    first an array does. Ring 0 holds the centre alone, whose intensity is 1 of 2^11 - 1."""
    mask = np.zeros((12, 12), np.uint32)
    mask[3, 5:9] = mask[4, 2:9] = 1
    intensity = np.zeros(mask.shape, np.uint32)
    intensity[mask > 0] = 2 ** np.arange(mask.sum())
    for way, values in _every_way_in(tmp_path, mask, intensity).items():
        assert values[0] == pytest.approx(1 / (2 ** 11 - 1), rel=1e-12), way


# Measures the ROI of one file pair out of core and prints by how much, in bytes, the radial features
# raise the peak memory of the process over MEAN alone. MEAN reads the same pixels, and the files, which
# some platforms map into memory, count in both
_PEAK_MEMORY = """
import sys
import nyxus

def peak():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("peak_ws", "ws", "a", "b", "c", "d", "commit", "peak_commit")]
        c = Counters(cb=ctypes.sizeof(Counters))
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        get = kernel32.K32GetProcessMemoryInfo
        get.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        assert get(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.peak_commit
    if sys.platform == "linux":
        # ru_maxrss would start at the memory of the process that launched this one
        with open("/proc/self/status") as f:
            return next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmHWM"))
    # macOS: the resident size also counts mapped files and freed blocks the system has not taken back,
    # the physical footprint only what the process holds. struct rusage_info_v4 is a 16-byte uuid and 35
    # 64-bit fields, ri_phys_footprint the 8th of them and ri_lifetime_max_phys_footprint the 29th
    import ctypes
    import os
    fields = (ctypes.c_uint64 * 37)()
    assert ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(fields)) == 0
    now, most = fields[2 + 7], fields[2 + 28]
    assert 2 ** 20 < now <= most < 2 ** 40, (now, most)
    return most

def run(features):
    nyx = nyxus.Nyxus(features, anisotropy_x=float(sys.argv[3]))
    nyx.set_params(ram_limit=0)
    return nyx.featurize_files([sys.argv[1]], [sys.argv[2]], False)

run(["MEAN"])
reading = peak()
df = run(["FRAC_AT_D", "MEAN_FRAC", "RADIAL_CV"])
assert abs(df[[f"FRAC_AT_D_{k}" for k in range(8)]].iloc[0].sum() - 1) < 1e-9
print("PEAK", peak() - reading)
"""


def test_2d_radial_ooc_memory_does_not_follow_the_roi_mechanics(tmp_path):
    """Four times the pixels take an out-of-core ROI no more memory, at square pixels and at pixels
    wider than high: the growth is under 4 bytes a pixel, less than one 32-bit value for each."""
    pixels, runs = {}, {}
    # under AddressSanitizer the freed blocks it sets aside count as memory: all but a little are let go
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = ":".join(filter(None, [env.get("ASAN_OPTIONS"), "quarantine_size_mb=1", "thread_local_quarantine_size_kb=64"]))
    for n in (1200, 2400):
        yy, xx = np.ogrid[:n, :n]
        mask = (((xx - n / 2) ** 2 + (yy - n / 2) ** 2 < (0.49 * n) ** 2) & ((xx % 300 > 30) | (yy % 400 > 25)))
        pixels[n] = int(mask.sum())
        files = [os.path.join(tmp_path, f"{what}_{n}.tif") for what in ("int", "seg")]
        intensity = np.random.default_rng(n).integers(1, 4000, mask.shape).astype(np.uint16)
        for path, image in zip(files, (intensity, mask.astype(np.uint16))):
            tifffile.imwrite(path, image, tile=(256, 256))
        for aniso in ("1.0", "1.5"):
            # a temporary directory for each: the file with a ROI's pixels is named after the label and the
            # thread alone, which can be equal in two processes
            temp = os.path.join(tmp_path, f"temp_{n}_{aniso}")
            os.mkdir(temp)
            runs[n, aniso] = subprocess.Popen([sys.executable, "-c", _PEAK_MEMORY, *files, aniso],
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                              env=dict(env, TMP=temp, TEMP=temp, TMPDIR=temp))
    peak = {}
    try:
        for key, run in runs.items():
            out, err = run.communicate(timeout=600)
            assert run.returncode == 0, (key, err)
            peak[key] = int(out.split("PEAK")[1])
    finally:
        for run in runs.values():
            if run.poll() is None:
                run.kill()
                run.communicate()
    for aniso in ("1.0", "1.5"):
        growth = (peak[2400, aniso] - peak[1200, aniso]) / (pixels[2400] - pixels[1200])
        assert growth < 4, f"{growth:.1f} bytes a pixel at an anisotropy of {aniso}: {peak}"


def test_2d_radial_in_memory_needs_no_temporary_directory_mechanics(tmp_path, monkeypatch):
    """A ROI measured in memory has its values whether or not the temporary directory exists."""
    mask = _single_centre_roi()
    intensity = np.random.default_rng(31).integers(1, 1000, mask.shape).astype(np.uint32)
    nyx = nyxus.Nyxus(list(FEATURES))
    want = nyx.featurize(intensity, mask)[COLUMNS].to_numpy(float)
    assert want.any()
    for name in ("TMP", "TEMP", "TMPDIR"):
        monkeypatch.setenv(name, os.path.join(tmp_path, "removed"))
    assert np.array_equal(nyx.featurize(intensity, mask)[COLUMNS].to_numpy(float), want)


@pytest.mark.parametrize("aniso", [1.0, 1.5])
def test_2d_radial_ooc_failure_names_the_feature_and_the_roi_mechanics(tmp_path, aniso):
    """An out-of-core ROI whose temporary file cannot be made is reported as any other feature's failure
    out of core, with and without anisotropy. The ROI has a pixel in each of 81 tiles of 128 x 128, more
    than are held in memory, and directories stand where the file would go. That they are in its way also
    shows the process is in its name, which keeps two processes measuring equal labels apart."""
    label = 90417
    mask = np.zeros((1152, 1152), np.uint32)
    mask[5::128, 5::128] = label
    ip, sp = os.path.join(tmp_path, "int.tif"), os.path.join(tmp_path, "seg.tif")
    tifffile.imwrite(ip, mask // label, tile=(256, 256))
    tifffile.imwrite(sp, mask, tile=(256, 256))
    nyx = nyxus.Nyxus(list(FEATURES), anisotropy_x=aniso)
    nyx.set_params(ram_limit=0)
    # the file is named after the process and the thread, the latter as the C++ library of each platform
    # prints its number
    idents = {str(threading.get_native_id()), str(threading.get_ident()), hex(threading.get_ident())}
    blocks = [os.path.join(tempfile.gettempdir(), f"radial_mask_roi{label}_pid{os.getpid()}_tid{i}.tiles.nyxus") for i in idents]
    try:
        for b in blocks:
            os.mkdir(b)
        with pytest.raises(RuntimeError, match=f"Error while computing feature .* over oversized ROI {label} : .*temporary file"):
            nyx.featurize_files([ip], [sp], False)
    finally:
        for b in blocks:
            if os.path.isdir(b):
                os.rmdir(b)


def test_2d_radial_beside_gpu_shape_moments_mechanics(tmp_path):
    """The radial features need no contour, the shape moments computed on a GPU do: requested together
    from files, both come out, the radial features with their CPU values."""
    features = list(FEATURES) + ["SPAT_MOMENT_00"]
    cpu = nyxus.Nyxus(features)
    if not nyxus.gpu_is_available(id(cpu)):
        pytest.skip("no GPU, or a build without CUDA")
    mask = _single_centre_roi()
    intensity = np.random.default_rng(29).integers(1, 1000, mask.shape).astype(np.uint32)
    ip, sp = os.path.join(tmp_path, "int.tif"), os.path.join(tmp_path, "seg.tif")
    tifffile.imwrite(ip, intensity)
    tifffile.imwrite(sp, mask)
    want = cpu.featurize_files([ip], [sp], False)
    got = nyxus.Nyxus(features, use_gpu_device=0).featurize_files([ip], [sp], False)
    assert np.array_equal(got[COLUMNS].to_numpy(float), want[COLUMNS].to_numpy(float))
    assert got["SPAT_MOMENT_00"].iloc[0] == pytest.approx(mask.sum(), rel=1e-6)
