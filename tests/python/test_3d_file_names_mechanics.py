"""How Nyxus3D.featurize_files resolves the names of its volumes.

Kind: *mechanics* per tests/vetting/SPEC.md 2 -- one pair of volumes under different spellings of
its names is compared with itself, and nothing is asserted against a reference.
"""
import numpy as np
import pytest

import nyxus

tifffile = pytest.importorskip("tifffile")


@pytest.fixture
def pair(tmp_path, monkeypatch):
    """A volume and its two-ROI mask in the working directory, and the bare names of both."""
    vol = (1 + np.arange(4 * 16 * 16, dtype=np.uint16).reshape(4, 16, 16) % 200)
    mask = np.zeros_like(vol)
    mask[:, 2:7, 2:7] = 1
    mask[:, 9:14, 9:14] = 2
    # photometric="minisblack" keeps a leading axis of 4 as Z rather than RGBA samples
    for name, data in (("int.ome.tif", vol), ("seg.ome.tif", mask)):
        tifffile.imwrite(str(tmp_path / name), data, photometric="minisblack", metadata={"axes": "ZYX"})
    monkeypatch.chdir(tmp_path)
    return "int.ome.tif", "seg.ome.tif"


# A bare name is relative to the working directory, as in 2D. What this discriminates: joining the
# name's empty directory with a separator, which looks for the file in the filesystem root.
@pytest.mark.parametrize("single_roi", [False, True])
def test_3d_file_names_bare_name_is_relative_mechanics(pair, tmp_path, single_roi):
    def run(prefix):
        return nyxus.Nyxus3D(["*3D_ALL_INTENSITY*"]).featurize_files(
            [prefix + pair[0]], [prefix + pair[1]], single_roi)

    ref = run(str(tmp_path) + "/")
    assert ref["ROI_label"].tolist() == ([1] if single_roi else [1, 2])
    for prefix in ("", "./"):
        # every column is compared, the image names among them
        assert run(prefix).equals(ref), "prefix %r" % prefix


# A bare name that is not in the working directory is refused by the name the caller gave
@pytest.mark.parametrize("which", ["intensity", "mask"])
def test_3d_file_names_missing_bare_name_refused_mechanics(pair, which):
    ints, segs = (["nosuch.ome.tif"], [pair[1]]) if which == "intensity" else ([pair[0]], ["nosuch.ome.tif"])
    with pytest.raises(RuntimeError, match=r"File does not exist: nosuch\.ome\.tif"):
        nyxus.Nyxus3D(["3MEAN"]).featurize_files(ints, segs, False)
