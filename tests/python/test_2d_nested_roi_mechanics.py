"""Nested ROIs: parent-child relations, the per-parent aggregation of child features, and the
command line's nested table on the same masks.

The fixture: a 64 x 64 parent mask (channel 1) with three square parents, and a child mask
(channel 0) with seven children. Every ROI has a constant intensity, so a child's MEAN is that
intensity and its AREA_PIXELS_COUNT is its pixel count, and every aggregate is computed by hand:

    parent 1 (x 2..29,  y 2..29)   children 1 (16 px, 100) and 2 (100 px, 40)
    parent 2 (x 34..61, y 2..29)   children 3 (36 px, 200) and 4 (32 px, 60)
    parent 3 (x 2..29,  y 34..61)  child 5 (48 px, 80)
    child 6 (x 40..45, y 40..45) lies in no parent; child 7 (x 27..36, y 22..25) overlaps the boxes
    of parents 1 and 2 without lying inside either.
"""
import math
import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from nyxus import Nested, Nyxus

tifffile = pytest.importorskip("tifffile")

from test_cli_mechanics import CLI, needs_cli

# label -> (pixel count, intensity) per parent, as the module docstring lays them out
CHILDREN = {1: {1: (16, 100), 2: (100, 40)}, 2: {3: (36, 200), 4: (32, 60)}, 3: {5: (48, 80)}}
RELATIONS = {(p, c) for p, ch in CHILDREN.items() for c in ch}


def _box(mask, inten, label, value, x0, x1, y0, y1):
    mask[y0:y1 + 1, x0:x1 + 1] = label
    inten[y0:y1 + 1, x0:x1 + 1] = value


def _write_pair(intdir, segdir, stem, offset=0, orphans_only=False):
    """Writes <stem>_c1.tif (parents) and <stem>_c0.tif (children) to both directories, every
    child intensity raised by 'offset'; with 'orphans_only', the child mask holds only children 6
    and 7, neither inside a parent."""
    pm, pi, cm, ci = (np.zeros((64, 64), np.uint16) for _ in range(4))
    _box(pm, pi, 1, 10, 2, 29, 2, 29)
    _box(pm, pi, 2, 20, 34, 61, 2, 29)
    _box(pm, pi, 3, 30, 2, 29, 34, 61)
    _box(cm, ci, 1, 100 + offset, 4, 7, 4, 7)
    _box(cm, ci, 2, 40 + offset, 10, 19, 10, 19)
    _box(cm, ci, 3, 200 + offset, 36, 41, 4, 9)
    _box(cm, ci, 4, 60 + offset, 44, 47, 20, 27)
    _box(cm, ci, 5, 80 + offset, 5, 12, 40, 45)
    if orphans_only:
        cm[:], ci[:] = 0, 0
    _box(cm, ci, 6, 30 + offset, 40, 45, 40, 45)
    _box(cm, ci, 7, 90 + offset, 27, 36, 22, 25)
    for d, par, chi in ((intdir, pi, ci), (segdir, pm, cm)):
        tifffile.imwrite(str(d / f"{stem}_c1.tif"), par)
        tifffile.imwrite(str(d / f"{stem}_c0.tif"), chi)


@pytest.fixture
def nested_dirs(tmp_path):
    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    _write_pair(intdir, segdir, "a")
    return intdir, segdir


def _relations(segdir, aggregate=()):
    nn = Nested(aggregate=aggregate if isinstance(aggregate, str) else list(aggregate))
    return nn, nn.find_relations(str(segdir), r".*_c1\.tif", r".*_c0\.tif")


def _child_features(intdir, segdir):
    return Nyxus(["MEAN", "AREA_PIXELS_COUNT"]).featurize_directory(
        str(intdir), str(segdir), file_pattern=r".*_c0\.tif")


def _by_hand(children, offset=0):
    """Every aggregate of MEAN over 'children' ({label: (pixels, intensity)})."""
    px = [p for p, _ in children.values()]
    f = [v + offset for _, v in children.values()]
    return {"mean": sum(f) / len(f), "sum": sum(f), "min": min(f), "max": max(f),
            "WMA": sum(p * v for p, v in zip(px, f)) / sum(px)}


def test_2d_nested_roi_relations_each_child_to_its_own_parent_mechanics(nested_dirs):
    """Each child is related to the one parent whose box holds it, and the child outside every
    parent and the child straddling two parents are related to none."""
    _, segdir = nested_dirs
    _, rels = _relations(segdir)
    assert set(zip(rels["Parent_Label"], rels["Child_Label"])) == RELATIONS
    assert len(rels) == len(RELATIONS)


def test_2d_nested_roi_relations_name_the_child_mask_and_pixels_mechanics(nested_dirs):
    """A relation names the mask each ROI comes from and the child's pixel count."""
    _, segdir = nested_dirs
    _, rels = _relations(segdir)
    assert list(rels.columns) == ["Image", "Child_Image", "Parent_Label", "Child_Label", "Child_Pixels"]
    assert set(rels["Image"].map(os.path.basename)) == {"a_c1.tif"}
    assert set(rels["Child_Image"].map(os.path.basename)) == {"a_c0.tif"}
    pixels = {c: p for ch in CHILDREN.values() for c, (p, _) in ch.items()}
    assert dict(zip(rels["Child_Label"], rels["Child_Pixels"])) == pixels


def test_2d_nested_roi_featurize_aggregates_per_parent_mechanics(nested_dirs):
    """Nested.featurize on unmodified featurize_directory output gives one row per parent, and each
    aggregate equals the one computed by hand from that parent's children only."""
    intdir, segdir = nested_dirs
    nn, rels = _relations(segdir, ["mean", "sum", "min", "max", "WMA"])
    df = nn.featurize(rels, _child_features(intdir, segdir))

    assert list(df.index.names) == ["Image", "Parent_Label"]
    assert sorted(df.index.get_level_values("Parent_Label")) == [1, 2, 3]
    assert [c[0] for c in df.columns] == ["MEAN"] * 5 + ["AREA_PIXELS_COUNT"] * 5
    for (_, parent), row in df.iterrows():
        for agg, want in _by_hand(CHILDREN[parent]).items():
            assert row[("MEAN", agg)] == pytest.approx(want, rel=1e-12), (parent, agg)
    p1 = df.xs(1, level="Parent_Label").iloc[0]
    assert p1[("AREA_PIXELS_COUNT", "sum")] == 116


def test_2d_nested_roi_featurize_wma_weights_by_child_pixels_mechanics(nested_dirs):
    """WMA is the pixel-weighted mean: it differs from the plain mean where the children differ in
    size, and equals it for a parent with a single child."""
    intdir, segdir = nested_dirs
    nn, rels = _relations(segdir, ["WMA", "mean"])
    df = nn.featurize(rels, _child_features(intdir, segdir)).droplevel("Image")

    assert df.loc[1, ("MEAN", "WMA")] == pytest.approx(5600 / 116, rel=1e-12)
    assert df.loc[2, ("MEAN", "WMA")] == pytest.approx(9120 / 68, rel=1e-12)
    for parent in (1, 2):
        assert not math.isclose(df.loc[parent, ("MEAN", "WMA")], df.loc[parent, ("MEAN", "mean")])
    assert df.loc[3, ("MEAN", "WMA")] == df.loc[3, ("MEAN", "mean")] == 80
    assert [c[1] for c in df.columns[:2]] == ["WMA", "mean"]


def test_2d_nested_roi_featurize_without_aggregation_lays_children_out_mechanics(nested_dirs):
    """Without aggregations each parent's row holds its own children's features under their labels
    and nothing under another parent's children."""
    intdir, segdir = nested_dirs
    nn, rels = _relations(segdir)
    df = nn.featurize(rels, _child_features(intdir, segdir)).droplevel("Image")

    for parent, children in CHILDREN.items():
        for label in range(1, 6):
            got = df.loc[parent, ("MEAN", label)]
            if label in children:
                assert got == children[label][1], (parent, label)
            else:
                assert pd.isna(got), (parent, label)


def test_2d_nested_roi_featurize_keeps_image_pairs_apart_mechanics(tmp_path):
    """Two image pairs reuse the same labels; each parent aggregates the children of its own pair."""
    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    _write_pair(intdir, segdir, "a")
    _write_pair(intdir, segdir, "b", offset=5)
    nn, rels = _relations(segdir, ["mean", "WMA"])
    df = nn.featurize(rels, _child_features(intdir, segdir))

    assert len(df) == 6
    for (image, parent), row in df.iterrows():
        offset = 5 if os.path.basename(image) == "b_c1.tif" else 0
        want = _by_hand(CHILDREN[parent], offset)
        assert row[("MEAN", "mean")] == pytest.approx(want["mean"], rel=1e-12), (image, parent)
        assert row[("MEAN", "WMA")] == pytest.approx(want["WMA"], rel=1e-12), (image, parent)


def test_2d_nested_roi_relations_skip_a_pair_without_nesting_mechanics(tmp_path):
    """A mask pair where no child lies in a parent adds no relations and does not stop the others;
    when no pair has one, the relations table is empty and so is the per-parent table."""
    intdir, segdir = tmp_path / "int", tmp_path / "seg"
    intdir.mkdir()
    segdir.mkdir()
    _write_pair(intdir, segdir, "a")
    _write_pair(intdir, segdir, "b", orphans_only=True)
    _, rels = _relations(segdir)
    assert set(rels["Image"].map(os.path.basename)) == {"a_c1.tif"}
    assert set(zip(rels["Parent_Label"], rels["Child_Label"])) == RELATIONS

    for f in ("a_c1.tif", "a_c0.tif"):
        (intdir / f).unlink()
        (segdir / f).unlink()
    nn, rels = _relations(segdir, ["mean", "WMA"])
    assert list(rels.columns) == ["Image", "Child_Image", "Parent_Label", "Child_Label", "Child_Pixels"]
    assert len(rels) == 0
    assert len(nn.featurize(rels, _child_features(intdir, segdir))) == 0


def test_2d_nested_roi_featurize_takes_a_bare_or_lowercase_aggregation_mechanics(nested_dirs):
    """A bare aggregate="mean" or aggregate=np.nanmean is one aggregation, a tuple is a sequence
    of aggregations as a list is, and "wma" is WMA."""
    intdir, segdir = nested_dirs
    cf = _child_features(intdir, segdir)
    nn, rels = _relations(segdir, "mean")
    df = nn.featurize(rels, cf).droplevel("Image")
    assert df.loc[1, ("MEAN", "mean")] == 70
    df = Nested(aggregate=np.nanmean).featurize(rels, cf).droplevel("Image")
    assert df.loc[1, ("MEAN", "nanmean")] == 70
    df = Nested(aggregate=("min", "max")).featurize(rels, cf).droplevel("Image")
    assert (df.loc[1, ("MEAN", "min")], df.loc[1, ("MEAN", "max")]) == (40, 100)
    nn, rels = _relations(segdir, ["wma", "WMA"])
    df = nn.featurize(rels, cf).droplevel("Image")
    assert df.loc[1, ("MEAN", "WMA")] == pytest.approx(5600 / 116, rel=1e-12)
    assert list(df.columns) == [("MEAN", "WMA"), ("AREA_PIXELS_COUNT", "WMA")]


def test_2d_nested_roi_featurize_leaves_out_a_child_without_features_mechanics(nested_dirs):
    """A related child with no feature row (a blacklisted ROI) is left out with a warning, and its
    parent aggregates the children that have one."""
    intdir, segdir = nested_dirs
    nn, rels = _relations(segdir, ["mean", "WMA"])
    cf = _child_features(intdir, segdir)
    with pytest.warns(UserWarning, match="1 relation"):
        df = nn.featurize(rels, cf[cf["ROI_label"] != 2]).droplevel("Image")
    assert df.loc[1, ("MEAN", "mean")] == df.loc[1, ("MEAN", "WMA")] == 100
    assert df.loc[2, ("MEAN", "mean")] == 130


def test_2d_nested_roi_featurize_refuses_ambiguous_or_foreign_input_mechanics(nested_dirs):
    """A child with several feature rows, child features without the Nyxus columns or without
    features, and relations without the child's mask are refused rather than joined on a guess."""
    intdir, segdir = nested_dirs
    nn, rels = _relations(segdir, ["mean"])
    cf = _child_features(intdir, segdir)

    with pytest.raises(ValueError, match="more than one row"):
        nn.featurize(rels, pd.concat([cf, cf]))
    with pytest.raises(ValueError, match="no feature columns"):
        Nested(aggregate=["mean", "WMA"]).featurize(rels, cf.loc[:, :"phys_z"])
    with pytest.raises(ValueError, match="ROI_label"):
        nn.featurize(rels, cf.rename(columns={"ROI_label": "label"}))
    with pytest.raises(ValueError, match="Child_Image"):
        nn.featurize(rels.drop(columns="Child_Image"), cf)

    # relations of two child masks under one parent mask share child labels; laid out by label
    # alone, the two children 1 of parent 1 would collide
    other = rels.assign(Child_Image=rels["Child_Image"].str.replace("a_c0", "b_c0"))
    cf2 = pd.concat([cf, cf.assign(mask_image=cf["mask_image"].str.replace("a_c0", "b_c0"))])
    with pytest.raises(ValueError, match="more than one child mask"):
        Nested().featurize(pd.concat([rels, other]), cf2)


@needs_cli
def test_2d_nested_roi_cli_agrees_with_python_mechanics(nested_dirs, tmp_path):
    """On the same masks, the command line's relations and its nested table under every --hag
    aggregation equal what find_relations and Nested.featurize return."""
    intdir, segdir = nested_dirs
    nn, rels = _relations(segdir, ["sum", "mean", "min", "max", "WMA"])
    py = nn.featurize(rels, _child_features(intdir, segdir)).droplevel("Image")

    for hag, agg in (("SUM", "sum"), ("MEAN", "mean"), ("MIN", "min"), ("MAX", "max"), ("WMA", "WMA")):
        out = tmp_path / ("out_" + hag)
        out.mkdir()
        done = subprocess.run([CLI, f"--intDir={intdir}{os.sep}", f"--segDir={segdir}{os.sep}",
                               f"--outDir={out}{os.sep}", "--features=MEAN,AREA_PIXELS_COUNT",
                               r"--filePattern=.*\.tif", "--outputType=separatecsv", "--hsig=_c",
                               "--hpar=1", "--hchi=0", f"--hag={hag}"],
                              capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stdout + done.stderr

        cli_rels = pd.read_csv(out / "a_c1_nested_relations.csv")
        assert set(zip(cli_rels["Parent_Label"], cli_rels["Child_Label"])) == RELATIONS

        table = pd.read_csv(out / "a_c1_nested_features.csv", index_col=False).set_index("ROI_label")
        for parent in CHILDREN:
            for feature in ("MEAN", "AREA_PIXELS_COUNT"):
                # the table writes doubles at the stream's default 6 significant digits
                assert table.loc[parent, "aggr_" + feature] == pytest.approx(
                    py.loc[parent, (feature, agg)], rel=1e-5), (hag, parent, feature)
