"""The plugin manifest (plugin.json) offers feature names Nyxus accepts.

A front end builds its feature list from the manifest's "features" input and passes the manifest's
default when the user picks nothing, so the default and every listed name must be ones the feature
parser knows. A group name carries its asterisks: *ALL_INTENSITY*, not ALL_INTENSITY.
"""
import json
import pathlib

import pytest

import nyxus

REPO = pathlib.Path(__file__).resolve().parent.parent.parent


def _feature_items():
    manifest = json.loads((REPO / "plugin.json").read_text(encoding="utf-8"))
    (features,) = [i for i in manifest["inputs"] if i["name"] == "features"]
    return features["options"]["items"]


def _listed_names():
    return [name for choice in _feature_items()["oneOf"] for name in choice["enum"]]


def test_plugin_manifest_default_is_a_listed_name_mechanics():
    assert _feature_items()["default"] in _listed_names()


def test_plugin_manifest_names_are_accepted_mechanics():
    names = _listed_names()
    assert len(names) == len(set(names)) > 100
    for name in [_feature_items()["default"]] + names:
        nyxus.Nyxus([name])


def test_plugin_manifest_group_without_asterisks_is_refused_mechanics():
    with pytest.raises(Exception, match="ALL_INTENSITY"):
        nyxus.Nyxus(["ALL_INTENSITY"])
