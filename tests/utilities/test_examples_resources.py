# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

"""Tests for installed, version-matched example resources."""

from pathlib import Path

import pytest

from gprMax import examples
from gprMax._version import __version__
from packaging_config import EXCLUDED_PACKAGE_DATA, distribution_packages


@pytest.mark.unit
def test_example_categories_are_available():
    categories = dict(examples.list_examples())

    assert {"gpr", "antennas", "features", "jupyter-notebooks", "rcs", "dgtd", "dgtd_subgrid"} <= categories.keys()
    assert all(count > 0 for count in categories.values())


@pytest.mark.unit
def test_example_source_uses_running_checkout_or_installed_resources(tmp_path, monkeypatch):
    other = tmp_path / "installed" / "gprMax" / "_examples"
    other.mkdir(parents=True)
    monkeypatch.setattr(examples.resources, "files", lambda package: other, raising=False)

    with examples._example_source() as source:
        assert source == Path(__file__).resolve().parents[2] / "examples"

    # A generic site-packages/examples directory may belong to another package.
    unrelated = tmp_path / "installed" / "examples"
    unrelated.mkdir()
    (unrelated / "README.rst").touch()
    monkeypatch.setattr(examples, "__file__", str(other.parent / "examples.py"))
    with examples._example_source() as source:
        assert source == other


@pytest.mark.unit
def test_gssi_native_input_matches_toolbox_antenna():
    from gprMax import Box, Edge, Plate
    from gprMax.hash_cmds_file import get_user_objects
    from gprMax.toolboxes.GPRAntennaModels.GSSI import antenna_like_GSSI_1500

    root = Path(__file__).resolve().parents[2] / "examples"
    path = root / "gpr/antennas/gssi_1500/antenna_like_GSSI_1500_fs.in"
    commands = path.read_text(encoding="utf-8").splitlines()
    actual = get_user_objects([s for s in commands if s and not s.startswith("##")])
    expected = antenna_like_GSSI_1500(0.125, 0.094, 0.100, resolution=0.001)

    # The parser groups sources before geometry. Preserve the drawing order of
    # the overlapping solids, plates, and edges when comparing the two models.
    def antenna_objects(objects):
        geometry = (Box, Plate, Edge)
        types = {type(obj) for obj in expected}
        other = [obj for obj in objects if type(obj) in types and not isinstance(obj, geometry)]
        return sorted(other, key=lambda obj: obj.hash) + [
            obj for obj in objects if isinstance(obj, geometry)
        ]

    parsed, reference = antenna_objects(actual), antenna_objects(expected)
    assert len(parsed) == len(reference)
    for obj, model in zip(parsed, reference):
        assert type(obj) is type(model)
        for key, value in model.kwargs.items():
            if key in ("p1", "p2"):
                assert obj.kwargs[key] == pytest.approx(value, abs=1e-12)
            else:
                assert obj.kwargs[key] == value


@pytest.mark.unit
def test_copy_examples_uses_versioned_default_and_preserves_layout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    workspace = examples.copy_examples()

    assert workspace == tmp_path / f"gprMax-examples-{__version__}"
    assert (workspace / "examples" / "README.rst").is_file()
    assert (workspace / "examples" / "gpr" / "basic" / "cylinder_Ascan_2D.in").is_file()
    assert (workspace / "examples" / "dgtd" / "buried_pipe" / "run.py").is_file()
    assert (workspace / "examples" / "dgtd_subgrid" / "buried_targets" / "run.py").is_file()
    assert not list((workspace / "examples").rglob("__pycache__"))
    assert not list((workspace / "examples").rglob("*.pyc"))


@pytest.mark.unit
def test_copy_examples_refuses_existing_tree_without_force(tmp_path):
    destination = tmp_path / "workspace"
    examples.copy_examples(destination)

    with pytest.raises(FileExistsError, match="already exists"):
        examples.copy_examples(destination)


@pytest.mark.unit
def test_copy_examples_force_updates_files_and_preserves_unrelated_files(tmp_path):
    destination = tmp_path / "workspace"
    examples.copy_examples(destination)
    marker = destination / "examples" / "local-notes.txt"
    marker.write_text("keep", encoding="utf-8")
    readme = destination / "examples" / "README.rst"
    readme.write_text("stale", encoding="utf-8")

    examples.copy_examples(destination, force=True)

    assert marker.read_text(encoding="utf-8") == "keep"
    assert readme.read_text(encoding="utf-8").startswith("==============")


@pytest.mark.unit
@pytest.mark.parametrize("error", [FileNotFoundError, ModuleNotFoundError])
def test_example_source_does_not_handle_errors_raised_by_caller(error):
    with pytest.raises(error, match="raised by caller"):
        with examples._example_source():
            raise error("raised by caller")


@pytest.mark.unit
def test_copy_examples_reports_destination_errors(tmp_path, monkeypatch):
    def fail_copy(source, target, **kwargs):
        raise FileNotFoundError(f"could not create {target}")

    monkeypatch.setattr(examples.shutil, "copytree", fail_copy)

    with pytest.raises(FileNotFoundError, match="could not create"):
        examples.copy_examples(tmp_path / "workspace")


@pytest.mark.unit
def test_examples_cli_lists_and_copies(tmp_path, capsys):
    assert examples.main(["list"]) == 0
    assert "Examples distributed with gprMax" in capsys.readouterr().out

    destination = tmp_path / "copied"
    assert examples.main(["copy", str(destination)]) == 0
    output = capsys.readouterr().out
    assert str(destination / "examples") in output
    assert "python -m gprMax examples/gpr/basic/cylinder_Ascan_2D.in" in output


@pytest.mark.unit
def test_wheel_packages_exclude_developer_archives_but_keep_toolboxes_and_examples():
    packages = set(distribution_packages())

    assert "gprMax" in packages
    assert "gprMax._examples" in packages
    assert "gprMax.toolboxes" in packages
    assert "gprMax.toolboxes.Marimo" in packages
    assert "gprMax.toolboxes.Marimo.recipes" in packages
    assert "gprMax.toolboxes.Marimo.examples" in packages
    assert not any(name == "testing" or name.startswith("testing.") for name in packages)
    assert not any(
        name == "reframe_tests" or name.startswith("reframe_tests.") for name in packages
    )


@pytest.mark.unit
def test_large_generated_toolbox_assets_are_excluded_from_wheels():
    package_exclusions = EXCLUDED_PACKAGE_DATA["gprMax"]
    cython_exclusions = EXCLUDED_PACKAGE_DATA["gprMax.cython"]
    step_exclusions = EXCLUDED_PACKAGE_DATA["gprMax.toolboxes.STEPtoVoxel"]
    stl_exclusions = EXCLUDED_PACKAGE_DATA["gprMax.toolboxes.STLtoVoxel"]

    assert {"config.pxd", "*.pxd"} <= set(package_exclusions)
    assert {"*.c", "*.pyx", "*.pxd", "*.jinja"} <= set(cython_exclusions)
    assert "examples/patch_antenna/output/*" in step_exclusions
    assert "examples/stl/Trinity_Alps.stl" in stl_exclusions
    assert "examples/stl/Stanford_Bunny.h5" in stl_exclusions
    assert "examples/stl/Stanford_Bunny.stl" not in stl_exclusions


@pytest.mark.unit
def test_source_distribution_uses_the_same_large_asset_exclusions():
    manifest = Path(__file__).resolve().parents[2] / "MANIFEST.in"
    directives = {
        line.strip()
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert "prune testing" in directives
    assert "prune reframe_tests" in directives
    assert "prune gprMax/toolboxes/STEPtoVoxel/examples/patch_antenna/output" in directives
    assert "prune gprMax/toolboxes/STLtoVoxel/examples/stl/point_cloud" in directives
    assert "global-exclude *.so *.pyd" in directives

    for path in EXCLUDED_PACKAGE_DATA["gprMax.toolboxes.STLtoVoxel"]:
        if "*" not in path:
            assert f"exclude gprMax/toolboxes/STLtoVoxel/{path}" in directives
