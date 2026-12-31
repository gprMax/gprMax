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

"""Smoke test executed from an installed binary wheel, outside the source tree."""

from __future__ import annotations

import importlib
import importlib.machinery
import os
import subprocess
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

from packaging.requirements import Requirement

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="gprmax-matplotlib-"))

import gprMax
from gprMax.examples import copy_examples, list_examples
from gprMax.toolboxes.STLtoVoxel.convert import convert_file

CYTHON_MODULES = (
    "dgtd",
    "dgtd_bulk",
    "eigenmode_dft",
    "eigenmode_source",
    "fields_updates_dispersive",
    "fields_updates_hsg",
    "fields_updates_normal",
    "fractals_generate",
    "geometry_outputs",
    "geometry_primitives",
    "impedance_surface",
    "network_port",
    "ntff",
    "plane_wave",
    "pml_build",
    "pml_updates_electric_HORIPML",
    "pml_updates_electric_MRIPML",
    "pml_updates_magnetic_HORIPML",
    "pml_updates_magnetic_MRIPML",
    "sar_averaging",
    "sar_tetra",
    "snapshots",
    "symmetry_boundaries",
    "symmetry_boundaries_dispersive",
    "symmetry_boundaries_dispersive_complex",
    "virtual_waveguide",
    "yee_cell_build",
    "yee_cell_setget_rigid",
)


def _assert_mesher_platforms() -> None:
    """Evaluate the installed metadata, including a source build on ARM Linux."""
    requirements = [Requirement(req) for req in distribution("gprMax").requires]
    (gmsh,) = [req for req in requirements if req.name == "gmsh"]
    assert gmsh.marker is not None
    for platform, machine, supported in (
        ("linux", "x86_64", True),
        ("linux", "aarch64", False),
        ("linux", "arm64", False),
        ("linux", "armv7l", False),
        ("win32", "AMD64", True),
        ("win32", "x86_64", True),
        ("win32", "ARM64", False),
        ("darwin", "arm64", True),
        ("darwin", "x86_64", True),
    ):
        environment = {"sys_platform": platform, "platform_machine": machine, "extra": ""}
        assert gmsh.marker.evaluate(environment) == supported, environment


def _assert_compiled_extensions_load() -> None:
    extension_suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    for name in CYTHON_MODULES:
        module = importlib.import_module(f"gprMax.cython.{name}")
        assert module.__file__ is not None
        assert module.__file__.endswith(extension_suffixes), module.__file__


def _assert_only_wheel_payload_is_installed() -> None:
    package = Path(gprMax.__file__).resolve().parent
    cython_dir = package / "cython"
    assert not list(cython_dir.glob("*.pyx"))
    assert not list(cython_dir.glob("*.c"))
    assert not list(package.rglob("*.pxd"))
    # The DGTD CUDA solver compiles these resources at runtime.
    for source in (
        "maxwell.h", "maxwell_tile.h", "kernels.cu", "hp_maxwell.cu",
        "observations.cu", "cuda2d.cu", "time_ntff.cu",
    ):
        assert (package / "dgtd" / source).is_file(), source
    for library in ("boundary", "integrators", "maxwell", "observations", "sources", "spectrum", "subgrid"):
        assert (package / "dgtd" / f"{library}.metal").is_file()
    for shader in ("metal_impedance.metal", "metal_modal.metal"):
        assert (package / "updates" / shader).is_file(), shader
    payload = distribution("gprMax")
    assert payload.read_text("top_level.txt").split() == ["gprMax"]
    assert not any(str(path).startswith("toolboxes/") for path in payload.files)


def _assert_toolbox_namespace_is_private(workspace: Path) -> None:
    foreign = workspace / "toolboxes"
    foreign.mkdir()
    (foreign / "__init__.py").write_text("SENTINEL = 'unrelated'\n", encoding="utf-8")
    script = (
        "import toolboxes\n"
        "import gprMax.toolboxes\n"
        "from gprMax.toolboxes.SFCW.processing import load_receiver\n"
        "assert toolboxes.SENTINEL == 'unrelated'\n"
        "assert load_receiver.__module__ == 'gprMax.toolboxes.SFCW.processing'\n"
    )
    subprocess.run([sys.executable, "-c", script], cwd=workspace, check=True)
    subprocess.run(
        [sys.executable, "-m", "gprMax.toolboxes.Plotting.plot_port", "--help"],
        cwd=workspace,
        check=True,
    )


def _assert_examples_are_available(workspace: Path) -> None:
    categories = dict(list_examples())
    assert categories.get("gpr", 0) > 0
    assert categories.get("antennas", 0) > 0

    copied = copy_examples(workspace)
    assert (copied / "examples" / "gpr" / "basic" / "cylinder_Ascan_2D.in").is_file()
    features = copied / "examples" / "features"
    for case in ("matched_port_2d", "copper_cylinder_2d"):
        folder = features / "impedance_surface" / case
        assert (folder / f"{case}.py").is_file()
        assert (folder / "README.rst").is_file()
        assert (folder / "plot_results.py").is_file()
        assert (folder / "figures" / "traces.png").is_file()
    guide = features / "impedance_surface" / "rectangular_waveguide_comparison"
    assert (guide / "run_comparison.py").is_file()
    assert (guide / "README.rst").is_file()
    assert (guide / "plot_results.py").is_file()
    assert (guide / "figures" / "comparison.png").is_file()
    assert (features / "eigenmode_ports" / "example_7_auto_degenerate_te11" / "auto_degenerate_te11.in").is_file()
    assert (features / "eigenmode_ports" / "matched_contact" / "matched_contact.py").is_file()
    assert (features / "eigenmode_ports" / "matched_contact" / "matched_contact.in").is_file()
    assert not list(features.rglob("*_EigenmodeExcitation.png"))
    # These scripts share helpers with other examples. Their imports must
    # work in a copied tree without the developer-only testing package.
    for number in (10, 11):
        (script,) = (features / "eigenmode_tracking").glob(f"example_{number}_*/tracked_modes.py")
        subprocess.run([sys.executable, str(script), "--help"], cwd=copied, check=True)
    standalone = copied / "examples" / "dgtd"
    coupled = copied / "examples" / "dgtd_subgrid"
    for folder in (standalone / "buried_pipe", coupled / "buried_targets"):
        assert (folder / "run.py").is_file()
        assert (folder / "README.md").is_file()
    assert (standalone / "_shared" / "plot_ascan.py").is_file()
    # Exercise redirected output on systems with a non-UTF-8 console, including Windows CI.
    comparison = subprocess.run(
        [sys.executable, "-m", "examples.dgtd.dipole.plot", "--output", "comparison.png"],
        cwd=copied,
        env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "ascii:strict"},
        stdout=subprocess.PIPE,
        check=True,
    )
    assert comparison.stdout.count(b"vs COMSOL") == 3
    assert (copied / "comparison.png").stat().st_size > 0
    assert (coupled / "buried_targets" / "compare.py").is_file()
    for table in ("summary.csv", "echoes.csv"):
        assert (coupled / "buried_targets" / "results" / table).is_file()
    for category in (standalone, coupled):
        assert (category / "buried_pipe" / "run.py").is_file()
        assert (category / "pec_sphere" / "figures" / "rcs.png").is_file()
        subprocess.run(
            [sys.executable, str(category / "pec_sphere" / "run_dgtd.py"), "--help"],
            cwd=copied,
            check=True,
        )


def _assert_matlab_utilities_are_available() -> None:
    toolboxes = Path(importlib.import_module("gprMax.toolboxes").__file__).resolve().parent
    matlab = toolboxes / "Utilities" / "MATLAB"
    assert (matlab / "gprmax_read_h5.m").is_file()
    assert (matlab / "gprmax_h5_to_mat.m").is_file()
    assert (matlab / "gprmax_h5_get.m").is_file()
    assert (matlab / "plot_Ascan.m").is_file()
    assert (matlab / "plot_Bscan.m").is_file()


def _assert_stl_toolbox_is_available() -> None:
    """Exercise the STL dependency from an installed distribution."""

    toolboxes = Path(importlib.import_module("gprMax.toolboxes").__file__).resolve().parent
    source = toolboxes / "STLtoVoxel" / "examples" / "stl" / "Stanford_Bunny.stl"
    assert source.is_file()

    volume = convert_file(source, (0.004, 0.004, 0.004), parallel=False)
    assert volume.ndim == 3
    assert volume.size > 0
    assert (volume >= 0).any()


def _run_tiny_cpu_model(output: Path) -> None:
    scene = gprMax.Scene()
    scene.add(gprMax.Discretisation(p1=(0.001, 0.001, 0.001)))
    scene.add(gprMax.Domain(p1=(0.01, 0.01, 0.01)))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(iterations=300))
    scene.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
    scene.add(
        gprMax.HertzianDipole(p1=(0.005, 0.005, 0.005), polarisation="z", waveform_id="pulse")
    )
    scene.add(gprMax.Rx(p1=(0.006, 0.005, 0.005), outputs=["Ez"]))

    gprMax.run(
        scenes=[scene],
        outputfile=str(output),
        hide_progress_bars=True,
        log_level=30,
    )
    assert output.with_suffix(".h5").is_file()


def main() -> None:
    assert "gmsh" not in sys.modules, "FDTD import must not load Gmsh"
    _assert_mesher_platforms()
    _assert_compiled_extensions_load()
    _assert_only_wheel_payload_is_installed()
    _assert_matlab_utilities_are_available()
    with tempfile.TemporaryDirectory(prefix="gprmax-wheel-") as directory:
        root = Path(directory)
        _assert_toolbox_namespace_is_private(root)
        _assert_examples_are_available(root / "workspace")
        _assert_stl_toolbox_is_available()
        with patch.dict(sys.modules, gmsh=None):
            _run_tiny_cpu_model(root / "smoke")
            for extent in ((0.01, 0.01, 0.01), (0.01, 0.01, float("inf"))):
                scene = gprMax.Scene()
                scene.add(gprMax.DGTDDomain(p1=extent))
                scene.add(gprMax.Discretisation((0.001,) * 3))
                scene.add(gprMax.TimeWindow(iterations=2))
                scene.add(gprMax.PMLThickness(thickness=0))
                try:
                    gprMax.run(
                        scenes=[scene], geometry_only=True, outputfile=root / "mesh",
                        hide_progress_bars=True, log_level=40,
                    )
                except ImportError as error:
                    assert "Gmsh Python module" in str(error)
                else:
                    raise AssertionError("DGTD mesh generation requires a Gmsh installation")


if __name__ == "__main__":
    main()
