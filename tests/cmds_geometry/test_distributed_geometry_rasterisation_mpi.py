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

"""Genuine multi-rank regressions for geometry rasterisation validation."""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

import gprMax

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = Path(sys.executable).with_name("mpiexec.exe" if os.name == "nt" else "mpiexec")
MPIEXEC = str(LAUNCHER) if LAUNCHER.is_file() else shutil.which("mpiexec")
REQUIRES_MPI = pytest.mark.skipif(
    MPIEXEC is None or importlib.util.find_spec("mpi4py") is None,
    reason="requires mpi4py and an MPI launcher",
)


def _environment():
    environment = os.environ.copy()
    environment.pop("FI_PROVIDER", None)
    environment.pop("MPI4PY_RC_FINALIZE", None)
    environment.update(
        {
            "PYTHONPATH": str(ROOT) + os.pathsep + environment.get("PYTHONPATH", ""),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "OMPI_MCA_rmaps_base_oversubscribe": "1",
            "PRTE_MCA_rmaps_default_mapping_policy": ":oversubscribe",
        }
    )
    return environment


def _run_mpi(tmp_path, output, case, partition, geofile=None, database=None):
    command = [
        MPIEXEC,
        "-n",
        "2",
        sys.executable,
        str(Path(__file__).resolve()),
        str(output),
        "--case",
        case,
        "--partition",
        *(str(value) for value in partition),
    ]
    if geofile is not None:
        command.extend(["--geofile", str(geofile), "--database", database])
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _write_source_geometry(tmp_path):
    output = tmp_path / "import_source"
    dl = 1e-3
    scene = gprMax.Scene()
    scene.add(gprMax.Discretisation(p1=(dl, dl, dl)))
    scene.add(gprMax.Domain(p1=(0.004, 0.004, 0.004)))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(iterations=1))
    scene.add(gprMax.Box(p1=(dl, dl, dl), p2=(3 * dl, 3 * dl, 3 * dl), material_id="pec"))
    scene.add(
        gprMax.GeometryObjectsWrite(
            p1=(0.0, 0.0, 0.0), p2=(0.004, 0.004, 0.004), filename=str(output)
        )
    )
    gprMax.run(
        scenes=[scene],
        n=1,
        geometry_only=True,
        outputfile=output,
        hide_progress_bars=True,
    )
    return output.with_suffix(".h5"), Path(f"{output}_materials.json")


def _copy_transparent(source, destination, *, clear_components):
    shutil.copy2(source, destination)
    with h5py.File(destination, "r+") as geometry:
        data = geometry["data"]
        data[...] = np.full(data.shape, -1, dtype=data.dtype)
        if clear_components:
            id_shape = geometry["ID"].shape
            del geometry["ID"]
            geometry.create_dataset("ID", data=np.full(id_shape, -1, dtype=np.int16))
            for name in ("rigidE", "rigidH"):
                dataset = geometry[name]
                dataset[...] = np.full(dataset.shape, -1, dtype=dataset.dtype)
    return destination


@pytest.fixture(scope="module")
def transparent_geometry_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("transparent_geometry")
    source, database = _write_source_geometry(root)
    return {
        "pec_edges": _copy_transparent(
            source, root / "transparent_pec.h5", clear_components=False
        ),
        "noop": _copy_transparent(source, root / "transparent_noop.h5", clear_components=True),
        "database": database.stem,
    }


@REQUIRES_MPI
def test_mpi_import_accepts_transparent_voxels_with_pec_edges(
    tmp_path, transparent_geometry_files
):
    output = tmp_path / "transparent_pec"
    _run_mpi(
        tmp_path,
        output,
        "geometry",
        (2, 1, 1),
        geofile=transparent_geometry_files["pec_edges"],
        database=transparent_geometry_files["database"],
    )

    pec_edges = 0
    for rank in range(2):
        with np.load(output.with_suffix(f".rank{rank}.npz")) as data:
            pec_edges += int(data["pec_edges"])
    assert pec_edges > 0


@REQUIRES_MPI
def test_mpi_import_accepts_completely_transparent_noop(tmp_path, transparent_geometry_files):
    output = tmp_path / "transparent_noop"
    _run_mpi(
        tmp_path,
        output,
        "geometry",
        (2, 1, 1),
        geofile=transparent_geometry_files["noop"],
        database=transparent_geometry_files["database"],
    )

    for rank in range(2):
        with np.load(output.with_suffix(f".rank{rank}.npz")) as data:
            assert int(data["pec_edges"]) == 0


@REQUIRES_MPI
def test_mpi_thin_wire_has_single_transverse_owner(tmp_path):
    output = tmp_path / "thin_wire"
    _run_mpi(tmp_path, output, "thin-wire", (1, 2, 1))

    records = []
    for rank in range(2):
        with np.load(output.with_suffix(f".rank{rank}.npz")) as data:
            assert int(data["wire_count"]) == 1
            np.testing.assert_array_equal(data["global_start"], [2, 4, 4])
            np.testing.assert_array_equal(data["global_stop"], [6, 4, 4])
            assert data["records"].shape == (1,)
            records.append(int(data["records"][0]))
    assert sorted(records) == [0, 4]


def _geometry_scene(geofile, database):
    dl = 1e-3
    scene = gprMax.Scene()
    scene.add(gprMax.Discretisation(p1=(dl, dl, dl)))
    scene.add(gprMax.Domain(p1=(0.004, 0.004, 0.004)))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(iterations=1))
    scene.add(gprMax.OMPThreads(n=1))
    scene.add(
        gprMax.GeometryObjectsRead(
            p1=(0.0, 0.0, 0.0),
            geofile=str(geofile),
            material_database=database,
        )
    )
    return scene


def _thin_wire_scene():
    dl = 1e-3
    scene = gprMax.Scene()
    scene.add(gprMax.Discretisation(p1=(dl, dl, dl)))
    scene.add(gprMax.Domain(p1=(0.016, 0.016, 0.016)))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(iterations=1))
    scene.add(gprMax.OMPThreads(n=1))
    scene.add(
        gprMax.ThinWire(
            p1=(0.002, 0.004, 0.004),
            p2=(0.006, 0.004, 0.004),
            radius=1e-4,
        )
    )
    return scene


def _build_and_capture(scene, output, partition):
    import gprMax.model as model_mod

    captured = {}
    original_build = model_mod.Model.build

    def patched_build(self):
        original_build(self)
        captured["grid"] = self.G

    model_mod.Model.build = patched_build
    try:
        gprMax.run(
            scenes=[scene],
            outputfile=output,
            geometry_only=True,
            mpi=tuple(partition),
            hide_progress_bars=True,
            log_level=40,
        )
    finally:
        model_mod.Model.build = original_build
    return captured["grid"]


def _worker(args):
    if args.case == "thin-wire":
        grid = _build_and_capture(_thin_wire_scene(), args.output, args.partition)
    else:
        grid = _build_and_capture(
            _geometry_scene(args.geofile, args.database), args.output, args.partition
        )

    from mpi4py import MPI

    destination = args.output.with_suffix(f".rank{MPI.COMM_WORLD.rank}.npz")
    if args.case == "thin-wire":
        wire = grid.thinwires[0]
        np.savez(
            destination,
            wire_count=len(grid.thinwires),
            global_start=np.asarray(wire.global_start, dtype=np.int64),
            global_stop=np.asarray(wire.global_stop, dtype=np.int64),
            records=np.asarray(
                [int(count) for count, _ in grid.geometry_rasterisation_records],
                dtype=np.int64,
            ),
        )
    else:
        pec_numid = next(material.numID for material in grid.materials if material.is_pec)
        np.savez(destination, pec_edges=np.count_nonzero(grid.ID == pec_numid))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=("geometry", "thin-wire"), required=True)
    parser.add_argument("--partition", type=int, nargs=3, required=True)
    parser.add_argument("--geofile", type=Path)
    parser.add_argument("--database")
    _worker(parser.parse_args())
