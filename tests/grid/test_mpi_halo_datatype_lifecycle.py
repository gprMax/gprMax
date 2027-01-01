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

from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI

import gprMax
import gprMax.model
from gprMax.contexts import Context, MPIContext
from gprMax.grid.mpi_grid import MPIGrid
from gprMax.mpi_model import MPIModel
from gprMax.utilities.mpi import Dim, Dir


class _RecordingDatatype:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def Free(self):
        self.calls.append(f"free_{self.name}")


def _empty_halo_maps():
    maps = np.empty((3, 2), dtype=object)
    maps.fill(MPI.DATATYPE_NULL)
    return maps


def test_halo_datatype_cleanup_is_complete_and_idempotent():
    calls = []
    send = _empty_halo_maps()
    recv = _empty_halo_maps()
    send[Dim.X][Dir.NEG] = _RecordingDatatype("send", calls)
    recv[Dim.Y][Dir.POS] = _RecordingDatatype("recv", calls)
    grid = SimpleNamespace(
        send_halo_map=send,
        recv_halo_map=recv,
        _halo_maps_initialised=True,
        _halo_maps_freed=False,
        complete_halo_swaps=lambda: calls.append("complete_halo_swaps"),
    )

    MPIGrid.free_halo_maps(grid)
    MPIGrid.free_halo_maps(grid)

    assert calls == ["complete_halo_swaps", "free_send", "free_recv"]
    assert grid._halo_maps_freed
    assert all(datatype == MPI.DATATYPE_NULL for datatype in send.flat)
    assert all(datatype == MPI.DATATYPE_NULL for datatype in recv.flat)


def _recording_context(calls, model):
    context = MPIContext.__new__(MPIContext)
    context.model = model
    context.rank = 0
    context.comm = SimpleNamespace(
        Barrier=lambda: calls.append("barrier"), Free=lambda: calls.append("free_comm")
    )
    return context


def test_mpi_context_retires_geometry_fixed_grid_after_all_runs(monkeypatch):
    calls = []
    grid = SimpleNamespace(
        free_halo_maps=lambda: calls.append("free_halo_maps"),
        free_communicators=lambda: calls.append("free_communicators"),
    )
    context = _recording_context(calls, SimpleNamespace(G=grid))

    monkeypatch.setattr(Context, "run", lambda self: calls.append("run_all_models") or {})

    assert context.run() == {}
    assert calls == [
        "run_all_models",
        "free_halo_maps",
        "free_communicators",
        "barrier",
        "free_comm",
    ]
    assert context.comm is None


def test_mpi_context_frees_its_communicator_after_ordinary_runs(monkeypatch):
    calls = []
    context = _recording_context(calls, None)

    monkeypatch.setattr(Context, "run", lambda self: calls.append("run_all_models") or {})

    assert context.run() == {}
    assert calls == ["run_all_models", "barrier", "free_comm"]
    assert context.comm is None


def test_spare_mpi_rank_has_no_communicator_to_free(monkeypatch):
    context = MPIContext.__new__(MPIContext)
    context.comm = None

    monkeypatch.setattr(Context, "run", lambda self: pytest.fail("spare rank ran models"))

    assert context.run() == {}
    context._free_comm()
    assert context.comm is None


@pytest.mark.parametrize("comm", (MPI.COMM_WORLD, MPI.COMM_NULL), ids=("world", "null"))
def test_mpi_context_never_frees_world_or_null_communicator(comm):
    context = MPIContext.__new__(MPIContext)
    context.comm = comm

    context._free_comm()

    assert context.comm is None
    assert MPI.COMM_WORLD != MPI.COMM_NULL
    MPI.COMM_WORLD.Barrier()


def test_split_communicator_is_released_after_each_run(monkeypatch):
    monkeypatch.setattr(Context, "run", lambda self: {})
    for _ in range(3):
        comm = MPI.COMM_WORLD.Split(color=0, key=MPI.COMM_WORLD.rank)
        context = MPIContext.__new__(MPIContext)
        context.model = None
        context.rank = MPI.COMM_WORLD.rank
        context.comm = comm

        assert context.run() == {}
        assert comm == MPI.COMM_NULL
        assert context.comm is None


GRID_COMMUNICATORS = (
    "comm",
    "x_comm",
    "y_comm",
    "z_comm",
    "x_line_comm",
    "y_line_comm",
    "z_line_comm",
    "pml_comm",
)


@pytest.mark.parametrize("has_pml", (True, False), ids=("pml", "no_pml"))
def test_retired_grid_frees_all_its_communicators(has_pml):
    grid = MPIGrid(MPI.COMM_WORLD.Create_cart([MPI.COMM_WORLD.size, 1, 1]))
    if has_pml:
        grid.pml_comm = grid.comm.Split(0, grid.comm.rank)
    handles = [getattr(grid, name) for name in GRID_COMMUNICATORS]

    grid.free_communicators()
    grid.free_communicators()

    assert all(comm == MPI.COMM_NULL for comm in handles)


def test_mpi_model_creates_one_grid(monkeypatch):
    created = []
    monkeypatch.setattr(MPIModel, "_create_grid", lambda self: created.append(self) or object())
    monkeypatch.setattr(
        gprMax.model.config, "get_model_config", lambda: SimpleNamespace(ompthreads=1)
    )
    monkeypatch.setattr(gprMax.model, "set_omp_threads", lambda threads: threads)

    model = MPIModel(comm=MPI.COMM_WORLD)

    assert created == [model]


def _scene():
    scene = gprMax.Scene()
    scene.add(gprMax.Discretisation(p1=(0.002,) * 3))
    scene.add(gprMax.Domain(p1=(0.024,) * 3))
    scene.add(gprMax.PMLThickness(thickness=2))
    scene.add(gprMax.TimeWindow(iterations=5))
    scene.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=6e9, id="pulse"))
    scene.add(gprMax.HertzianDipole(p1=(0.010,) * 3, polarisation="z", waveform_id="pulse"))
    scene.add(gprMax.Rx(p1=(0.012,) * 3))
    return scene


@pytest.mark.integration
@pytest.mark.parametrize(
    ("runs", "options"),
    (
        (3, {}),
        (1, {"n": 3, "geometry_fixed": True}),
    ),
    ids=("ordinary", "geometry_fixed"),
)
def test_mpi_runs_leave_no_grid_communicators_alive(tmp_path, monkeypatch, runs, options):
    grids = []
    original_init = MPIGrid.__init__

    def recording_init(self, comm):
        original_init(self, comm)
        grids.append(self)

    monkeypatch.setattr(MPIGrid, "__init__", recording_init)

    for run in range(runs):
        gprMax.run(
            scenes=[_scene()],
            mpi=(MPI.COMM_WORLD.size, 1, 1),
            outputfile=str(tmp_path / f"model{run}"),
            hide_progress_bars=True,
            log_level=40,
            **options,
        )

    assert len(grids) == runs
    for grid in grids:
        assert all(getattr(grid, name) == MPI.COMM_NULL for name in GRID_COMMUNICATORS)


def test_gathered_output_state_restores_rank_local_geometry_after_error():
    receiver = SimpleNamespace(coord=np.array((2, 3, 4), dtype=np.int32))
    source = SimpleNamespace(coord=np.array((5, 6, 7), dtype=np.int32))
    grid = SimpleNamespace(
        size=np.array((8, 9, 10), dtype=np.int32),
        global_size=np.array((16, 9, 10), dtype=np.int32),
        rxs=[receiver],
        voltagesources=[],
        magneticdipoles=[],
        hertziandipoles=[source],
        transmissionlines=[],
        magneticfrillsources=[],
        networkterminals=[],
        port_monitors=[],
    )
    local_rxs = grid.rxs
    local_sources = grid.hertziandipoles
    local_receiver_coord = receiver.coord
    local_source_coord = source.coord
    local_size = grid.size

    def gather_grid_objects():
        receiver.coord = receiver.coord + 10
        source.coord = source.coord + 10
        grid.rxs = [SimpleNamespace(coord=np.array((12, 13, 14)))]

    grid.gather_grid_objects = gather_grid_objects

    with pytest.raises(RuntimeError, match="write failed"):
        with MPIGrid.gathered_output_state(grid):
            grid.size = grid.global_size
            raise RuntimeError("write failed")

    assert grid.rxs is local_rxs
    assert grid.hertziandipoles is local_sources
    assert receiver.coord is local_receiver_coord
    assert source.coord is local_source_coord
    assert grid.size is local_size
    np.testing.assert_array_equal(receiver.coord, (2, 3, 4))
    np.testing.assert_array_equal(source.coord, (5, 6, 7))
    np.testing.assert_array_equal(grid.size, (8, 9, 10))
