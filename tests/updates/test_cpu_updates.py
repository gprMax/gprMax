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

import argparse
from types import SimpleNamespace

import numpy as np
import pytest
from pytest import MonkeyPatch

from gprMax import config, gprMax
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.materials import create_built_in_materials
from gprMax.pml import CFS
from gprMax.sources import HertzianDipole, MagneticDipole
from gprMax.updates.cpu_updates import CPUUpdates


def build_grid(nx: int, ny: int, nz: int, dl: float = 0.001, dt: float = 3e-9) -> FDTDGrid:
    grid = FDTDGrid()
    grid.nx = nx
    grid.ny = ny
    grid.nz = nz
    grid.dx = dl
    grid.dy = dl
    grid.dz = dl
    grid.dt = dt
    create_built_in_materials(grid)
    grid.initialise_geometry_arrays()
    grid.pmls["cfs"] = [CFS()]

    grid.build()

    return grid


@pytest.fixture
def config_mock(monkeypatch: MonkeyPatch):
    def _mock_simulation_config() -> config.SimulationConfig:
        args = argparse.Namespace(**gprMax.args_defaults)
        args.inputfile = "test.in"
        return config.SimulationConfig(args)

    def _mock_model_config() -> config.ModelConfig:
        model_config = config.ModelConfig(1)
        model_config.ompthreads = 1
        return model_config

    monkeypatch.setattr(config, "sim_config", _mock_simulation_config())
    monkeypatch.setattr(config, "get_model_config", _mock_model_config)


def test_update_magnetic_zero_grid(config_mock):
    grid = build_grid(100, 100, 100)

    expected_value = np.zeros((101, 101, 101))

    cpu_updates = CPUUpdates(grid)
    cpu_updates.update_magnetic()

    assert np.equal(grid.Ex, expected_value).all()
    assert np.equal(grid.Ey, expected_value).all()
    assert np.equal(grid.Ez, expected_value).all()
    assert np.equal(grid.Hx, expected_value).all()
    assert np.equal(grid.Hy, expected_value).all()
    assert np.equal(grid.Hz, expected_value).all()

    for pml in grid.pmls["slabs"]:
        assert np.equal(pml.HPhi1, 0).all()
        assert np.equal(pml.HPhi2, 0).all()
        assert np.equal(pml.EPhi1, 0).all()
        assert np.equal(pml.EPhi2, 0).all()


def test_update_magnetic(config_mock):
    grid = build_grid(21, 21, 21)

    free_space_numid = next(
        material.numID for material in grid.materials if material.ID == "free_space"
    )
    grid.updatecoeffsH[free_space_numid] = 1

    grid.Ex = np.tile(np.array([[[1, 2], [2, 1]], [[2, 1], [1, 2]]], dtype=np.float32), (11, 11, 11))
    grid.Ey = np.tile(np.array([[[1, 3], [3, 1]], [[3, 1], [1, 3]]], dtype=np.float32), (11, 11, 11))
    grid.Ez = np.tile(np.array([[[1, 4], [4, 1]], [[4, 1], [1, 4]]], dtype=np.float32), (11, 11, 11))
    grid.Hx = np.tile(np.array([[[3, 1], [1, 3]], [[1, 3], [3, 1]]], dtype=np.float32), (11, 11, 11))
    grid.Hy = np.tile(np.array([[[1, 5], [5, 1]], [[5, 1], [1, 5]]], dtype=np.float32), (11, 11, 11))
    grid.Hz = np.tile(np.array([[[5, 3], [3, 5]], [[3, 5], [5, 3]]], dtype=np.float32), (11, 11, 11))

    expected_Ex = grid.Ex.copy()
    expected_Ey = grid.Ey.copy()
    expected_Ez = grid.Ez.copy()
    expected_Hx = grid.Hx.copy()
    expected_Hy = grid.Hy.copy()
    expected_Hz = grid.Hz.copy()
    expected_Hx[:, :-1, :-1] = np.tile(np.array([[[2]]], dtype=np.float32), (22, 21, 21))
    expected_Hy[:-1, :, :-1] = np.tile(np.array([[[3]]], dtype=np.float32), (21, 22, 21))
    expected_Hz[:-1, :-1, :] = np.tile(np.array([[[4]]], dtype=np.float32), (21, 21, 22))

    # The own-axis range includes both domain walls; this is required for
    # symmetric PMC ghost-node updates at the lower and upper faces.
    cpu_updates = CPUUpdates(grid)
    cpu_updates.update_magnetic()

    assert np.equal(grid.Ex, expected_Ex).all()
    assert np.equal(grid.Ey, expected_Ey).all()
    assert np.equal(grid.Ez, expected_Ez).all()
    assert np.equal(grid.Hx, expected_Hx).all()
    assert np.equal(grid.Hy, expected_Hy).all()
    assert np.equal(grid.Hz, expected_Hz).all()


def test_update_electric_a_non_dispersive_zero_grid(config_mock):
    grid = build_grid(100, 100, 100)

    expected_value = np.zeros((101, 101, 101))

    cpu_updates = CPUUpdates(grid)
    cpu_updates.update_electric_a()

    assert np.equal(grid.Ex, expected_value).all()
    assert np.equal(grid.Ey, expected_value).all()
    assert np.equal(grid.Ez, expected_value).all()
    assert np.equal(grid.Hx, expected_value).all()
    assert np.equal(grid.Hy, expected_value).all()
    assert np.equal(grid.Hz, expected_value).all()


def test_update_electric_a_non_dispersive(config_mock):
    grid = build_grid(21, 21, 21)

    free_space_numid = next(
        material.numID for material in grid.materials if material.ID == "free_space"
    )
    grid.updatecoeffsE[free_space_numid] = 1

    grid.Ex = np.tile(np.array([[[3, 1], [1, 3]], [[1, 3], [3, 1]]], dtype=np.float32), (11, 11, 11))
    grid.Ey = np.tile(np.array([[[1, 5], [5, 1]], [[5, 1], [1, 5]]], dtype=np.float32), (11, 11, 11))
    grid.Ez = np.tile(np.array([[[5, 3], [3, 5]], [[3, 5], [5, 3]]], dtype=np.float32), (11, 11, 11))
    grid.Hx = np.tile(np.array([[[1, 2], [2, 1]], [[2, 1], [1, 2]]], dtype=np.float32), (11, 11, 11))
    grid.Hy = np.tile(np.array([[[1, 3], [3, 1]], [[3, 1], [1, 3]]], dtype=np.float32), (11, 11, 11))
    grid.Hz = np.tile(np.array([[[1, 4], [4, 1]], [[4, 1], [1, 4]]], dtype=np.float32), (11, 11, 11))

    expected_Ex = grid.Ex.copy()
    expected_Ey = grid.Ey.copy()
    expected_Ez = grid.Ez.copy()
    expected_Hx = grid.Hx.copy()
    expected_Hy = grid.Hy.copy()
    expected_Hz = grid.Hz.copy()
    # The outer electric-field edges are not part of the standard update region.
    expected_Ex[:-1, 1:-1, 1:-1] = np.tile(np.array([[[2]]], dtype=np.float32), (21, 20, 20))
    expected_Ey[1:-1, :-1, 1:-1] = np.tile(np.array([[[3]]], dtype=np.float32), (20, 21, 20))
    expected_Ez[1:-1, 1:-1, :-1] = np.tile(np.array([[[4]]], dtype=np.float32), (20, 20, 21))

    cpu_updates = CPUUpdates(grid)
    cpu_updates.update_electric_a()

    assert np.equal(grid.Ex, expected_Ex).all()
    assert np.equal(grid.Ey, expected_Ey).all()
    assert np.equal(grid.Ez, expected_Ez).all()
    assert np.equal(grid.Hx, expected_Hx).all()
    assert np.equal(grid.Hy, expected_Hy).all()
    assert np.equal(grid.Hz, expected_Hz).all()


def test_update_electric_b_non_dispersive(config_mock):
    grid = build_grid(100, 100, 100)

    expected_value = np.zeros((101, 101, 101))

    cpu_updates = CPUUpdates(grid)
    cpu_updates.update_electric_b()

    assert np.equal(grid.Ex, expected_value).all()
    assert np.equal(grid.Ey, expected_value).all()
    assert np.equal(grid.Ez, expected_value).all()
    assert np.equal(grid.Hx, expected_value).all()
    assert np.equal(grid.Hy, expected_value).all()
    assert np.equal(grid.Hz, expected_value).all()


def _dispersive_updates(grid, poles):
    """Use exactly representable coefficients to check individual Yee stages."""
    grid.maxpoles = len(poles)
    grid.dispersivedtype = np.complex64 if np.iscomplexobj(poles) else np.float32
    grid.initialise_dispersive_arrays()
    grid.initialise_dispersive_update_coeff_array()
    grid.updatecoeffsE[1] = (0.5, 1, 2, 3, 0.25)
    grid.updatecoeffsdispersive[1] = np.ravel(poles)
    updates = CPUUpdates(grid)
    updates.set_dispersive_updates()
    return updates


def test_update_electric_a_dispersive(config_mock, make_kernel_grid):
    grid = make_kernel_grid()
    updates = _dispersive_updates(grid, [(3, 0.5, 0.5)])
    grid.Ex.fill(4)
    grid.Tx.fill(2)
    grid.Hz[:] = np.arange(grid.ny + 1)[None, :, None]
    grid.Hy[:] = 2 * np.arange(grid.nz + 1)
    updates.update_electric_a()

    # The weighted curl is 2 - 6. The old pole contributes a current of 6.
    expected_e = np.full_like(grid.Ex, 4)
    expected_t = np.full_like(grid.Tx, 2)
    expected_e[:-1, 1:-1, 1:-1] = 0.5 * 4 - 4 - 0.25 * 6
    expected_t[:, :-1, 1:-1, 1:-1] = 0.5 * 2 + 0.5 * 4
    np.testing.assert_array_equal(grid.Ex, expected_e)
    np.testing.assert_array_equal(grid.Tx, expected_t)
    assert not grid.Ey.any() and not grid.Ez.any()


def test_update_electric_b_dispersive(config_mock, make_kernel_grid):
    grid = make_kernel_grid()
    updates = _dispersive_updates(grid, [(3, 0.5, 0.5)])
    grid.Ey[1, 2, 3] = 4
    grid.Ty[0, 1, 2, 3] = 2
    updates.update_electric_a()
    # A source between stages replaces the electric field seen by stage B.
    grid.Ey[1, 2, 3] = -6
    updates.update_electric_b()

    expected = np.zeros_like(grid.Ty)
    expected[0, 1, 2, 3] = 0.5 * 2 + 0.5 * (4 - (-6))
    np.testing.assert_array_equal(grid.Ty, expected)
    assert grid.Ey[1, 2, 3] == -6


def test_update_magnetic_pml(config_mock):
    grid = build_grid(100, 100, 100)

    grid_expected_value = np.zeros((101, 101, 101))

    cpu_updates = CPUUpdates(grid)
    cpu_updates.update_magnetic_pml()

    assert np.equal(grid.Ex, grid_expected_value).all()
    assert np.equal(grid.Ey, grid_expected_value).all()
    assert np.equal(grid.Ez, grid_expected_value).all()
    assert np.equal(grid.Hx, grid_expected_value).all()
    assert np.equal(grid.Hy, grid_expected_value).all()
    assert np.equal(grid.Hz, grid_expected_value).all()

    for pml in grid.pmls["slabs"]:
        assert np.equal(pml.HPhi1, 0).all()
        assert np.equal(pml.HPhi2, 0).all()
        assert np.equal(pml.EPhi1, 0).all()
        assert np.equal(pml.EPhi2, 0).all()


def test_update_electric_pml(config_mock):
    grid = build_grid(100, 100, 100)

    grid_expected_value = np.zeros((101, 101, 101))

    cpu_updates = CPUUpdates(grid)
    cpu_updates.update_electric_pml()

    assert np.equal(grid.Ex, grid_expected_value).all()
    assert np.equal(grid.Ey, grid_expected_value).all()
    assert np.equal(grid.Ez, grid_expected_value).all()
    assert np.equal(grid.Hx, grid_expected_value).all()
    assert np.equal(grid.Hy, grid_expected_value).all()
    assert np.equal(grid.Hz, grid_expected_value).all()

    for pml in grid.pmls["slabs"]:
        assert np.equal(pml.HPhi1, 0).all()
        assert np.equal(pml.HPhi2, 0).all()
        assert np.equal(pml.EPhi1, 0).all()
        assert np.equal(pml.EPhi2, 0).all()


def test_update_magnetic_sources(config_mock, make_kernel_grid):
    grid = make_kernel_grid(dl=0.25)
    grid.updatecoeffsH[1, 4] = 0.125
    grid.Hy.fill(1)
    dipole = MagneticDipole()
    dipole.coord[:] = (1, 2, 3)
    dipole.polarisation = "y"
    dipole.start = dipole.stop = grid.dt
    dipole.waveformvalues_wholedt = np.array([7, 2, 9], dtype=grid.Hy.dtype)
    grid.magneticdipoles.append(dipole)
    updates = CPUUpdates(grid)
    for iteration in range(3):
        updates.update_magnetic_sources(iteration)

    expected = np.ones_like(grid.Hy)
    expected[1, 2, 3] -= 0.125 * 2 / 0.25**3
    np.testing.assert_array_equal(grid.Hy, expected)
    assert not grid.Hx.any() and not grid.Hz.any()


def test_update_electric_sources(config_mock, make_kernel_grid):
    grid = make_kernel_grid(dl=0.25)
    grid.updatecoeffsE[1, 4] = 0.5
    grid.Ez.fill(1)
    dipole = HertzianDipole()
    dipole.coord[:] = (1, 2, 3)
    dipole.polarisation = "z"
    dipole.dl = grid.dz
    # The dipole caches the gated current at half steps before the
    # update kernel reads it. Include only the middle half step.
    grid.iterations = 3
    grid.waveforms.append(SimpleNamespace(ID="current", calculate_value=lambda t, dt: -2))
    dipole.waveformID = "current"
    dipole.start, dipole.stop = grid.dt, 2 * grid.dt
    dipole.calculate_waveform_values(grid)
    np.testing.assert_array_equal(dipole.waveformvalues_halfdt, [0, -2, 0, 0])
    grid.hertziandipoles.append(dipole)
    updates = CPUUpdates(grid)
    for iteration in range(3):
        updates.update_electric_sources(iteration)

    # One-cell current element gives the prescribed current per transverse area.
    expected = np.ones_like(grid.Ez)
    expected[1, 2, 3] -= 0.5 * (-2) / 0.25**2
    np.testing.assert_array_equal(grid.Ez, expected)
    assert not grid.Ex.any() and not grid.Ey.any()


def test_dispersive_update_a(config_mock, make_kernel_grid):
    grid = make_kernel_grid()
    updates = _dispersive_updates(grid, [(1 + 2j, 0.5j, 0.25), (-1 + 1j, 0.25, -0.5j)])
    grid.Ez[1, 2, 3] = 4
    grid.Tz[:, 1, 2, 3] = (1 + 2j, -2 + 1j)
    updates.update_electric_a()

    # Re((1+2i)^2) + Re((-1+i)(-2+i)) = -3 + 1. Both cross terms matter.
    expected_e = np.zeros_like(grid.Ez)
    expected_e[1, 2, 3] = 0.5 * 4 - 0.25 * (-2)
    np.testing.assert_array_equal(grid.Ez, expected_e)
    np.testing.assert_array_equal(grid.Tz[:, 1, 2, 3], [0.5j, -0.5 - 1.75j])


def test_dispersive_update_b(config_mock, make_kernel_grid):
    grid = make_kernel_grid()
    updates = _dispersive_updates(grid, [(1, 0.5, 0.25j), (2, 0.25, -0.5 + 1j)])
    grid.Tz.fill(1 + 1j)
    grid.Ez[2, 3, 0] = 2  # The lower z plane carries live Ez edges.
    grid.Ez[0, 3, 1] = 8  # The transverse boundary is excluded.
    updates.update_electric_b()

    expected = np.full_like(grid.Tz, 1 + 1j)
    expected[:, 2, 3, 0] = (1 + 0.5j, 2 - 1j)
    np.testing.assert_array_equal(grid.Tz, expected)
    assert not grid.Tx.any() and not grid.Ty.any()
