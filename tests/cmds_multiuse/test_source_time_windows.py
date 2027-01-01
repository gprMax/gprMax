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

"""Validation of optional start/stop time pairs for conventional sources."""

from types import SimpleNamespace

import numpy as np
import pytest

import gprMax
import gprMax.config as config
from gprMax.sources import TransmissionLine as TransmissionLineState
from gprMax.user_objects.cmds_multiuse import _configure_dpw_time_window


@pytest.fixture(autouse=True)
def source_config(monkeypatch):
    monkeypatch.setattr(config, "sim_config", SimpleNamespace())
    config.sim_config.general = {"solver": "cpu", "subgrid": False}
    config.sim_config.mpi = False
    config.sim_config.dtypes = {"float_or_double": np.float64}
    config.sim_config.em_consts = {"z0": 376.730313668}
    monkeypatch.setattr(config, "get_model_config", lambda: SimpleNamespace(mode="3D"))


def _grid():
    return SimpleNamespace(waveforms=[SimpleNamespace(ID="pulse")])


@pytest.mark.parametrize(
    "source",
    (
        gprMax.VoltageSource(
            p1=(0, 0, 0),
            polarisation="z",
            resistance=50,
            waveform_id="pulse",
            start=0,
        ),
        gprMax.HertzianDipole(p1=(0, 0, 0), polarisation="z", waveform_id="pulse", stop=1e-9),
        gprMax.MagneticDipole(p1=(0, 0, 0), polarisation="z", waveform_id="pulse", start=0),
        gprMax.TransmissionLine(
            p1=(0, 0, 0),
            polarisation="z",
            resistance=50,
            waveform_id="pulse",
            stop=1e-9,
        ),
        gprMax.MagneticFrillSource(
            p1=(0, 0, 0),
            polarisation="z",
            zcoax=50,
            waveform_id="pulse",
            start=0,
        ),
    ),
)
def test_lone_start_or_stop_is_rejected_instead_of_silently_ignored(source):
    with pytest.raises(ValueError, match="start and stop times must be supplied together"):
        source._validate_parameters(_grid())


@pytest.mark.parametrize(
    "source",
    (
        gprMax.DiscretePlaneWaveAngles(start=0),
        gprMax.DiscretePlaneWaveVector(stop=1e-9),
        gprMax.DiscretePlaneWaveAxial(start=0),
    ),
)
def test_plane_wave_lone_start_or_stop_is_rejected(source):
    runtime_source = SimpleNamespace()
    grid = SimpleNamespace(timewindow=2e-9)
    with pytest.raises(ValueError, match="start and stop times must be supplied together"):
        _configure_dpw_time_window(source, runtime_source, grid)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_plane_wave_non_finite_time_is_rejected(value):
    source = gprMax.DiscretePlaneWaveAxial(start=0, stop=value)
    with pytest.raises(ValueError, match="must be finite"):
        _configure_dpw_time_window(source, SimpleNamespace(), SimpleNamespace(timewindow=2e-9))


def _line_state(dt=1e-12):
    line = TransmissionLineState(100, dt)
    line.polarisation = "z"
    line.xcoord = line.ycoord = line.zcoord = 1
    line.start = 10e-12
    line.stop = 20e-12
    line.resistance = 50.0
    line.voltage[:] = np.linspace(1.0, -1.0, line.nl)
    line.current[:] = np.linspace(-0.5, 0.5, line.nl)
    line.waveformvalues_wholedt = np.zeros(101, dtype=np.float64)
    line.waveformvalues_halfdt = np.zeros(101, dtype=np.float64)
    line.abcv0 = 0.25
    line.abcv1 = -0.5
    return line


def test_transmission_line_updates_continue_after_stop():
    dt = 1e-12
    iteration = 30  # 30 ps, after the 20 ps stop
    line = _line_state(dt=dt)
    oracle = _line_state(dt=dt)

    calls = []

    def calculate_Iz(i, j, k):
        calls.append((i, j, k))
        return 7.5

    grid = SimpleNamespace(
        dt=dt,
        dx=1e-3,
        dy=2e-3,
        dz=3e-3,
        calculate_Iz=calculate_Iz,
    )
    Ex = np.zeros((2, 2, 2))
    Ey = np.zeros((2, 2, 2))
    Ez = np.zeros((2, 2, 2))
    voltage_before = line.voltage.copy()
    current_before = line.current.copy()

    line.update_magnetic(iteration, None, None, None, None, None, grid)
    line.update_electric(iteration, None, None, Ex, Ey, Ez, grid)

    # The post-stop result equals the ungated terminal relation with a zero
    # drive: the line advances, the antenna current is refreshed, and the
    # feed edge is prescribed exactly as inside the excitation window.
    oracle.current[oracle.antpos] = 7.5
    oracle.update_current(iteration, grid)
    oracle.update_voltage(iteration, grid)

    np.testing.assert_array_equal(line.voltage, oracle.voltage)
    np.testing.assert_array_equal(line.current, oracle.current)
    assert line.abcv0 == oracle.abcv0
    assert line.abcv1 == oracle.abcv1
    assert calls == [(1, 1, 1)]
    assert Ez[1, 1, 1] == pytest.approx(-line.voltage[line.antpos] / grid.dz)
    assert not np.array_equal(line.voltage, voltage_before)
    assert not np.array_equal(line.current, current_before)


def test_transmission_line_updates_continue_before_start():
    dt = 1e-12
    iteration = 10  # 10 ps, before the 50 ps excitation start
    line = _line_state(dt=dt)
    line.start = 50e-12
    line.stop = 60e-12
    oracle = _line_state(dt=dt)
    assert iteration * dt < line.start

    calls = []

    def calculate_Iz(i, j, k):
        calls.append((i, j, k))
        return 7.5

    grid = SimpleNamespace(
        dt=dt,
        dx=1e-3,
        dy=2e-3,
        dz=3e-3,
        calculate_Iz=calculate_Iz,
    )
    Ex = np.zeros((2, 2, 2))
    Ey = np.zeros((2, 2, 2))
    Ez = np.full((2, 2, 2), 3.0)
    voltage_before = line.voltage.copy()
    current_before = line.current.copy()

    line.update_magnetic(iteration, None, None, None, None, None, grid)
    line.update_electric(iteration, None, None, Ex, Ey, Ez, grid)

    # Before the excitation start the line is a passive receiver with zero
    # drive, not a disconnected component: it samples the antenna current,
    # advances its voltage and current, and prescribes the feed edge.
    oracle.current[oracle.antpos] = 7.5
    oracle.update_current(iteration, grid)
    oracle.update_voltage(iteration, grid)

    np.testing.assert_array_equal(line.voltage, oracle.voltage)
    np.testing.assert_array_equal(line.current, oracle.current)
    assert line.abcv0 == oracle.abcv0
    assert line.abcv1 == oracle.abcv1
    assert calls == [(1, 1, 1)]
    assert Ez[1, 1, 1] == pytest.approx(-line.voltage[line.antpos] / grid.dz)
    assert not np.array_equal(line.voltage, voltage_before)
    assert not np.array_equal(line.current, current_before)
