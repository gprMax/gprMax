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

"""Exact-frequency antenna-port power tests."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import gprMax.config as config
import gprMax.ports as ports
from gprMax.eigenmode_ports import EigenmodePortMonitor, EigenmodePortResult
from gprMax.materials import DispersiveMaterial
from gprMax.ntff.conventions import engineering_dft
from gprMax.ports import (
    MagneticFrillPortOutput,
    RationalNetworkPortOutput,
    TransmissionLinePortOutput,
    VoltageSourcePortMonitor,
    evaluate_port_power_spectrum,
    frequency_subset_indices,
    modal_power_spectrum,
)


@pytest.fixture(autouse=True)
def port_config(monkeypatch):
    monkeypatch.setattr(
        config,
        "sim_config",
        SimpleNamespace(
            dtypes={"float_or_double": np.float64, "complex": np.complex128},
            em_consts={"e0": config.e0},
        ),
    )


def _voltage_port(total_voltage, generator_voltage, *, dt, resistance=50.0, capacitance=0.0):
    source = SimpleNamespace(polarisation="z")
    receiver = SimpleNamespace()
    output = VoltageSourcePortMonitor("feed", source, receiver, 10.0)
    output.reference_impedance = resistance
    output.hard_source = False
    output.background_is_dispersive = False
    output.background_conductance = 0.0
    output.gap_capacitance = capacitance
    output.minimum_wavelength_cells = 10.0
    output.result = SimpleNamespace(
        total_voltage=np.asarray(total_voltage, dtype=np.float64),
        generator_voltage=np.asarray(generator_voltage, dtype=np.float64),
    )
    grid = SimpleNamespace(dt=dt)
    return output, grid


def _hard_voltage_port(total_voltage, loop_current, *, dt, resistance=50.0):
    output, grid = _voltage_port(
        total_voltage,
        total_voltage,
        dt=dt,
        resistance=resistance,
    )
    output.hard_source = True
    output._hard_loop_current = np.asarray(loop_current, dtype=np.float64)
    output.hard_voltage_time_offset = dt
    output.hard_current_time_offset = 0.5 * dt
    return output, grid


def _rational_network_port(total_voltage, network_current, *, dt, resistance=50.0):
    terminal = SimpleNamespace()
    output = RationalNetworkPortOutput("feed", terminal, resistance)
    output.background_conductance = 0.0
    output.gap_capacitance = 0.0
    output.minimum_wavelength_cells = 10.0
    output.result = SimpleNamespace(
        total_voltage=np.asarray(total_voltage, dtype=np.float64),
        network_current=np.asarray(network_current, dtype=np.float64),
    )
    return output, SimpleNamespace(dt=dt)


def _eigenmode_port(*, is_source):
    monitor = EigenmodePortMonitor.__new__(EigenmodePortMonitor)
    monitor.port_id = "modal"
    monitor.port_index = 1
    monitor.owner = SimpleNamespace()
    monitor.mode_indices = (1, 2)
    monitor.is_source = is_source
    monitor.excitation_mode_index = 1 if is_source else None
    monitor.excitation_mode_indices = (1,) if is_source else ()
    monitor.power_basis_valid = np.ones((2, 1), dtype=bool)
    monitor.power_matrix_valid = np.ones(1, dtype=bool)
    monitor.power_matrix = np.asarray(
        [[[2.0, 0.5 - 0.25j], [0.5 + 0.25j, 1.0]]],
        dtype=np.complex128,
    )
    monitor.electric_gram = monitor.power_matrix.copy()
    monitor.result = EigenmodePortResult(
        frequency=np.asarray([5.0]),
        incident=np.asarray([[2.0 + 0.0j], [1.0 - 0.5j]]),
        outgoing=np.asarray([[0.25 + 0.0j], [0.5 + 0.25j]]),
        power_wave_valid=np.ones((2, 1), dtype=bool),
        condition_number=np.ones(1),
        coefficient_valid=np.ones((2, 1), dtype=bool),
    )
    return monitor


def test_modal_power_quadratic_form_is_invariant_under_basis_change():
    amplitudes = np.asarray([[1.0 + 0.5j], [-0.25 + 0.75j]])
    matrix = np.asarray([[[1.5, 0.2j], [-0.2j, 0.8]]])
    transform = np.asarray([[1.0, 0.25j], [-0.3, 1.2]])
    transformed_amplitudes = np.linalg.solve(transform, amplitudes)
    transformed_matrix = np.asarray([np.conj(transform.T) @ matrix[0] @ transform])

    assert_allclose(
        modal_power_spectrum(amplitudes, matrix),
        modal_power_spectrum(transformed_amplitudes, transformed_matrix),
    )


@pytest.mark.parametrize("is_source", (True, False))
def test_eigenmode_port_power_uses_full_modal_matrix(monkeypatch, is_source):
    monitor = _eigenmode_port(is_source=is_source)
    monkeypatch.setattr(
        ports,
        "_port_mesh_valid",
        lambda output, grid, frequency: np.ones(frequency.shape, dtype=bool),
    )

    spectrum = evaluate_port_power_spectrum(monitor, SimpleNamespace(), [5.0])
    expected_accepted = modal_power_spectrum(
        monitor.result.incident, monitor.power_matrix
    ) - modal_power_spectrum(monitor.result.outgoing, monitor.power_matrix)

    assert spectrum.representation == "modal_power_waves"
    assert_allclose(spectrum.accepted_power, expected_accepted)
    if is_source:
        driven = np.zeros_like(monitor.result.incident)
        driven[0] = monitor.result.incident[0]
        assert_allclose(
            spectrum.incident_power,
            modal_power_spectrum(driven, monitor.power_matrix),
        )
    else:
        assert_allclose(spectrum.incident_power, 0)
    assert spectrum.terminal_valid.all()


def test_eigenmode_port_incident_power_uses_all_driven_modes_and_cross_terms(monkeypatch):
    monitor = _eigenmode_port(is_source=True)
    monitor.excitation_mode_index = None
    monitor.excitation_mode_indices = (1, 2)
    monkeypatch.setattr(
        ports,
        "_port_mesh_valid",
        lambda output, grid, frequency: np.ones(frequency.shape, dtype=bool),
    )

    spectrum = evaluate_port_power_spectrum(monitor, SimpleNamespace(), [5.0])

    assert_allclose(
        spectrum.incident_power,
        modal_power_spectrum(monitor.result.incident, monitor.power_matrix),
    )


def test_eigenmode_port_power_selects_antenna_frequency_subset(monkeypatch):
    monitor = _eigenmode_port(is_source=True)
    monitor.mode_indices = (1,)
    monitor.excitation_mode_indices = (1,)
    monitor.power_basis_valid = np.ones((1, 3), dtype=bool)
    monitor.power_matrix_valid = np.ones(3, dtype=bool)
    monitor.power_matrix = np.ones((3, 1, 1), dtype=np.complex128)
    monitor.electric_gram = np.ones((3, 1, 1), dtype=np.complex128)
    monitor.result = EigenmodePortResult(
        frequency=np.asarray([5.0, 6.0, 7.0]),
        incident=np.asarray([[1.0, 2.0, 3.0]], dtype=np.complex128),
        outgoing=np.zeros((1, 3), dtype=np.complex128),
        power_wave_valid=np.ones((1, 3), dtype=bool),
        condition_number=np.ones(3),
        coefficient_valid=np.ones((1, 3), dtype=bool),
    )
    monkeypatch.setattr(
        ports,
        "_port_mesh_valid",
        lambda output, grid, frequency: np.ones(frequency.shape, dtype=bool),
    )

    spectrum = evaluate_port_power_spectrum(monitor, SimpleNamespace(), [5.0, 7.0])

    assert_allclose(spectrum.incident_modal_amplitudes, [[1.0, 3.0]])
    assert_allclose(spectrum.incident_power, [1.0, 9.0])
    assert_allclose(spectrum.accepted_power, [1.0, 9.0])


def test_frequency_subset_matching_allows_simulation_precision_roundoff():
    available = np.asarray([8.9999995e9, 10e9, 11.000001e9], dtype=np.float32)

    indices = frequency_subset_indices(available, [9e9, 11e9])

    assert indices.tolist() == [0, 2]


def test_eigenmode_port_power_rejects_frequency_outside_dft_grid():
    monitor = _eigenmode_port(is_source=True)

    with pytest.raises(ValueError, match="must be a subset"):
        evaluate_port_power_spectrum(monitor, SimpleNamespace(), [5.5])


def test_lossy_eigenmode_accepted_power_keeps_interference_term(monkeypatch):
    monitor = _eigenmode_port(is_source=True)
    monitor.mode_indices = (1,)
    monitor.power_basis_valid = np.ones((1, 1), dtype=bool)
    monitor.power_matrix_valid = np.ones(1, dtype=bool)
    monitor.power_matrix = np.asarray([[[1.0]]], dtype=np.complex128)
    monitor.electric_gram = np.asarray([[[1.0 + 0.4j]]], dtype=np.complex128)
    incident = 1.2 + 0.7j
    outgoing = -0.3 + 0.8j
    monitor.result = EigenmodePortResult(
        frequency=np.asarray([5.0]),
        incident=np.asarray([[incident]]),
        outgoing=np.asarray([[outgoing]]),
        power_wave_valid=np.ones((1, 1), dtype=bool),
        condition_number=np.ones(1),
        coefficient_valid=np.ones((1, 1), dtype=bool),
    )
    monkeypatch.setattr(
        ports,
        "_port_mesh_valid",
        lambda output, grid, frequency: np.ones(frequency.shape, dtype=bool),
    )

    spectrum = evaluate_port_power_spectrum(monitor, SimpleNamespace(), [5.0])
    expected = np.real(
        np.conj(incident - outgoing) * monitor.electric_gram[0, 0, 0] * (incident + outgoing)
    )
    lossy_formula_without_interference = abs(incident) ** 2 - abs(outgoing) ** 2

    assert_allclose(spectrum.accepted_power, [expected])
    assert not np.isclose(expected, lossy_formula_without_interference)


def test_nyquist_research_override_retains_full_port_mesh_band(monkeypatch):
    output = SimpleNamespace(
        spectrum_limit="nyquist",
        minimum_wavelength_cells=10.0,
    )
    monkeypatch.setattr(
        ports,
        "minimum_wavelength_sampling",
        lambda grid, frequency: (
            np.zeros(np.asarray(frequency).shape),
            np.full(np.asarray(frequency).shape, "material"),
        ),
    )

    assert ports._port_mesh_valid(output, SimpleNamespace(), [1.0, 2.0]).all()


def test_zero_amplitude_voltage_port_retains_negative_coupled_power(monkeypatch):
    dt = 1e-3
    nsamples = 32
    output, grid = _voltage_port(
        np.full(nsamples, 2.0),
        np.zeros(nsamples),
        dt=dt,
    )
    monkeypatch.setattr(
        ports,
        "_port_mesh_valid",
        lambda output, grid, frequency: np.ones(frequency.shape, dtype=bool),
    )

    result = evaluate_port_power_spectrum(output, grid, [0.0])
    voltage_spectrum = 2 * nsamples * dt

    assert result.incident_power[0] == 0
    assert result.accepted_power[0] < 0
    assert_allclose(
        result.accepted_power[0],
        -(voltage_spectrum**2) / (2 * output.reference_impedance),
    )
    assert result.terminal_valid[0]


def test_voltage_port_terminal_current_reproduces_gap_corrected_s11(monkeypatch):
    dt = 1e-3
    nsamples = 64
    frequency = 1 / (nsamples * dt)
    time = (np.arange(nsamples) + 0.5) * dt
    generator = 4.0 * np.cos(2 * np.pi * frequency * time)
    total = 1.4 * np.cos(2 * np.pi * frequency * time + 0.35)
    output, grid = _voltage_port(
        total,
        generator,
        dt=dt,
        capacitance=2e-3,
    )
    monkeypatch.setattr(
        ports,
        "_port_mesh_valid",
        lambda output, grid, values: np.ones(values.shape, dtype=bool),
    )

    result = evaluate_port_power_spectrum(output, grid, [frequency])
    generator_spectrum = engineering_dft(
        generator,
        [frequency],
        dt,
        time_offset=0.5 * dt,
    )
    total_spectrum = engineering_dft(
        total,
        [frequency],
        dt,
        time_offset=0.5 * dt,
    )
    source_s11 = (total_spectrum - 0.5 * generator_spectrum) / (0.5 * generator_spectrum)
    omega_discrete = (2 / dt) * np.tan(np.pi * frequency * dt)
    correction = output.reference_impedance * 1j * omega_discrete * output.gap_capacitance
    expected_s11, _ = ports.correct_s11_for_parallel_gap(source_s11, correction)
    terminal_s11 = (
        result.terminal_voltage - output.reference_impedance * result.terminal_current
    ) / (result.terminal_voltage + output.reference_impedance * result.terminal_current)

    assert_allclose(terminal_s11, expected_s11, rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("active", [False, True], ids=["passive", "active"])
def test_dispersive_voltage_port_power_removes_debye_gap(precision, active):
    """A Debye shunt must not be counted as current entering the external load."""
    real_dtype, complex_dtype = (
        (np.float32, np.complex64) if precision == "single" else (np.float64, np.complex128)
    )
    config.sim_config.dtypes = {"float_or_double": real_dtype, "complex": complex_dtype}
    dt, nsamples = 1e-11, 128
    frequency = 5 / (nsamples * dt)
    omega = 2 * np.pi * frequency
    discrete_omega = 2 / dt * np.tan(omega * dt / 2)
    epsilon0 = config.sim_config.em_consts["e0"]
    area, length, sigma, epsilon_inf, delta_epsilon, tau = 2e-6, 1e-3, 0.2, 3.5, 5, 80e-12
    # Independent series-RC Debye susceptibility, with the same bilinear
    # frequency convention as the native port's feed-gap de-embedding.
    gap = (
        area
        / length
        * (
            sigma
            + 1j * discrete_omega * epsilon0 * epsilon_inf
            + 1j * discrete_omega * epsilon0 * delta_epsilon / (1 + 1j * discrete_omega * tau)
        )
    )
    voltage = 1.4 * np.exp(0.35j)
    load = 75 + 20j
    current = voltage / load if active else -voltage / 50 - gap * voltage
    generator = voltage + 50 * (current + gap * voltage) if active else 0j
    time = (np.arange(nsamples) + 0.5) * dt
    output, grid = _voltage_port(
        np.real(voltage * np.exp(1j * omega * time)),
        np.real(generator * np.exp(1j * omega * time)),
        dt=dt,
        capacitance=epsilon0 * epsilon_inf * area / length,
    )
    material = DispersiveMaterial(3, "feed")
    material.type = "debye"
    material.er, material.se = epsilon_inf, sigma
    material.poles = 1
    material.deltaer, material.tau = [delta_epsilon], [tau]
    output.background_is_dispersive = True
    output.background_material = material
    output.background_conductance = sigma * area / length
    output.area, output.dl = area, length
    output.spectrum_limit = "nyquist"

    result = evaluate_port_power_spectrum(output, grid, [frequency])
    transform_scale = nsamples * dt / 2
    expected_voltage, expected_current = transform_scale * voltage, transform_scale * current
    tolerance = 5e-6 if precision == "single" else 2e-12
    assert_allclose(result.terminal_voltage, [expected_voltage], rtol=tolerance)
    assert_allclose(result.terminal_current, [expected_current], rtol=tolerance)
    assert_allclose(
        result.accepted_power,
        [0.5 * np.real(expected_voltage * np.conj(expected_current))],
        rtol=tolerance,
    )
    assert result.terminal_valid.all()
    if active:
        assert_allclose(result.terminal_voltage / result.terminal_current, [load], rtol=tolerance)
    else:
        assert result.incident_power[0] == 0
        assert result.accepted_power[0] < 0


@pytest.mark.parametrize("dispersive", [False, True])
def test_voltage_port_power_masks_nyquist_without_invalidating_other_bins(dispersive):
    output, grid = _voltage_port(np.ones(32), np.full(32, 3.0), dt=1e-3, capacitance=2e-3)
    output.spectrum_limit = "nyquist"
    output.background_is_dispersive = dispersive
    if dispersive:
        output.area, output.dl = 1.0, 1.0
        output.background_material = SimpleNamespace(
            calculate_er=lambda frequency: 3.5 + 5 / (1 + 2j * np.pi * frequency * 0.001)
        )
    result = evaluate_port_power_spectrum(output, grid, [0.0, 10.0, 1 / (2 * grid.dt)])
    np.testing.assert_array_equal(result.terminal_valid, [True, True, False])
    assert np.isfinite(result.terminal_current[:2]).all()


def test_rational_network_port_uses_external_network_current_sign(monkeypatch):
    dt = 1e-3
    nsamples = 64
    frequency = 1 / (nsamples * dt)
    time = (np.arange(nsamples) + 0.5) * dt
    voltage = 2.0 * np.cos(2 * np.pi * frequency * time + 0.2)
    # Inetwork is defined from the FDTD gap into the external network, so a
    # positive current entering the antenna is stored with the opposite sign.
    terminal_current = 0.04 * np.cos(2 * np.pi * frequency * time - 0.1)
    output, grid = _rational_network_port(
        voltage,
        -terminal_current,
        dt=dt,
    )
    monkeypatch.setattr(
        ports,
        "_port_mesh_valid",
        lambda output, grid, values: np.ones(values.shape, dtype=bool),
    )

    result = evaluate_port_power_spectrum(output, grid, [frequency])
    expected_voltage = engineering_dft(voltage, [frequency], dt, time_offset=0.5 * dt)
    expected_current = engineering_dft(
        terminal_current,
        [frequency],
        dt,
        time_offset=0.5 * dt,
    )

    assert_allclose(result.terminal_voltage, expected_voltage)
    assert_allclose(result.terminal_current, expected_current)
    assert result.accepted_power[0] > 0


@pytest.mark.parametrize("voltage_offset", [0.0, 1.0], ids=["initial-E0", "legacy"])
def test_hard_voltage_port_uses_time_aligned_loop_current(monkeypatch, voltage_offset):
    dt = 1e-3
    nsamples = 64
    frequency = 1 / (nsamples * dt)
    voltage_time = (np.arange(nsamples) + voltage_offset) * dt
    current_time = (np.arange(nsamples) + voltage_offset - 0.5) * dt
    voltage = 2.0 * np.cos(2 * np.pi * frequency * voltage_time + 0.2)
    current = 0.04 * np.cos(2 * np.pi * frequency * current_time - 0.1)
    output, grid = _hard_voltage_port(voltage, current, dt=dt)
    output.hard_voltage_time_offset = voltage_offset * dt
    output.hard_current_time_offset = (voltage_offset - 0.5) * dt
    monkeypatch.setattr(
        ports,
        "_port_mesh_valid",
        lambda output, grid, values: np.ones(values.shape, dtype=bool),
    )

    result = evaluate_port_power_spectrum(output, grid, [frequency])
    expected_voltage = engineering_dft(voltage, [frequency], dt, time_offset=voltage_offset * dt)
    expected_current = engineering_dft(
        current,
        [frequency],
        dt,
        time_offset=(voltage_offset - 0.5) * dt,
    )
    expected_incident = 0.5 * (expected_voltage + output.reference_impedance * expected_current)

    assert_allclose(result.terminal_voltage, expected_voltage)
    assert_allclose(result.terminal_current, expected_current)
    assert_allclose(result.incident_voltage, expected_incident)
    assert result.terminal_valid[0]


@pytest.mark.parametrize(
    "output_type, volume",
    [
        pytest.param(TransmissionLinePortOutput, False, id="line"),
        pytest.param(TransmissionLinePortOutput, True, id="volume"),
        pytest.param(MagneticFrillPortOutput, False, id="frill"),
    ],
)
def test_automatic_source_ports_use_their_terminal_wave_definitions(monkeypatch, output_type, volume):
    dt = 1e-3
    nsamples = 32
    frequency = 1 / (nsamples * dt)
    time = np.arange(nsamples) * dt
    incident = np.cos(2 * np.pi * frequency * time)
    terminal = 1.4 * np.cos(2 * np.pi * frequency * time + 0.2)
    current = 0.03 * np.cos(2 * np.pi * frequency * time - 0.1)
    source = SimpleNamespace(
        Vinc=incident,
        Vtotal=terminal,
        Itot=current,
    )
    output = output_type.__new__(output_type)
    output.source = source
    output.source_index = 1
    output.result = SimpleNamespace()
    output.reference_impedance = 50.0
    output.minimum_wavelength_cells = 10.0
    if output_type is TransmissionLinePortOutput:
        output.volume = volume
        if volume:
            output.nsamples = nsamples
            source.Iinc = incident / output.reference_impedance
            source.Itotal = current
    grid = SimpleNamespace(dt=dt)
    monkeypatch.setattr(
        ports,
        "_port_mesh_valid",
        lambda output, grid, values: np.ones(values.shape, dtype=bool),
    )

    result = evaluate_port_power_spectrum(output, grid, [frequency])
    if volume:
        # Volume feeds store currents half a step before the electric field.
        # The first sample precedes the first update and has zero voltage.
        terminal = np.r_[0, (terminal[1:] + terminal[:-1]) / 2]
    offset = -dt / 2 if volume else 0
    expected_incident = engineering_dft(incident, [frequency], dt, time_offset=offset)
    expected_terminal = engineering_dft(terminal, [frequency], dt, time_offset=offset)
    if output_type is TransmissionLinePortOutput and not volume:
        expected_current = (2 * expected_incident - expected_terminal) / 50.0
    else:
        expected_current = engineering_dft(current, [frequency], dt, time_offset=offset)

    assert_allclose(result.incident_voltage, expected_incident)
    assert_allclose(result.terminal_voltage, expected_terminal)
    assert_allclose(result.terminal_current, expected_current)
    assert result.terminal_valid[0]


@pytest.mark.parametrize("muted", ["passive", "zero_generator"])
def test_inactive_network_input_excludes_coupled_reference_wave(muted):
    voltage = np.ones(16)
    output, grid = _rational_network_port(voltage, voltage / 100, dt=.001)
    output.terminal.excited = muted == "zero_generator"
    output.spectrum_limit = "nyquist"
    output.result.incident_voltage_spectrum = np.ones(9)
    if output.terminal.excited:
        output.result.generator_voltage = np.zeros_like(voltage)
    result = evaluate_port_power_spectrum(output, grid, [0.])
    assert result.incident_power[0] == 0
    assert result.incident_power_peak == 0
    assert result.terminal_valid[0]
    assert result.accepted_power[0] == pytest.approx(-.5 * .016**2 / 100)


@pytest.mark.parametrize("frequency", [1., 2.])
def test_antenna_and_absorption_share_native_terminal_peak(frequency):
    from gprMax.ntff.interface import combine_port_spectra
    from gprMax.sar import AbsorptionReference

    dt = 1 / 16
    phase = 2 * np.pi * dt * np.arange(16)
    generator = np.cos(phase) + .001 * np.cos(2 * phase)
    output, grid = _voltage_port(generator / 2, generator, dt=dt)
    output.spectrum_limit = "nyquist"
    output.result.incident_spectrum = dt * np.fft.rfft(generator / 2)
    spectrum = evaluate_port_power_spectrum(output, grid, [frequency])
    assert spectrum.incident_power_peak == pytest.approx(.25**2 / 100)
    metrics = combine_port_spectra([spectrum], np.float64, np.complex128)
    monitor = SimpleNamespace(
        frequencies=np.array([frequency]), normalisation="incident_power",
        complex_dtype=np.complex128, real_dtype=np.float64, source_floor_db=-40.,
        target_power=1., mesh_valid=np.ones(1, bool), _port_spectrum=lambda: spectrum,
    )
    _, db, source_valid, valid, *_ = AbsorptionReference._normalisation_data(monitor)
    expected_db = 0 if frequency == 1 else -60
    assert db[0] == pytest.approx(expected_db)
    assert metrics.incident_relative_db[0] == pytest.approx(expected_db)
    assert source_valid[0] == valid[0] == metrics.gain_valid[0] == (frequency == 1)


def test_invalid_nyquist_reconstruction_does_not_set_peak():
    voltage = np.ones(16)
    output, grid = _rational_network_port(voltage, voltage / 100, dt=.001)
    output.terminal.excited = True
    output.spectrum_limit = "nyquist"
    output.result.incident_voltage_spectrum = np.array([.01, 1.e5])
    output.result.gap_correction_valid = np.array([True, False])
    result = evaluate_port_power_spectrum(output, grid, [0.])
    assert result.incident_power_peak == pytest.approx(.01**2 / 100)
