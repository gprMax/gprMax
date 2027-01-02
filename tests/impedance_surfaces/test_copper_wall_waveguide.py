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

"""Focused coverage for the copper-wall waveguide validation."""

import json
import logging

import h5py
import numpy as np
import pytest

from testing.validation.impedance_surface import _wall_waveguide_common as plot_common
from testing.validation.impedance_surface.validate_copper_wall_waveguide import (
    DFT_POINTS,
    DOMAIN,
    EXCITATION_FMAX,
    EXCITATION_FMIN,
    EXCITATION_TRANSITION,
    FMAX,
    FMIN,
    GUIDE_HEIGHT,
    GUIDE_WIDTH,
    MAX_ATTENUATION_RELATIVE_L2_ERROR,
    MAX_FDTD_ATTENUATION_RELATIVE_L2_ERROR,
    MAX_SOURCE_REFLECTION_DB,
    METAL_PRESET,
    PORT1_X,
    PORT2_X,
    PROPAGATION_ANCHORS,
    REFERENCE_PLANE_SPACING,
    RESULTS_ROOT,
    SOURCE_ANCHORS,
    SOURCE_X,
    TIME_WINDOW,
    VALIDATION_POINTS,
    _check_anchors,
    _exact_anchor_neff,
    _read_port,
    analyse_s21,
    build_scene,
    continuum_beta,
    copper_surface_impedance,
    earliest_wall_end_round_trip,
    fitted_surface_impedance,
    magnitude_db,
    next_rectangular_mode_cutoff,
    perturbation_coefficient,
    run_validation,
    te10_cutoff,
    theoretical_s21,
    wall_surface_impedance,
    yee_beta,
)


@pytest.fixture(autouse=True)
def restore_package_logging():
    """Do not leak ``gprMax.run``'s application logger into later tests."""

    yield
    logger = logging.getLogger("gprMax")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.NOTSET)
    logger.propagate = True


def test_copper_benchmark_is_above_cutoff_and_causally_isolated():
    assert DOMAIN == pytest.approx((0.210, 0.0028, 0.002))
    assert FMIN > te10_cutoff()
    assert FMAX < next_rectangular_mode_cutoff()
    assert max(SOURCE_ANCHORS) < next_rectangular_mode_cutoff()
    assert TIME_WINDOW == pytest.approx(0.500e-9)
    assert earliest_wall_end_round_trip() - TIME_WINDOW > 80e-12
    assert SOURCE_X == pytest.approx(0.090)
    assert PORT1_X == pytest.approx(0.105)
    assert PORT2_X == pytest.approx(0.145)
    assert SOURCE_X < PORT1_X < PORT2_X
    assert REFERENCE_PLANE_SPACING == pytest.approx(PORT2_X - PORT1_X)
    assert GUIDE_WIDTH > GUIDE_HEIGHT
    assert EXCITATION_FMIN == pytest.approx(120e9)
    assert EXCITATION_FMAX == pytest.approx(150e9)
    assert EXCITATION_TRANSITION == pytest.approx(20e9)
    assert DFT_POINTS == 31
    assert VALIDATION_POINTS == 21
    assert len(SOURCE_ANCHORS) == len(set(SOURCE_ANCHORS)) == 35
    assert np.all(np.diff(SOURCE_ANCHORS) > 0)
    assert len([frequency for frequency in SOURCE_ANCHORS if FMIN <= frequency <= FMAX]) == 21
    assert len(PROPAGATION_ANCHORS) == len(set(PROPAGATION_ANCHORS)) == 11
    assert np.all(np.diff(PROPAGATION_ANCHORS) > 0)
    assert (
        len(
            [
                frequency
                for frequency in PROPAGATION_ANCHORS
                if EXCITATION_FMIN <= frequency <= EXCITATION_FMAX
            ]
        )
        == 7
    )


def test_adaptive_anchors_preserve_exact_source_solves_and_reject_stale_grids():
    requested = np.asarray(SOURCE_ANCHORS)
    adaptive = np.asarray((105e9, 115e9, 102.5e9, 107.5e9))
    anchors = np.sort(np.concatenate((requested, adaptive)))
    port = {
        "anchors": anchors,
        "requested_anchors": requested,
        "adaptive_anchors": adaptive,
        "anchor_neff": anchors / 1e12 - 1e-4j,
        "anchor_valid": np.ones(anchors.size, dtype=bool),
        "anchor_reference_valid": np.ones(anchors.size, dtype=bool),
    }
    _check_anchors(port, SOURCE_ANCHORS)
    np.testing.assert_array_equal(_exact_anchor_neff(port, requested), requested / 1e12 - 1e-4j)
    # A stale requested grid cannot be repaired by a later refinement.
    with pytest.raises(RuntimeError, match="stale FDFD anchors"):
        _check_anchors(port, anchors)
    with pytest.raises(RuntimeError, match="stale FDFD anchors"):
        _check_anchors(dict(port, anchors=anchors[1:]), SOURCE_ANCHORS)
    with pytest.raises(RuntimeError, match="duplicate FDFD anchors"):
        _check_anchors(dict(port, adaptive_anchors=requested[:1]), SOURCE_ANCHORS)


@pytest.mark.parametrize("tracking,refine", [(None, None), ("legacy", True), ("auto", False)])
def test_copper_benchmark_rejects_stale_tracking_cache(tmp_path, tracking, refine):
    path = tmp_path / "old.h5"
    with h5py.File(path, "w") as result:
        port = result.create_group("eigenmode_ports/port1")
        if tracking:
            group = port.create_group("mode_tracking")
            group.attrs["Tracking"] = tracking
            group.attrs["MidpointRefinementEnabled"] = refine
            group["requested_frequencies"] = SOURCE_ANCHORS
            group["adaptive_frequencies"] = ()
    with pytest.raises(RuntimeError, match="stale mode tracking"):
        _read_port(path, 1)


def test_copper_impedance_drives_equal_first_order_loss_and_phase_shift():
    frequency = np.linspace(FMIN, FMAX, 9)
    impedance = copper_surface_impedance(frequency)
    np.testing.assert_allclose(impedance.real, impedance.imag, rtol=2e-15)
    assert np.all(np.diff(impedance.real) > 0)

    coefficient = perturbation_coefficient(frequency)
    predicted = theoretical_s21(frequency, numerical_dispersion=False)
    alpha = -np.log(np.abs(predicted)) / REFERENCE_PLANE_SPACING
    phase_correction = np.angle(
        predicted / np.exp(-1j * continuum_beta(frequency) * REFERENCE_PLANE_SPACING)
    )
    np.testing.assert_allclose(alpha, coefficient * impedance.real, rtol=2e-13)
    np.testing.assert_allclose(
        phase_correction,
        -coefficient * impedance.imag * REFERENCE_PLANE_SPACING,
        rtol=1e-11,
        atol=2e-16,
    )
    insertion_loss_db = -magnitude_db(predicted)
    assert np.min(insertion_loss_db) >= 0.1


def test_copper_foster_fit_tracks_actual_surface_impedance():
    surface = wall_surface_impedance()
    assert surface.fit_order == "auto"
    assert surface.fit_pole_count == 3
    assert surface.fit_meets_tolerance
    frequency = np.linspace(FMIN, FMAX, 101)
    actual = copper_surface_impedance(frequency)
    fitted = fitted_surface_impedance(frequency)
    assert np.linalg.norm(fitted - actual) / np.linalg.norm(actual) < 2e-3


def test_yee_reference_exposes_the_continuum_phase_error():
    frequency = np.linspace(FMIN, FMAX, 11)
    assert np.all(yee_beta(frequency) > continuum_beta(frequency))
    assert np.max(
        np.abs(
            np.angle(
                theoretical_s21(frequency) / theoretical_s21(frequency, numerical_dispersion=False)
            )
        )
    ) > np.deg2rad(2)


def test_s21_analysis_recovers_an_exact_complex_reference():
    frequency = np.linspace(FMIN, FMAX, 11)
    analytical = theoretical_s21(frequency)
    near = 0.73 * np.exp(1j * np.linspace(0.1, 0.7, frequency.size))
    result = analyse_s21(frequency, near, near * analytical)
    np.testing.assert_allclose(result["measured_s21"], analytical, rtol=4e-16)
    assert result["maximum_magnitude_error_db"] < 4e-15
    assert result["maximum_phase_error_deg"] < 2e-14
    assert result["attenuation_relative_l2_error"] < 2e-13
    assert result["complex_relative_l2_error"] < 2e-16


def test_build_scene_uses_copper_and_two_passive_reference_ports():
    scene = build_scene()
    objects = (*scene.grid_objects, *scene.geometry_objects)
    names = [type(item).__name__ for item in objects]
    surface = next(item for item in objects if type(item).__name__ == "SurfaceImpedance")
    assert surface.preset == METAL_PRESET
    assert names.count("SurfaceImpedance") == 1
    assert names.count("Box") == 4
    assert names.count("EigenmodePort") == 3
    assert names.count("EigenmodeExcitation") == 1
    domain = next(item for item in scene.single_use_objects if type(item).__name__ == "Domain")
    time_window = next(
        item for item in scene.single_use_objects if type(item).__name__ == "TimeWindow"
    )
    band = next(item for item in scene.grid_objects if type(item).__name__ == "EigenmodeBand")
    ports = sorted(
        (item for item in scene.grid_objects if type(item).__name__ == "EigenmodePort"),
        key=lambda item: item.kwargs["port"],
    )
    assert domain.domain_size == pytest.approx(DOMAIN)
    assert time_window.time == pytest.approx(TIME_WINDOW)
    assert band.kwargs["fmin"] == pytest.approx(EXCITATION_FMIN)
    assert band.kwargs["fmax"] == pytest.approx(EXCITATION_FMAX)
    assert band.kwargs["points"] == DFT_POINTS
    assert band.kwargs["transition"] == pytest.approx(EXCITATION_TRANSITION)
    np.testing.assert_array_equal(ports[0].kwargs["anchors"], SOURCE_ANCHORS)
    np.testing.assert_array_equal(ports[1].kwargs["anchors"], PROPAGATION_ANCHORS)
    np.testing.assert_array_equal(ports[2].kwargs["anchors"], PROPAGATION_ANCHORS)
    settings = scene.validate().settings
    for number in (1, 2, 3):
        assert settings[f"EigenmodePort[{number}].tracking"] == "auto"
        assert settings[f"EigenmodePort[{number}].midpoint_refinement"]


def test_common_plot_reports_impedance_s11_fdfd_and_fdtd(tmp_path, monkeypatch):
    frequency = np.asarray((130e9, 140e9, 150e9))
    actual_impedance = np.asarray((0.09 + 0.09j, 0.10 + 0.10j, 0.11 + 0.11j))
    fitted_impedance = actual_impedance * (1 + 1e-4j)
    fdfd_alpha = np.asarray((0.67, 0.62, 0.59))
    fdtd_alpha = np.asarray((0.69, 0.64, 0.61))
    result = {
        "frequency_hz": frequency,
        "impedance_frequency_hz": frequency,
        "target_impedance_ohm": actual_impedance,
        "fitted_impedance_ohm": fitted_impedance,
        "source_reflection_db": np.asarray((-35.0, -40.0, -45.0)),
        "fdfd_theory_alpha_per_m": np.asarray((0.68, 0.63, 0.60)),
        "fdfd_alpha_per_m": fdfd_alpha,
        "fdtd_theory_alpha_per_m": np.asarray((0.68, 0.63, 0.60)),
        "fdtd_alpha_per_m": fdtd_alpha,
    }
    captured = {}
    original_subplots = plot_common.plt.subplots
    original_close = plot_common.plt.close

    def record_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        captured["figure"] = figure
        captured["axes"] = axes
        return figure, axes

    monkeypatch.setattr(plot_common.plt, "subplots", record_subplots)
    monkeypatch.setattr(plot_common.plt, "close", lambda figure: None)
    output = tmp_path / "copper_wall_waveguide.png"
    try:
        plot_common.plot_wall_waveguide_validation(
            output,
            result,
            title="Copper-wall rectangular waveguide",
            maximum_source_reflection_db=MAX_SOURCE_REFLECTION_DB,
        )
        axes = captured["axes"]
        np.testing.assert_array_equal(axes[0].lines[0].get_ydata(), actual_impedance.real)
        np.testing.assert_array_equal(axes[0].lines[1].get_ydata(), fitted_impedance.real)
        np.testing.assert_array_equal(axes[1].lines[0].get_ydata(), result["source_reflection_db"])
        np.testing.assert_array_equal(axes[2].lines[1].get_ydata(), fdfd_alpha)
        np.testing.assert_array_equal(axes[3].lines[1].get_ydata(), fdtd_alpha)
        assert axes[2].get_ylim()[0] == pytest.approx(0)
        assert axes[3].get_ylim()[0] == pytest.approx(0)
        assert output.is_file()
        assert output.stat().st_size > 1000
    finally:
        if "figure" in captured:
            original_close(captured["figure"])


def _check_validation_summary(summary):
    metrics = summary["metrics"]
    assert metrics["maximum_source_reflection_db"] < MAX_SOURCE_REFLECTION_DB
    assert metrics["fdfd_physical_alpha_relative_l2_error"] < MAX_ATTENUATION_RELATIVE_L2_ERROR
    assert metrics["fdtd_physical_alpha_relative_l2_error"] < MAX_FDTD_ATTENUATION_RELATIVE_L2_ERROR
    assert metrics["physical_insertion_loss_db_min"] >= 0.1
    assert summary["reference_plane_spacing_m"] == pytest.approx(REFERENCE_PLANE_SPACING)
    assert summary["fit_order"] == "auto"
    assert summary["fit_pole_count"] == 3
    assert summary["modal_dft_points"] == 31
    assert summary["source_modal_anchor_points"] == len(SOURCE_ANCHORS)
    assert summary["passive_modal_anchor_points"] == len(PROPAGATION_ANCHORS)
    requested_grids = (SOURCE_ANCHORS, PROPAGATION_ANCHORS, PROPAGATION_ANCHORS)
    for number, requested in enumerate(requested_grids, 1):
        port = f"port{number}"
        adaptive = summary["adaptive_anchors_hz_by_port"][port]
        # Automatic tracking can accept every requested interval. _read_port
        # checks that midpoint refinement was enabled, even in that case.
        assert all(min(requested) < f < max(requested) for f in adaptive)
        assert len(adaptive) == len(set(adaptive))
        assert set(adaptive).isdisjoint(requested)
        assert summary["resolved_anchor_count_by_port"][port] == len(requested) + len(adaptive)
    assert summary["fdtd_integration_duration_s"] >= TIME_WINDOW
    assert summary["wall_return_margin_s"] > 80e-12
    assert set(summary["acceptance"]["checks"]) == {
        "source_reflection",
        "fdfd_physical_attenuation",
        "fdtd_physical_attenuation",
    }
    assert summary["acceptance"]["passed"]


def test_copper_reference_records_current_anchors_and_s_parameters():
    output = RESULTS_ROOT / "copper_wall_waveguide"
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    _check_validation_summary(summary)
    data = np.genfromtxt(output / "copper_wall_waveguide.csv", names=True, delimiter=",")
    np.testing.assert_array_equal(data["frequency_hz"], np.linspace(FMIN, FMAX, VALIDATION_POINTS))
    s11 = data["source_S11_real"] + 1j * data["source_S11_imag"]
    assert np.max(magnitude_db(s11)) == pytest.approx(summary["metrics"]["maximum_source_reflection_db"])


@pytest.mark.integration
@pytest.mark.slow
def test_copper_wall_waveguide_fdfd_and_fdtd_outputs(tmp_path):
    _check_validation_summary(run_validation(tmp_path, threads=4))
    assert (tmp_path / "copper_wall_waveguide.csv").is_file()
    assert (tmp_path / "copper_wall_waveguide.png").is_file()
    assert (tmp_path / "summary.json").is_file()
