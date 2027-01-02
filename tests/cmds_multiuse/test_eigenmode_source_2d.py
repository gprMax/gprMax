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

import csv
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax
import gprMax.config as config
import gprMax.sources as sources_module
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.sources import EigenmodeSource as RuntimeEigenmodeSource

INF = float("inf")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_modal_drive_spectral_factor_combines_phase_and_true_time_delay():
    source = RuntimeEigenmodeSource(None)
    source.drive_amplitude = 2
    source.drive_phase_deg = 30
    source.drive_delay_s = 25e-12
    frequencies = np.asarray((2e9, 5e9))

    factor = source._drive_spectral_factor(frequencies)

    expected = 2 * np.exp(1j * np.deg2rad(30) - 1j * 2 * np.pi * frequencies * 25e-12)
    np.testing.assert_allclose(factor, expected, rtol=1e-14, atol=1e-14)


def _scene(mode):
    scene = gprMax.Scene()
    scene.add(gprMax.DomainMode(mode=mode))
    scene.add(gprMax.Discretisation(p1=(1e-3, 1e-3, 1e-3)))
    scene.add(gprMax.Domain(p1=(0.06, 0.05, INF)))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(time=0.12e-9))
    scene.add(gprMax.Waveform(wave_type="contsine", amp=1, freq=5e9, id="eig_pulse"))
    scene.add(gprMax.Box(p1=(0, 0, 0), p2=(0.06, 0.005, INF), material_id="pec"))
    scene.add(gprMax.Box(p1=(0, 0.045, 0), p2=(0.06, 0.05, INF), material_id="pec"))
    scene.add(gprMax.EigenmodeBand(id="band", fmin=5e9, fmax=5e9, points=1))
    scene.add(
        gprMax.EigenmodePort(
            port=1,
            p1=(0.015, 0.005, 0),
            p2=(0.015, 0.045, INF),
            direction="+",
            modes=(1,),
            anchors=(5e9,),
        )
    )
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="eig_pulse"))
    scene.add(gprMax.Rx(p1=(0.035, 0.025, INF)))
    return scene


def _user_waveform_broadband_scene(direction):
    scene = gprMax.Scene()
    scene.add(gprMax.DomainMode(mode="TM"))
    scene.add(gprMax.Discretisation(p1=(1e-3, 1e-3, 1e-3)))
    scene.add(gprMax.Domain(p1=(0.06, 0.05, INF)))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(time=4e-9))
    scene.add(
        gprMax.Waveform(
            wave_type="user",
            user_func=lambda time: np.sin(2 * np.pi * 5.5e9 * time)
            * np.exp(-(((time - 2e-9) / 0.5e-9) ** 2)),
            id="eig_pulse",
        )
    )
    scene.add(
        gprMax.Box(
            p1=(0, 0, 0),
            p2=(0.06, 0.005, INF),
            material_id="pec",
        )
    )
    scene.add(
        gprMax.Box(
            p1=(0, 0.045, 0),
            p2=(0.06, 0.05, INF),
            material_id="pec",
        )
    )
    scene.add(gprMax.EigenmodeBand(id="band", fmin=4e9, fmax=7e9, points=31))
    scene.add(
        gprMax.EigenmodePort(
            port=1,
            p1=(0.015, 0.005, 0),
            p2=(0.015, 0.045, INF),
            direction=direction,
            modes=(1,),
            anchors=(3.8e9, 5.5e9, 7.2e9),
        )
    )
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="eig_pulse"))
    return scene


def _dielectric_scene(conductivity=0):
    scene = gprMax.Scene()
    scene.add(gprMax.DomainMode(mode="TM"))
    scene.add(gprMax.Discretisation(p1=(1e-3, 1e-3, 1e-3)))
    scene.add(gprMax.Domain(p1=(0.08, 0.08, INF)))
    scene.add(gprMax.PMLThickness(thickness=(5, 5, 0, 5, 5, 0)))
    scene.add(gprMax.TimeWindow(time=0.14e-9))
    scene.add(
        gprMax.Material(
            er=9,
            se=conductivity,
            mr=1,
            sm=0,
            id="slab_core",
        )
    )
    scene.add(gprMax.Waveform(wave_type="contsine", amp=1, freq=5e9, id="eig_pulse"))
    scene.add(
        gprMax.Box(
            p1=(0, 0.03, 0),
            p2=(0.08, 0.05, INF),
            material_id="slab_core",
        )
    )
    scene.add(gprMax.EigenmodeBand(id="band", fmin=5e9, fmax=5e9, points=1))
    scene.add(
        gprMax.EigenmodePort(
            port=1,
            p1=(0.015, 0.005, 0),
            p2=(0.015, 0.075, INF),
            direction="+",
            modes=(1,),
            anchors=(5e9,),
        )
    )
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="eig_pulse"))
    scene.add(gprMax.Rx(p1=(0.05, 0.04, INF)))
    return scene


def _pmc_scene():
    scene = gprMax.Scene()
    scene.add(gprMax.DomainMode(mode="TE"))
    scene.add(gprMax.Discretisation(p1=(1e-3, 1e-3, 1e-3)))
    scene.add(gprMax.Domain(p1=(0.06, 0.05, INF)))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(time=0.12e-9))
    scene.add(gprMax.Waveform(wave_type="contsine", amp=1, freq=5e9, id="eig_pulse"))
    scene.add(gprMax.Box(p1=(0, 0, 0), p2=(0.06, 0.005, INF), material_id="pmc"))
    scene.add(gprMax.Box(p1=(0, 0.045, 0), p2=(0.06, 0.05, INF), material_id="pmc"))
    scene.add(gprMax.EigenmodeBand(id="band", fmin=5e9, fmax=5e9, points=1))
    scene.add(
        gprMax.EigenmodePort(
            port=1,
            p1=(0.015, 0.005, 0),
            p2=(0.015, 0.045, INF),
            direction="+",
            modes=(1,),
            anchors=(5e9,),
        )
    )
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="eig_pulse"))
    scene.add(gprMax.Rx(p1=(0.035, 0.025, INF)))
    return scene


@pytest.mark.parametrize(
    ("mode", "live_components", "dead_components"),
    [
        ("TM", ("Ez", "Hx", "Hy"), ("Ex", "Ey", "Hz")),
        ("TE", ("Ey", "Hz"), ("Ez", "Hx", "Hy")),
    ],
)
@pytest.mark.parametrize("cpu_precision", ["single", "double"])
def test_2d_eigenmode_injection_updates_only_live_system(
    tmp_path,
    mode,
    live_components,
    dead_components,
    cpu_precision,
):
    output = tmp_path / f"eigenmode_{mode.lower()}_{cpu_precision}"
    gprMax.run(
        scenes=[_scene(mode)],
        n=1,
        outputfile=output,
        cpu_precision=cpu_precision,
        hide_progress_bars=True,
    )
    assert not list(tmp_path.glob("*_Port*_Mode*.png"))
    assert not list(tmp_path.glob("*_EigenmodeExcitation.png"))

    with h5py.File(output.with_suffix(".h5"), "r") as handle:
        receiver = handle["rxs/rx1"]
        for component in live_components:
            assert np.max(np.abs(receiver[component][...])) > 0
        for component in dead_components:
            assert np.max(np.abs(receiver[component][...])) == 0


def test_2d_dielectric_mode_decays_before_source_boundary(tmp_path):
    output = tmp_path / "eigenmode_dielectric"
    scene = _dielectric_scene()
    gprMax.run(
        scenes=[scene],
        n=1,
        outputfile=output,
        hide_progress_bars=True,
    )

    with h5py.File(output.with_suffix(".h5"), "r") as handle:
        assert np.max(np.abs(handle["rxs/rx1/Ez"][...])) > 0


@pytest.mark.parametrize(
    ("conductivity", "expected_quadrature"),
    [(0, False), (2, True)],
)
def test_single_frequency_real_solver_selects_complex_profile_path(
    tmp_path,
    monkeypatch,
    conductivity,
    expected_quadrature,
):
    captured = {}
    original_prepare = RuntimeEigenmodeSource._prepare_single_frequency_injection

    def capture_prepared_source(source, grid):
        original_prepare(source, grid)
        neff = complex(source.complex_neff)
        beta = 2 * np.pi * source.frequency * neff / config.sim_config.em_consts["c"]
        forward_factor = np.exp(-1j * beta * grid.dl[source.normal_axis] / 2)
        captured.update(
            residual=source.complex_profile_residual,
            uses_quadrature=source.uses_quadrature,
            neff=neff,
            forward_factor=forward_factor,
            modal_power=np.real(source._modal_cross_power(source.modal_e, source.modal_h, grid)),
        )

    monkeypatch.setattr(
        RuntimeEigenmodeSource,
        "_prepare_single_frequency_injection",
        capture_prepared_source,
    )
    output = tmp_path / f"single_frequency_phase_{conductivity:g}"
    gprMax.run(
        scenes=[_dielectric_scene(conductivity)],
        n=1,
        outputfile=output,
        hide_progress_bars=True,
    )

    assert captured["uses_quadrature"] is expected_quadrature
    assert np.real(captured["neff"]) > 0
    assert captured["modal_power"] > 0
    if conductivity:
        assert np.imag(captured["neff"]) < 0
        assert abs(captured["forward_factor"]) < 1
    else:
        assert np.imag(captured["neff"]) == pytest.approx(0, abs=1e-12)
        assert abs(captured["forward_factor"]) == pytest.approx(1)

    if expected_quadrature:
        assert captured["residual"] > RuntimeEigenmodeSource.COMPLEX_PROFILE_TOLERANCE
    else:
        assert captured["residual"] <= RuntimeEigenmodeSource.COMPLEX_PROFILE_TOLERANCE
    with h5py.File(output.with_suffix(".h5"), "r") as handle:
        assert np.max(np.abs(handle["rxs/rx1/Ez"][...])) > 0


def test_2d_pmc_mode_enforces_magnetic_wall_and_injects(tmp_path):
    output = tmp_path / "eigenmode_pmc"
    scene = _pmc_scene()
    gprMax.run(
        scenes=[scene],
        n=1,
        outputfile=output,
        hide_progress_bars=True,
    )

    with h5py.File(output.with_suffix(".h5"), "r") as handle:
        assert np.max(np.abs(handle["rxs/rx1/Hz"][...])) > 0


def test_eigenmode_port_definition_is_available_with_mpi(monkeypatch):
    monkeypatch.setattr(config, "sim_config", type("_SC", (), {})())
    config.sim_config.general = {"solver": "cpu"}
    config.sim_config.mpi = True
    config.sim_config.get_model_config = lambda: SimpleNamespace(mode="2D TMz")
    grid = FDTDGrid()
    grid.eigenmodeband = object()
    port = gprMax.EigenmodePort(
        port=1,
        p1=(0.015, 0.005, 0),
        p2=(0.015, 0.045, INF),
        direction="+",
        modes=(1,),
    )
    port.build(grid)
    assert grid.eigenmodeportdefs[1].port == 1


def test_mpi_receiver_pml_check_uses_global_boundary_thickness(monkeypatch, caplog):
    """An interior rank's zero local PML must not cause a false warning."""

    from gprMax.user_objects.cmds_multiuse import _EigenmodeReceiverBuilder

    monkeypatch.setattr(config, "sim_config", type("_SC", (), {})())
    config.sim_config.general = {"solver": "cpu"}
    config.sim_config.mpi = True
    config.sim_config.get_model_config = lambda: SimpleNamespace(mode="2D TMz")

    grid = FDTDGrid()
    grid.size = np.asarray((100, 40, 1), dtype=np.int32)
    grid.global_size = grid.size.copy()
    grid.lower_extent = np.zeros(3, dtype=np.int32)
    grid.negative_halo_offset = np.zeros(3, dtype=np.int32)
    grid.dl = np.asarray((1e-3, 1e-3, 1e-3))
    grid.dt = 1e-12
    grid.iterations = 100
    grid.timewindow = grid.dt * grid.iterations
    grid.pmls["thickness"]["xmax"] = 0
    grid.comm = SimpleNamespace(allgather=lambda value: [value, 10])
    grid.is_coordinator = lambda: True

    receiver = _EigenmodeReceiverBuilder(
        normal="x",
        direction="-",
        p1=(0.005, 0),
        p2=(0.035, INF),
        w=0.09,
        mode_count=1,
        port_index=2,
        id="port2",
        dft_start=5e9,
        dft_stop=5e9,
        dft_points=1,
        frequency=5e9,
    )
    with caplog.at_level("WARNING"):
        receiver.build(grid)

    assert not any("Eigenmode receiver" in record.message for record in caplog.records)


def test_2d_eigenmode_normal_cannot_be_invariant_axis(tmp_path):
    scene = _scene("TM")
    scene.grid_objects = [
        obj for obj in scene.grid_objects if not isinstance(obj, gprMax.EigenmodePort)
    ]
    scene.add(
        gprMax.EigenmodePort(
            port=1,
            p1=(0.005, 0.005, INF),
            p2=(0.045, 0.045, INF),
            direction="+",
            modes=(1,),
            anchors=(5e9,),
        )
    )
    with pytest.raises(ValueError):
        gprMax.run(
            scenes=[scene],
            n=1,
            geometry_only=True,
            outputfile=tmp_path / "bad_normal",
            hide_progress_bars=True,
        )


def test_positive_direction_eigenmode_rejects_lower_boundary(tmp_path):
    scene = _scene("TM")
    scene.grid_objects = [
        obj for obj in scene.grid_objects if not isinstance(obj, gprMax.EigenmodePort)
    ]
    scene.add(
        gprMax.EigenmodePort(
            port=1,
            p1=(0, 0.005, 0),
            p2=(0, 0.045, INF),
            direction="+",
            modes=(1,),
            anchors=(5e9,),
        )
    )

    with pytest.raises(
        ValueError,
        match="at least one cell inside the lower domain boundary",
    ):
        gprMax.run(
            scenes=[scene],
            n=1,
            geometry_only=True,
            outputfile=tmp_path / "lower_boundary_source",
            hide_progress_bars=True,
        )


def test_real_solver_negative_broadband_power_and_user_waveform(tmp_path, monkeypatch):
    captured = {}
    warnings = []
    active_direction = {"value": None}
    original_prepare = RuntimeEigenmodeSource._prepare_broadband_time_traces

    def capture_prepared_source(source, grid, frequencies):
        original_prepare(source, grid, frequencies)
        direction_sign = 1 if source.direction == "+" else -1
        requested_power = np.asarray(
            [
                np.real(
                    source._modal_cross_power(
                        electric,
                        [direction_sign * field for field in magnetic],
                        grid,
                    )
                )
                for electric, magnetic in zip(source.anchor_modal_e, source.anchor_modal_h)
            ]
        )
        captured[source.direction] = {
            "requested_power": requested_power,
            "representative_frequency": source.representative_frequency,
        }

    def capture_warning(message, *args, **kwargs):
        del kwargs
        rendered = message % args if args else str(message)
        warnings.append((active_direction["value"], rendered))

    monkeypatch.setattr(
        RuntimeEigenmodeSource,
        "_prepare_broadband_time_traces",
        capture_prepared_source,
    )
    monkeypatch.setattr(sources_module.logger, "warning", capture_warning)

    for direction in ("+", "-"):
        active_direction["value"] = direction
        gprMax.run(
            scenes=[_user_waveform_broadband_scene(direction)],
            n=1,
            geometry_only=True,
            outputfile=tmp_path / f"broadband_{direction}",
            hide_progress_bars=True,
        )

    negative_warnings = [message for direction, message in warnings if direction == "-"]
    assert not any("fallback normalization" in message for message in negative_warnings)
    assert np.all(captured["+"]["requested_power"] > 0)
    assert np.all(captured["-"]["requested_power"] < 0)
    assert np.abs(captured["-"]["requested_power"]) == pytest.approx(
        np.abs(captured["+"]["requested_power"]),
        rel=1e-6,
    )
    assert captured["+"]["representative_frequency"] == pytest.approx(5.5e9, rel=0.05)
    assert captured["-"]["representative_frequency"] == pytest.approx(5.5e9, rel=0.05)


@pytest.mark.parametrize("mode", ["TM", "TE"])
@pytest.mark.parametrize("invariant_axis", [0, 1, 2])
def test_2d_eigenmode_builds_for_every_invariant_axis(tmp_path, mode, invariant_axis):
    letters = "xyz"
    normal_axis = (invariant_axis + 1) % 3
    transverse_axis = (invariant_axis + 2) % 3
    domain = [0.04, 0.04, 0.04]
    domain[invariant_axis] = INF

    scene = gprMax.Scene()
    scene.add(gprMax.DomainMode(mode=mode))
    scene.add(gprMax.Discretisation(p1=(1e-3, 1e-3, 1e-3)))
    scene.add(gprMax.Domain(p1=tuple(domain)))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(time=2e-12))
    scene.add(gprMax.Waveform(wave_type="contsine", amp=1, freq=10e9, id="w"))

    lower_wall_end = [0.04, 0.04, 0.04]
    lower_wall_end[invariant_axis] = INF
    lower_wall_end[transverse_axis] = 0.005
    scene.add(gprMax.Box(p1=(0, 0, 0), p2=tuple(lower_wall_end), material_id="pec"))
    upper_wall_start = [0, 0, 0]
    upper_wall_end = [0.04, 0.04, 0.04]
    upper_wall_start[transverse_axis] = 0.035
    upper_wall_end[invariant_axis] = INF
    scene.add(
        gprMax.Box(
            p1=tuple(upper_wall_start),
            p2=tuple(upper_wall_end),
            material_id="pec",
        )
    )

    full_lower = [0, 0, 0]
    full_upper = [0, 0, 0]
    full_lower[normal_axis] = full_upper[normal_axis] = 0.01
    full_lower[transverse_axis] = 0.005
    full_upper[transverse_axis] = 0.035
    full_lower[invariant_axis] = 0
    full_upper[invariant_axis] = INF
    scene.add(gprMax.EigenmodeBand(id="band", fmin=10e9, fmax=10e9, points=1))
    scene.add(
        gprMax.EigenmodePort(
            port=1,
            p1=tuple(full_lower),
            p2=tuple(full_upper),
            direction="+",
            modes=(1,),
            anchors=(10e9,),
        )
    )
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="w"))

    gprMax.run(
        scenes=[scene],
        n=1,
        geometry_only=True,
        outputfile=tmp_path / f"{mode}_{letters[invariant_axis]}",
        hide_progress_bars=True,
    )


@pytest.mark.parametrize(
    ("relative_path", "snapshot_count"),
    [
        ("straight_waveguide/2d_tm_dielectric.in", 6),
        ("straight_waveguide/2d_tm_single_frequency.in", 4),
        ("straight_waveguide/2d_te_dielectric.in", 6),
        ("bending_waveguide/2d_tm/small_bend.in", 4),
        ("bending_waveguide/2d_tm/medium_bend.in", 4),
        ("bending_waveguide/2d_tm/large_bend.in", 4),
        ("bending_waveguide/2d_te/small_bend.in", 4),
        ("bending_waveguide/2d_te/medium_bend.in", 4),
        ("bending_waveguide/2d_te/large_bend.in", 4),
        ("loss_comparison/nonlossy.in", 4),
        ("loss_comparison/lossy.in", 4),
    ],
)
def test_2d_regression_example_builds(tmp_path, monkeypatch, relative_path, snapshot_count):
    source = REPOSITORY_ROOT / "testing/eigenmode/ports/cases" / relative_path
    copied_input = tmp_path / source.name
    # Run the committed hash commands unchanged, keeping all side effects local.
    copied_input.write_bytes(source.read_bytes())

    grids = []
    original_build = FDTDGrid.build

    def capture_grid(grid):
        original_build(grid)
        grids.append(grid)

    monkeypatch.setattr(FDTDGrid, "build", capture_grid)

    assert copied_input.read_text().count("#snapshot:") == snapshot_count
    gprMax.run(
        inputfile=copied_input,
        n=1,
        geometry_only=True,
        outputfile=tmp_path / source.stem,
        hide_progress_bars=True,
    )
    assert len(grids) == 1
    grid = grids[0]
    assert len(grid.snapshots) == snapshot_count
    assert len(grid.eigenmodeports) == 2
    for port in grid.eigenmodeports:
        assert np.all(np.any(port.anchor_mode_valid, axis=0))
        for bank in (port.anchor_e, port.anchor_h):
            assert len(bank) == len(port.anchor_frequencies)
            for anchor in bank:
                for mode in anchor:
                    assert all(np.isfinite(component).all() for component in mode)
                    assert any(np.any(component) for component in mode)
    assert not list(tmp_path.glob("*.png"))


def _copy_straight_example(tmp_path, *, modes="1,2", narrow=False):
    source = (
        REPOSITORY_ROOT
        / "examples"
        / "features"
        / "eigenmode_ports"
        / "example_1_straight_waveguide"
        / "straight_waveguide.in"
    )
    copied_input = tmp_path / f"straight_modes_{modes.replace(',', '_')}.in"
    text = source.read_text(encoding="utf-8").replace(" 1,2 auto", f" {modes} auto")
    if narrow:
        # Reproduce the 70 mm window where mode 2 cuts off at the lowest guard.
        text = text.replace(" 0.005 0 ", " 0.015 0 ").replace(" 0.095 inf ", " 0.085 inf ")
    copied_input.write_text(text, encoding="utf-8")
    return copied_input


@pytest.mark.parametrize("narrow", [False, True], ids=["matched", "evanescent-guard"])
def test_straight_example_auto_ports_share_broadband_anchors(tmp_path, narrow, monkeypatch):
    inputfile = _copy_straight_example(tmp_path, narrow=narrow)
    outputfile = tmp_path / "straight_shared_anchors"

    grids = []
    original_build = FDTDGrid.build

    def capture_grid(grid):
        original_build(grid)
        if grid.virtual_waveguide_specs:
            grids.append(grid)

    monkeypatch.setattr(FDTDGrid, "build", capture_grid)
    gprMax.run(
        inputfile=inputfile,
        n=1,
        outputfile=outputfile,
        hide_progress_bars=True,
    )

    (grid,) = grids
    assert tuple(grid.pmls["thickness"].values()) == (5, 5, 0, 5, 5, 0)
    assert all(grid.virtual_waveguide_specs[i].matched for i in (1, 2))
    materials = {material.ID: material.numID for material in grid.materials}
    # Air lies behind each abrupt slab end. The matched port samples the
    # device-side dielectric for Ez on that plane, without averaging in air.
    expected = np.full((300, 100), materials["free_space"])
    expected[30:270, 40:60] = materials["slab_core"]
    np.testing.assert_array_equal(grid.solid[:, :, 0], expected)
    assert np.all(grid.ID[grid.IDlookup["Ez"], [30, 270], 50, 0] == materials["slab_core"])

    with h5py.File(outputfile.with_suffix(".h5"), "r") as output:
        port1 = output["eigenmode_ports/port1"]
        port2 = output["eigenmode_ports/port2"]
        assert (port1.attrs["PlaneIndex"], port2.attrs["PlaneIndex"]) == (30, 270)
        assert (port1.attrs["Direction"], port2.attrs["Direction"]) == ("+", "-")
        assert port1.attrs["ResolvedAnchorPolicy"] == "auto_broadband"
        expected_policy = "auto_mixed_mode_policies" if narrow else "auto_broadband"
        assert port2.attrs["ResolvedAnchorPolicy"] == expected_policy
        for port in (port1, port2):
            # The narrower window keeps the lowest guard as a generalized
            # reference even when it is unavailable for power interpolation.
            second = "auto_broadband_nonpropagating_trimmed" if narrow else "auto_broadband"
            np.testing.assert_array_equal(
                port.attrs["ModeAnchorPolicies"],
                ["auto_broadband", second],
            )
            assert bool(port["anchor_mode_propagating"][0, 1]) == (not narrow)
            assert port["anchor_mode_reference_valid"][0, 1]
            # Default tracking refines this open guide without changing
            # the requested DFT grid or dropping a propagating mode.
            tracking = port["mode_tracking"]
            assert tracking.attrs["Tracking"] == "auto"
            assert tracking.attrs["MidpointRefinementEnabled"]
            assert tracking["unresolved_interval_modes"].size == 0
            np.testing.assert_array_equal(
                port.attrs["CandidateAnchorFrequencies"],
                np.union1d(tracking["requested_frequencies"][:], tracking["adaptive_frequencies"][:]),
            )
            assert np.all(tracking["midpoint_residuals"][:] <= tracking["midpoint_tolerances"][:])
            np.testing.assert_allclose(port["frequency"], np.linspace(4e9, 6e9, 21))
            assert port["power_wave_valid_S"][:].all()
        np.testing.assert_array_equal(port1["anchor_mode_valid"], port2["anchor_mode_valid"])
        np.testing.assert_allclose(port1["anchor_complex_neff"], port2["anchor_complex_neff"])
        np.testing.assert_array_equal(
            port1.attrs["AnchorFrequencies"],
            port2.attrs["AnchorFrequencies"],
        )
        assert np.max(np.abs(port1["S"][0])) < 1e-3
        np.testing.assert_allclose(np.abs(port2["S"][0]), 1, atol=1e-3)

    with outputfile.with_name(outputfile.name + "_sparameters.csv").open(
        newline="",
        encoding="utf-8",
    ) as stream:
        s21_mode1_db = np.asarray(
            [
                float(row["S_magnitude_db"])
                for row in csv.DictReader(stream)
                if row["source_port"] == "1"
                and row["source_mode"] == "1"
                and row["destination_port"] == "2"
                and row["destination_mode"] == "1"
                and row["power_wave_valid"] == "1"
            ]
        )
    assert np.ptp(s21_mode1_db) < 0.01

    snapshot_metrics = []
    snapshot_dir = outputfile.with_name(outputfile.name + "_snaps")
    for path in snapshot_dir.glob("*.h5"):
        with h5py.File(path, "r") as snapshot:
            values = np.squeeze(snapshot["Ez"][...])
            x_energy = np.sum(np.abs(values) ** 2, axis=1)
            total_energy = float(np.sum(x_energy))
            centroid = float(np.sum(np.arange(values.shape[0]) * x_energy) / total_energy)
            snapshot_metrics.append((float(snapshot.attrs["time"]), centroid, total_energy))
    snapshot_metrics.sort()
    propagating = min(
        snapshot_metrics,
        key=lambda metric: abs(metric[0] - 1.6e-9),
    )
    assert propagating[1] > snapshot_metrics[0][1] + 40
    assert snapshot_metrics[-1][2] < 0.05 * max(metric[2] for metric in snapshot_metrics)


def test_spurious_modes_resolve_automatic_anchors_per_port_and_mode(
    tmp_path,
    monkeypatch,
):
    inputfile = _copy_straight_example(tmp_path, modes="1,2,3,4")
    outputfile = tmp_path / "straight_guard_trim"

    warnings = []
    monkeypatch.setattr(sources_module.logger, "warning", warnings.append)
    gprMax.run(
        inputfile=inputfile,
        n=1,
        outputfile=outputfile,
        hide_progress_bars=True,
    )

    with h5py.File(outputfile.with_suffix(".h5"), "r") as output:
        port1 = output["eigenmode_ports/port1"]
        port2 = output["eigenmode_ports/port2"]

        def text_values(values):
            return tuple(
                value.decode() if isinstance(value, bytes) else str(value) for value in values
            )

        source_candidates = np.asarray(port1.attrs["CandidateAnchorFrequencies"])
        receiver_candidates = np.asarray(port2.attrs["CandidateAnchorFrequencies"])
        np.testing.assert_array_equal(source_candidates, receiver_candidates)
        assert np.any(np.isclose(source_candidates, 4e9))
        assert source_candidates[-1] >= 6e9

        all_policies = []
        for port in (port1, port2):
            # A high-order mode cuts on above the centre. Keep its valid
            # upper-band samples when interpolation reaches the depth limit.
            mask = port["power_wave_valid_S"][:]
            assert mask[:2].all()
            assert mask[3].any() and not mask[3].all()
            assert np.isfinite(port["S"][:][mask]).all()
            tracking = port["mode_tracking"]
            if np.any(tracking["midpoint_residuals"][:] > tracking["midpoint_tolerances"][:]):
                assert any("Refinement limit reached" in warning for warning in warnings)
            candidates = np.asarray(port.attrs["CandidateAnchorFrequencies"])
            resolved = np.asarray(port.attrs["AnchorFrequencies"])
            valid = port["anchor_mode_valid"][...].astype(bool)
            propagating = port["anchor_mode_propagating"][...].astype(bool)
            policies = text_values(port.attrs["ModeAnchorPolicies"])
            all_policies.extend(policies)

            assert valid.shape == propagating.shape == (len(candidates), 4)
            assert len(policies) == 4
            assert np.all(np.any(valid, axis=0))
            assert np.all(valid <= propagating)
            np.testing.assert_array_equal(
                resolved,
                candidates[np.any(valid, axis=1)],
            )
            for mode_position in range(valid.shape[1]):
                indices = np.flatnonzero(valid[:, mode_position])
                assert np.all(np.diff(indices) == 1)

            unique_policies = set(policies)
            expected_scalar = (
                policies[0]
                if port.attrs["IsSource"]
                else (policies[0] if len(unique_policies) == 1 else "auto_mixed_mode_policies")
            )
            assert port.attrs["ResolvedAnchorPolicy"] == expected_scalar

    if any("guard_trimmed" in policy for policy in all_policies):
        assert any("spectral guard" in warning for warning in warnings)
        assert any("endpoint modal profile" in warning for warning in warnings)
    if any("nonpropagating_trimmed" in policy for policy in all_policies):
        assert any("non-propagating anchor" in warning for warning in warnings)


@pytest.mark.parametrize(
    ("plot_control", "expected_plot_count"),
    [("n", 0), ("y", 4)],
)
def test_hash_modal_plot_control_overrides_geometry_only_default(
    tmp_path,
    plot_control,
    expected_plot_count,
):
    source = (
        REPOSITORY_ROOT
        / "examples"
        / "features"
        / "eigenmode_ports"
        / "example_1_straight_waveguide"
        / "straight_waveguide.in"
    )
    copied_input = tmp_path / f"dielectric_slab_{plot_control}.in"
    lines = source.read_text().splitlines()
    copied_input.write_text(
        "\n".join(
            f"{line} {plot_control}" if line.startswith("#eigenmode_port:") else line
            for line in lines
        )
        + "\n"
    )

    gprMax.run(
        inputfile=copied_input,
        n=1,
        geometry_only=True,
        outputfile=tmp_path / f"dielectric_slab_{plot_control}",
        hide_progress_bars=True,
    )

    plot_count = len(list(tmp_path.glob(f"{copied_input.stem}_Port*_Mode*.png")))
    assert plot_count == expected_plot_count
    waveform_plot_count = len(list(tmp_path.glob(f"{copied_input.stem}_EigenmodeExcitation.png")))
    assert waveform_plot_count == 1


@pytest.mark.parametrize(
    ("plot_control", "expected_plot_count"),
    [("n", 0), ("y", 1)],
)
def test_hash_excitation_plot_control_is_independent_of_modal_plots(
    tmp_path,
    plot_control,
    expected_plot_count,
):
    source = (
        REPOSITORY_ROOT
        / "examples"
        / "features"
        / "eigenmode_ports"
        / "example_1_straight_waveguide"
        / "straight_waveguide.in"
    )
    copied_input = tmp_path / f"dielectric_slab_excitation_{plot_control}.in"
    lines = source.read_text().splitlines()
    copied_input.write_text(
        "\n".join(
            f"{line} n"
            if line.startswith("#eigenmode_port:")
            else f"{line.rsplit(' ', 1)[0]} {plot_control}"
            if line.startswith("#eigenmode_excitation:")
            else line
            for line in lines
        )
        + "\n"
    )

    gprMax.run(
        inputfile=copied_input,
        n=1,
        geometry_only=True,
        outputfile=tmp_path / copied_input.stem,
        hide_progress_bars=True,
    )

    assert not list(tmp_path.glob(f"{copied_input.stem}_Port*_Mode*.png"))
    waveform_plot_count = len(list(tmp_path.glob(f"{copied_input.stem}_EigenmodeExcitation.png")))
    assert waveform_plot_count == expected_plot_count
