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

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

import gprMax.config as config
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.hash_cmds_multiuse import process_multicmds
from gprMax.user_objects.cmds_multiuse import (
    EigenmodeBand,
    EigenmodeExcitation,
    EigenmodePort,
    build_eigenmode_runtime_ports,
)


def _configure_grid(monkeypatch):
    monkeypatch.setattr(
        config,
        "sim_config",
        SimpleNamespace(general={"solver": "cpu"}, mpi=False),
    )
    monkeypatch.setattr(config, "get_model_config", lambda: SimpleNamespace(mode="2D TMz"))
    grid = FDTDGrid()
    grid.size = np.asarray((100, 40, 1), dtype=np.int64)
    grid.dl = np.asarray((1e-3, 1e-3, 1e-3))
    grid.dt = 1e-12
    grid.iterations = 4096
    grid.timewindow = grid.dt * grid.iterations
    grid.pmls["thickness"].update({"x0": 10, "xmax": 10, "y0": 5, "ymax": 5, "z0": 0, "zmax": 0})
    return grid


def _build_definitions(
    grid,
    *,
    source_anchors="auto",
    receiver_anchors="auto",
    band_frequencies=(),
):
    EigenmodeBand(
        id="wg",
        fmin=4e9,
        fmax=6e9,
        points=21,
        frequencies=band_frequencies,
    ).build(grid)
    EigenmodePort(
        port=1,
        p1=(0.01, 0.005, 0),
        p2=(0.01, 0.035, float("inf")),
        direction="+",
        modes=(1, 2),
        anchors=source_anchors,
    ).build(grid)
    EigenmodePort(
        port=2,
        p1=(0.09, 0.005, 0),
        p2=(0.09, 0.035, float("inf")),
        direction="-",
        modes=(1,),
        anchors=receiver_anchors,
    ).build(grid)


def test_one_band_is_shared_while_each_port_owns_anchors(monkeypatch):
    grid = _configure_grid(monkeypatch)
    _build_definitions(grid, receiver_anchors=(2e9, 4e9, 6e9, 8e9))

    EigenmodeExcitation(
        port=1,
        mode=1,
        waveform="auto",
        plot_waveform=False,
    ).build(grid)
    build_eigenmode_runtime_ports(grid)

    assert grid.eigenmodeband.id == "wg"
    assert grid.eigenmodeportdefs[1].anchor_policy == "auto"
    assert grid.eigenmodeportdefs[2].anchor_policy == "explicit"
    assert grid.eigenmodeportdefs[2].resolved_anchors == (2e9, 4e9, 6e9, 8e9)
    assert grid.eigenmodesources[0].mode_indices == (1, 2)
    assert grid.eigenmodereceivers[0].mode_indices == (1,)
    assert grid.eigenmodesources[0].dft_points == 21
    assert grid.eigenmodesources[0].plot_waveform is False
    assert grid.eigenmodereceivers[0].dft_points == 21
    for runtime in (grid.eigenmodesources[0], grid.eigenmodereceivers[0]):
        assert runtime.tracking == "auto"
        assert runtime.tracking_config.midpoint_refinement
    assert grid.eigenmodeportdefs[1].resolved_anchors != grid.eigenmodeportdefs[2].resolved_anchors


def test_single_explicit_anchor_is_intentional_constant_basis(monkeypatch):
    grid = _configure_grid(monkeypatch)
    _build_definitions(grid, source_anchors=(5e9,), receiver_anchors=(5e9,))

    EigenmodeExcitation(port=1, mode=1, waveform="auto").build(grid)
    build_eigenmode_runtime_ports(grid)

    assert grid.eigenmodesources[0].frequencies == (5e9,)
    assert grid.eigenmodereceivers[0].frequencies == (5e9,)


def test_explicit_tracking_policy_overrides_default(monkeypatch):
    grid = _configure_grid(monkeypatch)
    EigenmodeBand(id="wg", fmin=4e9, fmax=6e9, points=21).build(grid)
    EigenmodePort(
        port=1,
        p1=(0.01, 0.005, 0),
        p2=(0.01, 0.035, float("inf")),
        direction="+",
        modes=(1, 2),
        anchors="auto",
        tracking="auto",
        verification="fast",
        tracking_config={"max_solves": 17},
        degenerate=(1, 2),
    ).build(grid)

    spec = grid.eigenmodeportdefs[1]
    assert spec.tracking == "auto"
    assert spec.verification == "fast"
    assert spec.tracking_config.max_solves == 17
    assert spec.degenerate == ()

    legacy_grid = _configure_grid(monkeypatch)
    EigenmodeBand(id="wg", fmin=4e9, fmax=6e9, points=21).build(legacy_grid)
    EigenmodePort(
        port=1,
        p1=(0.01, 0.005, 0),
        p2=(0.01, 0.035, float("inf")),
        direction="+",
        modes=(1,),
        tracking="legacy",
    ).build(legacy_grid)
    assert legacy_grid.eigenmodeportdefs[1].tracking == "legacy"


def test_manual_degenerate_group_keeps_legacy_assignment(monkeypatch):
    grid = _configure_grid(monkeypatch)
    EigenmodeBand(id="wg", fmin=4e9, fmax=6e9, points=21).build(grid)
    EigenmodePort(
        port=1,
        p1=(0.01, 0.005, 0),
        p2=(0.01, 0.035, float("inf")),
        direction="+",
        modes=(1, 2),
        degenerate=(1, 2),
    ).build(grid)
    spec = grid.eigenmodeportdefs[1]
    assert spec.tracking == "legacy"
    assert spec.degenerate == ((1, 2),)


def test_duplicate_global_band_is_rejected(monkeypatch):
    grid = _configure_grid(monkeypatch)
    EigenmodeBand(id="first", fmin=4e9, fmax=6e9, points=21).build(grid)

    with pytest.raises(ValueError, match="Exactly one EigenmodeBand"):
        EigenmodeBand(id="second", fmin=4e9, fmax=6e9, points=21).build(grid)


def test_hash_commands_parse_global_band_per_port_anchors_and_excitation(monkeypatch):
    monkeypatch.setattr(config, "get_model_config", lambda: SimpleNamespace(mode="2D TMz"))
    commands = defaultdict(lambda: None)
    commands["#eigenmode_band"] = ["wg 4e9 6e9 21"]
    commands["#eigenmode_port"] = [
        "1 0.01 0.005 0 0.01 0.035 inf + 1,2 auto y",
        "2 0.09 0.005 0 0.09 0.035 inf - 1 4e9 5e9 6e9 n",
    ]
    commands["#eigenmode_excitation"] = ["1 1 auto n"]

    objects = process_multicmds(commands)

    band = next(obj for obj in objects if isinstance(obj, EigenmodeBand))
    ports = [obj for obj in objects if isinstance(obj, EigenmodePort)]
    excitation = next(obj for obj in objects if isinstance(obj, EigenmodeExcitation))
    assert band.kwargs == {"id": "wg", "fmin": 4e9, "fmax": 6e9, "points": 21}
    assert ports[0].kwargs["anchors"] == "auto"
    assert ports[0].kwargs["plot_fields"] is True
    assert ports[1].kwargs["anchors"] == (4e9, 5e9, 6e9)
    assert ports[1].kwargs["plot_fields"] is False
    assert excitation.kwargs == {
        "port": 1,
        "mode": 1,
        "waveform": "auto",
        "plot_waveform": False,
    }


def test_hash_port_parses_tracking_and_verification_options():
    commands = defaultdict(lambda: None)
    commands["#eigenmode_band"] = ["wg 4e9 6e9 21"]
    commands["#eigenmode_port"] = [
        "1 0.01 0.005 0 0.01 0.035 inf + 1 auto "
        "tracking=auto verification=fast max_solves=12 edge_fraction_max=0.02"
    ]
    commands["#eigenmode_excitation"] = ["1 1 auto n"]

    objects = process_multicmds(commands)
    port = next(obj for obj in objects if isinstance(obj, EigenmodePort))

    assert port.kwargs["tracking"] == "auto"
    assert port.kwargs["verification"] == "fast"
    assert port.kwargs["tracking_config"].max_solves == 12
    assert port.kwargs["tracking_config"].edge_fraction_max == pytest.approx(0.02)


def test_band_additional_frequencies_are_sorted_deduplicated_and_shared(monkeypatch):
    grid = _configure_grid(monkeypatch)
    _build_definitions(
        grid,
        band_frequencies=(4.55e9, 5.05e9, 4.55e9),
    )
    EigenmodeExcitation(port=1, mode=1, waveform="auto").build(grid)
    build_eigenmode_runtime_ports(grid)

    expected = tuple(
        np.unique(
            np.concatenate(
                (
                    np.linspace(4e9, 6e9, 21),
                    np.asarray((4.55e9, 5.05e9)),
                )
            )
        )
    )
    assert grid.eigenmodeband.dft_frequencies == expected
    assert grid.eigenmodesources[0].dft_frequencies == expected
    assert grid.eigenmodereceivers[0].dft_frequencies == expected


def test_hash_band_parses_additional_dft_frequencies():
    commands = defaultdict(lambda: None)
    commands["#eigenmode_band"] = ["wg 4e9 6e9 10 5e9 5.5e9"]

    objects = process_multicmds(commands)

    band = next(obj for obj in objects if isinstance(obj, EigenmodeBand))
    assert band.kwargs == {
        "id": "wg",
        "fmin": 4e9,
        "fmax": 6e9,
        "points": 10,
        "frequencies": (5e9, 5.5e9),
    }


def test_band_rejects_additional_frequency_outside_limits(monkeypatch):
    grid = _configure_grid(monkeypatch)

    with pytest.raises(ValueError, match="inside the inclusive band limits"):
        EigenmodeBand(
            id="wg",
            fmin=4e9,
            fmax=6e9,
            points=10,
            frequencies=(3.9e9,),
        ).build(grid)


def test_hash_excitation_plot_control_does_not_require_waveform_argument():
    commands = defaultdict(lambda: None)
    commands["#eigenmode_band"] = ["wg 4e9 6e9 21"]
    commands["#eigenmode_port"] = ["1 0.01 0.005 0 0.01 0.035 inf + 1 auto"]
    commands["#eigenmode_excitation"] = ["1 1 y"]

    objects = process_multicmds(commands)

    excitation = next(obj for obj in objects if isinstance(obj, EigenmodeExcitation))
    assert excitation.kwargs == {"port": 1, "mode": 1, "plot_waveform": True}


def test_multiple_excitations_share_waveform_and_build_one_owner_per_port(monkeypatch):
    grid = _configure_grid(monkeypatch)
    _build_definitions(grid)

    first = EigenmodeExcitation(
        port=1,
        mode=1,
        waveform="auto",
        power=4,
        phase_deg=30,
        delay_s=2e-12,
    )
    second = EigenmodeExcitation(port=2, mode=1, waveform="auto", amplitude=0.5)
    first.build(grid)
    second.build(grid)
    build_eigenmode_runtime_ports(grid)

    assert len(grid.waveforms) == 1
    assert len(grid.eigenmodeexcitations) == 2
    assert len(grid.eigenmodesources) == 2
    assert not grid.eigenmodereceivers
    assert grid.eigenmodesources[0].drive_amplitude == pytest.approx(2)
    assert grid.eigenmodesources[0].drive_phase_deg == pytest.approx(30)
    assert grid.eigenmodesources[0].drive_delay_s == pytest.approx(2e-12)


def test_multiple_modes_on_one_port_build_one_physical_owner(monkeypatch):
    grid = _configure_grid(monkeypatch)
    _build_definitions(grid)

    EigenmodeExcitation(port=1, mode=1, waveform="auto").build(grid)
    EigenmodeExcitation(port=1, mode=2, waveform="auto", phase_deg=90).build(grid)
    build_eigenmode_runtime_ports(grid)

    assert len(grid.eigenmodesources) == 1
    assert len(grid.eigenmodesources[0].drive_specs) == 2
    assert len(grid.eigenmodereceivers) == 1


def test_duplicate_modal_drive_and_mixed_waveforms_are_rejected(monkeypatch):
    grid = _configure_grid(monkeypatch)
    _build_definitions(grid)
    grid.waveforms.append(SimpleNamespace(ID="other"))
    EigenmodeExcitation(port=1, mode=1, waveform="auto").build(grid)

    with pytest.raises(ValueError, match="already driven"):
        EigenmodeExcitation(port=1, mode=1, waveform="auto").build(grid)
    with pytest.raises(ValueError, match="share one base waveform"):
        EigenmodeExcitation(port=1, mode=2, waveform="other").build(grid)


def test_drive_amplitude_and_power_are_mutually_exclusive(monkeypatch):
    grid = _configure_grid(monkeypatch)
    _build_definitions(grid)

    with pytest.raises(ValueError, match="amplitude or power"):
        EigenmodeExcitation(
            port=1,
            mode=1,
            waveform="auto",
            amplitude=1,
            power=1,
        ).build(grid)


def test_hash_multiple_excitations_parse_drive_controls():
    commands = defaultdict(lambda: None)
    commands["#eigenmode_band"] = ["wg 4e9 6e9 21"]
    commands["#eigenmode_port"] = [
        "1 0.01 0.005 0 0.01 0.035 inf + 1 auto",
        "2 0.09 0.005 0 0.09 0.035 inf - 1 auto",
    ]
    commands["#eigenmode_excitation"] = [
        "1 1 auto 1 0 0 n",
        "2 1 auto 0.5 90 2e-12 y",
    ]

    objects = process_multicmds(commands)
    excitations = [obj for obj in objects if isinstance(obj, EigenmodeExcitation)]

    assert len(excitations) == 2
    assert excitations[1].kwargs == {
        "port": 2,
        "mode": 1,
        "waveform": "auto",
        "amplitude": 0.5,
        "phase_deg": 90.0,
        "delay_s": 2e-12,
        "plot_waveform": True,
    }


def test_hash_ports_require_one_band_and_excitation():
    commands = defaultdict(lambda: None)
    commands["#eigenmode_port"] = ["1 0 0 0 0 1 1 + 1 auto"]

    with pytest.raises(ValueError, match="exactly one #eigenmode_band"):
        process_multicmds(commands)


def test_grid_rejects_port_definitions_without_excitation(monkeypatch):
    monkeypatch.setattr(config, 'sim_config', SimpleNamespace(geometry_only=False))
    grid = FDTDGrid()
    grid.eigenmodeband = object()
    grid.eigenmodeportdefs[1] = object()

    with pytest.raises(ValueError, match="at least one EigenmodeExcitation"):
        grid._eigenmode_port_grid_init()

@pytest.mark.parametrize('geometry_only', (False, True))
def test_hash_undriven_ports_require_geometry_inspection(monkeypatch, geometry_only):
    monkeypatch.setattr(config, 'sim_config', SimpleNamespace(geometry_only=geometry_only))
    commands = defaultdict(lambda: None)
    commands['#eigenmode_band'] = ['inspection 40e9 42e9 5']
    commands['#eigenmode_port'] = ['1 0 0 0 0 1 1 + 16 auto']
    if geometry_only:
        objects = process_multicmds(commands)
        assert any(isinstance(obj, EigenmodePort) for obj in objects)
        assert not any(isinstance(obj, EigenmodeExcitation) for obj in objects)
    else:
        with pytest.raises(ValueError, match='at least one #eigenmode_excitation'):
            process_multicmds(commands)
