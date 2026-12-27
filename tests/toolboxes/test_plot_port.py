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

from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pytest
from matplotlib.figure import Figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gprMax.toolboxes.Plotting.plot_port import (
    discover_port_outputs,
    main,
    plot_port_parameters,
    plot_port_signals,
    plot_port_validity,
    read_port_output,
    read_port_params,
    save_port_figures,
    select_port_paths,
)


def _primary_output(group, *, source_type="VoltageSource", offset=0):
    frequency = np.array([0, 0.5e9, 1e9, 1.5e9, 2e9])
    s11 = np.array([0.8, 0.4, 0.1 + 0.05j, 0.3, 0.6], dtype=np.complex128) + offset
    zin = 50 * (1 + s11) / (1 - s11)
    group.attrs["SourceType"] = source_type
    group.attrs["ReferenceImpedance"] = 50.0
    group.attrs["PortMode"] = "test"
    group.attrs["TailRelativeLevelDB"] = -55.0
    group.create_dataset("frequency", data=frequency)
    group.create_dataset("S11", data=s11)
    group.create_dataset("Zin", data=zin)
    group.create_dataset("Yin", data=1 / zin)
    group.create_dataset("valid_S11", data=[0, 1, 1, 1, 0])
    group.create_dataset("valid_Zin", data=[0, 1, 1, 1, 0])
    group.create_dataset("valid_Yin", data=[0, 1, 1, 1, 0])
    group.create_dataset("source_valid", data=[0, 1, 1, 1, 0])
    group.create_dataset("mesh_valid", data=[1, 1, 1, 1, 0])
    group.create_dataset("incident_relative_dB", data=[-100, -12, 0, -15, -45])
    group.create_dataset("cells_per_minimum_wavelength", data=[100, 40, 20, 13, 10])
    group.attrs["IncidentFloorDB"] = -40.0
    group.attrs["MinimumWavelengthCells"] = 10.0
    return frequency


def _write_voltage_port(output, path="ports/feed", offset=0):
    group = output.require_group(path)
    frequency = _primary_output(group, offset=offset)
    time = np.arange(8) * 1e-10
    group.create_dataset("time", data=time)
    group.create_dataset("Vgenerator", data=np.sin(np.arange(8)))
    group.create_dataset("Vtotal", data=0.8 * np.sin(np.arange(8)))
    group.create_dataset("Vincident_spectrum", data=np.ones(frequency.size, dtype=complex))
    group.create_dataset("Vtotal_spectrum", data=np.full(frequency.size, 0.8 + 0j))


def _write_network_port(output):
    group = output.require_group("ports/network")
    frequency = _primary_output(group, source_type="RationalNetworkTerminal")
    time = np.arange(8) * 1e-10
    group.create_dataset("time", data=time)
    group.create_dataset("Vgenerator", data=np.sin(np.arange(8)))
    group.create_dataset("Vtotal", data=0.7 * np.sin(np.arange(8)))
    group.create_dataset("Inetwork", data=0.01 * np.cos(np.arange(8)))
    group.create_dataset("Vgenerator_spectrum", data=np.ones(frequency.size, dtype=complex))
    group.create_dataset("Inetwork_spectrum", data=np.full(frequency.size, 0.01 + 0j))


def _write_transmission_line(output):
    group = output.require_group("tls/tl1")
    frequency = _primary_output(group, source_type="TransmissionLine")
    time = np.arange(8) * 1e-10
    group.create_dataset("time_voltage", data=time)
    group.create_dataset("time_current", data=time - 0.5e-10)
    for name, scale in (("Vinc", 1), ("Vtotal", 0.8), ("Iinc", 0.02), ("Itotal", 0.018)):
        group.create_dataset(name, data=scale * np.sin(np.arange(8)))
    group.create_dataset("Vincident_spectrum", data=np.ones(frequency.size, dtype=complex))
    group.create_dataset("Iincident_spectrum", data=np.full(frequency.size, 0.02 + 0j))
    group.create_dataset("Vreflected_current_spectrum", data=group["S11"][...])
    group.create_dataset("S11_current", data=group["S11"][...] * (1 + 1e-4j))
    group.create_dataset("Zin_current", data=group["Zin"][...] * (1 + 1e-4j))
    group.create_dataset("valid_S11_current", data=[0, 1, 1, 1, 0])
    group.create_dataset("valid_Zin_current", data=[0, 1, 1, 1, 0])
    group.create_dataset("line_propagation_valid", data=[1, 1, 1, 1, 0])


def _write_frill(output):
    group = output.require_group("frills/frill1")
    frequency = _primary_output(group, source_type="MagneticFrillSource")
    time = np.arange(8) * 1e-10
    group.create_dataset("time", data=time)
    group.create_dataset("Vinc", data=np.sin(np.arange(8)))
    group.create_dataset("Vtotal", data=0.6 * np.sin(np.arange(8)))
    group.create_dataset("Itot", data=0.012 * np.cos(np.arange(8)))
    group.create_dataset("Vincident_spectrum", data=np.ones(frequency.size, dtype=complex))
    group.create_dataset("Itotal_spectrum", data=np.full(frequency.size, 0.012 + 0j))


@pytest.fixture
def port_file(tmp_path):
    filename = tmp_path / "ports.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["dt"] = 1e-10
        _write_voltage_port(output)
        _write_network_port(output)
        _write_transmission_line(output)
        _write_frill(output)
        _write_voltage_port(output, "subgrids/fine/ports/subgrid_feed", offset=0.05)
    return filename


def test_discovery_and_repeated_selection_cover_every_current_port_location(port_file):
    available = discover_port_outputs(port_file)

    assert available == (
        "frills/frill1",
        "ports/feed",
        "ports/network",
        "subgrids/fine/ports/subgrid_feed",
        "tls/tl1",
    )
    assert select_port_paths(available, ("feed", "tls/tl1"), port_file) == (
        "ports/feed",
        "tls/tl1",
    )


def test_reader_uses_stored_primary_values_and_validity(port_file):
    port = read_port_output(port_file, "feed")

    assert port.path == "ports/feed"
    assert port.source_type == "VoltageSource"
    assert port.metadata["ReferenceImpedance"] == 50
    np.testing.assert_array_equal(port.primary_s11.valid, [False, True, True, True, False])
    assert [trace.name for trace in port.time_traces] == ["Vgenerator", "Vtotal"]
    assert [trace.name for trace in port.spectral_traces] == [
        "Vincident_spectrum",
        "Vtotal_spectrum",
    ]
    assert set(port.diagnostics) == {
        "incident_relative_dB",
        "cells_per_minimum_wavelength",
    }


def test_network_current_and_generator_spectrum_are_available(port_file):
    port = read_port_output(port_file, "network")

    assert "Inetwork" in [trace.name for trace in port.time_traces]
    assert "Vgenerator_spectrum" in [trace.name for trace in port.spectral_traces]
    assert "Inetwork_spectrum" in [trace.name for trace in port.spectral_traces]


def test_retired_reader_returns_a_safe_compatibility_view(port_file):
    result = read_port_params(port_file, "feed")

    np.testing.assert_array_equal(
        result["s11"], read_port_output(port_file, "feed").primary_s11.values
    )
    assert [trace["name"] for trace in result["time_traces"]["voltage"]] == [
        "Vgenerator",
        "Vtotal",
    ]
    assert result["time_traces"]["current"] == []


def test_transmission_line_diagnostics_are_preserved(port_file):
    port = read_port_output(port_file, "tl1")

    assert [trace.name for trace in port.s_parameters] == ["S11", "S11_current"]
    assert [trace.name for trace in port.impedances] == ["Zin", "Zin_current"]
    assert "line_propagation_valid" in port.validity_masks
    assert {trace.quantity for trace in port.time_traces} == {"voltage", "current"}
    assert "Vreflected_current_spectrum" in [trace.name for trace in port.spectral_traces]


def test_native_transmission_line_extra_endpoint_can_be_plotted(port_file):
    with h5py.File(port_file, "a") as output:
        group = output["tls/tl1"]
        for name in ("Vinc", "Vtotal", "Iinc", "Itotal"):
            values = group[name][...]
            del group[name]
            group[name] = np.append(values, np.nan)  # nonphysical allocation endpoint
    port = read_port_output(port_file, "tl1")
    assert len(port.time_traces) == 4
    for trace in port.time_traces:
        assert len(trace.values) == len(trace.time) == 8
        assert np.isfinite(trace.values).all()
    figure = plot_port_signals(port)
    plt.close(figure)


def test_frill_voltage_and_current_histories_are_adaptive(port_file):
    port = read_port_output(port_file, "frill1")

    assert [trace.name for trace in port.time_traces] == ["Vinc", "Vtotal", "Itot"]
    assert {trace.quantity for trace in port.time_traces} == {"voltage", "current"}


@pytest.mark.parametrize("show_invalid", [False, True])
def test_port_parameters_do_not_join_disconnected_frequency_bands(port_file, show_invalid):
    with h5py.File(port_file, "a") as output:
        output["ports/feed/valid_S11"][:] = [0, 1, 0, 1, 0]
    port = read_port_output(port_file, "feed")
    figure = plot_port_parameters(port, show_invalid=show_invalid)
    try:
        s11 = port.primary_s11
        magnitude = 20 * np.log10(np.abs(s11.values))
        phase = np.angle(s11.values, deg=True)
        for axis, values in zip(figure.axes[:2], (magnitude, phase), strict=True):
            valid = next(line for line in axis.lines if line.get_label() == s11.label)
            np.testing.assert_allclose(valid.get_xdata(), [0.5, 1, 1.5, 2])
            np.testing.assert_allclose(valid.get_ydata(), [values[1], np.nan, values[3], np.nan])
            assert valid.get_marker() == "."
            np.testing.assert_array_equal(valid.get_markevery(), [0, 2])
            dotted = [line for line in axis.lines if line.get_linestyle() == ":"]
            assert len(dotted) == int(show_invalid)
            if show_invalid:
                np.testing.assert_allclose(
                    dotted[0].get_ydata(), [np.nan, values[2], np.nan, values[4]]
                )
                np.testing.assert_array_equal(dotted[0].get_markevery(), [1, 3])
        # Zin has its own mask and stays continuous through 1 GHz.
        zin = port.impedances[0]
        resistance = next(line for line in figure.axes[2].lines if line.get_label() == zin.label)
        np.testing.assert_allclose(resistance.get_ydata()[:3], zin.values.real[1:4])
    finally:
        plt.close(figure)


def test_plots_save_with_port_specific_names_and_supported_formats(port_file, tmp_path):
    first = read_port_output(port_file, "feed")
    second = read_port_output(port_file, "tl1")
    first_figures = (
        plot_port_parameters(first),
        plot_port_signals(first),
        plot_port_validity(first),
    )
    second_figure = plot_port_parameters(second, show_invalid=True)

    first_paths = save_port_figures(
        port_file,
        first,
        output_dir=tmp_path,
        image_format="svg",
        parameters=first_figures[0],
        signals=first_figures[1],
        validity=first_figures[2],
    )
    second_paths = save_port_figures(
        port_file,
        second,
        output_dir=tmp_path,
        parameters=second_figure,
    )

    assert [path.name for path in first_paths] == [
        "ports_ports_feed_parameters.svg",
        "ports_ports_feed_signals.svg",
        "ports_ports_feed_validity.svg",
    ]
    assert second_paths[0].name == "ports_tls_tl1_parameters.png"
    assert all(path.is_file() and path.stat().st_size > 0 for path in first_paths + second_paths)
    for figure in (*first_figures, second_figure):
        plt.close(figure)


def test_cli_saves_all_ports_by_default(port_file, tmp_path):
    assert (
        main(
            [
                str(port_file),
                "--parameters-only",
                "--save",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )

    assert len(list(tmp_path.glob("*_parameters.png"))) == 5


def test_reader_rejects_wrong_frequency_shape(tmp_path):
    filename = Path(tmp_path) / "malformed.h5"
    with h5py.File(filename, "w") as output:
        group = output.require_group("ports/feed")
        group.create_dataset("frequency", data=[0, 1])
        group.create_dataset("S11", data=[1])

    with pytest.raises(ValueError, match="must be a one-dimensional array with 2 values"):
        read_port_output(filename)


def test_save_port_figures_rejects_input_alias(port_file, tmp_path):
    port = read_port_output(port_file, "feed")
    figure = plot_port_parameters(port)
    stem = f"{port_file.stem}_ports_feed"
    alias = tmp_path / f"{stem}_parameters.png"
    alias.symlink_to(port_file)

    initial_figs = set(plt.get_fignums())
    with pytest.raises(ValueError, match="must not overwrite an input file"):
        save_port_figures(
            port_file,
            port,
            output_dir=tmp_path,
            parameters=figure,
        )
    assert set(plt.get_fignums()) == initial_figs - {figure.number}


def test_save_port_figures_preserves_destination_on_failure(port_file, tmp_path, monkeypatch):
    port = read_port_output(port_file, "feed")
    figure = plot_port_parameters(port)

    paths = save_port_figures(
        port_file,
        port,
        output_dir=tmp_path,
        parameters=figure,
    )
    plt.close(figure)
    dest = paths[0]
    sentinel = b"existing_port_plot"
    dest.write_bytes(sentinel)

    new_figure = plot_port_parameters(port)

    def failing_savefig(self, fname, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Figure, "savefig", failing_savefig)
    with pytest.raises(OSError, match="disk full"):
        save_port_figures(
            port_file,
            port,
            output_dir=tmp_path,
            parameters=new_figure,
        )
    assert dest.read_bytes() == sentinel
    assert new_figure.number not in plt.get_fignums()


def test_save_port_figures_handles_symlink_destination(port_file, tmp_path):
    port = read_port_output(port_file, "feed")
    figure = plot_port_parameters(port)

    stem = f"{port_file.stem}_ports_feed"
    target = tmp_path / "plot_target.png"
    target.write_bytes(b"stale")
    link = tmp_path / f"{stem}_parameters.png"
    link.symlink_to(target)

    paths = save_port_figures(
        port_file,
        port,
        output_dir=tmp_path,
        parameters=figure,
    )
    plt.close(figure)

    assert link.is_symlink()
    assert target.read_bytes().startswith(b"\x89PNG")


def test_plot_port_cli_closes_figures_on_error(port_file, tmp_path, monkeypatch):
    def failing_savefig(self, fname, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Figure, "savefig", failing_savefig)
    initial_figs = set(plt.get_fignums())
    with pytest.raises(OSError, match="disk full"):
        main([str(port_file), "--parameters-only", "--save", "--output-dir", str(tmp_path)])
    assert set(plt.get_fignums()) == initial_figs


def test_plot_port_cli_closes_parameters_figure_if_signals_plot_fails(port_file, monkeypatch):
    import gprMax.toolboxes.Plotting.plot_port as plot_port_mod

    def failing_signals(*args, **kwargs):
        raise RuntimeError("signals plot failed")

    monkeypatch.setattr(plot_port_mod, "plot_port_signals", failing_signals)
    initial_figs = set(plt.get_fignums())
    with pytest.raises(RuntimeError, match="signals plot failed"):
        main([str(port_file), "-save"])
    assert set(plt.get_fignums()) == initial_figs
