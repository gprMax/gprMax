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

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from gprMax.toolboxes.Plotting.plot_Ascan import fft_plot_range
from gprMax.toolboxes.Plotting.plot_Ascan import main as plot_ascan_main
from gprMax.toolboxes.Plotting.plot_Ascan import mpl_plot
from gprMax.toolboxes.Plotting.plot_Bscan import gather_receiver_outputs
from gprMax.toolboxes.Plotting.plot_source_wave import check_timewindow
from gprMax.toolboxes.Plotting.plot_source_wave import mpl_plot as plot_source_wave
from gprMax.user_objects.cmds_singleuse import TimeWindow
from gprMax.utilities.utilities import handle_plot_output
from gprMax.waveforms import Waveform


def _plotted_source_wave(tmp_path, monkeypatch, wave_type, freq, dt, iterations, fft=False):
    monkeypatch.chdir(tmp_path)
    w = Waveform()
    w.type = wave_type
    w.amp = 1
    w.freq = freq
    plt.close("all")
    pyplot = plot_source_wave(w, (iterations - 1) * dt, dt, iterations, fft=fft, show=False)
    fig = pyplot.gcf()
    lines = [(ax.lines[-1].get_xdata(), ax.lines[-1].get_ydata()) for ax in fig.axes]
    pyplot.close(fig)
    return lines


def test_bscan_gather_does_not_duplicate_first_receiver(tmp_path):
    filename = tmp_path / "receivers.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 2
        output.attrs["dt"] = 1e-10
        output.create_dataset("rxs/rx1/Ez", data=[1, 2, 3])
        output.create_dataset("rxs/rx2/Ez", data=[4, 5, 6])

    gathered, dt = gather_receiver_outputs(filename, "Ez")

    np.testing.assert_array_equal(gathered, [[1, 4], [2, 5], [3, 6]])
    assert dt == 1e-10


@pytest.mark.parametrize("timewindow, dt", [("6e-9", 1.926e-12), ("3e-9", 1.1e-12)])
def test_plot_source_wave_time_window_matches_solver(timewindow, dt):
    model = SimpleNamespace(dt=dt)
    TimeWindow(time=float(timewindow)).build(model)

    _, iterations = check_timewindow(timewindow, dt)

    assert iterations == model.iterations
    assert (iterations - 1) * dt >= float(timewindow)


def test_plot_source_wave_impulse_has_single_nonzero_sample(tmp_path, monkeypatch):
    dt = 1e-12
    [(time, waveform)] = _plotted_source_wave(tmp_path, monkeypatch, "impulse", 1e9, dt, 234)

    assert np.count_nonzero(waveform) == 1
    assert waveform[0] == 1
    np.testing.assert_array_equal(time, np.arange(234, dtype=float) * dt)


@pytest.mark.parametrize("samples", [9, 10])
@pytest.mark.parametrize("freq", [1, 1e9, 1e12])
def test_plot_source_wave_fft_fallback_plots_all_nonnegative_bins(
    tmp_path, monkeypatch, samples, freq
):
    dt = 1e-12
    _, (freqs, _) = _plotted_source_wave(
        tmp_path, monkeypatch, "impulse", freq, dt, samples, fft=True
    )

    allfreqs = np.fft.fftfreq(samples, dt)
    np.testing.assert_array_equal(freqs, allfreqs[allfreqs >= 0])


def test_plot_source_wave_impulse_fft_independent_of_placeholder_frequency(tmp_path, monkeypatch):
    dt = 1e-12
    samples = 100
    _, (freqs_1, _) = _plotted_source_wave(
        tmp_path, monkeypatch, "impulse", 1, dt, samples, fft=True
    )
    _, (freqs_1e9, _) = _plotted_source_wave(
        tmp_path, monkeypatch, "impulse", 1e9, dt, samples, fft=True
    )

    allfreqs = np.fft.fftfreq(samples, dt)
    np.testing.assert_array_equal(freqs_1, allfreqs[allfreqs >= 0])
    np.testing.assert_array_equal(freqs_1, freqs_1e9)


@pytest.mark.parametrize("samples, stop", [(8, 4), (9, 5), (1, 1)])
def test_fft_plot_range_handles_zero_signal(samples, stop):
    freqs = np.fft.fftfreq(samples, 1e-10)
    power = np.full(samples, -np.inf)

    assert fft_plot_range(freqs, power) == np.s_[0:stop]


@pytest.mark.parametrize("samples", [9, 10])
def test_plot_ascan_fft_of_zero_trace_plots_all_nonnegative_bins(tmp_path, samples):
    dt = 1e-10
    filename = tmp_path / "zero.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 1
        output.attrs["dt"] = dt
        output.attrs["Title"] = "Test"
        rx = output.create_group("rxs/rx1")
        rx.attrs["Name"] = "rx1"
        rx.create_dataset("Ex", data=np.zeros(samples))

    plt.close("all")
    pyplot = mpl_plot(filename, ["Ex"], fft=True, show=False)
    freqs = pyplot.gcf().axes[1].lines[-1].get_xdata()
    pyplot.close("all")

    allfreqs = np.fft.fftfreq(samples, dt)
    np.testing.assert_array_equal(freqs, allfreqs[allfreqs >= 0])


@pytest.mark.parametrize("samples", [9, 10])
def test_plot_ascan_fft_of_impulse_plots_all_nonnegative_bins(tmp_path, samples):
    dt = 1e-10
    filename = tmp_path / "impulse.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 1
        output.attrs["dt"] = dt
        output.attrs["Title"] = "Test"
        rx = output.create_group("rxs/rx1")
        rx.attrs["Name"] = "rx1"
        data = np.zeros(samples)
        data[0] = 1.0
        rx.create_dataset("Ex", data=data)

    plt.close("all")
    pyplot = mpl_plot(filename, ["Ex"], fft=True, show=False)
    freqs = pyplot.gcf().axes[1].lines[-1].get_xdata()
    pyplot.close("all")

    allfreqs = np.fft.fftfreq(samples, dt)
    np.testing.assert_array_equal(freqs, allfreqs[allfreqs >= 0])


@pytest.mark.parametrize(
    ("outputs", "fft", "axes_count"),
    [(["Ex"], False, 1), (["Ex"], True, 2), (["Ex", "Ey"], False, 6)],
)
def test_plot_ascan_keeps_same_named_receivers_in_separate_figures(
    tmp_path, outputs, fft, axes_count
):
    def make_output(stem, peak):
        filename = tmp_path / (stem + ".h5")
        with h5py.File(filename, "w") as output:
            output.attrs["nrx"] = 1
            output.attrs["dt"] = 1e-10
            rx = output.create_group("rxs/rx1")
            rx.attrs["Name"] = "same receiver"
            for component in ("Ex", "Ey"):
                rx.create_dataset(component, data=[0.0, peak, 0.0, -peak])
        return filename

    first = make_output("first", 1.0)
    second = make_output("second", 2.0)
    plt.close("all")
    try:
        first_fig = mpl_plot(first, outputs, fft=fft, show=False).gcf()
        second_fig = mpl_plot(second, outputs, fft=fft, show=False).gcf()

        assert first_fig is not second_fig
        assert len(first_fig.axes) == len(second_fig.axes) == axes_count
        assert first_fig.get_label() == second_fig.get_label() == "/rxs/rx1/ - same receiver"
        np.testing.assert_array_equal(first_fig.axes[0].lines[0].get_ydata(), [0, 1, 0, -1])
        np.testing.assert_array_equal(second_fig.axes[0].lines[0].get_ydata(), [0, 2, 0, -2])
        for stem in ("first", "second"):
            png = tmp_path / f"{stem}_rxs_rx1.png"
            assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        plt.close("all")


def test_plot_ascan_single_output_missing_reports_correct_receiver(tmp_path):
    filename = tmp_path / "receivers.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 2
        output.attrs["dt"] = 1e-10
        output.attrs["Title"] = "Test"
        rx1 = output.create_group("rxs/rx1")
        rx1.attrs["Name"] = "rx1"
        rx1.create_dataset("Ez", data=[1, 2, 3])
        rx2 = output.create_group("rxs/rx2")
        rx2.attrs["Name"] = "rx2"
        rx2.create_dataset("Ey", data=[4, 5, 6])

    with pytest.raises(ValueError, match=r"available output for receiver 2 is Ey"):
        mpl_plot(filename, ["Ez"], show=False)


def test_plot_bscan_gather_filename(tmp_path):
    root = Path(__file__).resolve().parents[2]
    filename = tmp_path / "receivers.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 2
        output.attrs["dt"] = 1e-10
        output.create_dataset("rxs/rx1/Ez", data=np.array([[1.0, 2.0], [3.0, 4.0]]))
        output.create_dataset("rxs/rx2/Ez", data=np.array([[5.0, 6.0], [7.0, 8.0]]))

    env = dict(
        os.environ,
        PYTHONPATH=str(root),
        MPLCONFIGDIR=str(tmp_path / "mpl"),
        MPLBACKEND="Agg",
    )
    subprocess.run(
        [sys.executable, "-m", "gprMax.toolboxes.Plotting.plot_Bscan", str(filename), "Ez"],
        check=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    rx2_file = tmp_path / "receivers_rx2.png"
    assert rx2_file.exists()
    rx2_content = rx2_file.read_bytes()

    subprocess.run(
        [
            sys.executable,
            "-m",
            "gprMax.toolboxes.Plotting.plot_Bscan",
            str(filename),
            "Ez",
            "-gather",
        ],
        check=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    gathered_file = tmp_path / "receivers_gathered.png"
    assert gathered_file.exists()
    assert rx2_file.read_bytes() == rx2_content


def test_plot_ascan_unnamed_receiver_and_byte_name(tmp_path):
    filename = tmp_path / "unnamed.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 2
        output.attrs["dt"] = 1e-10
        rx1 = output.create_group("rxs/rx1")
        rx1.create_dataset("Ez", data=[1.0, 2.0, 3.0])
        rx1.create_dataset("Ex", data=[4.0, 5.0, 6.0])
        rx2 = output.create_group("rxs/rx2")
        rx2.attrs["Name"] = b"named_rx"
        rx2.create_dataset("Ez", data=[7.0, 8.0, 9.0])
        rx2.create_dataset("Ex", data=[10.0, 11.0, 12.0])

    plt.close("all")
    pyplot = mpl_plot(filename, ["Ez"], show=False)
    assert len(pyplot.get_fignums()) == 2
    pyplot.close("all")

    pyplot = mpl_plot(filename, ["Ez"], fft=True, show=False)
    assert len(pyplot.get_fignums()) == 2
    pyplot.close("all")

    pyplot = mpl_plot(filename, ["Ex", "Ez"], show=False)
    assert len(pyplot.get_fignums()) == 2
    pyplot.close("all")


def test_missing_nrx_attribute_raises_value_error(tmp_path):
    filename = tmp_path / "no_nrx.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["dt"] = 1e-10

    with pytest.raises(ValueError, match="No receivers found"):
        mpl_plot(filename, ["Ez"], show=False)

    with pytest.raises(ValueError, match="No receivers found"):
        gather_receiver_outputs(filename, "Ez")


def test_gather_receiver_outputs_empty_receivers_raises_value_error(tmp_path):
    filename = tmp_path / "empty_rxs.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 1
        output.attrs["dt"] = 1e-10

    with pytest.raises(ValueError, match="No receivers found"):
        gather_receiver_outputs(filename, "Ez")


def test_plot_ascan_missing_rxs_group_raises_value_error(tmp_path):
    filename = tmp_path / "missing_rxs.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 1
        output.attrs["dt"] = 1e-10

    with pytest.raises(ValueError, match="No receivers found"):
        mpl_plot(filename, ["Ez"], show=False)


def test_plot_ascan_empty_rxs_group_raises_value_error(tmp_path):
    filename = tmp_path / "empty_rxs_group.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 1
        output.attrs["dt"] = 1e-10
        output.create_group("rxs")

    with pytest.raises(ValueError, match="No receivers found"):
        mpl_plot(filename, ["Ez"], show=False)


def test_plot_ascan_all_unrecorded_receivers_raises_value_error(tmp_path):
    filename = tmp_path / "unrecorded_rxs.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 1
        output.attrs["dt"] = 1e-10
        rx1 = output.create_group("rxs/rx1")
        rx1.attrs["Recorded"] = False

    with pytest.raises(ValueError, match="No recorded receivers found"):
        mpl_plot(filename, ["Ez"], show=False)


def test_plot_bscan_trace_group_rx_prefix(tmp_path):
    from gprMax.toolboxes.Plotting.plot_Bscan import mpl_plot as bscan_plot

    filename = tmp_path / "bscan_rx.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 1
        output.attrs["dt"] = 1e-10
        rx1 = output.create_group("rxs/rx1")
        rx1.create_dataset("Ez", data=np.array([[1.0, 2.0], [3.0, 4.0]]))

    plt.close("all")
    pyplot = bscan_plot(
        filename,
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        1e-10,
        1,
        "Ez",
        trace_group="rx1",
        show=False,
    )
    assert len(pyplot.get_fignums()) == 1
    pyplot.close("all")


def _write_bscan_h5(filename):
    with h5py.File(filename, "w") as output:
        output.attrs["Iterations"] = 2
        output.attrs["nrx"] = 1
        output.attrs["dt"] = 1e-10
        rx1 = output.create_group("rxs/rx1")
        rx1.attrs["Name"] = "surface"
        field = rx1.create_dataset("Ez", data=np.array([[1.0, 2.0], [3.0, 4.0]]))
        field.attrs["SampleInterval"] = 1e-10
        field.attrs["TimeSampleOffset"] = 0.0
        field.attrs["Quantity"] = "Ez"


def test_plot_bscan_main_accepts_argv_and_saves_to_output_dir(tmp_path):
    from gprMax.toolboxes.Plotting.plot_Bscan import main as bscan_main

    filename = tmp_path / "bscan_cli.h5"
    _write_bscan_h5(filename)
    out_dir = tmp_path / "plots"

    plt.close("all")
    pyplot = bscan_main([str(filename), "Ez", "-o", str(out_dir)])
    pyplot.close("all")

    assert (out_dir / "bscan_cli_rx1.png").exists()
    assert not (tmp_path / "bscan_cli_rx1.png").exists()


@pytest.mark.parametrize("flag", ["--output-dir", "--output"])
def test_plot_bscan_main_long_flags_accepted(tmp_path, flag):
    from gprMax.toolboxes.Plotting.plot_Bscan import main as bscan_main

    filename = tmp_path / "bscan_long.h5"
    _write_bscan_h5(filename)
    out_dir = tmp_path / "custom_out"

    plt.close("all")
    pyplot = bscan_main([str(filename), "Ez", "-gather", flag, str(out_dir)])
    pyplot.close("all")

    assert (out_dir / "bscan_long_gathered.png").exists()


def test_plot_bscan_main_nested_directory_creation(tmp_path):
    from gprMax.toolboxes.Plotting.plot_Bscan import main as bscan_main

    filename = tmp_path / "bscan_nested.h5"
    _write_bscan_h5(filename)
    out_dir = tmp_path / "nested" / "deep" / "plots"

    plt.close("all")
    pyplot = bscan_main([str(filename), "Ez", "-o", str(out_dir)])
    pyplot.close("all")

    assert (out_dir / "bscan_nested_rx1.png").exists()


def test_plot_bscan_empty_output_dir_rejected(tmp_path):
    from gprMax.toolboxes.Plotting.plot_Bscan import main as bscan_main

    filename = tmp_path / "bscan_empty_dir.h5"
    _write_bscan_h5(filename)

    with pytest.raises(ValueError, match="Output directory cannot be empty"):
        bscan_main([str(filename), "Ez", "-o", ""])


def test_plot_bscan_default_saves_next_to_file_when_save_flag(tmp_path):
    from gprMax.toolboxes.Plotting.plot_Bscan import main as bscan_main

    filename = tmp_path / "bscan_default.h5"
    _write_bscan_h5(filename)

    plt.close("all")
    pyplot = bscan_main([str(filename), "Ez", "-save"])
    pyplot.close("all")

    assert (tmp_path / "bscan_default_rx1.png").exists()


@pytest.mark.parametrize("ext", [".h5", ".out"])
def test_plot_bscan_main_preserves_dotted_filenames(tmp_path, ext):
    from gprMax.toolboxes.Plotting.plot_Bscan import main as bscan_main

    file_v1 = tmp_path / f"model.v1{ext}"
    file_v2 = tmp_path / f"model.v2{ext}"
    _write_bscan_h5(file_v1)
    _write_bscan_h5(file_v2)
    out_dir = tmp_path / "plots"

    plt.close("all")
    try:
        bscan_main([str(file_v1), "Ez", "-o", str(out_dir)])
        plt.close("all")
        bscan_main([str(file_v2), "Ez", "-o", str(out_dir)])
    finally:
        plt.close("all")

    assert (out_dir / "model.v1_rx1.png").exists()
    assert (out_dir / "model.v2_rx1.png").exists()
    assert not (out_dir / "model_rx1.png").exists()


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_plot_bscan_output_dir_rejects_input_alias(tmp_path, link_kind):
    from gprMax.toolboxes.Plotting.plot_Bscan import main as bscan_main

    filename = tmp_path / "bscan_alias.h5"
    _write_bscan_h5(filename)
    original_bytes = filename.read_bytes()

    out_dir = tmp_path / "plots"
    out_dir.mkdir()
    alias_png = out_dir / "bscan_alias_rx1.png"
    if link_kind == "symlink":
        alias_png.symlink_to(filename)
    else:
        os.link(filename, alias_png)

    plt.close("all")
    try:
        with pytest.raises(ValueError, match="must not overwrite an input file"):
            bscan_main([str(filename), "Ez", "-o", str(out_dir)])
    finally:
        plt.close("all")

    assert filename.read_bytes() == original_bytes


def _create_ascan_test_file(path):
    with h5py.File(path, "w") as output:
        output.attrs["nrx"] = 2
        output.attrs["dt"] = 1e-10
        rx1 = output.create_group("rxs/rx1")
        rx1.create_dataset("Ez", data=[1.0, 2.0, 3.0])
        rx2 = output.create_group("rxs/rx2")
        rx2.create_dataset("Ez", data=[4.0, 5.0, 6.0])
    return path


def _create_ascan_selection_test_file(path):
    with h5py.File(path, "w") as output:
        output.attrs["nrx"] = 2
        output.attrs["dt"] = 1e-10
        rx1 = output.create_group("rxs/rx1")
        rx1.attrs["Name"] = "surface"
        rx1.attrs["StudyID"] = "rx-surface"
        rx1.create_dataset("Ez", data=[1.0, 2.0, 3.0])
        rx2 = output.create_group("rxs/rx2")
        rx2.attrs["Name"] = "buried"
        rx2.attrs["StudyID"] = "rx-buried"
        rx2.create_dataset("Ez", data=[4.0, 5.0, 6.0])
        subgrid = output.create_group("subgrids/fine")
        subgrid.attrs["nrx"] = 1
        subgrid.attrs["ReceiverOrderSchemaVersion"] = 1
        subgrid.attrs["ReceiverOrder"] = "construction"
        subgrid.attrs["ReceiverLayout"] = "fine"
        fine_rx = subgrid.create_group("rxs/rx1")
        fine_rx.attrs["Name"] = "fine"
        fine_rx.attrs["StudyID"] = "rx-fine"
        fine_rx.attrs["BuildIndex"] = 0
        fine_rx.create_dataset("Ez", data=[7.0, 8.0, 9.0])
    return path


def test_plot_ascan_main_accepts_argv_and_saves_to_output_dir(tmp_path):
    input_dir = tmp_path / "models"
    input_dir.mkdir()
    ascan_file = _create_ascan_test_file(input_dir / "sim.h5")
    output_dir = tmp_path / "plots"

    try:
        plot_ascan_main([str(ascan_file), "--outputs", "Ez", "-o", str(output_dir)])
    finally:
        plt.close("all")

    assert (output_dir / "sim_rxs_rx1.png").exists()
    assert (output_dir / "sim_rxs_rx2.png").exists()
    assert not list(input_dir.glob("*.png"))


def test_plot_ascan_main_long_flags_accepted(tmp_path):
    ascan_file = _create_ascan_test_file(tmp_path / "sim.h5")
    output_dir = tmp_path / "plots_long"

    try:
        plot_ascan_main([str(ascan_file), "--outputs", "Ez", "--output-dir", str(output_dir)])
    finally:
        plt.close("all")

    assert (output_dir / "sim_rxs_rx1.png").exists()
    assert (output_dir / "sim_rxs_rx2.png").exists()


def test_plot_ascan_main_nested_directory_creation(tmp_path):
    ascan_file = _create_ascan_test_file(tmp_path / "sim.h5")
    nested_dir = tmp_path / "deep" / "nested" / "plots"

    try:
        plot_ascan_main([str(ascan_file), "--outputs", "Ez", "--output", str(nested_dir)])
    finally:
        plt.close("all")

    assert (nested_dir / "sim_rxs_rx1.png").exists()
    assert (nested_dir / "sim_rxs_rx2.png").exists()


def test_plot_ascan_empty_output_dir_rejected(tmp_path):
    ascan_file = _create_ascan_test_file(tmp_path / "sim.h5")
    with pytest.raises(ValueError, match="Output directory cannot be empty"):
        plot_ascan_main([str(ascan_file), "--outputs", "Ez", "-o", ""])

    with pytest.raises(ValueError, match="Output directory cannot be empty"):
        plot_ascan_main([str(ascan_file), "--outputs", "Ez", "--output-dir", "   "])

    with pytest.raises(ValueError, match="Output directory cannot be empty"):
        mpl_plot(ascan_file, ["Ez"], show=False, output_dir="")


def test_plot_ascan_default_saves_next_to_file_when_save_flag(tmp_path):
    ascan_file = _create_ascan_test_file(tmp_path / "sim.h5")
    try:
        plot_ascan_main([str(ascan_file), "--outputs", "Ez", "-save"])
    finally:
        plt.close("all")

    assert (tmp_path / "sim_rxs_rx1.png").exists()
    assert (tmp_path / "sim_rxs_rx2.png").exists()


def test_plot_ascan_receiver_selector_plots_only_selected_receiver(tmp_path):
    filename = _create_ascan_selection_test_file(tmp_path / "sim.h5")

    plt.close("all")
    try:
        pyplot = mpl_plot(filename, ["Ez"], show=False, receivers="name:buried")
        figures = [pyplot.figure(number) for number in pyplot.get_fignums()]
        assert len(figures) == 1
        assert figures[0].get_label() == "/rxs/rx2/ - buried"
        np.testing.assert_array_equal(figures[0].axes[0].lines[0].get_ydata(), [4.0, 5.0, 6.0])
    finally:
        plt.close("all")

    assert (tmp_path / "sim_rxs_rx2.png").exists()
    assert not (tmp_path / "sim_rxs_rx1.png").exists()
    assert not (tmp_path / "sim_subgrids_fine_rxs_rx1.png").exists()


@pytest.mark.parametrize(
    ("selectors", "expected"),
    [
        (["2"], ["/rxs/rx2/ - buried"]),
        (["rx1"], ["/rxs/rx1/ - surface"]),
        (["rxs/rx2"], ["/rxs/rx2/ - buried"]),
        (["name:fine"], ["/subgrids/fine/rxs/rx1/ - fine"]),
        (["subgrids/fine/rxs/rx1"], ["/subgrids/fine/rxs/rx1/ - fine"]),
        (
            ["study:rx-surface", "study:rx-buried"],
            ["/rxs/rx1/ - surface", "/rxs/rx2/ - buried"],
        ),
        (["build:0"], ["/subgrids/fine/rxs/rx1/ - fine"]),
        (["2", "2"], ["/rxs/rx2/ - buried"]),
    ],
)
def test_plot_ascan_receiver_selectors(tmp_path, selectors, expected):
    filename = _create_ascan_selection_test_file(tmp_path / "sim.h5")

    plt.close("all")
    try:
        pyplot = mpl_plot(filename, ["Ez"], show=False, receivers=selectors)
        labels = [pyplot.figure(number).get_label() for number in pyplot.get_fignums()]
    finally:
        plt.close("all")

    assert labels == expected


def test_plot_ascan_receiver_selector_rejects_ambiguous_name(tmp_path):
    filename = tmp_path / "ambiguous.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["nrx"] = 1
        output.attrs["dt"] = 1e-10
        rx = output.create_group("rxs/rx1")
        rx.attrs["Name"] = "shared"
        rx.create_dataset("Ez", data=[1.0, 2.0, 3.0])
        subgrid = output.create_group("subgrids/fine")
        subgrid.attrs["nrx"] = 1
        fine_rx = subgrid.create_group("rxs/rx1")
        fine_rx.attrs["Name"] = "shared"
        fine_rx.create_dataset("Ez", data=[4.0, 5.0, 6.0])

    plt.close("all")
    try:
        with pytest.raises(ValueError, match="has 2 matches"):
            mpl_plot(filename, ["Ez"], show=False, receivers="name:shared")
    finally:
        plt.close("all")
    assert not list(tmp_path.glob("*.png"))


def test_plot_ascan_receiver_selector_reports_missing_receiver(tmp_path):
    filename = _create_ascan_selection_test_file(tmp_path / "sim.h5")

    plt.close("all")
    try:
        with pytest.raises(ValueError, match="Receiver '9' is not present"):
            mpl_plot(filename, ["Ez"], show=False, receivers="9")
    finally:
        plt.close("all")


def test_plot_ascan_main_receiver_options_and_output_dir(tmp_path):
    filename = _create_ascan_selection_test_file(tmp_path / "sim.h5")
    out_dir = tmp_path / "plots"

    plt.close("all")
    try:
        pyplot = plot_ascan_main(
            [
                str(filename),
                "--outputs",
                "Ez",
                "--receiver",
                "2",
                "--receiver",
                "1",
                "--receiver",
                "name:fine",
                "-o",
                str(out_dir),
            ]
        )
        labels = [pyplot.figure(number).get_label() for number in pyplot.get_fignums()]
    finally:
        plt.close("all")

    assert labels == [
        "/rxs/rx2/ - buried",
        "/rxs/rx1/ - surface",
        "/subgrids/fine/rxs/rx1/ - fine",
    ]
    assert (out_dir / "sim_rxs_rx2.png").exists()
    assert (out_dir / "sim_rxs_rx1.png").exists()
    assert (out_dir / "sim_subgrids_fine_rxs_rx1.png").exists()


@pytest.mark.parametrize("ext", [".h5", ".out"])
def test_plot_ascan_main_preserves_dotted_filenames(tmp_path, ext):
    input_dir = tmp_path / "models"
    input_dir.mkdir()
    file_v1 = _create_ascan_test_file(input_dir / f"model.v1{ext}")
    file_v2 = _create_ascan_test_file(input_dir / f"model.v2{ext}")
    output_dir = tmp_path / "plots"

    try:
        plot_ascan_main([str(file_v1), "--outputs", "Ez", "-o", str(output_dir)])
        plt.close("all")
        plot_ascan_main([str(file_v2), "--outputs", "Ez", "-o", str(output_dir)])
    finally:
        plt.close("all")

    assert (output_dir / "model.v1_rxs_rx1.png").exists()
    assert (output_dir / "model.v2_rxs_rx1.png").exists()
    assert not (output_dir / "model_rxs_rx1.png").exists()


@pytest.mark.parametrize("ext", [".h5", ".out"])
def test_plot_ascan_mpl_plot_preserves_dotted_filenames(tmp_path, ext):
    input_dir = tmp_path / "models"
    input_dir.mkdir()
    file_v1 = _create_ascan_test_file(input_dir / f"model.v1{ext}")
    file_v2 = _create_ascan_test_file(input_dir / f"model.v2{ext}")
    output_dir = tmp_path / "plots_api"

    try:
        mpl_plot(file_v1, ["Ez"], show=False, output_dir=output_dir)
        plt.close("all")
        mpl_plot(file_v2, ["Ez"], show=False, output_dir=output_dir)
    finally:
        plt.close("all")

    assert (output_dir / "model.v1_rxs_rx1.png").exists()
    assert (output_dir / "model.v2_rxs_rx1.png").exists()
    assert not (output_dir / "model_rxs_rx1.png").exists()


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_plot_ascan_output_dir_rejects_input_alias(tmp_path, link_kind):
    input_dir = tmp_path / "models"
    input_dir.mkdir()
    ascan_file = _create_ascan_test_file(input_dir / "sim.h5")
    original_bytes = ascan_file.read_bytes()

    output_dir = tmp_path / "plots"
    output_dir.mkdir()
    alias_png = output_dir / "sim_rxs_rx1.png"
    if link_kind == "symlink":
        alias_png.symlink_to(ascan_file)
    else:
        os.link(ascan_file, alias_png)

    plt.close("all")
    try:
        with pytest.raises(ValueError, match="must not overwrite an input file"):
            plot_ascan_main([str(ascan_file), "--outputs", "Ez", "-o", str(output_dir)])
        plt.close("all")
        with pytest.raises(ValueError, match="must not overwrite an input file"):
            mpl_plot(ascan_file, ["Ez"], show=False, output_dir=output_dir)
    finally:
        plt.close("all")

    assert ascan_file.read_bytes() == original_bytes


def test_handle_plot_output_rejects_input_alias(tmp_path):
    fig = plt.figure()
    input_file = tmp_path / "plot.png"
    input_file.write_bytes(b"initial")

    initial_figs = set(plt.get_fignums())
    with pytest.raises(ValueError, match="must not overwrite an input file"):
        handle_plot_output(
            plt, fig, str(input_file), suffix="", show=False, input_filenames=[input_file]
        )
    assert set(plt.get_fignums()) == initial_figs - {fig.number}


def test_handle_plot_output_rejects_destination_aliasing_input_hdf5(tmp_path):
    fig = plt.figure()
    sim_file = tmp_path / "sim.h5"
    sim_file.write_bytes(b"hdf5_data")
    dest_symlink = tmp_path / "sim_rx1.png"
    dest_symlink.symlink_to(sim_file)

    initial_figs = set(plt.get_fignums())
    with pytest.raises(ValueError, match="must not overwrite an input file"):
        handle_plot_output(
            plt, fig, str(sim_file), suffix="_rx1", show=False, input_filenames=[sim_file]
        )
    assert set(plt.get_fignums()) == initial_figs - {fig.number}


def test_handle_plot_output_allows_explicit_png_output(tmp_path):
    fig = plt.figure()
    output_png = tmp_path / "wave.png"
    handle_plot_output(plt, fig, str(output_png), suffix="", show=False)
    assert output_png.is_file()
    assert output_png.stat().st_size > 0

    fig2 = plt.figure()
    handle_plot_output(plt, fig2, str(output_png), suffix="", show=False)
    assert output_png.is_file()
    assert output_png.stat().st_size > 0


def test_plot_source_wave_cli_explicit_png_output_integration(tmp_path):
    from gprMax.toolboxes.Plotting.plot_source_wave import main as plot_source_wave_main

    target = tmp_path / "custom_wave.png"
    plt.close("all")
    try:
        plot_source_wave_main(["gaussian", "1", "1e9", "6e-9", "1.926e-12", "-o", str(target)])
        assert target.is_file()
        assert target.stat().st_size > 0
    finally:
        plt.close("all")


def test_handle_plot_output_creates_parent_directories(tmp_path):
    fig = plt.figure()
    nested_output = tmp_path / "sub" / "folder" / "sim.h5"
    handle_plot_output(plt, fig, str(nested_output), suffix="_rx1", show=False)
    plt.close(fig)

    dest = tmp_path / "sub" / "folder" / "sim_rx1.png"
    assert dest.is_file()
    assert dest.stat().st_size > 0


def test_handle_plot_output_writes_atomically_and_preserves_existing(tmp_path, monkeypatch):
    fig = plt.figure()
    sim_file = tmp_path / "sim.h5"
    dest = tmp_path / "sim_rx1.png"
    sentinel = b"existing_plot_content"
    dest.write_bytes(sentinel)

    def failing_savefig(self, fname, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Figure, "savefig", failing_savefig)
    with pytest.raises(OSError, match="disk full"):
        handle_plot_output(plt, fig, str(sim_file), suffix="_rx1", show=False)
    assert dest.read_bytes() == sentinel
    assert fig.number not in plt.get_fignums()


def test_handle_plot_output_handles_symlink_destination(tmp_path):
    fig = plt.figure()
    sim_file = tmp_path / "sim.h5"
    target = tmp_path / "plot_target.png"
    target.write_bytes(b"stale")
    link = tmp_path / "sim_rx1.png"
    link.symlink_to(target)

    handle_plot_output(plt, fig, str(sim_file), suffix="_rx1", show=False)
    plt.close(fig)

    assert link.is_symlink()
    assert target.read_bytes().startswith(b"\x89PNG")


def test_handle_plot_output_preserves_dotted_filenames(tmp_path):
    fig1 = plt.figure()
    dotted_noext = tmp_path / "model_1.5GHz"
    handle_plot_output(plt, fig1, str(dotted_noext), suffix="_preview", show=False)
    plt.close(fig1)

    assert (tmp_path / "model_1.5GHz_preview.png").is_file()
    assert not (tmp_path / "model_1_preview.png").exists()

    fig2 = plt.figure()
    dotted_h5 = tmp_path / "survey_v1.2.h5"
    handle_plot_output(plt, fig2, str(dotted_h5), suffix="_rx1", show=False)
    plt.close(fig2)

    assert (tmp_path / "survey_v1.2_rx1.png").is_file()

    fig3 = plt.figure()
    dotted_out = tmp_path / "survey.v1.out"
    handle_plot_output(plt, fig3, str(dotted_out), suffix="_rx1", show=False)
    plt.close(fig3)

    assert (tmp_path / "survey.v1_rx1.png").is_file()
    assert not (tmp_path / "survey.v1.out_rx1.png").exists()


@pytest.mark.parametrize(
    ("input_name", "expected_png"),
    [
        ("legacy.out", "legacy_rxs_rx1.png"),
        ("survey.v1.out", "survey.v1_rxs_rx1.png"),
    ],
)
def test_plot_ascan_strips_legacy_out_extension(tmp_path, input_name, expected_png):
    filename = tmp_path / input_name
    with h5py.File(filename, "w") as output:
        output.attrs["gprMax"] = "3.1.7"
        output.attrs["Title"] = "Legacy A-scan"
        output.attrs["Iterations"] = 4
        output.attrs["dt"] = 1e-10
        output.attrs["nrx"] = 1
        rx1 = output.create_group("rxs/rx1")
        rx1.create_dataset("Ez", data=[0.0, 1.0, -0.5, 0.25])

    plt.close("all")
    try:
        mpl_plot(str(filename), ["Ez"], show=False)
    finally:
        plt.close("all")

    assert (tmp_path / expected_png).is_file()
    assert not (tmp_path / f"{input_name}_rxs_rx1.png").exists()
