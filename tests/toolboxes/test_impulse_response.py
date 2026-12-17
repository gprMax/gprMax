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

import bz2
import gzip
import lzma
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from numpy.testing import assert_allclose, assert_array_equal

from gprMax.toolboxes.ImpulseResponse import (
    BUILTIN_WAVEFORM_TYPES,
    SourceSampling,
    TargetWaveform,
    find_single_impulse,
    load_csv_waveforms,
    load_source_sampling,
    sample_builtin_waveform,
    synthesise_output,
    synthesise_receiver,
    waveform_energy_above,
    write_synthesised_output,
)
from gprMax.toolboxes.ImpulseResponse.plotting import plot_synthesis_results
from gprMax.toolboxes.SFCW.processing import SampledSignal, load_receiver, load_source
from gprMax.waveforms import Waveform as GprMaxWaveform


def _source(samples, dt=1e-10, time_offset=0.5e-10, evaluation_offset=None):
    signal = SampledSignal(
        path="/srcs/src1",
        samples=np.asarray(samples, dtype=np.float64),
        dt=dt,
        time_offset=time_offset,
        quantity="electric_current",
        units="A",
        source_type="HertzianDipole",
        filename="impulse.h5",
    )
    return SourceSampling(
        signal=signal,
        evaluation_time_offset=time_offset if evaluation_offset is None else evaluation_offset,
        update_lattice="electric_half_step",
        driving_quantity="electric_current",
    )


def _target(source, samples, waveform_id="target"):
    return TargetWaveform(
        id=waveform_id,
        samples=np.asarray(samples, dtype=np.float64),
        dt=source.signal.dt,
        source_time_offset=source.signal.time_offset,
        evaluation_time_offset=source.evaluation_time_offset,
        waveform_type="sampled",
    )


def test_find_single_impulse_reports_shift_and_amplitude():
    samples = np.zeros(32)
    samples[7] = -2.5
    assert find_single_impulse(samples) == (7, -2.5)
    with pytest.raises(ValueError, match="2 significant"):
        find_single_impulse(np.r_[1.0, 2.0, np.zeros(4)])


def test_shifted_impulse_is_removed_from_causal_convolution():
    count = 64
    impulse_index = 4
    amplitude = 2.0
    impulse = np.zeros(count)
    impulse[impulse_index] = amplitude
    source = _source(impulse)
    kernel = np.zeros(count - impulse_index)
    kernel[[1, 4, 9]] = (0.8, -0.3, 0.1)
    measured = np.zeros(count)
    measured[impulse_index:] = amplitude * kernel
    receiver = SampledSignal("/rxs/rx1/Ez", measured, source.signal.dt, 0.0, quantity="Ez")
    target_samples = np.zeros(count)
    target_samples[[0, 2, 5]] = (1.0, -0.25, 0.4)

    result, index, recovered_amplitude = synthesise_receiver(
        source,
        receiver,
        _target(source, target_samples),
    )

    expected = np.convolve(kernel, target_samples)[:count]
    assert index == impulse_index
    assert recovered_amplitude == amplitude
    assert_allclose(result.samples, expected, rtol=3e-14, atol=3e-14)


def test_bscan_traces_are_convolved_only_along_time_axis():
    count = 80
    impulse = np.r_[1.0, np.zeros(count - 1)]
    source = _source(impulse)
    receiver_samples = np.zeros((count, 3))
    receiver_samples[2, 0] = 1.0
    receiver_samples[5, 1] = -2.0
    receiver_samples[9, 2] = 0.25
    receiver = SampledSignal("/rxs/rx1/Ez", receiver_samples, source.signal.dt, 0.0, quantity="Ez")
    target_samples = np.zeros(count)
    target_samples[:3] = (1.0, 0.5, -0.2)

    result, _, _ = synthesise_receiver(source, receiver, _target(source, target_samples))

    assert result.samples.shape == receiver_samples.shape
    for trace in range(3):
        assert_allclose(
            result.samples[:, trace],
            np.convolve(receiver_samples[:, trace], target_samples)[:count],
            rtol=3e-14,
            atol=3e-14,
        )


def test_builtin_ricker_uses_half_step_source_evaluation():
    source = _source(np.r_[1.0, np.zeros(127)], dt=1e-11, time_offset=0.5e-11)
    waveform = sample_builtin_waveform(source, "ricker", 1.7, 500e6, "ricker500")
    times = 0.5 * source.signal.dt + source.signal.dt * np.arange(128)
    zeta = np.pi**2 * (500e6) ** 2
    delay = times - np.sqrt(2) / 500e6
    expected = (
        -1.7 * (2 * zeta * (2 * zeta * delay**2 - 1) * np.exp(-zeta * delay**2)) / (2 * zeta)
    )
    assert_allclose(waveform.samples, expected, rtol=2e-15, atol=2e-15)


def test_builtin_gauspulse_uses_half_step_source_evaluation():
    source = _source(np.r_[1.0, np.zeros(127)], dt=1e-11, time_offset=0.5e-11)
    waveform = sample_builtin_waveform(source, "gauspulse", 1.7, 500e6, "gauspulse500")
    times = 0.5 * source.signal.dt + source.signal.dt * np.arange(128)
    zeta = -((np.pi * 500e6 * 0.5) ** 2) / (4 * np.log(10 ** (-6 / 20)))
    chi = np.sqrt(-np.log(10 ** (-60 / 20)) / zeta)
    delay = times - chi
    expected = 1.7 * np.exp(-zeta * delay**2) * np.cos(2 * np.pi * 500e6 * delay)
    assert_allclose(waveform.samples, expected, rtol=2e-15, atol=2e-15)


def test_builtin_stop_time_zeros_later_updates():
    source = _source(np.r_[1.0, np.zeros(31)], dt=1e-10, time_offset=0.5e-10)
    waveform = sample_builtin_waveform(
        source,
        "contsine",
        1.0,
        500e6,
        "finite_sine",
        start_time=2e-10,
        stop_time=8e-10,
    )

    assert np.all(waveform.samples[:2] == 0)
    assert np.any(waveform.samples[2:9] != 0)
    assert np.all(waveform.samples[9:] == 0)


@pytest.mark.parametrize("waveform_type", BUILTIN_WAVEFORM_TYPES)
def test_builtin_samples_match_gprmax_waveform_definition(waveform_type):
    source = _source(np.r_[1.0, np.zeros(63)], dt=1e-11, time_offset=0.5e-11)
    result = sample_builtin_waveform(source, waveform_type, 1.3, 500e6, "comparison")
    reference = GprMaxWaveform()
    reference.type = waveform_type
    reference.amp = 1.3
    reference.freq = 500e6
    times = source.evaluation_time_offset + source.signal.dt * np.arange(64)
    expected = np.asarray([reference.calculate_value(time, source.signal.dt) for time in times])
    assert_allclose(result.samples, expected, rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize("physical_steps", [0, 1], ids=["initial-E0", "legacy"])
@pytest.mark.parametrize("explicit_evaluation", [False, True])
def test_hard_source_uses_evaluation_offset_not_physical_output_offset(
    tmp_path, physical_steps, explicit_evaluation
):
    output = tmp_path / "hard.h5"
    dt = 2e-11
    with h5py.File(output, "w") as file:
        file.attrs["dt"] = dt
        excitation = file.create_group("srcs/src1/excitation")
        excitation.attrs["SampleInterval"] = dt
        excitation.attrs["TimeSampleOffset"] = physical_steps * dt
        if explicit_evaluation:
            excitation.attrs["WaveformEvaluationTimeOffset"] = 0.0
        excitation.attrs["DrivingQuantity"] = "imposed_gap_voltage"
        excitation.attrs["UpdateLattice"] = "electric"
        excitation.create_dataset("samples", data=np.r_[1.0, np.zeros(15)])

    source = load_source_sampling(output)
    waveform = sample_builtin_waveform(source, "impulse", 1, 1, "impulse")

    assert source.signal.time_offset == physical_steps * dt
    assert source.evaluation_time_offset == 0
    assert_array_equal(np.flatnonzero(waveform.samples), [0])


def test_csv_waveforms_are_resampled_on_source_evaluation_times(tmp_path):
    source = _source(np.r_[1.0, np.zeros(7)], dt=1.0, time_offset=0.5)
    csv = tmp_path / "pulses.csv"
    csv.write_text("time,pulse_a,pulse_b\n0,0,1\n1,2,0\n2,0,-1\n")

    first, second = load_csv_waveforms(csv, source)

    assert first.id == "pulse_a"
    assert_allclose(first.samples[:3], (1.0, 1.0, 0.0))
    assert_allclose(second.samples[:3], (0.5, -0.5, 0.0))
    assert np.all(first.samples[3:] == 0)


_OPENERS = {".csv": open, ".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open, ".lzma": lzma.open}


def _write_csv(tmp_path, text, suffix=".csv"):
    # Plain text and each compressed container formerly read by NumPy's
    # filename suffix dispatch; ".lzma" is the legacy LZMA-alone format.
    path = tmp_path / ("pulses.csv" + ("" if suffix == ".csv" else suffix))
    options = {"format": lzma.FORMAT_ALONE} if suffix == ".lzma" else {}
    with _OPENERS[suffix](path, "wt", encoding="utf-8", **options) as stream:
        stream.write(text)
    return path


def _csv_with_header(tmp_path, header, suffix=".csv"):
    rows = "".join(f"{t}{',0' * header.count(',')}\n" for t in range(3))
    return _write_csv(tmp_path, f"{header}\n{rows}", suffix)


@pytest.mark.parametrize("suffix", list(_OPENERS))
def test_csv_waveform_ids_are_raw_header_names(tmp_path, suffix):
    source = _source(np.r_[1.0, np.zeros(7)], dt=1.0, time_offset=0.5)
    text = "time,pulse-1,pulse.2,file,a-b,ab\n0,0,1,2,3,4\n1,2,0,0,0,0\n2,0,-1,0,0,0\n"
    csv = _write_csv(tmp_path, text, suffix)

    waveforms = load_csv_waveforms(csv, source)

    # Each ID and its samples come from the same raw column, not a NumPy field name.
    assert [item.id for item in waveforms] == ["pulse-1", "pulse.2", "file", "a-b", "ab"]
    assert {item.input_file for item in waveforms} == {str(csv)}
    assert_allclose(waveforms[0].samples[:3], (1.0, 1.0, 0.0))
    assert_allclose(waveforms[1].samples[:3], (0.5, -0.5, 0.0))
    assert_allclose([item.samples[0] for item in waveforms[2:]], (1.0, 1.5, 2.0))


@pytest.mark.parametrize("suffix", list(_OPENERS))
def test_csv_header_conventions_are_preserved(tmp_path, suffix):
    source = _source(np.r_[1.0, np.zeros(7)], dt=1.0, time_offset=0.5)
    text = "\n# Time, A ,a\n0,2,4\n# data comment\n\n1,0,0 # trailing\n2,0,0\n"
    csv = _write_csv(tmp_path, text, suffix)

    upper, lower = load_csv_waveforms(csv, source)

    assert (upper.id, lower.id) == ("A", "a")
    assert_allclose(upper.samples[:3], (1.0, 0.0, 0.0))
    assert_allclose(lower.samples[:3], (2.0, 0.0, 0.0))


@pytest.mark.parametrize("suffix", list(_OPENERS))
@pytest.mark.parametrize(
    "header",
    [
        pytest.param("time,pulse_a,b", id="plain"),
        pytest.param("t,pulse_a,b", id="t"),
        pytest.param("Seconds,pulse_a,b", id="seconds-mixed-case"),
        pytest.param(" time , pulse_a , b ", id="padded-names"),
        pytest.param("\n\ntime,pulse_a,b", id="leading-blank-lines"),
        pytest.param("# time,pulse_a,b", id="commented"),
        pytest.param("  #time,pulse_a,b", id="indented-comment"),
        pytest.param("\ufeff# time,pulse_a,b", id="bom-commented"),
        pytest.param("\ufeff#time,pulse_a,b", id="bom-commented-unspaced"),
        pytest.param("\ufeff  # time,pulse_a,b", id="bom-indented-comment"),
        pytest.param("\ufeff#\ntime,pulse_a,b", id="bom-empty-comment-then-plain"),
        pytest.param("\ufeff#\n# time,pulse_a,b", id="bom-empty-comment-then-commented"),
    ],
)
def test_csv_accepts_existing_header_conventions(tmp_path, header, suffix):
    # Supported header forms keep their raw IDs; a UTF-8 BOM before a commented
    # header is not part of any name.
    source = _source(np.r_[1.0, np.zeros(7)], dt=1.0, time_offset=0.5)
    csv = _write_csv(tmp_path, f"{header}\n0,0,1\n1,2,0\n2,0,-1\n", suffix)
    if suffix == ".csv":
        assert csv.read_bytes().startswith(b"\xef\xbb\xbf") == header.startswith("\ufeff")

    first, second = load_csv_waveforms(csv, source)

    assert (first.id, second.id) == ("pulse_a", "b")
    assert_allclose(first.samples[:3], (1.0, 1.0, 0.0))
    assert_allclose(second.samples[:3], (0.5, -0.5, 0.0))


@pytest.mark.parametrize("suffix", list(_OPENERS))
@pytest.mark.parametrize(
    "header, invalid",
    [
        ("time,measured pulse", "measured pulse"),
        ('time,"p"', '"p"'),
        ("time,?,b", "?"),
        ("time,,b", ""),
    ],
)
def test_csv_rejects_header_names_that_are_not_waveform_ids(tmp_path, header, invalid, suffix):
    source = _source(np.r_[1.0, np.zeros(7)], dt=1.0, time_offset=0.5)
    with pytest.raises(ValueError, match="waveform IDs must contain only") as error:
        load_csv_waveforms(_csv_with_header(tmp_path, header, suffix), source)
    assert f"got {invalid!r}" in str(error.value)


@pytest.mark.parametrize("suffix", list(_OPENERS))
@pytest.mark.parametrize("header", ["time,a,a", "time,a,a,a_1"])
def test_csv_rejects_duplicate_header_names(tmp_path, header, suffix):
    source = _source(np.r_[1.0, np.zeros(7)], dt=1.0, time_offset=0.5)
    with pytest.raises(ValueError, match=r"must be unique; duplicates: \['a'\]"):
        load_csv_waveforms(_csv_with_header(tmp_path, header, suffix), source)


@pytest.mark.parametrize("suffix", list(_OPENERS))
@pytest.mark.parametrize(
    "header", ["time,pulse#1,c", "time,a,b # note", "x#time,a", "\ufeffx#time,a"]
)
def test_csv_rejects_hash_inside_header(tmp_path, header, suffix):
    source = _source(np.r_[1.0, np.zeros(7)], dt=1.0, time_offset=0.5)
    with pytest.raises(ValueError, match="header names must not contain '#'"):
        load_csv_waveforms(_csv_with_header(tmp_path, header, suffix), source)


@pytest.mark.parametrize("suffix", list(_OPENERS))
@pytest.mark.parametrize("ids", [("a-b", "ab", "ab_1", "ab_1_1"), ("a.b", "ab", "ab_1", "ab_1_1")])
def test_unique_valid_raw_ids_keep_their_own_column_values(tmp_path, ids, suffix):
    # NumPy field-name validation maps these distinct IDs onto repeated field names.
    source = _source(np.zeros(5), dt=1.0, time_offset=0.0)
    values = 10 * np.arange(1, len(ids) + 1) + np.arange(3)[:, None]
    body = "".join(f"{t}," + ",".join(map(str, row)) + "\n" for t, row in enumerate(values))
    csv = _write_csv(tmp_path, ",".join(("time",) + ids) + "\n" + body, suffix)

    waveforms = load_csv_waveforms(csv, source)

    assert [item.id for item in waveforms] == list(ids)
    for item, column in zip(waveforms, values.T):
        assert_allclose(item.samples, np.r_[column, 0.0, 0.0])


@pytest.mark.parametrize("suffix", list(_OPENERS))
@pytest.mark.parametrize(
    "header, ids",
    [
        pytest.param("time,time", ("time",), id="time"),
        pytest.param("t,t", ("t",), id="t"),
        pytest.param("seconds,seconds", ("seconds",), id="seconds"),
        pytest.param("Time,time,TIME", ("time", "TIME"), id="case-variants"),
        pytest.param("t,seconds,time", ("seconds", "time"), id="other-time-labels"),
    ],
)
def test_csv_waveform_ids_may_equal_the_time_column_label(tmp_path, header, ids, suffix):
    # The first column is the time coordinate, not a waveform, so its label is
    # neither reserved nor counted among the waveform IDs.
    source = _source(np.zeros(5), dt=1.0, time_offset=0.0)
    assert sample_builtin_waveform(source, "ricker", 1.0, 0.25, ids[0]).id == ids[0]
    values = 10 * np.arange(1, len(ids) + 1) + np.arange(3)[:, None]
    body = "".join(f"{t}," + ",".join(map(str, row)) + "\n" for t, row in enumerate(values))
    csv = _write_csv(tmp_path, f"{header}\n{body}", suffix)

    waveforms = load_csv_waveforms(csv, source)

    assert [item.id for item in waveforms] == list(ids)
    for item, column in zip(waveforms, values.T):
        assert_allclose(item.samples, np.r_[column, 0.0, 0.0])


@pytest.mark.parametrize("suffix", list(_OPENERS))
@pytest.mark.parametrize(
    "header, duplicate",
    [("time,time,time", "time"), ("t,a,t,t", "t"), ("Seconds,seconds,b,seconds", "seconds")],
)
def test_csv_rejects_duplicate_ids_equal_to_time_label(tmp_path, header, duplicate, suffix):
    source = _source(np.r_[1.0, np.zeros(7)], dt=1.0, time_offset=0.5)
    with pytest.raises(ValueError, match=rf"must be unique; duplicates: \['{duplicate}'\]"):
        load_csv_waveforms(_csv_with_header(tmp_path, header, suffix), source)


@pytest.mark.parametrize("suffix", list(_OPENERS))
@pytest.mark.parametrize(
    "text, message",
    [
        pytest.param("\ufefftime,a\n0,1\n1,2\n", "first 'time' column", id="plain-bom"),
        pytest.param("time,a\n0,1\n", "strictly increasing", id="one-row"),
        pytest.param("time,a,b\n0,1\n1,2\n", "same number of columns", id="short-rows"),
    ],
)
def test_csv_rejects_unsupported_layouts(tmp_path, text, message, suffix):
    # A plain BOM header stays unsupported; positional columns must match the header.
    source = _source(np.r_[1.0, np.zeros(7)], dt=1.0, time_offset=0.5)
    csv = _write_csv(tmp_path, text, suffix)
    with pytest.raises(ValueError, match=message):
        load_csv_waveforms(csv, source)


def test_csv_filename_lookup_matches_numpy(tmp_path):
    # A missing plain name also finds a compressed sibling, as np.genfromtxt does.
    source = _source(np.zeros(5), dt=1.0, time_offset=0.0)
    csv = _write_csv(tmp_path, "time,pulse\n0,10\n1,11\n2,12\n", ".gz").with_suffix("")

    (waveform,) = load_csv_waveforms(csv, source)

    assert (waveform.id, waveform.input_file) == ("pulse", str(csv))
    assert_allclose(waveform.samples, (10.0, 11.0, 12.0, 0.0, 0.0))
    with pytest.raises(FileNotFoundError):
        load_csv_waveforms(tmp_path / "missing.csv", source)


@pytest.mark.parametrize("waveform_id", ["pulse-1", "time"])
def test_cli_writes_and_deduplicates_raw_csv_waveform_ids(tmp_path, waveform_id):
    from gprMax.toolboxes.ImpulseResponse.cli import main

    impulse_file = tmp_path / "impulse.h5"
    _write_impulse_h5(impulse_file)
    csv = tmp_path / "pulses.csv"
    csv.write_text(f"time,{waveform_id}\n0,0\n1e-10,1\n2e-10,0\n")
    arguments = ["process", str(impulse_file), "--waveform-file", str(csv)]
    cli_duplicate = rf"^waveform IDs must be unique; duplicates: \['{waveform_id}'\]$"
    with pytest.raises(ValueError, match=cli_duplicate):
        main(arguments + ["--waveform", "ricker", "1.0", "300e6", waveform_id])

    assert main(arguments) == 0
    output = tmp_path / "impulse_waveforms" / f"impulse_{waveform_id}.h5"
    with h5py.File(output, "r") as file:
        assert file["srcs/src1/excitation"].attrs["WaveformID"] == waveform_id


def test_waveform_energy_limit_reports_out_of_band_fraction():
    count = 128
    dt = 1e-3
    time = dt * np.arange(count)
    samples = np.sin(2 * np.pi * 62.5 * time) + np.sin(2 * np.pi * 125 * time)
    fraction = waveform_energy_above(samples, dt, 80.0)
    assert fraction == pytest.approx(0.5, abs=2e-14)


def test_waveform_energy_weights_tone_against_dc():
    count = 128
    samples = 1.0 + np.cos(2 * np.pi * 16 * np.arange(count) / count)

    # DC has mean-square value 1; the unit cosine contributes 1/2.
    assert waveform_energy_above(samples, 1.0, 8 / count) == pytest.approx(1 / 3)


def test_waveform_energy_does_not_double_even_length_nyquist():
    count = 128
    indices = np.arange(count)
    samples = np.cos(2 * np.pi * 16 * indices / count) + (-1.0) ** indices

    # The alternating Nyquist samples have mean-square value 1, not 1/2.
    assert waveform_energy_above(samples, 1.0, 32 / count) == pytest.approx(2 / 3)
    assert waveform_energy_above(samples, 1.0, 0.5) == 0.0


@pytest.mark.parametrize(
    "count, dt, cutoff, expected",
    [
        pytest.param(50, 1e-11, 50e9, 0.0, id="rounded-up-bin"),
        pytest.param(98, 2.0**-36, np.nextafter(2.0**35, 0.0), 1.0, id="rounded-down-bin"),
        pytest.param(64, 2.0**-36, 2.0**35, 0.0, id="exact-grid-at-nyquist"),
        pytest.param(
            64, 2.0**-36, np.nextafter(2.0**35, 0.0), 1.0, id="exact-grid-below-nyquist"
        ),
    ],
)
def test_waveform_energy_classifies_nyquist_bin(count, dt, cutoff, expected):
    # For even N, (-1)**n is the DFT basis at k=N/2, so only Nyquist carries energy.
    samples = (-1.0) ** np.arange(count)

    assert waveform_energy_above(samples, dt, cutoff) == expected


@pytest.mark.parametrize(
    "dt, nyquist, above",
    [
        pytest.param(
            np.float16(2.0**-20), 2.0**19, np.nextafter(2.0**19, np.inf), id="float16"
        ),
        pytest.param(
            np.float32(3 * 2.0**-38), 2.0**37 / 3, np.float32(2.0**37 / 3), id="float32"
        ),
        pytest.param(
            np.array(2.0**-20, dtype=np.float16),
            2.0**19,
            np.nextafter(2.0**19, np.inf),
            id="zero-dimensional-float16",
        ),
    ],
)
def test_waveform_energy_uses_nyquist_with_narrow_numpy_intervals(dt, nyquist, above):
    samples = (-1.0) ** np.arange(64)

    assert waveform_energy_above(samples, dt, nyquist) == 0.0
    assert waveform_energy_above(samples, dt, np.nextafter(nyquist, 0.0)) == 1.0
    with pytest.raises(ValueError, match="valid maximum frequency"):
        waveform_energy_above(samples, dt, above)


def test_waveform_energy_weights_dc_and_nyquist_equally():
    count = 128
    samples = 1.0 + (-1.0) ** np.arange(count)

    assert waveform_energy_above(samples, 1.0, 0.25) == pytest.approx(0.5)


def test_waveform_energy_doubles_last_bin_for_odd_sample_count():
    count = 127
    samples = 1.0 + np.cos(2 * np.pi * (count // 2) * np.arange(count) / count)

    assert waveform_energy_above(samples, 1.0, 0.25) == pytest.approx(1 / 3)
    # The last bin is at 63/127 Hz, below this cutoff and the 0.5 Hz Nyquist limit.
    assert waveform_energy_above(samples, 1.0, 0.499) == 0.0


def test_waveform_energy_excludes_the_cutoff_bin():
    count = 128
    indices = np.arange(count)
    samples = (
        1.0 + np.cos(2 * np.pi * 16 * indices / count) + np.cos(2 * np.pi * 32 * indices / count)
    )

    assert waveform_energy_above(samples, 1.0, 16 / count) == pytest.approx(0.25)


@pytest.mark.parametrize("count", [1, 2, 127, 128])
def test_waveform_energy_zero_record(count):
    assert waveform_energy_above(np.zeros(count), 1.0, 0.25) == 0.0


@pytest.mark.parametrize("amplitude", [1e-250, -1e-250, 0.25, -3.0, 1e250])
def test_waveform_energy_is_independent_of_amplitude_scale(amplitude):
    count = 128
    samples = amplitude * (1.0 + np.cos(2 * np.pi * 16 * np.arange(count) / count))

    assert waveform_energy_above(samples, 1.0, 8 / count) == pytest.approx(1 / 3)


@pytest.mark.parametrize("count", [1, 2, 3, 127, 128])
def test_waveform_energy_matches_full_fft_and_parseval(count):
    samples = np.random.default_rng(124).normal(size=count) + 0.4
    dt = 0.125
    cutoff = 1.25
    spectrum = np.fft.fft(samples)
    above = np.abs(np.fft.fftfreq(count, d=dt)) > cutoff
    spectral_energy = np.abs(spectrum) ** 2
    expected = np.sum(spectral_energy[above]) / np.sum(spectral_energy)
    retained = spectrum.copy()
    retained[~above] = 0.0
    above_samples = np.fft.ifft(retained).real
    parseval_fraction = np.sum(above_samples**2) / np.sum(samples**2)

    assert waveform_energy_above(samples, dt, cutoff) == pytest.approx(expected, abs=1e-14)
    assert waveform_energy_above(samples, dt, cutoff) == pytest.approx(parseval_fraction, abs=1e-14)


@pytest.mark.parametrize("samples", [[], [[1.0, 2.0]], [1.0 + 1.0j], [np.nan], [np.inf]])
def test_waveform_energy_rejects_invalid_histories(samples):
    with pytest.raises(ValueError, match="finite real one-dimensional"):
        waveform_energy_above(samples, 1.0, 0.25)


@pytest.mark.parametrize("dt", [0.0, -1.0, np.nan, np.inf])
def test_waveform_energy_rejects_invalid_sample_interval(dt):
    with pytest.raises(ValueError, match="sample interval must be finite and positive"):
        waveform_energy_above([1.0, 2.0], dt, 0.25)


@pytest.mark.parametrize("frequency", [0.0, -0.25, 0.6, np.nan, np.inf])
def test_waveform_energy_rejects_invalid_cutoff(frequency):
    with pytest.raises(ValueError, match="valid maximum frequency"):
        waveform_energy_above([1.0, 2.0], 1.0, frequency)


def _write_impulse_h5(path: Path, *, second_active_source=False, count=64, dt=1e-10):
    with h5py.File(path, "w") as output:
        output.attrs["dt"] = dt
        output.attrs["Iterations"] = count
        output.attrs["dx_dy_dz"] = (0.01, 0.01, 0.01)
        source = output.create_group("srcs/src1")
        source.attrs["Type"] = "HertzianDipole"
        excitation = source.create_group("excitation")
        excitation.attrs["SampleInterval"] = dt
        excitation.attrs["TimeSampleOffset"] = 0.5 * dt
        excitation.attrs["DrivingQuantity"] = "electric_current"
        excitation.attrs["Units"] = "A"
        excitation.attrs["UpdateLattice"] = "electric_half_step"
        excitation.create_dataset("samples", data=np.r_[1.0, np.zeros(count - 1)])
        if second_active_source:
            other = output.create_group("srcs/src2/excitation")
            other.attrs["SampleInterval"] = dt
            other.attrs["TimeSampleOffset"] = 0.5 * dt
            other.create_dataset("samples", data=np.r_[1.0, np.zeros(count - 1)])
        receiver = output.create_group("rxs/rx1")
        receiver.attrs["Name"] = "response"
        samples = np.zeros(count)
        samples[[3, 8, 14]] = (0.8, -0.2, 0.05)
        field = receiver.create_dataset("Ez", data=samples)
        field.attrs["SampleInterval"] = dt
        field.attrs["TimeSampleOffset"] = 0.0
        field.attrs["Quantity"] = "Ez"


@pytest.mark.parametrize("waveform_type", ["ricker", "gauspulse"])
def test_batch_synthesis_writes_receiver_compatible_hdf5(tmp_path, waveform_type):
    impulse_file = tmp_path / "impulse.h5"
    _write_impulse_h5(impulse_file)
    source = load_source_sampling(impulse_file)
    waveform = sample_builtin_waveform(source, waveform_type, 1.0, 300e6, f"{waveform_type}300")
    result = synthesise_output(impulse_file, waveform)
    output = write_synthesised_output(tmp_path / f"{waveform_type}.h5", result)

    stored_source = load_source(output)
    stored_receiver = load_receiver(output)
    assert_allclose(stored_source.samples, waveform.samples)
    assert_allclose(stored_receiver.samples, result.receivers[0].samples)
    with h5py.File(output, "r") as file:
        assert file.attrs["Format"] == "gprMax impulse-response waveform synthesis"
        assert file["/rxs/rx1/Ez"].attrs["SynthesisedFromImpulse"]
        assert_allclose(file["/impulse_reference/source_samples"], source.signal.samples)


def test_cli_process_supports_gauspulse(tmp_path, capsys):
    from gprMax.toolboxes.ImpulseResponse.cli import main

    impulse_file = tmp_path / "impulse.h5"
    _write_impulse_h5(impulse_file)
    ret = main(["process", str(impulse_file), "--waveform", "gauspulse", "1.0", "300e6", "gp1"])
    assert ret == 0
    assert (tmp_path / "impulse_waveforms" / "impulse_gp1.h5").exists()


def test_cli_reports_no_waveform_energy_above_nyquist(tmp_path, capsys):
    from gprMax.toolboxes.ImpulseResponse.cli import main

    count, dt = 50, 1e-11
    impulse_file = tmp_path / "impulse.h5"
    _write_impulse_h5(impulse_file, count=count, dt=dt)
    waveform_file = tmp_path / "waveforms.csv"
    samples = (-1.0) ** np.arange(count)
    source_times = dt * np.arange(count) + 0.5 * dt
    np.savetxt(
        waveform_file, np.column_stack((source_times, samples)), delimiter=",", header="time,alt"
    )

    args = [
        "process",
        str(impulse_file),
        "--waveform-file",
        str(waveform_file),
        "--max-frequency",
        "50e9",
    ]
    assert main(args) == 0
    assert "spectral energy above the stated valid band: 0%" in capsys.readouterr().out
    with h5py.File(tmp_path / "impulse_waveforms" / "impulse_alt.h5") as output:
        assert_array_equal(output["srcs/src1/excitation/samples"][:], samples)
        assert output.attrs["ValidMaximumFrequency"] == 50e9
        assert output.attrs["WaveformEnergyAboveValidBand"] == 0.0


def test_named_subset_preserves_identity_and_is_readable_by_plot_and_merge(tmp_path):
    from gprMax.toolboxes.Plotting.plot_Bscan import gather_receiver_outputs
    from gprMax.toolboxes.Utilities.outputfiles_merge import get_output_data, merge_files

    original = tmp_path / "subset-input.h5"
    _write_impulse_h5(original)
    with h5py.File(original, "r+") as output:
        output.attrs.update(
            nrx=2,
            ReceiverOrder="construction",
            ReceiverOrderSchemaVersion=1,
            ReceiverLayout="original-layout",
        )
        output.move("rxs/rx1", "rxs/rx2")
        output["rxs/rx2"].attrs.update(BuildIndex=1, NameKind="user", Position=(0, 0, 0))
        rx = output.create_group("rxs/rx1")
        rx.attrs.update(Name="other", BuildIndex=0, NameKind="user")
        rx["Ez"] = np.ones(64)
    source = load_source_sampling(original)
    waveform = sample_builtin_waveform(source, "ricker", 1.0, 300e6, "target")
    result = synthesise_output(original, waveform, receiver_selections=[("name:response", "Ez")])
    output = write_synthesised_output(tmp_path / "subset.h5", result)
    assert load_receiver(output, "name:response", "Ez").path == "/rxs/rx2/Ez"
    values = result.receivers[0].samples
    assert_allclose(get_output_data(output, 2, "Ez")[0], values)
    assert_allclose(gather_receiver_outputs(output, "Ez")[0][:, 0], values)
    merged = merge_files([output, output], tmp_path / "subset-merged.h5")
    with h5py.File(merged) as stored:
        assert stored.attrs["nrx"] == 1
        assert stored["rxs/rx2"].attrs["BuildIndex"] == 1
        assert stored.attrs["ReceiverLayout"] == "original-layout"
        assert_allclose(stored["rxs/rx2/Ez"][:, 0], values)


@pytest.fixture
def separate_impulse_inputs(tmp_path):
    files = {role: tmp_path / f"{role}.h5" for role in ("source", "receiver")}
    for role, path in files.items():
        _write_impulse_h5(path)
        with h5py.File(path, "r+") as output:
            del output["rxs" if role == "source" else "srcs"]
    source = load_source_sampling(files["source"])
    waveform = sample_builtin_waveform(source, "ricker", 1.0, 300e6, "ricker300")
    result = synthesise_output(files["receiver"], waveform, source_filename=files["source"])
    return files, result


@pytest.mark.parametrize("input_role", ["source", "receiver"])
@pytest.mark.parametrize("alias_kind", ["same_path", "relative_path", "symlink", "hardlink"])
def test_synthesis_output_rejects_input_aliases(
    tmp_path, monkeypatch, separate_impulse_inputs, input_role, alias_kind
):
    files, result = separate_impulse_inputs
    before = {role: path.read_bytes() for role, path in files.items()}
    destination = files[input_role]
    if alias_kind == "relative_path":
        monkeypatch.chdir(tmp_path)
        destination = Path(destination.name)
    elif alias_kind == "symlink":
        destination = tmp_path / "alias.h5"
        try:
            destination.symlink_to(files[input_role])
        except OSError as error:
            pytest.skip(f"Filesystem does not permit symlink creation: {error}")
    elif alias_kind == "hardlink":
        destination = tmp_path / "alias.h5"
        destination.hardlink_to(files[input_role])

    try:
        with pytest.raises(ValueError, match="must not overwrite an input"):
            write_synthesised_output(destination, result)
    finally:
        for role, path in files.items():
            assert path.read_bytes() == before[role]


@pytest.mark.parametrize("existing_output", [False, True])
def test_synthesis_output_with_separate_inputs_preserves_data(
    tmp_path, separate_impulse_inputs, existing_output
):
    files, result = separate_impulse_inputs
    before = {role: path.read_bytes() for role, path in files.items()}
    destination = tmp_path / "processed" / "ricker.h5"
    if existing_output:
        destination.parent.mkdir()
        with h5py.File(destination, "w") as output:
            output.create_dataset("old_output", data=[0.0])

    assert write_synthesised_output(destination, result) == destination

    for role, path in files.items():
        assert path.read_bytes() == before[role]
    assert_array_equal(load_source(destination).samples, result.waveform.samples)
    assert_array_equal(load_receiver(destination).samples, result.receivers[0].samples)
    with h5py.File(destination, "r") as output:
        assert output.attrs["InputImpulseFile"] == str(files["receiver"])
        assert output.attrs["InputSourceFile"] == str(files["source"])
        assert output.attrs["Format"] == "gprMax impulse-response waveform synthesis"
        assert "old_output" not in output
        assert_array_equal(
            output["impulse_reference/source_samples"], result.impulse_source.signal.samples
        )


def test_batch_synthesis_rejects_another_active_source(tmp_path):
    impulse_file = tmp_path / "multiple.h5"
    _write_impulse_h5(impulse_file, second_active_source=True)
    source = load_source_sampling(impulse_file, "/srcs/src1")
    waveform = sample_builtin_waveform(source, "ricker", 1.0, 300e6, "ricker300")
    with pytest.raises(ValueError, match="additional active sources"):
        synthesise_output(impulse_file, waveform, source_path="/srcs/src1")


def test_write_synthesised_output_preserves_destination_on_failure(
    tmp_path, separate_impulse_inputs, monkeypatch
):
    files, result = separate_impulse_inputs
    destination = tmp_path / "ricker.h5"
    sentinel = b"existing_impulse_content"
    destination.write_bytes(sentinel)

    def failing_create_dataset(self, name, *args, **kwargs):
        if name == "samples":
            raise OSError("disk full")
        return original_create_dataset(self, name, *args, **kwargs)

    original_create_dataset = h5py.Group.create_dataset
    monkeypatch.setattr(h5py.Group, "create_dataset", failing_create_dataset)

    with pytest.raises(OSError, match="disk full"):
        write_synthesised_output(destination, result)

    assert destination.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir() if p.name == "ricker.h5"]


def test_plot_synthesis_results_validates_output_and_writes_atomically(
    tmp_path, separate_impulse_inputs, monkeypatch
):
    files, result = separate_impulse_inputs

    with pytest.raises(ValueError, match="must not overwrite an input"):
        plot_synthesis_results([result], output=files["source"])
    assert files["source"].is_file()

    plot_file = tmp_path / "plots" / "synthesis.png"
    fig = plot_synthesis_results([result], output=plot_file)
    assert plot_file.is_file()
    assert plot_file.stat().st_size > 0

    sentinel = b"existing_plot_bytes"
    plot_file.write_bytes(sentinel)

    def failing_savefig(self, fname, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Figure, "savefig", failing_savefig)
    with pytest.raises(OSError, match="disk full"):
        plot_synthesis_results([result], output=plot_file)
    assert plot_file.read_bytes() == sentinel


def test_plot_synthesis_results_handles_extensionless_and_symlink_targets(
    tmp_path, separate_impulse_inputs
):
    _, result = separate_impulse_inputs

    extensionless = tmp_path / "plot_noext"
    plot_synthesis_results([result], output=extensionless)
    expected_png = tmp_path / "plot_noext.png"
    assert expected_png.is_file()
    assert expected_png.read_bytes().startswith(b"\x89PNG")
    assert not extensionless.exists()

    target = tmp_path / "plot_target"
    target.write_bytes(b"stale")
    link = tmp_path / "plot.png"
    link.symlink_to(target)
    plot_synthesis_results([result], output=link)
    assert link.is_symlink()
    assert target.read_bytes().startswith(b"\x89PNG")
    assert not (tmp_path / "plot_target.png").exists()

    target_pdf = tmp_path / "plot_target.pdf"
    target_pdf.write_bytes(b"stale")
    link_pdf = tmp_path / "plot_alias.png"
    link_pdf.symlink_to(target_pdf)
    plot_synthesis_results([result], output=link_pdf)
    assert link_pdf.is_symlink()
    assert target_pdf.read_bytes().startswith(b"\x89PNG")


def test_plot_synthesis_results_closes_figure_on_validation_and_directory_error(
    tmp_path, separate_impulse_inputs
):
    files, result = separate_impulse_inputs

    initial_figs = set(plt.get_fignums())
    with pytest.raises(ValueError, match="must not overwrite an input"):
        plot_synthesis_results([result], output=files["source"])
    assert set(plt.get_fignums()) == initial_figs

    file_blocker = tmp_path / "blocker_file"
    file_blocker.write_text("not_a_dir")
    blocked_path = file_blocker / "plot.png"
    with pytest.raises(OSError):
        plot_synthesis_results([result], output=blocked_path)
    assert set(plt.get_fignums()) == initial_figs


def test_impulse_response_cli_rejects_plot_overwriting_output(tmp_path):
    from gprMax.toolboxes.ImpulseResponse.cli import main

    impulse_file = tmp_path / "impulse.h5"
    _write_impulse_h5(impulse_file)
    out_dir = tmp_path / "waveforms"
    out_file = out_dir / "impulse_ricker300.h5"

    with pytest.raises(ValueError, match="must not overwrite an input"):
        main(
            [
                "process",
                str(impulse_file),
                "--waveform",
                "ricker",
                "1.0",
                "300e6",
                "ricker300",
                "--output-dir",
                str(out_dir),
                "--plot",
                str(impulse_file),
            ]
        )

    with pytest.raises(ValueError, match="must not overwrite an input"):
        main(
            [
                "process",
                str(impulse_file),
                "--waveform",
                "ricker",
                "1.0",
                "300e6",
                "ricker300",
                "--output-dir",
                str(out_dir),
                "--plot",
                str(out_file),
            ]
        )
