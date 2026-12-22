# Copyright (C) 2026: The University of Edinburgh, United Kingdom
#
# This file is part of gprMax.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Synthesize receiver histories for new waveforms from a stored impulse run.

SFCW supplies signal loading and the time-first array convention. Here the
stored scalar impulse fixes the convolution's amplitude and index shift;
target waveforms are sampled using the source's waveform-evaluation times.
The output writer retains receiver paths and timing metadata for downstream
gprMax readers. No FDTD field updates are performed in this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
from numpy.lib.npyio import DataSource
from scipy.signal import fftconvolve

from gprMax.toolboxes.Utilities.output_paths import atomic_output_path
from gprMax.toolboxes.SFCW.processing import (
    SampledSignal,
    _validate_output_path,
    apply_tail_taper,
    list_receivers,
    list_sources,
    load_receiver,
    load_source,
    tail_relative_db,
)

BUILTIN_WAVEFORM_TYPES = (
    "gaussian",
    "gauspulse",
    "gaussiandot",
    "gaussiandotnorm",
    "gaussiandotdot",
    "gaussiandotdotnorm",
    "gaussianprime",
    "gaussiandoubleprime",
    "ricker",
    "sine",
    "contsine",
    "impulse",
)


@dataclass(frozen=True)
class SourceSampling:
    """Stored scalar source and its waveform-evaluation convention.

    ``evaluation_time_offset`` is in seconds and can differ from the physical
    sample-zero time in ``signal``. Older hard-source files evaluate sample
    n at ``n*dt`` but impose it at ``(n+1)*dt``; corrected files initialise
    E(0) and use zero for both offsets. Preserve each file's convention.
    """

    signal: SampledSignal
    evaluation_time_offset: float
    update_lattice: str
    driving_quantity: str


@dataclass(frozen=True)
class TargetWaveform:
    """One-dimensional target driving samples on the source update lattice.

    ``dt``, offsets and start/stop times are in seconds; frequency is in Hz.
    Samples use the selected source's driving quantity and units. Evaluation
    times choose waveform values, whereas ``source_time_offset`` locates
    those values on the stored physical source history.
    """

    id: str
    samples: npt.NDArray[np.float64]
    dt: float
    source_time_offset: float
    evaluation_time_offset: float
    waveform_type: str
    amplitude: float | None = None
    frequency: float | None = None
    start_time: float = 0.0
    stop_time: float | None = None
    input_file: str = ""

    @property
    def source_times(self) -> npt.NDArray[np.float64]:
        """Physical times associated with the stored driving samples."""

        return self.source_time_offset + self.dt * np.arange(self.samples.size, dtype=np.float64)


@dataclass(frozen=True)
class SynthesisedReceiver:
    """One receiver component synthesised for a target waveform."""

    input: SampledSignal
    samples: npt.NDArray[np.float64]
    impulse_tail_relative_db: float


@dataclass(frozen=True)
class SynthesisResult:
    """All requested receiver components for one target waveform."""

    waveform: TargetWaveform
    impulse_source: SourceSampling
    receivers: tuple[SynthesisedReceiver, ...]
    impulse_index: int
    impulse_amplitude: float
    receiver_file: str
    source_file: str
    tail_taper_fraction: float
    valid_max_frequency: float | None
    energy_above_valid_band: float | None


def _text(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _normalise_path(path: str) -> str:
    return "/" + str(path).strip("/")


def _validate_id(value: str) -> str:
    identifier = str(value).strip()
    if not identifier or re.fullmatch(r"[A-Za-z0-9_.-]+", identifier) is None:
        raise ValueError(
            "waveform IDs must contain only letters, digits, underscores, dots, or hyphens; "
            f"got {value!r}"
        )
    return identifier


def _csv_waveform_ids(stream) -> list[str]:
    """Consume the CSV header from ``stream`` and return its unique waveform IDs.

    The first column is the time coordinate, not a waveform, so its label is
    neither reserved nor compared with the IDs.
    """

    names: list[str] = []
    for number, line in enumerate(stream, start=1):
        if "#" in line:
            # A header may be fully commented, but text before '#' or a second
            # '#' would otherwise be dropped from or merged into the raw names.
            prefix, _, line = line.partition("#")
            if number == 1:
                # A UTF-8 byte-order mark is file encoding, not header text.
                prefix = prefix.removeprefix("\ufeff")
            if prefix.strip() or "#" in line:
                raise ValueError("waveform CSV header names must not contain '#'")
        text = line.strip(" \r\n")
        if text:
            names = [name.strip() for name in text.split(",")]
            break
    if len(names) < 2 or names[0].lower() not in {"time", "t", "seconds"}:
        raise ValueError("waveform CSV must contain a first 'time' column and one or more signals")
    identifiers = [_validate_id(name) for name in names[1:]]
    duplicates = sorted({name for name in identifiers if identifiers.count(name) > 1})
    if duplicates:
        raise ValueError(f"CSV waveform IDs must be unique; duplicates: {duplicates}")
    return identifiers


def load_source_sampling(
    filename: str | Path,
    source_path: str | None = None,
) -> SourceSampling:
    """Load the impulse source and its waveform-evaluation time convention."""

    signal = load_source(filename, source_path)
    group_path = _normalise_path(signal.path)
    with h5py.File(filename, "r") as output:
        excitation = output[f"{group_path}/excitation"]
        driving_quantity = _text(excitation.attrs.get("DrivingQuantity", signal.quantity))
        update_lattice = _text(excitation.attrs.get("UpdateLattice", ""))
        if "WaveformEvaluationTimeOffset" in excitation.attrs:
            evaluation_offset = float(excitation.attrs["WaveformEvaluationTimeOffset"])
        elif driving_quantity == "imposed_gap_voltage":
            # Legacy hard-source files can omit the evaluation attribute.
            # Their waveform clock starts at zero even if the physical
            # history is delayed by dt. Corrected files also evaluate at zero.
            evaluation_offset = 0.0
        else:
            evaluation_offset = signal.time_offset
    return SourceSampling(
        signal=signal,
        evaluation_time_offset=evaluation_offset,
        update_lattice=update_lattice,
        driving_quantity=driving_quantity,
    )


def find_single_impulse(samples: npt.ArrayLike) -> tuple[int, float]:
    """Return the index and amplitude of a one-sample discrete impulse."""

    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("the selected source must contain one finite time history")
    peak = float(np.max(np.abs(values), initial=0.0))
    if peak == 0:
        raise ValueError("the selected source excitation is identically zero")
    tolerance = 64 * np.finfo(np.float64).eps * peak
    significant = np.flatnonzero(np.abs(values) > tolerance)
    if significant.size != 1:
        raise ValueError(
            "waveform synthesis requires a one-sample impulse excitation; "
            f"the selected source has {significant.size} significant samples"
        )
    index = int(significant[0])
    return index, float(values[index])


def validate_single_active_source(filename: str | Path, selected_path: str) -> None:
    """Reject a reference run containing another active scalar source."""

    selected = _normalise_path(selected_path)
    active: list[str] = []
    for path in list_sources(filename):
        signal = load_source(filename, path)
        peak = float(np.max(np.abs(signal.samples), initial=0.0))
        if peak > 0:
            active.append(_normalise_path(path))
    others = [path for path in active if path != selected]
    if others:
        raise ValueError(
            "the impulse reference must contain one active scalar source; "
            f"additional active sources were found at {others}"
        )


def _builtin_values(waveform_type: str, amplitude: float, frequency: float, time, dt):
    """Vectorised equivalent of :class:`gprMax.waveforms.Waveform`."""

    key = str(waveform_type).lower()
    if key not in BUILTIN_WAVEFORM_TYPES:
        raise ValueError(f"unknown built-in waveform {waveform_type!r}")
    if not np.isfinite(amplitude):
        raise ValueError("waveform amplitude must be finite")
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("waveform frequency must be finite and positive")
    values = np.asarray(time, dtype=np.float64)

    if key in {
        "gaussian",
        "gaussiandot",
        "gaussiandotnorm",
        "gaussianprime",
        "gaussiandoubleprime",
    }:
        chi = 1 / frequency
        zeta = 2 * np.pi**2 * frequency**2
    elif key in {"gaussiandotdot", "gaussiandotdotnorm", "ricker"}:
        chi = np.sqrt(2) / frequency
        zeta = np.pi**2 * frequency**2
    elif key == "gauspulse":
        zeta = -((np.pi * frequency * 0.5) ** 2) / (4 * np.log(10 ** (-6 / 20)))
        chi = np.sqrt(-np.log(10 ** (-60 / 20)) / zeta)

    if key == "gaussian":
        result = np.exp(-zeta * (values - chi) ** 2)
    elif key == "gauspulse":
        delay = values - chi
        result = np.exp(-zeta * delay**2) * np.cos(2 * np.pi * frequency * delay)
    elif key in {"gaussiandot", "gaussianprime"}:
        delay = values - chi
        result = -2 * zeta * delay * np.exp(-zeta * delay**2)
    elif key == "gaussiandotnorm":
        delay = values - chi
        normalise = np.sqrt(np.e / (2 * zeta))
        result = -2 * zeta * delay * np.exp(-zeta * delay**2) * normalise
    elif key in {"gaussiandotdot", "gaussiandoubleprime"}:
        delay = values - chi
        result = 2 * zeta * (2 * zeta * delay**2 - 1) * np.exp(-zeta * delay**2)
    elif key == "gaussiandotdotnorm":
        delay = values - chi
        result = (2 * zeta * (2 * zeta * delay**2 - 1) * np.exp(-zeta * delay**2)) / (2 * zeta)
    elif key == "ricker":
        delay = values - chi
        result = -(2 * zeta * (2 * zeta * delay**2 - 1) * np.exp(-zeta * delay**2)) / (2 * zeta)
    elif key == "sine":
        result = np.sin(2 * np.pi * frequency * values)
        result = np.where(values * frequency > 1, 0.0, result)
    elif key == "contsine":
        ramp = np.minimum(0.25 * values * frequency, 1.0)
        result = ramp * np.sin(2 * np.pi * frequency * values)
    else:
        result = np.where((values == 0) | (values < dt), 1.0, 0.0)
    return np.asarray(amplitude * result, dtype=np.float64)


def sample_builtin_waveform(
    source: SourceSampling,
    waveform_type: str,
    amplitude: float,
    frequency: float,
    waveform_id: str,
    *,
    start_time: float = 0.0,
    stop_time: float | None = None,
) -> TargetWaveform:
    """Sample one built-in waveform using the source's evaluation offset.

    Activation is tested at update indices ``n*dt`` with inclusive start/stop
    bounds. Active values are evaluated at ``n*dt-start_time+evaluation_offset``.
    Using the physical output offset instead would shift legacy hard-source
    values. Corrected hard sources use zero for both offsets.
    """

    if not np.isfinite(start_time) or start_time < 0:
        raise ValueError("start_time must be finite and non-negative")
    if stop_time is not None and (not np.isfinite(stop_time) or stop_time < start_time):
        raise ValueError("stop_time must be finite and no earlier than start_time")
    signal = source.signal
    update_times = signal.dt * np.arange(signal.samples.size, dtype=np.float64)
    local_times = update_times - start_time + source.evaluation_time_offset
    active = update_times >= start_time
    if stop_time is not None:
        active &= update_times <= stop_time
    samples = np.zeros(signal.samples.size, dtype=np.float64)
    samples[active] = _builtin_values(
        waveform_type,
        float(amplitude),
        float(frequency),
        local_times[active],
        signal.dt,
    )
    return TargetWaveform(
        id=_validate_id(waveform_id),
        samples=samples,
        dt=signal.dt,
        source_time_offset=signal.time_offset,
        evaluation_time_offset=source.evaluation_time_offset,
        waveform_type=str(waveform_type).lower(),
        amplitude=float(amplitude),
        frequency=float(frequency),
        start_time=float(start_time),
        stop_time=None if stop_time is None else float(stop_time),
    )


def load_csv_waveforms(
    filename: str | Path,
    source: SourceSampling,
    *,
    start_time: float = 0.0,
) -> tuple[TargetWaveform, ...]:
    """Resample named CSV waveforms at source evaluation times.

    The first column is time in seconds; subsequent columns are driving
    values in the selected source's units. Times must increase strictly.
    Linear interpolation uses zero outside the CSV interval, and updates
    before ``start_time`` remain zero regardless of the evaluation offset.
    Each later column name is used verbatim as a unique waveform ID, and an ID
    may repeat the time label. As with :func:`numpy.genfromtxt`, a filename
    ending in ``.gz``, ``.bz2``, ``.xz`` or ``.lzma`` is decompressed before
    the header and data are read.
    """

    path = Path(filename)
    # np.genfromtxt opens a filename through NumPy's public DataSource, which
    # picks the decompressor from the suffix. Header and data share one text
    # stream, so data start after the decompressed header line. Data are read
    # without field names: NumPy name validation can map distinct valid IDs
    # (for example "a-b", "ab" and "ab_1") onto one field. Columns are matched
    # by position and each waveform keeps its raw header name.
    with DataSource().open(str(path), "rt", encoding="utf-8") as stream:
        identifiers = _csv_waveform_ids(stream)
        table = np.genfromtxt(stream, delimiter=",", dtype=np.float64, encoding="utf-8", ndmin=2)
    columns = table.T if table.size else np.empty((len(identifiers) + 1, 0))
    if len(columns) != len(identifiers) + 1:
        raise ValueError("waveform CSV header and data must have the same number of columns")
    times = columns[0]
    if times.size < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("CSV waveform times must be finite and strictly increasing")
    if not np.isfinite(start_time) or start_time < 0:
        raise ValueError("start_time must be finite and non-negative")

    signal = source.signal
    update_times = signal.dt * np.arange(signal.samples.size, dtype=np.float64)
    local_times = update_times - start_time + source.evaluation_time_offset
    active = update_times >= start_time
    waveforms: list[TargetWaveform] = []
    for identifier, values in zip(identifiers, columns[1:]):
        if values.shape != times.shape or not np.all(np.isfinite(values)):
            raise ValueError(f"CSV waveform column {identifier!r} must contain finite values")
        samples = np.zeros(signal.samples.size, dtype=np.float64)
        samples[active] = np.interp(
            local_times[active],
            times,
            values,
            left=0.0,
            right=0.0,
        )
        waveforms.append(
            TargetWaveform(
                id=identifier,
                samples=samples,
                dt=signal.dt,
                source_time_offset=signal.time_offset,
                evaluation_time_offset=source.evaluation_time_offset,
                waveform_type="sampled_csv",
                start_time=float(start_time),
                input_file=str(path),
            )
        )
    return tuple(waveforms)


def waveform_energy_above(samples: npt.ArrayLike, dt: float, frequency: float) -> float:
    """Return the fraction of real-signal discrete energy above a frequency.

    ``samples`` is a finite, real, non-empty one-dimensional history; ``dt``
    is in seconds and the cutoff is in Hz. Positive-frequency RFFT bins are
    doubled to include their negative-frequency partners, except for DC and
    the even-length Nyquist bin. The fraction uses bins strictly above the
    cutoff and is zero for an all-zero waveform. It is not an estimate of
    FDTD accuracy within the retained band.
    """

    raw = np.asarray(samples)
    if raw.ndim != 1 or raw.size == 0 or np.iscomplexobj(raw):
        raise ValueError("samples must contain one finite real one-dimensional time history")
    values = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("samples must contain one finite real one-dimensional time history")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("sample interval must be finite and positive")
    if not np.isfinite(frequency) or frequency <= 0 or frequency > 1 / (2 * dt):
        raise ValueError("valid maximum frequency must lie in (0, Nyquist]")
    peak = float(np.max(np.abs(values)))
    if peak == 0:
        return 0.0
    # A common amplitude scale cancels in the energy ratio and avoids squaring
    # very large or very small input amplitudes in their original units.
    spectrum = np.fft.rfft(values / peak)
    frequencies = np.fft.rfftfreq(values.size, d=dt)
    energy = np.abs(spectrum) ** 2
    if values.size % 2 == 0:
        energy[1:-1] *= 2
    else:
        energy[1:] *= 2
    total = float(np.sum(energy))
    return float(np.sum(energy[frequencies > frequency]) / total)


def synthesise_receiver(
    impulse_source: SourceSampling,
    receiver: SampledSignal,
    waveform: TargetWaveform,
    *,
    tail_taper_fraction: float = 0.0,
) -> tuple[SynthesisedReceiver, int, float]:
    """Convolve a receiver's discrete impulse response along time axis 0.

    Receiver arrays are ``(nt,)`` or ``(nt, ntraces)``. Division by the stored
    impulse amplitude defines a discrete convolution kernel, so no extra
    ``dt`` factor is applied. The full convolution is sliced from the source
    impulse index to remove its original delay and retain the receiver's
    sample count. Receiver timing metadata remains unchanged; source waveform
    evaluation has already been handled when sampling the target waveform.
    """

    source = impulse_source.signal
    if not np.isclose(source.dt, receiver.dt, rtol=0, atol=32 * np.finfo(float).eps * source.dt):
        raise ValueError("source and receiver sample intervals are different")
    if not np.isclose(source.dt, waveform.dt, rtol=0, atol=32 * np.finfo(float).eps * source.dt):
        raise ValueError("source and target-waveform sample intervals are different")
    if waveform.samples.ndim != 1 or waveform.samples.size != source.samples.size:
        raise ValueError("target waveform must have the same sample count as the impulse source")
    if not np.isfinite(tail_taper_fraction) or not 0 <= tail_taper_fraction <= 1:
        raise ValueError("tail_taper_fraction must lie in [0, 1]")

    impulse_index, impulse_amplitude = find_single_impulse(source.samples)
    tail_db = tail_relative_db(receiver.samples)
    impulse_output = apply_tail_taper(receiver.samples, tail_taper_fraction)
    target_shape = (waveform.samples.size,) + (1,) * (impulse_output.ndim - 1)
    full = fftconvolve(
        impulse_output / impulse_amplitude,
        waveform.samples.reshape(target_shape),
        mode="full",
        axes=0,
    )
    stop = impulse_index + receiver.samples.shape[0]
    if stop > full.shape[0]:
        pad = [(0, stop - full.shape[0])] + [(0, 0)] * (full.ndim - 1)
        full = np.pad(full, pad)
    samples = np.asarray(full[impulse_index:stop], dtype=np.float64)
    return (
        SynthesisedReceiver(
            input=receiver,
            samples=samples,
            impulse_tail_relative_db=tail_db,
        ),
        impulse_index,
        impulse_amplitude,
    )


def _receiver_selections(
    filename: str | Path,
    selections: list[tuple[str, str]] | tuple[tuple[str, str], ...] | None,
) -> tuple[tuple[str, str], ...]:
    available = list_receivers(filename)
    if selections is None:
        requested = tuple(
            (path, component) for path, components in available.items() for component in components
        )
        if not requested:
            raise ValueError(f"no receiver components are available in {filename}")
        return requested
    requested: list[tuple[str, str]] = []
    for path, component in selections:
        normalised = (
            load_receiver(filename, path, component).path.rsplit("/", 1)[0]
            if path.startswith(("name:", "study:"))
            else _normalise_path(path)
        )
        if normalised not in available or component not in available[normalised]:
            raise ValueError(
                f"receiver selection {normalised}:{component} is unavailable; "
                f"available receivers are {available}"
            )
        requested.append((normalised, component))
    if not requested:
        raise ValueError("at least one receiver component must be selected")
    return tuple(requested)


def synthesise_output(
    filename: str | Path,
    waveform: TargetWaveform,
    *,
    source_filename: str | Path | None = None,
    source_path: str | None = None,
    receiver_selections: list[tuple[str, str]] | tuple[tuple[str, str], ...] | None = None,
    tail_taper_fraction: float = 0.0,
    valid_max_frequency: float | None = None,
) -> SynthesisResult:
    """Synthesize selected receiver outputs for one target waveform."""

    receiver_file = Path(filename)
    source_file = Path(source_filename or filename)
    source = load_source_sampling(source_file, source_path)
    validate_single_active_source(source_file, source.signal.path)
    selections = _receiver_selections(receiver_file, receiver_selections)
    receivers: list[SynthesisedReceiver] = []
    impulse_index = 0
    impulse_amplitude = 0.0
    for path, component in selections:
        receiver = load_receiver(receiver_file, path, component)
        result, impulse_index, impulse_amplitude = synthesise_receiver(
            source,
            receiver,
            waveform,
            tail_taper_fraction=tail_taper_fraction,
        )
        receivers.append(result)
    energy = None
    if valid_max_frequency is not None:
        energy = waveform_energy_above(waveform.samples, waveform.dt, valid_max_frequency)
    return SynthesisResult(
        waveform=waveform,
        impulse_source=source,
        receivers=tuple(receivers),
        impulse_index=impulse_index,
        impulse_amplitude=impulse_amplitude,
        receiver_file=str(receiver_file),
        source_file=str(source_file),
        tail_taper_fraction=float(tail_taper_fraction),
        valid_max_frequency=None if valid_max_frequency is None else float(valid_max_frequency),
        energy_above_valid_band=energy,
    )


def _copy_attrs(source, destination) -> None:
    for key, value in source.attrs.items():
        destination.attrs[key] = value


def _copy_group_attrs(filename: str | Path, path: str, destination) -> None:
    with h5py.File(filename, "r") as source:
        if path in source:
            _copy_attrs(source[path], destination)


def _copy_trace_metadata(original, grid) -> None:
    """Keep acquisition metadata for the sources and receivers written to this grid."""
    source = original.get(grid.name.rstrip("/") + "/trace_metadata")
    if not isinstance(source, h5py.Group):
        return
    metadata = grid.create_group("trace_metadata")
    _copy_attrs(source, metadata)
    for name, item in source.items():
        if isinstance(item, h5py.Dataset):
            source.copy(item, metadata)
        elif name in grid and isinstance(grid[name], h5py.Group):
            selected = metadata.create_group(name)
            _copy_attrs(item, selected)
            for object_name in grid[name]:
                if object_name in item:
                    item.copy(object_name, selected)


def write_synthesised_output(filename: str | Path, result: SynthesisResult) -> Path:
    """Write a receiver-compatible HDF5 file, rejecting aliases of either input."""

    path = _validate_output_path(filename, (result.receiver_file, result.source_file))
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output_path(path) as temporary, h5py.File(
        result.receiver_file, "r"
    ) as original, h5py.File(temporary, "w") as output:
        _copy_attrs(original, output)
        output.attrs["Format"] = "gprMax impulse-response waveform synthesis"
        output.attrs["InputImpulseFile"] = result.receiver_file
        output.attrs["InputSourceFile"] = result.source_file
        output.attrs["ImpulseSourcePath"] = result.impulse_source.signal.path
        output.attrs["ImpulseIndex"] = result.impulse_index
        output.attrs["ImpulseAmplitude"] = result.impulse_amplitude
        output.attrs["TailTaperFraction"] = result.tail_taper_fraction
        output.attrs["Iterations"] = result.receivers[0].samples.shape[0]
        output.attrs["nsrc"] = 1
        output.attrs["nrx"] = len({item.input.path.rsplit("/", 1)[0] for item in result.receivers})
        if result.valid_max_frequency is not None:
            output.attrs["ValidMaximumFrequency"] = result.valid_max_frequency
            output.attrs["WaveformEnergyAboveValidBand"] = result.energy_above_valid_band

        source_path = _normalise_path(result.impulse_source.signal.path)
        source_group = output.require_group(source_path)
        _copy_group_attrs(result.source_file, source_path, source_group)
        excitation_path = f"{source_path}/excitation"
        excitation = output.require_group(excitation_path)
        _copy_group_attrs(result.source_file, excitation_path, excitation)
        excitation.attrs["WaveformID"] = result.waveform.id
        excitation.attrs["WaveformType"] = result.waveform.waveform_type
        excitation.attrs["WaveformEvaluationTimeOffset"] = result.waveform.evaluation_time_offset
        excitation.attrs["SourceStartTime"] = result.waveform.start_time
        excitation.attrs["SourceStopTime"] = (
            result.waveform.samples.size * result.waveform.dt
            if result.waveform.stop_time is None
            else result.waveform.stop_time
        )
        if result.waveform.amplitude is not None:
            excitation.attrs["WaveformAmplitude"] = result.waveform.amplitude
        if result.waveform.frequency is not None:
            excitation.attrs["WaveformFrequency"] = result.waveform.frequency
        if result.waveform.input_file:
            excitation.attrs["WaveformInputFile"] = result.waveform.input_file
        samples = excitation.create_dataset(
            "samples",
            data=result.waveform.samples,
            compression="gzip",
            shuffle=True,
        )
        samples.attrs["SampleCount"] = result.waveform.samples.size

        reference = output.create_group("impulse_reference")
        reference.attrs["SourcePath"] = source_path
        reference.attrs["SourceTimeSampleOffset"] = result.impulse_source.signal.time_offset
        reference.attrs[
            "WaveformEvaluationTimeOffset"
        ] = result.impulse_source.evaluation_time_offset
        reference.create_dataset(
            "source_samples",
            data=result.impulse_source.signal.samples,
            compression="gzip",
            shuffle=True,
        )

        for receiver in result.receivers:
            dataset_path = _normalise_path(receiver.input.path)
            group_path = dataset_path.rsplit("/", 1)[0]
            grid_path = group_path.rsplit("/rxs/", 1)[0]
            if grid_path:
                _copy_attrs(original[grid_path], output.require_group(grid_path))
            group = output.require_group(group_path)
            _copy_group_attrs(result.receiver_file, group_path, group)
            dataset = group.create_dataset(
                dataset_path.rsplit("/", 1)[1],
                data=receiver.samples,
                compression="gzip",
                shuffle=True,
            )
            with h5py.File(result.receiver_file, "r") as receiver_source:
                _copy_attrs(receiver_source[dataset_path], dataset)
            dataset.attrs["SynthesisedFromImpulse"] = True
            dataset.attrs["ImpulseTailRelativeDB"] = receiver.impulse_tail_relative_db
        # A selected subset retains original paths/BuildIndices, not a new
        # acquisition layout. Counts are local to each emitted grid namespace.
        grids = [output]
        if "subgrids" in output:
            grids.extend(output["subgrids"].values())
        for grid in grids:
            grid.attrs["nrx"] = len(grid.get("rxs", {}))
            _copy_trace_metadata(original, grid)
    return path
