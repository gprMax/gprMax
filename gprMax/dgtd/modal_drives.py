"""Coherent excitation of several modal channels on one physical DG aperture."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gprMax.eigenmode_config import EigenmodeBandpassWaveform, modal_index


@dataclass(frozen=True)
class ModalDrive:
    """One-based channel and its amplitude, phase in degrees and delay in seconds."""

    mode: int
    waveform: str
    amplitude: float
    phase_deg: float
    delay_s: float
    plot_waveform: bool

    def factor(self, bins):
        return self.amplitude * np.exp(
            1j * (np.deg2rad(self.phase_deg) - 2 * np.pi * bins * self.delay_s)
        )


def group_drives(excitations):
    """Validate distinct (port, mode) pairs sharing a common base waveform."""
    drives = {}
    names = set()
    for obj in excitations:
        p = obj.kwargs
        number = modal_index(p.get("port"), "port")
        mode = modal_index(p.get("mode"), "mode")
        channels = drives.setdefault(number, [])
        if any(d.mode == mode for d in channels):
            raise ValueError(f"Duplicate DG waveguide excitation on port {number}, mode {mode}")
        if "amplitude" in p and "power" in p:
            raise ValueError("EigenmodeExcitation accepts amplitude or power")
        power = float(p.get("power", 1))
        if not np.isfinite(power) or power <= 0:
            raise ValueError("EigenmodeExcitation power must be positive")
        amplitude = float(p.get("amplitude", np.sqrt(power)))
        phase, delay = float(p.get("phase_deg", 0)), float(p.get("delay_s", 0))
        if not np.isfinite([amplitude, phase, delay]).all() or amplitude == 0:
            raise ValueError("Invalid eigenmode excitation amplitude, phase or delay")
        name = p.get("waveform", "auto")
        if not isinstance(name, str) or not name:
            raise ValueError("EigenmodeExcitation waveform must be a waveform ID or 'auto'")
        name = "auto" if name.lower() == "auto" else name
        names.add(name)
        plot = p.get("plot_waveform")
        if plot is not None and not isinstance(plot, (bool, np.bool_)):
            raise ValueError("EigenmodeExcitation plot_waveform must be True, False or None")
        channels.append(ModalDrive(mode, name, amplitude, phase, delay, bool(plot)))
    if len(names) > 1:
        raise ValueError("Simultaneous DG eigenmode excitations must use one base waveform")
    return drives


def study_band(band, excitations, drives, dt, steps, waveforms):
    """All ports in a modal sweep need the same guard range in every column."""
    if len(excitations) == 1 and getattr(excitations[0], "_reusable_study", False):
        band._study_samples = base_samples(next(iter(drives.values())), band, dt, steps, waveforms)
        band._study_banks = getattr(excitations[0], "_dgtd_banks", None)
    return band


def study_bank(band, op, port, element_order, build):
    """Reuse a pristine tracked basis per aperture and mesh within a fixed study."""
    cache = getattr(band, "_study_banks", None)
    if cache is None:
        return build()
    mesh = op.mesh.mesh_hash if hasattr(op, "perimeter") else op.mesh_hash
    key = (port, mesh, op.spec.order, element_order, band.significant_range)
    if key not in cache:
        cache[key] = build()
    # Projection and TE orientation update frame arrays in place, and the 3D
    # runtime releases the frames once it has built its observation rows.
    return deepcopy(cache[key])


def launch_samples(drives, band, dt, steps, waveforms, *, fields_only):
    """Use the transient source plan in previews whenever the record permits."""
    from gprMax.eigenmode_config import InsufficientDriveWindow

    if not drives:
        return None
    try:
        return base_samples(drives, band, dt, steps, waveforms)
    except InsufficientDriveWindow:
        if not fields_only or any(d.plot_waveform for d in drives):
            raise
        return None


def base_samples(drives, band, dt, iterations, waveforms):
    """Sample the common incident envelope once for an aperture."""
    if hasattr(band, "_study_samples"):
        return band._study_samples
    name = drives[0].waveform
    if name == "auto":
        waveform = EigenmodeBandpassWaveform(
            band_id=band.id,
            fmin=band.fmin,
            fmax=band.fmax,
            amplitude=1.0,
            dt=dt,
            sample_count=iterations,
            spectral_threshold=band.spectral_threshold,
            transition=band.transition,
        )
        band.significant_range = (waveform.significant_low, waveform.significant_high)
        return waveform.samples
    else:
        if name not in waveforms:
            raise ValueError(f"Unknown DG eigenmode drive waveform {name!r}")
        waveform = waveforms[name]
        band.resolve_spectrum(
            SimpleNamespace(dt=dt, iterations=iterations), waveform, generated_waveform=False
        )
    times = np.arange(iterations) * dt
    return np.array([waveform.calculate_value(t, dt) for t in times], dtype=float)


def drive_bins(samples, dt):
    """Positive-frequency grid of the zero-padded modal synthesis."""
    return np.fft.rfftfreq(1 << (2 * len(samples) - 1).bit_length(), dt)


def drive_signals(samples, dt, frequencies, coefficients, drives=None):
    """Combine complex sheets on positive-frequency bins before stepping.

    Rows of the factored lift are ordered by frequency, then drive. Interpolate
    each modal profile before applying its phase and true time delay. An
    inverse FFT per independent real sheet recovers a real Maxwell source.
    """
    bins = drive_bins(samples, dt)
    nfft = 2 * (len(bins) - 1)
    spectrum = np.fft.rfft(samples, nfft)
    if drives is None:
        drives = (ModalDrive(1, "auto", 1.0, 0.0, 0.0, False),)
    weights = []
    for drive in drives:
        if abs(drive.delay_s) >= len(samples) * dt:
            raise ValueError("DG eigenmode drive delay must be shorter than the time record")
        weights.append(spectrum * drive.factor(bins))
    profiles = coefficients.reshape(len(frequencies), len(drives), -1)
    for column in range(profiles.shape[-1]):
        response = sum(
            weight * np.interp(bins, frequencies, profiles[:, i, column])
            for i, weight in enumerate(weights)
        )
        yield np.fft.irfft(response, nfft)[: len(samples)]


def plot_drives(prefix, number, drives, band, samples, dt, drive_count):
    """Plot each selected input with the same padded transform as the sheet."""
    from gprMax.eigenmode_plotting import plot_eigenmode_excitation

    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for drive in drives:
        if not drive.plot_waveform:
            continue
        suffix = f"_Port{number}_Mode{drive.mode}" if drive_count > 1 else ""
        signal = next(drive_signals(samples, dt, [0], np.ones((1, 1)), [drive]))
        plot_eigenmode_excitation(
            samples=signal,
            dt=dt,
            dft_frequencies=band.dft_frequencies,
            band_start=band.fmin,
            band_stop=band.fmax,
            spectral_threshold=band.spectral_threshold,
            port_index=number,
            waveform_id=drive.waveform,
            output_path=prefix.with_name(f"{prefix.name}_EigenmodeExcitation{suffix}.png"),
        )
