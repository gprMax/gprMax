"""Terminal-plane spectra for DG voltage, line and network feeds."""

import numpy as np

from gprMax.ports import (
    DEFAULT_INCIDENT_FLOOR_DB,
    DEFAULT_MINIMUM_WAVELENGTH_CELLS,
    _safe_complex_divide,
    terminal_mesh_band,
)


def applied_terminal_spectra(voltage, instantaneous, applied, resistance, *, matched, frill):
    """Form power waves from the actual drive, preserving measured voltage response."""
    incident = applied if matched else applied / 2
    if frill:
        # The reported frill voltage includes twice the prescribed incident wave.
        voltage = voltage + 2 * (applied - instantaneous)
    return voltage, (2 * incident - voltage) / resistance, incident


def applied_fft(values, step, dt, count, frequencies):
    """Interval means are centred half a fine tick after the first field sample."""
    spectrum = step * np.fft.rfft(values, n=round(dt / step) * count)[:len(frequencies)]
    return spectrum * np.exp(-1j * np.pi * frequencies * step)


def terminal_spectrum(
    op, voltage, current, dt, reference, limit, *, samples=None, current_offset=0.0,
    network=False, driven=True, incident_voltage=None, applied_voltage=None,
    applied_dt=None, matched=False, frill=False, measured=False, network_drive=None,
):
    """Current enters the EM domain. Apply its actual sampling time before forming waves."""
    count = samples or len(voltage)
    frequency = np.fft.rfftfreq(count, dt)
    resolution = op.bulk.wavelength_resolution(op, frequency)
    full = limit == "nyquist"
    minimum = DEFAULT_MINIMUM_WAVELENGTH_CELLS if full else limit
    mesh, last, _ = terminal_mesh_band(frequency, resolution, minimum)
    keep = slice(None) if full else slice(0, last + 1)
    f, mesh = frequency[keep], mesh[keep]
    v, i = (dt * np.fft.rfft(x, n=count)[keep] for x in (voltage, current))
    if current_offset:
        i *= np.exp(-2j * np.pi * f * current_offset)
    if applied_voltage is not None:
        # Keep exactly the output bins, including zero-padding for a stopped study.
        # The applied history ends at the last observed sample, with no extra step.
        applied = applied_fft(applied_voltage, applied_dt, dt, count, f)
    if network_drive is not None:
        generator, (dv, di) = network_drive
        generator_spectrum = dt * np.fft.rfft(generator, n=count)[keep]
        if applied_voltage is not None:
            delta = applied - generator_spectrum
            v += dv * delta
            i += di * delta
            generator_spectrum = applied
    if applied_voltage is not None and not network:
        if measured:
            inc = applied if matched else applied / 2
            v = 2 * inc - reference * i
        else:
            instantaneous = dt * np.fft.rfft(incident_voltage, n=count)[keep] if frill else None
            v, i, inc = applied_terminal_spectra(
                v, instantaneous, applied, reference, matched=matched, frill=frill
            )
        ref = v - inc
    elif incident_voltage is None:
        inc, ref = (v + reference * i) / 2, (v - reference * i) / 2
    else:
        # A matched source specifies the incident wave exactly. Subtracting
        # two response spectra can manufacture a drive from roundoff.
        inc = dt * np.fft.rfft(incident_voltage, n=count)[keep]
        ref = v - inc
    peak = abs(inc).max(initial=0)
    db = np.full_like(f, -np.inf)
    nonzero = abs(inc) > 0
    db[nonzero] = 20 * np.log10(abs(inc[nonzero]) / peak)
    source = driven & (db >= DEFAULT_INCIDENT_FLOOR_DB)
    s11, sok = _safe_complex_divide(ref, inc, complex)
    zin, zok = _safe_complex_divide(v, i, complex)
    yin, yok = _safe_complex_divide(i, v, complex)
    # A passive network still has a measurable impedance when driven elsewhere.
    reliable = mesh if network else mesh & source
    tail = np.max(abs(voltage[-max(1, len(voltage) // 20):]))
    tail_db = 20 * np.log10(tail / np.max(abs(voltage))) if tail else -np.inf
    result = dict(
        frequency=f, s11=s11, zin=zin, yin=yin, source_valid=source, mesh_valid=mesh,
        gap_correction_valid=np.ones_like(mesh), valid_s11=mesh & source & sok,
        valid_zin=reliable & zok, valid_yin=reliable & yok, incident_relative_db=db,
        cells_per_minimum_wavelength=resolution[keep], tail_relative_db=tail_db,
    )
    if network_drive is not None:
        result["generator_spectrum"] = generator_spectrum
    metadata = dict(
        GapCorrection="none", TailRelativeLevelDB=tail_db, IncidentFloorDB=DEFAULT_INCIDENT_FLOOR_DB,
        MinimumWavelengthCells=minimum, SpectrumLimitMode="nyquist" if full else "minimum_wavelength_cells",
        MeshFrequencyLimit=frequency[last], NyquistFrequency=0.5 / dt,
        IndependentFrequencyResolution=1 / (len(voltage) * dt), Window="rectangular",
        SampleInterval=dt, CurrentTimeSampleOffset=current_offset,
    )
    if applied_voltage is not None:
        metadata.update(
            GeneratorSpectrumSampling="interval_mean",
            GeneratorSampleInterval=applied_dt,
            GeneratorTimeSampleOffset=applied_dt / 2,
        )
    return v, i, inc, ref, result, metadata
