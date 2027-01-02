"""Native port spectra at the requested DGTD observation frequencies."""

import numpy as np

from gprMax.ntff.conventions import engineering_dft
from gprMax.ntff.interface import combine_port_spectra, validate_identifier
from gprMax.ports import (
    PortPowerSpectrum,
    frequency_subset_indices,
    modal_port_power,
    terminal_incident_power_peak,
)

from .radiation_sources import check_port_ids
from .terminal_spectrum import applied_terminal_spectra


def _modal(port, identifier, frequencies):
    try:
        idx = frequency_subset_indices(port["frequency"][:], frequencies)
    except ValueError as exc:
        raise ValueError(
            "DGTD antenna frequencies must be present in every associated modal band"
        ) from exc
    modes = np.asarray(port.attrs["ModeIndices"])
    driven = np.flatnonzero(np.isin(modes, port.attrs.get("ExcitationModes", ())))
    a, b = (port[key][:][:, idx] for key in ("incident", "outgoing"))
    basis = port["power_basis_valid"][:][:, idx]
    # The full complex flux includes forward/backward interference in a
    # lossy guide. Only a scalar |S|² interpretation needs power_wave_valid.
    measured = port["coefficient_valid"][:][:, idx]
    matrix = port["power_matrix"][:][idx]
    cross = port["electric_cross_power_matrix"][:][idx]
    matrix_ok = port["power_matrix_valid"][:][idx]
    inc, acc, valid = modal_port_power(a, b, basis, measured, driven, matrix, cross, matrix_ok)
    if driven.size:
        valid &= port["incident_valid"][:][driven][:, idx].all(axis=0)
    missing = np.full(len(frequencies), np.nan + 1j * np.nan)
    return PortPowerSpectrum(
        port_id=identifier, source_type="EigenmodePort", reference_impedance=np.nan,
        frequency=frequencies, incident_voltage=missing, terminal_voltage=missing,
        terminal_current=missing, incident_power=inc, accepted_power=acc,
        mesh_valid=np.ones_like(valid), terminal_valid=valid, representation="modal_power_waves",
        mode_indices=tuple(modes), incident_modal_amplitudes=a, outgoing_modal_amplitudes=b,
        mode_power_matrix=matrix, mode_cross_power_matrix=cross,
        modal_valid=basis & measured & matrix_ok[None, :],
    )


def _terminal(port, identifier, frequencies, resolution):
    network = "Inetwork" in port
    if not network and "Itotal" not in port:
        raise ValueError(f"DGTD port {identifier!r} has no measured terminal current")
    current = port["Inetwork" if network else "Itotal"]
    time = port["time"][:]
    dt = port.attrs.get("SampleInterval")
    if dt is None:
        dt = time[1] - time[0]
    z = port.attrs["ReferenceImpedance"]

    def voltage(key):
        # A reaction current can end one sample before the hard voltage.
        return engineering_dft(port[key][:len(current)], frequencies, dt, time_offset=time[0])

    v = voltage("Vtotal")
    if "Vgenerator_applied" in port:
        # A gated pulse can lie entirely between two recorded output times.
        # Its terminal law uses the mean drive on the fine integration clock.
        trace = port["Vgenerator_applied"]
        values = trace[:]
        driven = np.any(values)
        generator = engineering_dft(
            values, frequencies, trace.attrs["SampleInterval"],
            time_offset=trace.attrs["TimeSampleOffset"],
        )
        if network:
            dv, di = port.attrs["GeneratorFeedthrough"]
            delta = generator - voltage("Vgenerator")
            v += dv * delta
            i = -voltage("Inetwork") + di * delta
            incoming = (v + z * i) / 2 if driven else np.zeros_like(v)
        elif port.attrs.get("MeasuredCurrent", False):
            i = voltage("Itotal")
            incoming = generator if "Vinc" in port else generator / 2
            v = 2 * incoming - z * i
        else:
            frill = "InnerConductorRadius" in port.attrs
            v, i, incoming = applied_terminal_spectra(
                v, voltage("Vgenerator") if frill else None, generator, z,
                matched="Vinc" in port, frill=frill,
            )
    else:
        i = engineering_dft(
            -current[:] if network else current[:], frequencies, dt,
            time_offset=time[0] + port.attrs.get("CurrentTimeSampleOffset", 0.0),
        )
        # Avoid cancellation of the measured fields at a weak or muted generator.
        # The reference wave of a passive termination is not an external drive.
        driven = not network or bool(port.attrs.get("WaveformID", ""))
        if "Vgenerator" in port:
            driven = driven and np.any(port["Vgenerator"][:])
        if not driven:
            incoming = np.zeros_like(v)
        elif "Vinc" in port:  # Matched transmission line or coaxial frill.
            incoming = voltage("Vinc")
        elif not network and port.attrs.get("Resistance", 0.0) > 0:
            incoming = voltage("Vgenerator") / 2
        else:  # A hard voltage constraint or a driven rational network.
            incoming = (v + z * i) / 2
    peak = 0.0
    if driven and "Vincident_spectrum" in port:
        peak = terminal_incident_power_peak(port["Vincident_spectrum"][:], z)
    mesh = np.ones(len(frequencies), bool)
    if port.attrs.get("SpectrumLimitMode") == "minimum_wavelength_cells":
        # Use the actual frequencies, including bins between native FFT samples.
        if resolution is not None:
            mesh = resolution >= port.attrs["MinimumWavelengthCells"]
        elif port.attrs["MeshFrequencyLimit"] > 0:
            mesh = frequencies <= port.attrs["MeshFrequencyLimit"]
    inc = abs(incoming) ** 2 / (2 * z)
    acc = 0.5 * (v * i.conj()).real
    return PortPowerSpectrum(
        port_id=identifier, source_type=port.attrs.get("SourceType", "Terminal"),
        reference_impedance=z, frequency=frequencies, incident_voltage=incoming,
        terminal_voltage=v, terminal_current=i, incident_power=inc, accepted_power=acc,
        mesh_valid=mesh, terminal_valid=np.isfinite(inc) & np.isfinite(acc),
        incident_power_peak=peak,
    )


def port_metrics(
    root, association, frequencies, *, op=None, floor_db=-40.0, image_count=1, complete=False
):
    """Share the adapter with single-port absorption and multi-port radiation."""
    frequencies = np.asarray(frequencies, dtype=float)
    groups = [root[name] for name in ("eigenmode_ports", "ports", "tls", "frills") if name in root]
    requested = association.port_ids
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("DGTD antenna normalization requires a nonempty list of distinct ports")
    if complete:
        check_port_ids(requested, [name for group in groups for name in group])
    spectra = []
    resolution = None
    for identifier in requested:
        validate_identifier("DGTD antenna port", identifier)
        matches = [group[identifier] for group in groups if identifier in group]
        if len(matches) != 1:
            raise ValueError(f"DGTD antenna port {identifier!r} is missing or ambiguous")
        port = matches[0]
        if "incident" in port:
            spectrum = _modal(port, identifier, frequencies)
        else:
            if (
                resolution is None and op is not None
                and port.attrs.get("SpectrumLimitMode") == "minimum_wavelength_cells"
            ):
                resolution = op.bulk.wavelength_resolution(op, frequencies)
            spectrum = _terminal(port, identifier, frequencies, resolution)
        spectra.append(spectrum)
    return combine_port_spectra(
        spectra, np.float64, np.complex128, floor_db=floor_db, image_count=image_count,
    )
