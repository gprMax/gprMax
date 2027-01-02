"""Export single-drive S columns and coherent multi-drive reflection coefficients."""

import csv
from pathlib import Path

import numpy as np

from gprMax.eigenmode_ports import (
    INCIDENT_FLOOR_DB,
    _complex_csv_fields,
    _incident_ratio_valid,
    power_matrix_valid,
)

from .modal_drives import plot_drives


def modal_power_matrices(cross, propagating, checks):
    """Validate net flux independently of the scalar power-wave convention."""
    matrix = (cross + cross.conj().swapaxes(1, 2)) / 2
    valid = power_matrix_valid(matrix, propagating, matrix.real.dtype)
    if checks:
        passed = np.stack([check["passed"] for check in checks])
        valid &= (~propagating.T | passed).all(axis=1)
    return matrix, valid


def _write_port(group, port, spectra, response_type, matrix, matrix_valid):
    v, i, a, b, physical, impedance = spectra
    group.attrs.update(
        Direction=port.direction,
        Normal=port.normal,
        ModeIndices=port.indices,
        IsSource=bool(port.drives),
        Mode=port.mode_name,
        P1=port.corners[0],
        P2=port.corners[1],
        BandMinHz=port.band.fmin,
        BandMaxHz=port.band.fmax,
        SpectralThreshold=port.band.spectral_threshold,
        IncidentFloorDB=INCIDENT_FLOOR_DB,
        Tracking="auto",
        Normalization="reciprocal traveling-wave coefficients",
        ResponseType=response_type,
        LaunchOffset_m=port.launch_offset,
    )
    group["beta_rad_per_m"] = port.beta
    group["beta_rad_per_m"].attrs["Units"] = "rad/m"
    group["power_basis_valid"] = port.propagating
    group["electric_cross_power_matrix"] = port.cross_power
    group["power_matrix"] = matrix
    group["power_matrix_valid"] = matrix_valid
    group["tracking_overlap"] = port.overlap
    group["tracking_frequency"] = port.tracking_frequencies
    if np.any(np.isfinite(port.line_impedance)):
        group["line_impedance"] = port.line_impedance
    if port.drives:
        if len(port.drives) == 1:
            group.attrs["ExcitationMode"] = port.drives[0].mode
        group.attrs.update(
            ExcitationModes=[d.mode for d in port.drives],
            DriveAmplitudes=[d.amplitude for d in port.drives],
            DrivePowers=[d.amplitude**2 for d in port.drives],
            DrivePhasesDegrees=[d.phase_deg for d in port.drives],
            DriveDelays=[d.delay_s for d in port.drives],
            DriveWaveformIDs=[d.waveform for d in port.drives],
        )
    port.write_termination(group)
    port.write_diagnostics(group)
    group["electric_coefficient_spectrum"], group["magnetic_coefficient_spectrum"] = v, i
    group["frequency"], group["mode_impedance"] = port.band.dft_frequencies, impedance
    group["incident"], group["outgoing"] = a, b
    group["coefficient_valid"], group["power_wave_valid"] = physical, port.power_valid
    incident_valid = np.array(
        [_incident_ratio_valid(*vals) for vals in zip(a, physical, port.propagating)]
    )
    group["incident_valid"] = incident_valid
    group["frequency"].attrs["Units"] = group["tracking_frequency"].attrs["Units"] = "Hz"
    for key in ("incident", "outgoing", "tracking_overlap", "coefficient_valid", "power_wave_valid"):
        group[key].attrs["AxisOrder"] = "mode,frequency"
    for key in ("power_matrix", "electric_cross_power_matrix"):
        group[key].attrs["AxisOrder"] = "frequency,mode,mode"
    return incident_valid


def _write_csv(prefix, ports, results, source):
    """Use the FDTD column order and units, including independent validity flags."""
    prefix = Path(prefix)
    suffix = "sparameters" if source is not None else "active_sparameters"
    path = prefix.with_name(f"{prefix.name}_{suffix}.csv")
    key = "S" if source is not None else "active_S"
    labels = [key + "_" + s for s in ("real", "imag", "magnitude", "magnitude_db", "phase_deg")]
    labels.append("coefficient_magnitude_squared")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if source is not None:
            writer.writerow(
                (
                    "frequency_hz",
                    "source_port",
                    "source_mode",
                    "destination_port",
                    "destination_mode",
                    *labels,
                    "power_wave_valid",
                    "coefficient_valid",
                )
            )
        else:
            writer.writerow(
                (
                    "frequency_hz",
                    "port",
                    "mode",
                    *labels,
                    "coefficient_valid",
                    "power_wave_valid",
                    "drive_amplitude",
                    "drive_power",
                    "drive_phase_deg",
                    "drive_delay_s",
                )
            )
        for port in ports:
            values, valid, power = results[port.number]
            drives = {d.mode: d for d in port.drives}
            for row, mode in enumerate(port.indices):
                if source is None and mode not in drives:
                    continue
                for index, frequency in enumerate(port.band.dft_frequencies):
                    fields = _complex_csv_fields(values[row, index])
                    cv, pv = int(valid[row, index]), int(power[row, index])
                    if source is not None:
                        writer.writerow(
                            (
                                frequency,
                                source.number,
                                source.drives[0].mode,
                                port.number,
                                mode,
                                *fields,
                                pv,
                                cv,
                            )
                        )
                    else:
                        drive = drives[mode]
                        writer.writerow(
                            (
                                frequency,
                                port.number,
                                mode,
                                *fields,
                                cv,
                                pv,
                                drive.amplitude,
                                drive.amplitude**2,
                                drive.phase_deg,
                                drive.delay_s,
                            )
                        )


def write_modal_results(h5, ports, dt, count, additional_drive, output_prefix=None):
    """Write modal waves and ratios over all monitored modes and frequency bins.

    One isolated drive yields an S column. When drives are simultaneous, each
    driven mode is normalized by its own incident wave. An undriven channel
    can have nonzero incident power from reflections and still has no active S.
    """
    spectra = {p.number: p.spectra(dt, count) for p in ports}
    channels = [p for p in ports for _ in p.drives]
    source = channels[0] if len(channels) == 1 and not additional_drive else None
    response_type = "s_parameter_column" if source else "driven" if channels else "passive"
    results = {}
    matrices, wave_valid = {}, {}
    for port in ports:
        matrix, matrix_valid = modal_power_matrices(
            port.cross_power, port.propagating, port.checks
        )
        matrices[port.number] = matrix, matrix_valid
        # A complex or non-orthogonal basis can carry real power even when
        # individual squared amplitudes cannot be interpreted as powers.
        wave_valid[port.number] = matrix_valid & (~port.propagating | port.power_valid).all(axis=0)
    for port in ports:
        group = h5.create_group(f"eigenmode_ports/port{port.number}")
        record = spectra[port.number]
        incident_valid = _write_port(group, port, record, response_type, *matrices[port.number])
        if not channels:
            continue
        if output_prefix is not None and any(d.plot_waveform for d in port.drives):
            plot_drives(
                output_prefix,
                port.number,
                port.drives,
                port.band,
                port.plot_samples,
                dt,
                len(channels),
            )
        _, _, incident, outgoing, physical, _ = record
        if source is not None:
            key = "S"
            row = source.indices.index(source.drives[0].mode)
            reference = spectra[source.number]
            incident = reference[2][row]
            ref_power = source.power_valid[row]
            valid = physical & _incident_ratio_valid(incident, reference[4][row], source.propagating[row])
            power = valid & port.power_valid & ref_power & wave_valid[source.number]
        else:
            key = "active_S"
            driven = np.isin(port.indices, [d.mode for d in port.drives])[:, None]
            group["active_S_driven"] = np.broadcast_to(driven, outgoing.shape).astype(np.uint8)
            valid = physical & incident_valid & driven
            power = valid & port.power_valid
        power &= wave_valid[port.number]
        values = np.full_like(outgoing, complex(np.nan, np.nan))
        np.divide(outgoing, incident, out=values, where=valid)
        group[key] = values
        group[key].attrs["AxisOrder"] = "mode,frequency"
        group["coefficient_valid_" + key] = valid
        group["power_wave_valid_" + key] = power
        if source is not None and len(port.indices) == 1:
            name = f"S{port.number}{source.number}"
            group[name], group[f"valid_{name}"] = values[0], valid[0]
        results[port.number] = values, valid, power
    if channels and output_prefix is not None:
        _write_csv(output_prefix, ports, results, source)
