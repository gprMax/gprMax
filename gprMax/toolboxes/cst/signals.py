"""One-dimensional CST results from port waves and closed-surface flux."""

import numpy as np
from scipy.constants import c


def _ratio(a, b):
    b = np.asarray(b, complex)
    return np.divide(a, b, where=b != 0, out=np.full_like(b, np.nan))


def discrete_signals(project, curves, active):
    """Use peak phasors for 1 W incident on a single driven port."""
    references = {}
    for key, rows in curves.items():
        number = key[0]
        z = project.discrete[number].resistance
        freq, real, imag = np.asarray(rows).T
        s = real + 1j * imag
        references.setdefault(number, set()).update(freq)
        driven = active or number == key[2]
        if driven:
            label = f"Active Zin{number}" if active else f"Zin{number}"
            yield "Input Impedance", label, freq, z * _ratio(1 + s, 1 - s), "Ohm"
        # Active reflection alone does not specify the complex excitation weight.
        if active:
            continue
        label = f"Port {number} [{key[2]}]"
        a = float(driven)
        yield r"Discrete Ports\Voltages", label, freq, np.sqrt(2 * z) * (a + s), "V"
        yield r"Discrete Ports\Currents", label, freq, np.sqrt(2 / z) * (a - s), "A"
    for number, bins in references.items():
        z = project.discrete[number].resistance
        yield "Reference Impedance", f"ZRef {number}(1)", sorted(bins), np.full(len(bins), z), "Ohm"


def voltage_signals(number, voltage, reference, rows):
    """An ideal voltage port prescribes a peak voltage, independent of impedance."""
    freq, real, imag = np.asarray(rows).T
    label = f"Port {number} [{number}]"
    v = np.full(len(freq), voltage)
    yield r"Discrete Ports\Voltages", label, freq, v, "V"
    yield r"Discrete Ports\Currents", label, freq, _ratio(v, real + 1j * imag), "A"
    yield "Reference Impedance", f"ZRef {number}(1)", freq, np.full(len(freq), reference), "Ohm"


def balance_signals(project, curves, modal):
    """Only a complete power-wave column defines the outgoing power fraction."""
    channels = (
        {(p, 1) for p in project.discrete}
        if project.discrete else
        {(p, m) for p, port in project.ports.items() for m in range(1, port.modes + 1)}
    )
    for port, mode in sorted({key[2:] for key in curves}):
        column = [
            {f: re**2 + im**2 for f, re, im in curves[key]}
            for key in curves if key[2:] == (port, mode) and key not in modal
        ]
        if not column or len(column) != len(channels):
            continue
        freq = sorted(set.intersection(*(set(values) for values in column)))
        fraction = np.array([sum(values[f] for values in column) for f in freq])
        excitation = str(port) if all(m == 1 for _, m in channels) else f"{port}({mode})"
        yield "Balance", f"Balance [{excitation}]", freq, np.sqrt(fraction), "1"
        folder = rf"Power\Excitation [{excitation}]"
        yield folder, "Power Outgoing all Ports", freq, fraction, "W"


def mode_signals(number, mode, hz, beta, impedance, line=None):
    """DGTD uses exp(-j beta z). CST uses exp(-gamma z)."""
    label = f"{number}({mode})"
    freq = hz / 1e9
    gamma = 1j * beta
    yield r"Port Information\Gamma", label, freq, gamma, "1^1.:m^-1"
    effective = (beta * c / (2 * np.pi * hz)) ** 2
    yield r"Port Information\Effective Dielectric Constant", label, freq, effective, "1"
    attenuating = gamma.real > 0
    if attenuating.any():
        distance = np.log(100) / gamma.real[attenuating]
        yield r"Port Information\Distance (-40 dB)", label, freq[attenuating], distance, "m"
    wave = np.where(impedance != 0, impedance, np.nan)
    yield r"Port Information\Wave Impedance", label, freq, wave, "Ohm"
    if line is not None:
        yield r"Port Information\Line Impedance", label, freq, line, "Ohm"


def guide_signals(solution):
    for name, port in solution["eigenmode_ports"].items():
        number = int(name.removeprefix("port"))
        hz = port["frequency"][:]
        for j, mode in enumerate(port.attrs["ModeIndices"]):
            line = port["line_impedance"][j] if "line_impedance" in port else None
            yield from mode_signals(
                number, mode, hz, port["beta_rad_per_m"][j], port["mode_impedance"][j], line
            )


def scattering_signals(radiation):
    """The CST Huygens box lies outside the total-field region, in free space."""
    if "net_surface_power" not in radiation:
        return
    valid = radiation["rcs_valid"][:].astype(bool)
    incident = np.sum(abs(radiation["incident_electric"][:]) ** 2, axis=1)
    flux = radiation["net_surface_power"][:]
    valid &= (incident > 0) & (flux >= 0)
    freq = radiation["frequencies"][:][valid] / 1e9
    # Normalize to 1 V/m peak incident field. The incident intensity is 1/(2 eta).
    power = flux[valid] / incident[valid]
    yield r"Power\Excitation [pw]", "Power Scattered", freq, power, "W"
    area = 2 * radiation.attrs["impedance"] * power
    yield "Cross Sections", "Total RCS [pw]", freq, area, "m^2"


def efficiency_signals(excitation, frequencies, powers):
    for key, label in (("Accepted", "Rad."), ("Stimulated", "Tot.")):
        values = _ratio(powers["Radiated"], powers[key])
        yield "Efficiencies", f"{label} Efficiency [{excitation}]", frequencies / 1e9, values, "1"
