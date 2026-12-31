"""Axis-aligned CST wires and linear lumped elements on a DGTD domain."""

import csv
from dataclasses import dataclass

import h5py
import numpy as np
from scipy.special import dawsn

import gprMax as g
from gprMax.ports import DEFAULT_INCIDENT_FLOOR_DB


@dataclass(frozen=True)
class Terminal:
    p1: tuple
    p2: tuple
    resistance: float
    inductance: float = 0
    capacitance: float = 0
    series: bool = False
    voltage: float | None = None


def admittance(load):
    """Realise 1/(R+sL+1/sC) or 1/R+1/sL+sC, omitting absent branches."""
    r, l, c = load.resistance, load.inductance, load.capacitance
    if min(r, l, c) < 0 or not any((r, l, c)):
        raise ValueError("CST lumped elements require nonnegative RLC and at least one component")
    if not load.series or sum(v > 0 for v in (r, l, c)) == 1:
        return dict(
            conductance=1 / r if r else 0,
            capacitance=c,
            poles=(0,) if l else (),
            residues=(1 / l,) if l else (),
        )
    if not l:
        return dict(conductance=1 / r, poles=(-1 / (r * c),), residues=(-1 / (r * r * c),))
    if not c:
        return dict(poles=(-r / l,), residues=(1 / l,))
    half = -r / (2 * l)
    root = np.lib.scimath.sqrt(half**2 - 1 / (l * c))
    if abs(root) <= 1e-8 * abs(half):
        raise ValueError("A repeated series RLC pole requires a higher-order network model")
    p = half + root if half == 0 or np.iscomplexobj(root) else 1 / (l * c * (half - root))
    q = half - root
    return dict(poles=(p, q), residues=(p / (l * (p - q)), q / (l * (q - p))))


def _feed_geometry(domain, project, number, feed, width):
    """Optionally replace the ideal line by a square, vacuum-filled DGTD gap."""
    if width is None:
        return dict(p1=feed.p1, p2=feed.p2), 1
    if not np.isfinite(width) or width <= 0:
        raise ValueError("A volume feed requires a positive finite width")
    delta = np.subtract(feed.p2, feed.p1)
    axis = int(np.argmax(abs(delta)))
    transverse = (delta == 0) * width / 2
    lo = np.minimum(feed.p1, feed.p2) - transverse
    hi = np.maximum(feed.p1, feed.p2) + transverse
    for box in project.solids.values():
        overlap = np.minimum(hi, box.hi) - np.maximum(lo, box.lo)
        if box.material.lower() != "vacuum" and np.all(overlap > 1e-12):
            raise ValueError(f"Volume feed {number} intersects {box.name}")
    tag = f"cst_gap_{number}"
    domain.add(g.Box(p1=tuple(lo), p2=tuple(hi), material_id="free_space", tag=tag))
    return dict(gap=tag, polarisation="xyz"[axis]), np.sign(delta[axis])


def add_terminals(domain, project, drives, feed_widths=None):
    feed_widths = feed_widths or {}
    if set(feed_widths) - project.discrete.keys():
        raise ValueError("Only discrete ports support a volume feed")
    if (project.discrete or project.loads) and any(v != "none" for v in project.symmetry.values()):
        raise ValueError("CST line terminals require a full model without symmetry")

    for i, load in enumerate(project.loads):
        name = f"cst_load_{i}"
        if load.resistance and not load.inductance and not load.capacitance:
            # A resistor is an unconstrained current load. Adjacent wires may
            # share a tetrahedron without a coupled voltage constraint.
            domain.add(g.Waveform(wave_type="ricker", amp=0, freq=sum(project.band) / 2, id=name))
            domain.add(
                g.VoltageSource(
                    p1=load.p1,
                    p2=load.p2,
                    resistance=load.resistance,
                    waveform_id=name,
                    id=name,
                )
            )
            continue
        domain.add(g.RationalNetwork(id=name, **admittance(load)))
        domain.add(g.NetworkTerminal(p1=load.p1, p2=load.p2, network_id=name, id=f"load_{i}"))
    if not project.discrete:
        return
    if set(drives) - {(n, 1) for n in project.discrete}:
        raise ValueError("Discrete ports have one mode per terminal")
    centre = sum(project.band) / 2
    coherent = any(phase or delay for _, phase, delay in drives.values())
    for number, feed in sorted(project.discrete.items()):
        amplitude, phase, delay = drives.get((number, 1), (0, 0, 0))
        name = f"cst_line_{number}"
        geometry, sign = _feed_geometry(domain, project, number, feed, feed_widths.get(number))
        amplitude *= sign
        if feed.voltage is not None:
            amplitude *= feed.voltage
        if coherent:
            domain.add(
                g.Waveform(
                    wave_type="user",
                    id=name,
                    user_func=_phased_pulse(centre, amplitude, phase, delay),
                )
            )
        else:
            domain.add(g.Waveform(wave_type="ricker", amp=amplitude, freq=centre, id=name))
        if feed.voltage is not None:
            domain.add(g.VoltageSource(**geometry, resistance=0, waveform_id=name, id=name))
        else:
            domain.add(g.TransmissionLine(**geometry, resistance=feed.resistance, waveform_id=name))


def _phased_pulse(frequency, amplitude, phase, delay):
    """Rotate the positive-frequency Ricker spectrum using its Hilbert transform."""
    phi = np.deg2rad(phase)
    real = amplitude * np.cos(phi)
    imag = amplitude * np.sin(phi) * 2 / np.sqrt(np.pi)

    def pulse(t):
        x = np.pi * (frequency * (t - delay) - 3)
        y = 1 - 2 * x * x
        return float(real * y * np.exp(-x * x) - imag * (x + y * dawsn(x)))

    return pulse


def _dft(values, times, frequencies):
    dt = times[1] - times[0]
    return np.array([np.dot(values, np.exp(-2j * np.pi * f * times)) * dt for f in frequencies])


def _incident(line, frequencies):
    if "Vgenerator_applied" in line:
        signal = line["Vgenerator_applied"]
        times = (
            signal.attrs["TimeSampleOffset"]
            + np.arange(len(signal)) * signal.attrs["SampleInterval"]
        )
    else:
        signal, times = line["Vinc"], line["time"][:]
    inc = _dft(signal[:], times, frequencies)
    peak = np.abs(np.fft.rfft(signal[:])).max() * (times[1] - times[0])
    if not peak:
        raise ValueError("Discrete source has no incident energy")
    return inc, peak * 10 ** (DEFAULT_INCIDENT_FLOOR_DB / 20)


def terminal_column(directory, project, sources, points):
    """Evaluate power waves at exact sweep bins using each line's own Z0."""
    frequencies = np.linspace(*project.band, points)
    ports = sorted(project.discrete)
    active = len(sources) > 1
    path = directory / (
        "simulation_active_sparameters.csv" if active else "simulation_sparameters.csv"
    )
    with h5py.File(directory / "simulation.h5") as f, path.open("w", newline="") as out:
        writer = csv.writer(out)
        keys = (
            ("port", "mode", "active_S_real", "active_S_imag")
            if active
            else (
                "source_port",
                "source_mode",
                "destination_port",
                "destination_mode",
                "S_real",
                "S_imag",
            )
        )
        writer.writerow(("frequency_hz", *keys, "power_wave_valid", "coefficient_valid"))
        lines = {number: f[f"tls/tl{i}"] for i, number in enumerate(ports, 1)}
        for source in sources:
            drive = lines[source]
            inc, threshold = _incident(drive, frequencies)

            def orientation(number):
                feed = project.discrete[number]
                return -1 if lines[number].attrs.get("GapVolumeGroup") and feed.p1 > feed.p2 else 1

            inc *= orientation(source)
            for number in [source] if active else ports:
                line = lines[number]
                v = _dft(line["Vtotal"][:], line["time"][:], frequencies)
                v *= orientation(number)
                reflected = v - inc if source == number else v
                factor = np.sqrt(
                    project.discrete[source].resistance / project.discrete[number].resistance
                )
                labels = (number, 1) if active else (source, 1, number, 1)
                for hz, a, b in zip(frequencies, inc, reflected):
                    valid = abs(a) >= threshold and hz <= min(
                        drive.attrs["MeshFrequencyLimit"],
                        line.attrs["MeshFrequencyLimit"],
                    )
                    coeff = factor * b / a if valid else complex(np.nan, np.nan)
                    writer.writerow((hz, *labels, coeff.real, coeff.imag, int(valid), int(valid)))
