"""Axis-aligned CST edge ports, rectangular face ports and linear lumped elements."""

import csv
from dataclasses import asdict, dataclass, replace

import h5py
import numpy as np
from scipy.constants import c as speed_of_light
from scipy.special import dawsn

import gprMax as g
from gprMax.dgtd.feed import (
    gap_spacing_limit,
    line_dimensions,
    spacing_limit,
    square_bounds,
)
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
    face_axis: int | None = None
    face_width: float | None = None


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


@dataclass(frozen=True)
class Feed:
    tag: str
    axis: int
    start: tuple
    end: tuple
    radius: float | None = None
    width: float | None = None
    limited_by: str | None = None
    face_axis: int | None = None
    support: float | None = None

    @property
    def line(self):
        return self.radius is not None

    @property
    def sheet(self):
        return self.face_axis is not None

    @property
    def bounds(self):
        if self.face_axis is None:
            return square_bounds(self.start, self.end, self.axis, 2 * self.radius)
        pad = np.zeros(3)
        pad[self.face_axis] = self.width / 2
        return np.array(
            [np.minimum(self.start, self.end) - pad, np.maximum(self.start, self.end) + pad]
        )

    @property
    def description(self):
        if self.radius is not None:
            return f"{self.tag} line radius {self.radius:g} m"
        return f"{self.tag} sheet width {self.width:g} m"

    def add(self, domain):
        if self.line:
            return dict(p1=self.start, p2=self.end, radius="auto")
        lo, hi = self.bounds
        domain.add_sheet_gap(self.tag, lo, hi)
        return dict(gap=self.tag, polarisation="xyz"[self.axis])


def _conductor(solid, params):
    return (solid.material.lower() == "pec" or params.get("boundary") == "pec"
            or "conductivity" in params or "resistance" in params)


def _fit_line(feed, project, neighbors, frequency):
    """Use the same contact and spacing rules as the native DGTD line."""
    from gprMax.cad.query import contact_width

    width, reason = 8 * feed.radius, None
    for solid in project.ordered_solids():
        material = project.materials.get(solid.material, {})
        if not _conductor(solid, material):
            continue
        limit = contact_width(solid.cad().shape(), feed.start, feed.end, feed.axis)
        if limit < width:
            width, reason = limit, f"contact with {solid.name}"
    for other in neighbors:
        if feed is other or feed.axis != other.axis:
            continue
        if other.line:
            limit = spacing_limit(feed.start, feed.end, feed.axis, other.start, other.end)
        else:
            limit = gap_spacing_limit(feed.start, feed.end, feed.axis, *other.bounds)
        if limit <= 0:
            raise ValueError(f"{feed.tag} overlaps {other.tag}. No space for a finite feed.")
        if limit < width:
            width, reason = limit, f"spacing to {other.tag}"
    radius, support = line_dimensions(
        frequency, abs(feed.end[feed.axis] - feed.start[feed.axis]), width / 2, "auto"
    )
    return replace(feed, radius=radius, support=support, limited_by=reason)


def _overlaps(a, b):
    """Allow touching boundaries. A zero-width coordinate can lie inside a solid."""
    a, b = np.asarray(a), np.asarray(b)
    # Strict inequalities let a sheet touch a box. Coplanar sheets can
    # still overlap in the other two dimensions.
    inside = (a[1] > b[0] + 1e-12) & (b[1] > a[0] + 1e-12)
    coplanar = (a[0] == a[1]) & (b[0] == b[1]) & (abs(a[0] - b[0]) <= 1e-12)
    return np.all(inside | coplanar)


def _face_feed(project, number, wire):
    """Preserve the picked sheet width and check both contacts."""
    from gprMax.cad.query import contact_width

    axis = int(np.argmax(abs(np.subtract(wire.p2, wire.p1))))
    width, side = wire.face_width, wire.face_axis
    tag = f"cst_gap_{number}"
    if (
        side not in (0, 1, 2)
        or side == axis
        or width is None
        or not np.isfinite(width)
        or width <= 0
    ):
        raise ValueError(f"{tag} requires a positive face width perpendicular to the port axis")
    for solid in project.ordered_solids():
        params = project.materials.get(solid.material, {})
        if not _conductor(solid, params):
            continue
        limit = contact_width(solid.cad().shape(), wire.p1, wire.p2, axis, side=side, width=width)
        if width > limit + 1e-10:
            raise ValueError(f"{tag} picked face width extends beyond the contact on {solid.name}")
    return Feed(tag, axis, wire.p1, wire.p2, width=width, face_axis=side)


def _intersects(feed, solid):
    """Check the finite feed against the actual body, including slots and bores."""
    if not _overlaps(feed.bounds, (solid.lo, solid.hi)):
        return False
    from gprMax.cad import CADGeometry, occ

    if feed.line:
        gap = CADGeometry.cylinder(feed.start, feed.end, feed.radius)
    else:
        lo, hi = feed.bounds
        delta = np.eye(3)[feed.axis] * (hi - lo)
        gap = CADGeometry.polygon([lo, lo + delta, hi, hi - delta])
    common = occ.boolean("intersect", gap.shape(), [solid.cad().shape()], simplify=False).Shape()
    return occ.dimension(common) == min(solid.dimension, gap.dimension)


def resolve_feeds(project):
    """Fit sheets and wavelength-based lines independently of mesh and DFT bins."""
    terminals = []
    radius = speed_of_light / (100 * project.band[1])

    def line(tag, wire):
        axis = int(np.argmax(abs(np.subtract(wire.p2, wire.p1))))
        return Feed(tag, axis, wire.p1, wire.p2, radius=radius)

    for number, wire in project.discrete.items():
        if wire.face_axis is not None:
            terminals.append(_face_feed(project, number, wire))
        else:
            terminals.append(line(f"cst_gap_{number}", wire))
    for index, wire in enumerate(project.loads, 1):
        terminals.append(line(f"cst_load_gap_{index}", wire))

    feeds = {}
    for feed in terminals:
        if feed.line:
            feed = _fit_line(feed, project, terminals, project.band[1])
        tag = feed.tag
        bounds = feed.bounds

        for solid in project.ordered_solids():
            if solid.material.lower() != "vacuum" and _intersects(feed, solid):
                raise ValueError(f"{tag} overlaps {solid.name}. Check feed dimensions.")
        for other in feeds.values():
            if _overlaps(bounds, other.bounds):
                raise ValueError(
                    f"{tag} overlaps the bounds of {other.tag}. "
                    "Check the terminal positions and cross sections."
                )
        feeds[tag] = feed

    return feeds


def feed_report(project):
    """Report the fitted line and sheet dimensions in SI units."""
    result = {}
    for tag, feed in resolve_feeds(project).items():
        item = result[tag] = {k: v for k, v in asdict(feed).items() if v is not None and k != "tag"}
        if feed.line:
            item.update(
                shape="line",
                initial_radius_m=speed_of_light / (100 * project.band[1]),
                fmax_hz=project.band[1],
                nominal_area_m2=np.pi * feed.radius**2,
            )
        else:
            item.update(
                shape="sheet",
                normal_axis=3 - feed.axis - feed.face_axis,
                sheet_area_m2=feed.width * abs(feed.end[feed.axis] - feed.start[feed.axis]),
            )
    return result


def add_terminals(domain, project, drives, feeds):
    if (project.discrete or project.loads) and any(v != "none" for v in project.symmetry.values()):
        raise ValueError("CST discrete terminals require a full model without symmetry")

    for i, load in enumerate(project.loads):
        name = f"cst_load_{i}"
        geometry = feeds[f"cst_load_gap_{i + 1}"].add(domain)
        if load.resistance and not load.inductance and not load.capacitance:
            # A pure resistance needs no internal network state.
            domain.add(g.Waveform(wave_type="ricker", amp=0, freq=sum(project.band) / 2, id=name))
            domain.add(
                g.VoltageSource(
                    **geometry,
                    resistance=load.resistance,
                    waveform_id=name,
                    id=name,
                )
            )
            continue
        domain.add(g.RationalNetwork(id=name, **admittance(load)))
        domain.add(g.NetworkTerminal(**geometry, network_id=name, id=f"load_{i}"))
    if not project.discrete:
        return
    if set(drives) - {(n, 1) for n in project.discrete}:
        raise ValueError("Discrete ports have one mode per terminal")
    centre = sum(project.band) / 2
    coherent = any(phase or delay for _, phase, delay in drives.values())
    for number, feed in sorted(project.discrete.items()):
        amplitude, phase, delay = drives.get((number, 1), (0, 0, 0))
        name = f"cst_line_{number}"
        geometry = feeds[f"cst_gap_{number}"].add(domain)
        # Named gaps use the positive axis. Restore the directed CST reference.
        if "gap" in geometry and feed.p1 > feed.p2:
            amplitude = -amplitude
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
                attrs = lines[number].attrs
                named = attrs.get("GapVolumeGroup") or attrs.get("GapSheetGroup")
                return -1 if named and feed.p1 > feed.p2 else 1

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
                nyquist = min(drive.attrs["NyquistFrequency"], line.attrs["NyquistFrequency"])
                for hz, a, b in zip(frequencies, inc, reflected):
                    valid = hz <= nyquist and abs(a) >= threshold and np.isfinite(b)
                    coeff = factor * b / a if valid else complex(np.nan, np.nan)
                    writer.writerow((hz, *labels, coeff.real, coeff.imag, int(valid), int(valid)))
