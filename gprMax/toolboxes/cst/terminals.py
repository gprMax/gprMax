"""Axis-aligned CST edge ports, rectangular face ports and linear lumped elements."""

import csv
from dataclasses import asdict, dataclass, replace

import h5py
import numpy as np
from scipy.constants import c as speed_of_light
from scipy.special import dawsn

import gprMax as g
from gprMax.dgtd.feed import (
    contact_limit, gap_spacing_limit, line_dimensions, spacing_limit, square_bounds,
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
    automatic: bool = False
    limited_by: str | None = None
    face_axis: int | None = None
    thickness: float | None = None
    support: float | None = None
    cylinder: bool = False

    @property
    def line(self):
        return self.radius is not None and not self.cylinder

    @property
    def sheet(self):
        return self.face_axis is not None and self.thickness is None

    @property
    def span(self):
        return 2 * self.radius if self.radius is not None else self.width

    @property
    def bounds(self):
        if self.face_axis is None:
            return square_bounds(self.start, self.end, self.axis, self.span)
        pad = np.full(3, (self.thickness or 0.) / 2)
        pad[self.axis] = 0
        pad[self.face_axis] = self.width / 2
        return np.array(
            [np.minimum(self.start, self.end) - pad, np.maximum(self.start, self.end) + pad]
        )

    @property
    def description(self):
        if self.radius is not None:
            kind = "cylinder" if self.cylinder else "line"
            return f"{self.tag} {kind} radius {self.radius:g} m"
        if self.sheet:
            return f"{self.tag} sheet width {self.width:g} m"
        prefix = "automatic " if self.automatic else ""
        suffix = f" limited by {self.limited_by}" if self.limited_by else ""
        if self.thickness is not None:
            return (
                f"{self.tag} face width {self.width:g} m, "
                f"{prefix}thickness {self.thickness:g} m{suffix}"
            )
        return f"{self.tag} {prefix}square width {self.width:g} m{suffix}"

    def add(self, domain):
        if self.line:
            return dict(p1=self.start, p2=self.end, radius="auto" if self.automatic else self.radius)
        if self.sheet:
            lo, hi = self.bounds
            domain.add(g.Plate(p1=tuple(lo), p2=tuple(hi), tag=self.tag))
            return dict(gap=self.tag, polarisation="xyz"[self.axis])
        options = dict(material_id="free_space", tag=self.tag)
        if self.cylinder:
            first, last = sorted((self.start, self.end))
            domain.add(g.Cylinder(p1=first, p2=last, r=self.radius, **options))
        else:
            lo, hi = self.bounds
            domain.add(g.Box(p1=tuple(lo), p2=tuple(hi), **options))
        return dict(gap=self.tag, polarisation="xyz"[self.axis])


def _fit_line(feed, solids, neighbors, frequency):
    """Use the same contact and spacing rules as the native DGTD line."""
    width, reason = 8 * max(feed.radius, speed_of_light / (100 * frequency)), None
    for solid in solids:
        if solid.material.lower() != "pec":
            continue
        if solid.kind != "brick" and solid.axis != feed.axis:
            continue
        radius = None if solid.kind == "brick" else solid.radius
        limit = contact_limit(feed.start, feed.end, feed.axis, solid.lo, solid.hi, radius)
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
    if not feed.automatic and width / 2 <= feed.radius:
        raise ValueError(f"{feed.tag} overlaps a contact edge or another terminal")
    radius, support = line_dimensions(frequency, abs(feed.end[feed.axis] - feed.start[feed.axis]),
                                      width / 2, "auto" if feed.automatic else feed.radius)
    return replace(feed, radius=radius, support=support, limited_by=reason)


def _overlaps(a, b):
    """Allow touching boundaries. A zero-width coordinate can lie inside a solid."""
    a, b = np.asarray(a), np.asarray(b)
    # Strict inequalities let a sheet touch a box. Coplanar sheets can
    # still overlap in the other two dimensions.
    inside = (a[1] > b[0] + 1e-12) & (b[1] > a[0] + 1e-12)
    coplanar = (a[0] == a[1]) & (b[0] == b[1]) & (abs(a[0] - b[0]) <= 1e-12)
    return np.all(inside | coplanar)


def _face_feed(project, number, wire, thickness):
    """Fit the picked sheet, or extrude it only on an explicit thickness request."""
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
    normal = 3 - axis - side
    if thickness is not None and (not np.isfinite(thickness) or thickness <= 0):
        raise ValueError(f"{tag} requires a positive finite face thickness")
    a, b = sorted((wire.p1[axis], wire.p2[axis]))
    for solid in project.solids.values():
        if solid.kind != "brick" or solid.material.lower() != "pec":
            continue
        lo, hi = solid.lo, solid.hi
        if abs(hi[axis] - a) > 1e-12 and abs(lo[axis] - b) > 1e-12:
            continue
        clearance = np.minimum(np.subtract(wire.p1, lo), np.subtract(hi, wire.p1))
        if min(clearance[side], clearance[normal]) < -1e-12:
            continue
        if width > 2 * clearance[side] + 1e-12:
            raise ValueError(f"{tag} picked face width extends beyond the contact on {solid.name}")
        limit = 2 * clearance[normal]
        if thickness is not None and thickness > limit + 1e-12:
            raise ValueError(f"{tag} face thickness does not fit the contact on {solid.name}")
    return Feed(
        tag,
        axis,
        wire.p1,
        wire.p2,
        width=width,
        face_axis=side,
        thickness=thickness,
    )


def volume_feeds(
    project,
    feed_widths=None,
    feed_radii=None,
    load_radii=None,
    load_widths=None,
    *,
    face_thicknesses=None,
    feed_cylinder_radii=None,
    load_cylinder_radii=None,
):
    """Resolve physical dimensions once per band, independently of mesh and DFT bins."""
    feed_widths, feed_radii = feed_widths or {}, feed_radii or {}
    face_thicknesses = face_thicknesses or {}
    feed_cylinder_radii = feed_cylinder_radii or {}
    load_cylinder_radii = load_cylinder_radii or {}
    faces = {number for number, port in project.discrete.items() if port.face_axis is not None}
    if face_thicknesses.keys() - faces:
        raise ValueError("Face thickness requires an existing discrete face port")
    if faces & (feed_widths.keys() | feed_radii.keys() | feed_cylinder_radii.keys()):
        raise ValueError("A CST face port fixes its width. Specify only the face thickness.")
    load_widths, load_radii = load_widths or {}, load_radii or {}
    if (feed_widths.keys() | feed_radii.keys() | feed_cylinder_radii.keys()) - project.discrete.keys():
        raise ValueError("Feed dimensions require existing discrete ports")
    if (load_widths.keys() | load_radii.keys() | load_cylinder_radii.keys()) - set(range(1, len(project.loads) + 1)):
        raise ValueError("Load dimensions use one-based lumped element numbers in history order")
    for widths, radii, cylinders in (
        (feed_widths, feed_radii, feed_cylinder_radii),
        (load_widths, load_radii, load_cylinder_radii),
    ):
        if widths.keys() & radii.keys() or cylinders.keys() & (widths.keys() | radii.keys()):
            raise ValueError("Specify only a width or a radius (line or cylinder) per port or load")
    terminals = []

    def add(tag, wire, radius, width, cylinder):
        if cylinder is not None:
            radius = cylinder
        automatic = radius is None and width is None
        if automatic:
            radius = speed_of_light / (100 * project.band[1])
        size = radius if width is None else width
        if size is None or not np.isfinite(size) or size <= 0:
            raise ValueError(f"{tag} requires a positive finite radius or width")
        axis = int(np.argmax(abs(np.subtract(wire.p2, wire.p1))))
        terminals.append(Feed(tag, axis, wire.p1, wire.p2, radius, width, automatic, cylinder=cylinder is not None))

    for number, wire in project.discrete.items():
        if number in faces:
            terminals.append(_face_feed(project, number, wire, face_thicknesses.get(number)))
        else:
            add(f"cst_gap_{number}", wire, feed_radii.get(number), feed_widths.get(number), feed_cylinder_radii.get(number))
    for index, wire in enumerate(project.loads, 1):
        add(f"cst_load_gap_{index}", wire, load_radii.get(index), load_widths.get(index), load_cylinder_radii.get(index))

    feeds = {}
    for feed in terminals:
        if feed.line:
            feed = _fit_line(feed, project.solids.values(), terminals, project.band[1])
        tag = feed.tag
        bounds = feed.bounds

        # Reject ambiguous intersections before a later solid can silently
        # replace part of a named gap. Bounds are conservative for round CAD.
        for solid in project.solids.values():
            if solid.material.lower() != "vacuum" and _overlaps(bounds, (solid.lo, solid.hi)):
                raise ValueError(
                    f"{tag} overlaps the bounds of {solid.name}. Check feed dimensions."
                )
        for other in feeds.values():
            if _overlaps(bounds, other.bounds):
                raise ValueError(
                    f"{tag} overlaps the bounds of {other.tag}. "
                    "Check the terminal positions and cross sections."
                )
        feeds[tag] = feed

    return feeds


def feed_report(
    project,
    *,
    feed_widths=None,
    feed_radii=None,
    load_radii=None,
    load_widths=None,
    face_thicknesses=None,
    feed_cylinder_radii=None,
    load_cylinder_radii=None,
    curvature_points=None,
):
    """Report physical line dimensions and fitted gap areas in SI units."""
    feeds = volume_feeds(
        project, feed_widths, feed_radii, load_radii, load_widths, face_thicknesses=face_thicknesses,
        feed_cylinder_radii=feed_cylinder_radii, load_cylinder_radii=load_cylinder_radii,
    )
    if not feeds:
        return {}
    result = {}
    for tag, feed in feeds.items():
        sides = 4
        if feed.cylinder:
            sides = g.DGTDMesh("coarse", curvature_points=curvature_points).sizing(project.band[1]).curvature_points
            ideal = np.pi * feed.radius**2
            area = sides / 2 * np.sin(2 * np.pi / sides) * feed.radius**2
            shape = "circular"
        elif feed.line:
            ideal = np.pi * feed.radius**2
            area = sides = None
            shape = "line"
        elif feed.sheet:
            shape = "sheet"
            ideal = area = sides = None
        elif feed.thickness is not None:
            ideal = area = feed.width * feed.thickness
            shape = "rectangle"
        else:
            ideal = area = feed.width**2
            shape = "square"
        result[tag] = dict(
            **asdict(feed),
            shape=shape,
            initial_radius_m=speed_of_light / (100 * project.band[1])
            if feed.automatic and shape == "line"
            else None,
            fmax_hz=project.band[1],
            sides=sides,
            nominal_area_m2=ideal,
            mesh_area_m2=area,
        )
        if feed.face_axis is not None:
            result[tag].update(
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
                for hz, a, b in zip(frequencies, inc, reflected):
                    valid = abs(a) >= threshold and hz <= min(
                        drive.attrs["MeshFrequencyLimit"],
                        line.attrs["MeshFrequencyLimit"],
                    )
                    coeff = factor * b / a if valid else complex(np.nan, np.nan)
                    writer.writerow((hz, *labels, coeff.real, coeff.imag, int(valid), int(valid)))
