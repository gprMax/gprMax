"""Convert DGTD Huygens quadrature to CST 2024/2025 native farfield monitors."""

import re
import struct
import warnings

import numpy as np
from scipy.constants import c, mu_0

from .native import frequency_index, tree_item


def _physical(project, xyz):
    # DGTD saves all images. CST completes the missing faces itself.
    mask = np.ones(len(xyz), bool)
    for j, a in enumerate("xyz"):
        if project.symmetry[a] != "none":
            centre = (xyz[:, j].min() + xyz[:, j].max()) / 2
            mask &= xyz[:, j] >= centre
    return mask


def display_mesh(project, radiation):
    """CST indexes its far-field integration grid separately from the volume mesh."""
    if radiation is None:
        corners = np.array([(b.lo, b.hi) for b in project.solids.values()])
        return [np.linspace(a, b, 33) for a, b in zip(corners[:, 0].min(0), corners[:, 1].max(0))]
    if "surface_dft" not in radiation:
        raise ValueError("Native CST farfields require the DGTD surface DFT")
    positions = radiation["surface_dft/positions"][:]
    lower, upper = positions.min(axis=0), positions.max(axis=0)
    step = c / project.band[1] / 64
    axes = []
    for j, a in enumerate("xyz"):
        symmetric = project.symmetry[a] != "none"
        lo = (lower[j] + upper[j]) / 2 if symmetric else lower[j]
        hi = upper[j]
        inside = np.linspace(lo, hi, max(16, int(np.ceil((hi - lo) / step))) + 1)
        axes.append(np.r_[[] if symmetric else [lo - step], inside, hi + step])
    return axes


def _deposit(u, v, x, y, values):
    """Conserve complex surface integrals on a staggered array of edge centres.

    The field records store area-weighted samples. Bilinear scatter reproduces
    the constant and first spatial moments of the DG quadrature, including
    half-cell extrapolation at an edge. Arrays have v rows and u columns.
    """
    i = np.clip(np.searchsorted(u, x) - 1, 0, len(u) - 2)
    j = np.clip(np.searchsorted(v, y) - 1, 0, len(v) - 2)
    a = (x - u[i]) / (u[i + 1] - u[i])
    b = (y - v[j]) / (v[j + 1] - v[j])
    grid = np.zeros((len(v), len(u)), complex)
    for dj, wy in enumerate((1 - b, b)):
        for di, wx in enumerate((1 - a, a)):
            np.add.at(grid, (j + dj, i + di), values * wx * wy)
    return grid


def _face(xyz, normal, area, electric, magnetic, axes, j):
    """Recover tangential E and B from Love currents J=n x H and M=-n x E."""
    u, v = (j + 1) % 3, (j + 2) % 3
    x, y = xyz[:, u], xyz[:, v]
    a, b = axes[u], axes[v]
    mid_a, mid_b = (a[:-1] + a[1:]) / 2, (b[:-1] + b[1:]) / 2
    e = np.cross(normal, magnetic) * area[:, None]
    flux = -mu_0 * np.cross(normal, electric) * area[:, None]
    block = np.zeros((4, len(b), len(a)), complex)
    block[0, :, :-1] = _deposit(mid_a, b, x, y, e[:, u])
    block[1, :-1, :] = _deposit(a, mid_b, x, y, e[:, v])
    block[2, :-1, :] = _deposit(a, mid_b, x, y, flux[:, u])
    block[3, :, :-1] = _deposit(mid_a, b, x, y, flux[:, v])
    return block


def _edge_grid(axis):
    """Positions and dual widths on a CST integration face."""
    step = np.diff(axis)
    return (
        (axis, np.r_[step[0], step[:-1] + step[1:], step[-1]] / 2),
        ((axis[:-1] + axis[1:]) / 2, step),
    )


def _orthogonal_basis(x, w, degree):
    t = 2 * (x - x[0]) / (x[-1] - x[0]) - 1
    polynomials = np.polynomial.legendre.legvander(t, min(len(x) - 1, degree))
    return np.linalg.qr(np.sqrt(w[:, None]) * polynomials)[0]


def _conserve_power(blocks, axes, radiated=1.0):
    """Enforce the radiated power without changing low-order radiation moments.

    FarfieldPlot integrates the *product* of deposited fields on dual cells.
    Depositing two sparse quadratures independently conserves their integrals,
    but can strongly bias that product. Project the magnetic flux onto the
    required Poynting constraint with minimum weighted L2 change, holding
    electric fields and polynomial moments of magnetic flux fixed. The
    high spatial orders have negligible influence on the far-zone integral
    for an electrically small box. These are equivalent radiation currents,
    not point samples of the near field.
    """
    # Each missing face indicates one symmetry plane. For peak phasors,
    # P = images / (2 mu_0) * Re sum (Eu Bv* - Ev Bu*) / dual_area.
    images = 2 ** sum(block is None for block in blocks)
    target = 2 * mu_0 * radiated / images
    pairs = []
    for face, block in enumerate(blocks):
        if block is None:
            continue
        j = face // 2
        sign = 1 if face % 2 else -1
        (a, mid_a), (b, mid_b) = (_edge_grid(axes[i % 3]) for i in (j + 1, j + 2))
        pairs.extend(
            [
                (sign * block[0, :, :-1], block[3, :, :-1], mid_a, b),
                (-sign * block[1, :-1, :], block[2, :-1, :], a, mid_b),
            ]
        )
    power = 0.0
    fields = []
    for e, flux, (x, wx), (y, wy) in pairs:
        root = np.sqrt(wy[:, None] * wx)
        field = e / root
        power += np.vdot(field, flux / root).real
        fields.append((field, flux, root, (x, wx), (y, wy)))
    error = target - power
    if abs(error) < 1.0e-7 * target:
        return
    # A nearly polynomial field may leave no independent correction at
    # high order. Reduce the order only if the constraint is singular.
    total = sum(np.vdot(a, a).real for a, *_ in fields)
    for degree in (12, 8, 4, 1):
        corrections = []
        norm = 0.0
        for field, flux, root, x, y in fields:
            u, v = _orthogonal_basis(*x, degree), _orthogonal_basis(*y, degree)
            residual = field - v @ (v.T @ field @ u) @ u.T
            corrections.append((flux, root * residual))
            norm += np.vdot(residual, residual).real
        if norm > 1.0e-12 * total:
            for flux, delta in corrections:
                flux += delta * (error / norm)
            return
    raise ValueError("Insufficient independent Huygens samples to preserve radiated power")


def _encode(block):
    if block is None:
        return b""
    parts = (block[:2].real, block[:2].imag, block[2:].real, block[2:].imag)
    values = np.concatenate(parts).astype("<f4")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite Huygens field")
    return values.tobytes()


def _write_monitor(path, label, hz, unit, mesh, project, surface, index, power, radiated):
    xyz = surface["positions"][:]
    normals = surface["normals"][:]
    areas = surface["area_weights"][:]
    if not np.isfinite(power) or power <= 0:
        raise ValueError(f"Invalid radiated power at {hz:g} Hz")
    # Use the same normalization for the complex currents and CST power signals.
    electric = surface["electric_current"][index] / np.sqrt(power)
    magnetic = surface["magnetic_current"][index] / np.sqrt(power)
    keep = _physical(project, xyz)
    starts = [int(project.symmetry[a] == "none") for a in "xyz"]
    stops = [len(v) - 2 for v in mesh]
    axes = [a[i : j + 1] for a, i, j in zip(mesh, starts, stops)]
    bounds = [x for a in axes for x in (a[0], a[-1])]
    dimensions, conditions, blocks = [], [], []
    for j, axis in enumerate("xyz"):
        for sign in (-1, 1):
            law = project.symmetry[axis] if sign < 0 else "none"
            conditions.append({"none": 10, "magnetic": 11, "electric": 12}[law])
            if law != "none":
                dimensions.extend((0, 0))
                blocks.append(None)
                continue
            mask = keep & (sign * normals[:, j] > 0.999999)
            if not mask.any():
                raise ValueError(f"No DGTD Huygens samples for {axis} side {sign}")
            grid = _face(
                xyz[mask],
                normals[mask],
                areas[mask],
                electric[mask],
                magnetic[mask],
                axes,
                j,
            )
            dimensions.extend((grid.shape[2], grid.shape[1]))
            blocks.append(grid)
    if project.plane_wave is None:
        _conserve_power(blocks, axes, radiated)
    name = label.encode("ascii")
    version = 8 if project.version.startswith("2024") else 9
    header = b"**FarfieldMonitor**" + struct.pack("<iii", 1, version, len(name)) + name
    first, last = 0, np.prod([len(a) for a in axes]) - 1
    offset = 0.0
    header += struct.pack(
        "<19i4di13dqqi",
        *dimensions,
        *conditions,
        0,
        hz,
        unit,
        offset,
        offset,
        1,
        0.5 if project.plane_wave else 1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        *bounds,
        first,
        last,
        0,
    )
    if version == 8:
        header = header[:-4]
    path.write_bytes(header + b"".join(map(_encode, blocks)))


def antenna_ports(project):
    """Associate all external feeds and terminations with the antenna."""
    import gprMax as g

    if project.ports:
        ids = [f"port{n}" for n in project.ports]
    elif project.voltage_port:
        ids = [f"cst_line_{project.voltage_port}"]
    else:
        ids = [f"tl{i}" for i in range(1, len(project.discrete) + 1)]
    return g.NTFFAntennaPorts("radiation", ids)


def _port_powers(project, radiation, frequencies):
    """Use the same port powers and validity masks as the DGTD pattern."""
    from gprMax.dgtd.antenna_power import port_metrics

    pattern = radiation["far_field/pattern"]
    if "port_power" in pattern:
        saved = pattern["port_power"]
        return (
            np.where(saved["realized_gain_valid"][:], saved["incident_power"][:], np.nan),
            np.where(saved["gain_valid"][:], saved["accepted_power"][:], np.nan),
        )

    # For a field-only export, reconstruct the powers at exact monitor bins.
    # Passive lumped elements belong to the antenna, not to its external ports.
    association = antenna_ports(project)
    images = 2 ** sum(kind != "none" for kind in project.symmetry.values())
    available = np.ones(len(frequencies), dtype=bool)
    if project.ports:
        for name in association.port_ids:
            bins = radiation.file[f"eigenmode_ports/{name}/frequency"][:]
            tol = 8 * np.finfo(bins.dtype).eps
            available &= [np.isclose(bins, hz, rtol=tol, atol=0).any() for hz in frequencies]
    incident = np.full(len(frequencies), np.nan)
    accepted = np.full(len(frequencies), np.nan)
    if available.any():
        metrics = port_metrics(
            radiation.file, association, frequencies[available], image_count=images
        )
        incident[available] = np.where(metrics.realized_gain_valid, metrics.incident_power, np.nan)
        accepted[available] = np.where(metrics.gain_valid, metrics.accepted_power, np.nan)
    return incident, accepted


def antenna_powers(project, radiation):
    """Normalize the full antenna to 1 W incident, including all driven modes."""
    if project.plane_wave is not None:
        return None
    frequencies = radiation["frequencies"][:]
    radiated = radiation["far_field/pattern/radiated_power"][:]
    if not np.isfinite(radiated).all() or np.any(radiated <= 0):
        raise ValueError("Expected positive radiated power at each CST antenna monitor")
    incident, accepted = _port_powers(project, radiation, frequencies)
    valid = np.isfinite(incident) & (incident > 0)
    gain_valid = valid & np.isfinite(accepted) & (accepted > 0)
    if not gain_valid.all():
        warnings.warn(
            f"Invalid or missing port power at {frequencies[~gain_valid]} Hz. "
            "Gain requires positive accepted power and realized gain requires incident power.",
            stacklevel=2,
        )
    scale = np.where(valid, incident, radiated)
    return dict(
        Stimulated=valid.astype(float),
        Accepted=np.where(gain_valid, accepted / scale, 0.0),
        Radiated=radiated / scale,
    )


def farfield_entries(directory, project, radiation, mesh, excitation, powers=None):
    """Match the saved monitor names exactly for CST's FarfieldPlot lookup."""
    entries = []
    for label, (kind, hz) in project.monitors.items():
        if kind != "farfield":
            continue
        if not re.fullmatch(r"[A-Za-z0-9_ .(),=+-]+", label) or label.startswith("."):
            raise ValueError(f"Unsafe or unsupported CST farfield monitor name {label!r}")
        index = frequency_index(radiation["frequencies"][:], hz)
        radiated = 1.0
        if project.plane_wave:
            if not radiation["rcs_valid"][index]:
                continue
            # CST uses a unit incident electric field for absolute RCS.
            power = np.linalg.norm(radiation["incident_electric"][index]) ** 2
        else:
            if powers is not None:
                radiated = powers["Radiated"][index]
            power = radiation["far_field/pattern/radiated_power"][index] / radiated
        filename = f"{label}_{excitation}.ffm"
        _write_monitor(
            directory / filename,
            label,
            hz,
            project.frequency_scale,
            mesh,
            project,
            radiation["surface_dft"],
            index,
            power,
            radiated,
        )
        entries.append(tree_item("FARFIELD", rf"Farfields\{label} [{excitation}]", filename))
    return entries
