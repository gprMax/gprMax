"""Convert DGTD Huygens quadrature to CST 2025 native farfield monitors."""

import re
import struct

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


def display_mesh(project, volume, radiation):
    """Keep every near-field sample in place and extend to the Huygens faces."""
    axes = [volume[a + "_m"][:] for a in "xyz"] if volume is not None else [None] * 3
    if radiation is None:
        if volume is None:
            corners = np.array([(b.lo, b.hi) for b in project.solids.values()])
            axes = [
                np.linspace(a, b, 33) for a, b in zip(corners[:, 0].min(0), corners[:, 1].max(0))
            ]
            for i, a in enumerate("xyz"):
                if project.symmetry[a] != "none":
                    axes[i] = axes[i][16:]
        return axes
    if "surface_dft" not in radiation:
        raise ValueError(
            "Native CST farfields require the DGTD surface DFT. Run the updated CST scene."
        )
    positions = radiation["surface_dft/positions"][:]
    lower, upper = positions.min(axis=0), positions.max(axis=0)
    step = c / project.band[1] / 64
    for j, a in enumerate("xyz"):
        symmetric = project.symmetry[a] != "none"
        lo = (lower[j] + upper[j]) / 2 if symmetric else lower[j]
        hi = upper[j]
        if axes[j] is None:
            inside = np.linspace(lo, hi, max(16, int(np.ceil((hi - lo) / step))) + 1)
        else:
            interior = axes[j]
            if (
                (symmetric and not np.isclose(lo, interior[0], rtol=0, atol=1e-12))
                or (not symmetric and lo >= interior[0])
                or hi <= interior[-1]
            ):
                raise ValueError("CST near-field grid must lie inside the Huygens box")
            left = (
                np.linspace(lo, interior[0], int(np.ceil((interior[0] - lo) / step)) + 1)[:-1]
                if not symmetric
                else []
            )
            right = np.linspace(interior[-1], hi, int(np.ceil((hi - interior[-1]) / step)) + 1)[1:]
            inside = np.r_[left, interior, right]
        # The viewer addresses the first and last integration points by
        # linear index on the display mesh, with a guard cell on open sides.
        axes[j] = np.r_[[] if symmetric else [lo - step], inside, hi + step]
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


def _conserve_power(blocks, axes):
    """Enforce 1 W radiated power without changing low-order radiation moments.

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
    target = 2 * mu_0 / images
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


def _write_monitor(path, label, hz, unit, mesh, project, surface, index, power):
    xyz = surface["positions"][:]
    normals = surface["normals"][:]
    areas = surface["area_weights"][:]
    if not np.isfinite(power) or power <= 0:
        raise ValueError(f"Invalid radiated power at {hz:g} Hz")
    # Use a common 1 W radiated reference for the complex pattern and the
    # native monitor. No source gain or efficiency is inferred.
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
                xyz[mask], normals[mask], areas[mask], electric[mask], magnetic[mask], axes, j
            )
            dimensions.extend((grid.shape[2], grid.shape[1]))
            blocks.append(grid)
    _conserve_power(blocks, axes)
    stride = [1, len(mesh[0]), len(mesh[0]) * len(mesh[1])]
    name = label.encode("ascii")
    header = b"**FarfieldMonitor**" + struct.pack("<iii", 1, 9, len(name)) + name
    # The frequency-domain viewer builds a uniform integration mesh from
    # the face bounds. The transient viewer indexes the saved Model.msh.
    fd = project.solver == "HF Frequency Domain"
    first, last = (
        (0, np.prod([len(a) for a in axes]) - 1)
        if fd
        else (np.dot(stride, starts), np.dot(stride, stops))
    )
    offset = 0.0 if fd else -1.0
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
        1.0,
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
    path.write_bytes(header + b"".join(map(_encode, blocks)))


def farfield_entries(directory, project, radiation, mesh, excitation):
    """Match the saved monitor names exactly for CST's FarfieldPlot lookup."""
    entries = []
    for label, (kind, hz) in project.monitors.items():
        if kind != "farfield":
            continue
        if not re.fullmatch(r"[A-Za-z0-9_ .(),=+-]+", label) or label.startswith("."):
            raise ValueError(f"Unsafe or unsupported CST farfield monitor name {label!r}")
        index = frequency_index(radiation["frequencies"][:], hz)
        power = radiation["far_field/pattern/radiated_power"][index]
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
        )
        entries.append(tree_item("FARFIELD", rf"Farfields\{label} [{excitation}]", filename))
    return entries
