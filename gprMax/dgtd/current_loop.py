"""Compile an oriented rectangular circulation of H into one DG receiver row."""

import numpy as np

from .native_ports import _row

CURRENTS = ("Ix", "Iy", "Iz")


def loop_size(obj, outputs, *, reference_spacing=None):
    value = getattr(obj, "current_loop", None)
    if not set(outputs).intersection(CURRENTS):
        if value is not None:
            raise ValueError("DGTD current_loop requires at least one Ix, Iy or Iz output")
        return None
    if value is None:
        value = getattr(obj, "_dgtd_reference_spacing", reference_spacing)
    lengths = np.asarray(value, dtype=float)
    if lengths.ndim == 0:
        lengths = np.repeat(lengths, 3)
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError(
            "DGTD Ix, Iy and Iz require current_loop as a positive length or three "
            "positive x, y and z lengths in metres, or a standalone Discretisation"
        )
    return lengths


def loop_center(obj, point, output):
    """Yee circulation is centred on the positive half-edge for each component.

    An explicitly dimensioned DG probe is centred on the requested point.
    """
    center = np.array(point, dtype=float, copy=True)
    spacing = getattr(obj, "_dgtd_reference_spacing", None)
    if spacing is not None and obj.current_loop is None:
        axis = CURRENTS.index(output)
        center[axis] += 0.5 * spacing[axis]
    return center


def _cuts(op, ends):
    """Clip a straight leg against the four (or three) barycentric half-spaces."""
    xyz = op.xyz[: op.physical_count]
    if np.array_equal(ends[0], ends[1]):
        return np.array([0.0, 1.0])
    candidates = (xyz.max(axis=1) >= ends.min(axis=0)) & (xyz.min(axis=1) <= ends.max(axis=0))
    corner = xyz[candidates.all(axis=1)]
    jac = (corner[:, 1:] - corner[:, :1]).transpose(0, 2, 1)
    coords = np.linalg.solve(jac, (ends - corner[:, :1]).transpose(0, 2, 1))
    bary = np.concatenate((1 - coords.sum(axis=1, keepdims=True), coords), axis=1)
    left = bary[..., 0]
    delta = bary[..., 1] - left
    crossing = np.divide(-left, delta, out=np.zeros_like(delta), where=delta != 0)
    lower = np.max(crossing, axis=1, where=delta > 0, initial=0)
    upper = np.min(crossing, axis=1, where=delta < 0, initial=1)
    intersects = (upper > lower) & ~np.any((delta == 0) & (left < -1e-10), axis=1)
    breaks = np.sort(np.r_[0.0, lower[intersects], upper[intersects], 1.0])
    return breaks[np.r_[True, np.diff(breaks) > 1e-12]]


def _average_planar_traces(op, cells, bary, weights):
    """Split the weight equally when a path follows a shared triangle edge."""
    faces = bary.argmin(axis=1)
    other = op.plus[cells, faces]
    shared = (bary.min(axis=1) < 1e-10) & (other >= 0) & (other < op.physical_count)
    if not shared.any():
        return cells, bary, weights
    # The same edge can have opposite local orientations. Match its vertices
    # before transferring the barycentric coordinates to the second trace.
    left = op.mesh.tri[cells[shared]]
    right = op.mesh.tri[other[shared]]
    match = right[:, :, None] == left[:, None, :]
    local = np.einsum("kij,kj->ki", match, bary[shared])
    weights[shared] *= 0.5
    return np.r_[cells, other[shared]], np.vstack((bary, local)), np.r_[weights, weights[shared]]


def segment_weights(op, locator, pml, a, b, *, label="current_loop", average=None):
    """Integrate nodal basis functions over the unit parameter of a straight segment."""
    planar = hasattr(op, "components")
    ends = np.array([a, b])
    if planar:
        ends = ends[:, op.axes[:2]]
    breaks = _cuts(op, ends)
    degree = int(op.ref.powers[0].sum())
    order = degree // 2 + 1
    if op.geometry_order > 1:
        # Chord crossings only seed the quadrature for curved cells. Bisect
        # intervals spanning multiple physical owners before integrating.
        order = degree + 3
        breaks = np.unique(np.r_[breaks, np.linspace(0.0, 1.0, 17)])
        for _ in range(18):
            mid = (breaks[:-1] + breaks[1:]) * 0.5
            points = ends[0] + np.sort(np.r_[mid, breaks])[:, None] * (ends[1] - ends[0])
            owner = op.locate(points)[0] if planar else locator.coordinates(points)[0]
            split = (owner[::2][:-1] != owner[1::2]) | (owner[::2][1:] != owner[1::2])
            if not split.any():
                break
            breaks = np.sort(np.r_[breaks, mid[split]])
    z, w = np.polynomial.legendre.leggauss(order)
    half = np.diff(breaks) / 2
    abscissa = (breaks[:-1, None] + half[:, None] * (1 + z)).ravel()
    weights = (half[:, None] * w).ravel()
    points = ends[0] + abscissa[:, None] * (ends[1] - ends[0])
    if planar:
        cells, bary = op.locate(points)
        if np.any(cells < 0):
            raise ValueError(f"DGTD {label} extends outside the meshed plane")
        if average:
            cells, bary, weights = _average_planar_traces(op, cells, bary, weights)
        if op.pml_nodes[cells].any():
            raise ValueError(f"DGTD {label} overlaps PML")
        return cells[:, None], weights[:, None] * op.ref.basis(bary)
    if average is None:
        average = op.receiver_trace == "average"
    if average:
        idx, cells, bary = locator.containing(points)
        count = np.bincount(idx, minlength=len(points))
        if np.any(count == 0):
            raise ValueError(f"DGTD {label} extends outside the meshed volume")
        weights = weights[idx] / count[idx]
    else:
        cells, bary = locator.coordinates(points)
        if np.any(cells < 0):
            raise ValueError(f"DGTD {label} extends outside the meshed volume")
    if pml is not None and pml[cells].any():
        raise ValueError(f"DGTD {label} overlaps PML")
    return cells[:, None], weights[:, None] * op.ref.basis(bary)


def current_row(op, point, output, lengths, *, locator=None, pml=None):
    """Positive normal follows the right-hand rule for the named axis."""
    components = getattr(op, "components", ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"))
    axis = CURRENTS.index(output)
    u, v = (axis + 1) % 3, (axis + 2) % 3
    du, dv = np.diag(lengths)[[u, v]]
    a = np.asarray(point) - 0.5 * (du + dv)
    corners = (a, a + du, a + du + dv, a + dv, a)
    ids, values = [], []
    for first, last, tangent in zip(corners[:-1], corners[1:], (u, v, u, v)):
        cells, weights = segment_weights(op, locator, pml, first, last)
        field = "H" + "xyz"[tangent]
        if field in components:
            nodes = cells * op.n + np.arange(op.n)
            ids.extend((len(components) * nodes + components.index(field)).ravel())
            values.extend(((last[tangent] - first[tangent]) * weights).ravel())
    return _row(np.asarray(ids, dtype=int), np.asarray(values), op.size)
