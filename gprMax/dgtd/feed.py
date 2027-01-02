"""Fixed physical radii and mesh-independent support for DGTD line terminals."""

import numpy as np
from scipy.constants import c


def square_bounds(a, b, axis, width):
    """Bounding box in increasing physical coordinates, regardless of polarity."""
    pad = np.full(3, width / 2)
    pad[axis] = 0
    return np.array([np.minimum(a, b) - pad, np.maximum(a, b) + pad])


def spacing_limit(a, b, axis, other_a, other_b):
    """Available diameter for two parallel lines sharing their transverse clearance."""
    x = sorted((a[axis], b[axis]))
    y = sorted((other_a[axis], other_b[axis]))
    if min(x[1], y[1]) <= max(x[0], y[0]) + 1e-12:
        return np.inf
    return np.max(abs(np.subtract(a, other_a))[np.arange(3) != axis])


def gap_spacing_limit(a, b, axis, lo, hi):
    """Available diameter beside a fixed, tagged volume."""
    start, stop = sorted((a[axis], b[axis]))
    if min(stop, hi[axis]) <= max(start, lo[axis]) + 1e-12:
        return np.inf
    return 2 * np.max(
        np.maximum(np.subtract(lo, a), np.subtract(a, hi))[np.arange(3) != axis]
    )


def contact_limit(a, b, axis, lo, hi, radius=None):
    """Largest centred disk on an adjoining rectangular or circular conductor contact."""
    start, stop = sorted((a[axis], b[axis]))
    if abs(hi[axis] - start) > 1e-12 and abs(lo[axis] - stop) > 1e-12:
        return np.inf
    side = np.arange(3) != axis
    if radius is None:
        clearance = np.minimum(np.subtract(a, lo), np.subtract(hi, a))[side].min()
    else:
        centre = 0.5 * np.add(lo, hi)
        clearance = radius - np.linalg.norm((a - centre)[side])
    return 2 * clearance if clearance > 0 else np.inf


def _contact_width(solids, a, b, axis, width, impedance_walls=()):
    """Reserve space for neighbouring volumes and the edges of known conductor caps."""
    transverse = np.arange(3) != axis
    for kind, solid in solids:
        if kind == "CADGeometry" and solid.get("material_id") in ("pec", *impedance_walls):
            from gprMax.cad import decode_shape
            from gprMax.cad.query import contact_width

            width = min(width, contact_width(decode_shape(solid["brep"]), a, b, axis))
            continue
        if kind not in ("Box", "Plate", "Cylinder", "ThinWire"):
            continue
        start, stop = np.asarray(solid["p1"]), np.asarray(solid["p2"])
        lo, hi = np.minimum(start, stop), np.maximum(start, stop)
        radius = None
        if kind in ("Cylinder", "ThinWire"):
            if not np.array_equal(start[transverse], stop[transverse]):
                continue
            radius = solid["r"] if kind == "Cylinder" else solid["radius"]
        if solid.get("tag") and kind in ("Box", "Cylinder"):
            pad = transverse * (radius or 0)
            limit = gap_spacing_limit(a, b, axis, lo - pad, hi + pad)
            if limit > 0:
                width = min(width, limit)
        if kind == "ThinWire" or solid.get("material_id") in ("pec", *impedance_walls):
            width = min(width, contact_limit(a, b, axis, lo, hi, radius))
    return width


def endpoints(obj, axis, frequency):
    """Resolve axial geometry without changing the public command or its polarity."""
    if obj.p2 is not None:
        return np.asarray([obj.point, obj.p2], dtype=float)
    if frequency is None or not np.isfinite(frequency) or frequency <= 0:
        raise ValueError(
            "A one-point DGTD feed needs a design frequency for its 1/10 wavelength length. "
            "Specify DGTDMesh(max_frequency=...) for native CAD, p1 and p2, or a named gap."
        )
    offset = np.zeros(3)
    offset[axis] = c / (20 * frequency)
    return np.asarray([obj.point - offset, obj.point + offset])


def line_dimensions(frequency, length, clearance, radius):
    """Select a physical radius once. The numerical support has a 10% guard."""
    if clearance <= 0:
        raise ValueError("Overlapping DG terminals leave no room for a finite radius")
    nominal = c / (100 * frequency) if frequency else length / 16
    if radius == "auto":
        radius = min(nominal, clearance / 4)
    if radius >= clearance:
        raise ValueError(
            "DGTD line radius exceeds the available clearance. Use a fitted gap."
        )
    support = min(0.9 * clearance, 3.6 * max(nominal, radius))
    return float(radius), float(support)


def columns(cad, terminals, frequency, sheets=()):
    """Resolve line dimensions without inserting feed solids into the CAD."""
    paths = []
    for obj in terminals:
        axis = "xyz".index(obj.polarisation.lower())
        ends = endpoints(obj, axis, frequency)
        if not np.isfinite(ends).all():
            raise ValueError("DGTD terminal endpoints must be finite")
        a, b = sorted(map(tuple, ends))
        paths.append((axis, a, b, obj.radius))
    records, boxes = [], []
    for i, (axis, a, b, radius) in enumerate(paths):
        width = np.inf
        for j, (other_axis, start, stop, _) in enumerate(paths):
            if i != j and axis == other_axis:
                width = min(width, spacing_limit(a, b, axis, start, stop))
        for lo, hi in sheets:
            width = min(width, gap_spacing_limit(a, b, axis, lo, hi))
        if cad is not None:
            lower, upper = np.asarray(cad["bounds"])
            if a[axis] < lower[axis] - 1e-12 or b[axis] > upper[axis] + 1e-12:
                raise ValueError(
                    "DGTD feed extends outside the domain. Use a fitted gap."
                )
            transverse = np.arange(3) != axis
            wall = np.minimum(a - lower, upper - a)[transverse].min()
            width = _contact_width(
                cad["solids"], np.asarray(a), np.asarray(b), axis, min(width, 2 * wall),
                cad.get("impedance_walls", ())
            )
        radius, support = line_dimensions(
            frequency, b[axis] - a[axis], width / 2, radius
        )
        lo, hi = square_bounds(a, b, axis, 2 * max(radius, support))
        for start, end in boxes:
            if np.all(np.minimum(hi, end) - np.maximum(lo, start) > 1e-12):
                raise ValueError("Overlapping DG terminals require distinct supports")
        boxes.append((lo, hi))
        records.append((a, b, radius, support))
    return tuple(records)


def feed_targets(spec, targets):
    """Grade towards projected lines and both edges of fitted sheets."""
    if (
        not (spec.terminal_columns or spec.terminal_sheets)
        or not spec.grade_feeds
        or not spec.solid_cad
        or spec.mesh_sizing.growth_rate < 1.2
    ):
        return targets
    marks = []
    if targets is not None:
        marks.append(targets)
    for lower, upper in spec.terminal_sheets.values():
        # The magnetic jump ends at the rim. Keep geometry fixed under remeshing.
        extent = np.subtract(upper, lower)
        axes = np.flatnonzero(extent)
        size = max(
            extent[axes].min() * min(0.5, spec.order / 6),
            spec.mesh_sizing.min_size or 0,
        )
        if size >= (spec.mesh_sizing.max_size or np.inf):
            continue
        for axis in axes:
            offset = np.eye(3)[axis] * extent[axis]
            count = min(256, int(np.ceil(extent[axis] / size))) + 1
            edge = np.linspace(np.zeros(3), offset, count)
            points = np.vstack((lower + edge, upper - edge))
            marks.append(np.column_stack((points, np.full(len(points), size))))
    for a, b, _, support in spec.terminal_columns:
        length = np.linalg.norm(np.subtract(b, a))
        size = max(support * min(0.6, spec.order / 6), spec.mesh_sizing.min_size or 0)
        if size >= (spec.mesh_sizing.max_size or np.inf):
            continue
        axis = int(np.argmax(np.subtract(b, a)))
        offsets = np.delete(np.eye(3), axis, axis=0) * (support * 0.75)
        cross = np.vstack((np.zeros(3), offsets, -offsets))
        path = np.linspace(a, b, min(256, int(np.ceil(length / size))) + 1)
        points = (path[:, None] + cross).reshape(-1, 3)
        marks.append(np.column_stack((points, np.full(len(points), size))))
    return np.vstack(marks) if marks else None


def _check_walls(op, hull, cells, lo, hi, tol):
    """Reject interior sheets even when there is no missing volume at a PEC wall."""
    from .geometry import geometry_basis

    other = op.plus[cells, :, 0] // op.n
    i, face = np.where((other < 0) | (other >= op.physical_count))
    if not len(i):
        return
    # Use the open box so end contacts and walls tangent to a side are legal.
    faces = geometry_basis(op.geometry_order).faces
    center, half = (hi + lo) / 2, (hi - lo) / 2 - tol
    nodes = hull[cells[i, None], faces[face]] - center
    near = np.all((nodes.max(axis=1) > -half) & (nodes.min(axis=1) < half), axis=1)
    for j in np.flatnonzero(near):
        # Separating axes of a triangle and box. Project the entire Bernstein
        # hull for curved faces to avoid missing a bulge across the contact.
        corners = np.delete(op.xyz[cells[i[j]]], face[j], axis=0)
        edges = corners - np.roll(corners, 1, axis=0)
        axes = np.vstack(
            (
                np.cross(edges[0], edges[1]),
                np.cross(edges[:, None], np.eye(3)).reshape(-1, 3),
            )
        )
        axes = axes[np.linalg.norm(axes, axis=1) > 0]
        dots = nodes[j] @ axes.T
        radius = abs(axes) @ half
        if np.all((dots.max(axis=0) > -radius) & (dots.min(axis=0) < radius)):
            raise ValueError("DGTD line support crosses a wall or domain boundary")
