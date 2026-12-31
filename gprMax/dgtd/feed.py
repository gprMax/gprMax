"""Finite square current columns for tetrahedral terminals."""

import numpy as np
from scipy.constants import c


def automatic_width(frequency):
    """Match the area of a vacuum cylinder of radius lambda_min / 100."""
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Automatic DGTD feeds need a positive finite frequency")
    return np.sqrt(np.pi) * (c / (100 * frequency))


def square_bounds(a, b, axis, width):
    """Bounding box in increasing physical coordinates, regardless of polarity."""
    pad = np.full(3, width / 2)
    pad[axis] = 0
    return np.array([np.minimum(a, b) - pad, np.maximum(a, b) + pad])


def spacing_limit(a, b, axis, other_a, other_b, other_width=None):
    """Cap neighbouring parallel squares so they share at most a side."""
    x = sorted((a[axis], b[axis]))
    y = sorted((other_a[axis], other_b[axis]))
    if min(x[1], y[1]) <= max(x[0], y[0]) + 1e-12:
        return np.inf
    distance = np.max(abs(np.subtract(a, other_a))[np.arange(3) != axis])
    return distance if other_width is None else 2 * distance - other_width


def box_contact_limit(a, b, axis, lo, hi):
    """Largest centred square on an adjoining rectangular conductor cap."""
    start, stop = sorted((a[axis], b[axis]))
    if abs(hi[axis] - start) > 1e-12 and abs(lo[axis] - stop) > 1e-12:
        return np.inf
    clearance = np.minimum(np.subtract(a, lo), np.subtract(hi, a))[np.arange(3) != axis].min()
    return 2 * clearance if clearance > 0 else np.inf


def _contact_width(solids, a, b, axis, width):
    """Keep a centred square within a known flat conductor end face."""
    transverse = np.arange(3) != axis
    for kind, solid in solids:
        if kind not in ("Box", "Plate", "Cylinder", "ThinWire"):
            continue
        if kind != "ThinWire" and solid.get("material_id") != "pec":
            continue
        start, stop = np.asarray(solid["p1"]), np.asarray(solid["p2"])
        lo, hi = np.minimum(start, stop), np.maximum(start, stop)
        if not (abs(hi[axis] - a[axis]) < 1e-12 or abs(lo[axis] - b[axis]) < 1e-12):
            continue
        if kind in ("Box", "Plate"):
            width = min(width, box_contact_limit(a, b, axis, lo, hi))
        elif np.array_equal(start[transverse], stop[transverse]):
            radius = solid["r"] if kind == "Cylinder" else solid["radius"]
            clearance = radius - np.linalg.norm((a - start)[transverse])
            if clearance > 0:
                width = min(width, np.sqrt(2) * clearance)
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


def columns(cad, terminals, frequency):
    """Resolve all column dimensions at the same band before partitioning the CAD."""
    records = []
    paths = []
    for obj in terminals:
        axis = "xyz".index(obj.polarisation.lower())
        ends = endpoints(obj, axis, frequency)
        if not np.isfinite(ends).all():
            raise ValueError("DGTD terminal endpoints must be finite")
        a, b = sorted(map(tuple, ends))
        paths.append((axis, a, b))
    for i, (axis, a, b) in enumerate(paths):
        width = automatic_width(frequency) if frequency is not None else (b[axis] - a[axis]) / 4
        for j, (other_axis, start, stop) in enumerate(paths):
            if i != j and axis == other_axis:
                width = min(width, spacing_limit(a, b, axis, start, stop))
        if width <= 0:
            raise ValueError("Overlapping DG terminals require their own gap and polarisation")
        if cad is not None:
            width = _contact_width(cad["solids"], np.asarray(a), np.asarray(b), axis, width)
        records.append((a, b, width))
    return tuple(records)


def partition(cad, records):
    """Insert fixed volumes in the CAD, preserving the host material."""
    boxes = []
    for a, b, width in records:
        axis = np.argmax(np.subtract(b, a))
        lo, hi = square_bounds(a, b, axis, width)
        if cad is not None and (
            np.any(lo + 1e-12 < cad["bounds"][0]) or np.any(hi - 1e-12 > cad["bounds"][1])
        ):
            raise ValueError("Automatic DGTD feed extends outside the domain. Use a fitted gap.")
        for _, box in boxes:
            if np.all(np.minimum(hi, box["p2"]) - np.maximum(lo, box["p1"]) > 1e-12):
                raise ValueError("Overlapping DG terminals require separate feed volumes")
        boxes.append(("Box", dict(p1=lo.tolist(), p2=hi.tolist(), material_id="free_space")))
    if cad is not None and boxes:
        # Later solids win in an OCC fragment. Inserting the partition first
        # leaves dielectric inclusions, conductors and named groups intact.
        cad["solids"] = boxes + list(cad["solids"])


def _clip_moments(op, cell, lo, span):
    """Integrate each basis function over an affine tetrahedron cut by the box."""
    from itertools import combinations

    from scipy.spatial import ConvexHull

    from .geometry import quadrature

    # Unit box coordinates u. Its six planes and the tetrahedron's four
    # barycentric inequalities define a convex polyhedron. Each vertex is
    # an intersection of three planes, including coplanar degeneracies.
    linear = op.inverse[cell] * span
    offset = op.inverse[cell] @ (lo - op.xyz[cell, 0])
    linear = np.vstack((-linear.sum(axis=0), linear))
    offset = np.r_[1 - offset.sum(), offset]
    normals = np.vstack((linear, np.eye(3), -np.eye(3)))
    shifts = np.r_[offset, np.zeros(3), np.ones(3)]
    scale = np.linalg.norm(normals, axis=1)
    normals /= scale[:, None]
    shifts /= scale
    planes = np.array(list(combinations(range(10), 3)))
    planes = planes[abs(np.linalg.det(normals[planes])) > 1e-13]
    points = np.linalg.solve(normals[planes], -shifts[planes, None])[..., 0]
    points = points[(points @ normals.T + shifts >= -1e-11).all(axis=1)]
    if len(points) < 4:
        return None
    points = np.unique(points.round(13), axis=0)
    center = points.mean(axis=0)
    if len(points) < 4 or np.linalg.matrix_rank(points - center, tol=1e-11) < 3:
        return None
    faces = points[ConvexHull(points).simplices]
    # A fan from the centroid gives a disjoint union of simplexes.
    jac = abs(np.linalg.det(faces - center)) * np.prod(span)
    bary, weights = quadrature(3, op.ref.order)
    u = center + bary[:, 1:] @ (faces - center)
    basis = op.ref.basis(u @ linear.T + offset)
    return np.einsum("t,q,tqi->i", jac, weights, basis)


def _mapped_moments(op, cells, lo, hi):
    """Integrate a square crossing genuinely curved cells by nested cubature."""
    from scipy.stats import qmc

    from .field_monitors import FieldLocator
    from .geometry import mass_matrices

    locator = FieldLocator(op, cells)
    corners = np.stack(np.meshgrid(*zip(lo, hi), indexing="ij"), axis=-1).reshape(-1, 3)
    if np.unique(locator.containing(corners)[0]).size != 8:
        raise ValueError("Automatic DGTD feed extends outside the meshed volume")
    mass = mass_matrices(op, cells)
    volume = np.prod(hi - lo)
    previous = None
    # Refine the physical box quadrature until the change in the projected
    # source is small in the physical mass norm. Never drop missing points.
    # A tensor rule can miss the same thin region along a near-aligned
    # curved face at every node on a whole plane. Scramble reproducibly.
    sampler = qmc.Sobol(3, seed=17)
    total = np.zeros((len(cells), op.n))
    for power in range(11, 19):
        points = lo + sampler.random_base2(power if previous is None else power - 1) * (hi - lo)
        for first in range(0, len(points), 2048):
            block = points[first:first + 2048]
            idx, elements, bary = locator.containing(block)
            counts = np.bincount(idx, minlength=len(block))
            if not counts.all():
                raise ValueError("Automatic DGTD feed extends outside the meshed volume")
            np.add.at(total, np.searchsorted(cells, elements), op.ref.basis(bary) / counts[idx, None])
        result = total * (volume / (1 << power))
        if previous is not None:
            diff = result - previous
            change = np.sum(diff * np.linalg.solve(mass, diff[..., None])[..., 0])
            if change <= 0.005**2 * volume:
                active = result.sum(axis=1) > 0
                return cells[active], result[active]
        previous = result
    raise ValueError("Unresolved automatic feed on curved cells. Fit a named gap to the mesh.")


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
        axes = np.vstack((
            np.cross(edges[0], edges[1]),
            np.cross(edges[:, None], np.eye(3)).reshape(-1, 3),
        ))
        axes = axes[np.linalg.norm(axes, axis=1) > 0]
        dots = nodes[j] @ axes.T
        radius = abs(axes) @ half
        if np.all((dots.max(axis=0) > -radius) & (dots.min(axis=0) < radius)):
            raise ValueError("Automatic DGTD feed crosses a wall or domain boundary")


def moments(op, bounds):
    """Integrate physical test functions, exactly for fitted and affine meshes."""
    from .geometry import control_points, mass_matrices

    lo, hi = bounds
    span = hi - lo
    tol = 1e-10 * span.min() + 64 * np.finfo(float).eps * abs(bounds).max()
    hull = control_points(op, slice(op.physical_count))
    lower, upper = hull.min(axis=1), hull.max(axis=1)
    near = np.all((upper > lo + tol) & (lower < hi - tol), axis=1)
    candidates = np.flatnonzero(near)
    _check_walls(op, hull, candidates, lo, hi, tol)
    inside = np.all((lower >= lo - tol) & (upper <= hi + tol), axis=1)
    cells = np.flatnonzero(near & inside)
    integral = mass_matrices(op, cells).sum(axis=1)
    if not np.isclose(integral.sum(), np.prod(span), rtol=1e-9, atol=0):
        cuts = np.flatnonzero(near & ~inside)
        if op.curved is not None and np.any(op.curved.lookup[cuts] >= 0):
            return _mapped_moments(op, candidates, lo, hi)
        partial = []
        for cell in cuts:
            row = _clip_moments(op, cell, lo, span)
            if row is not None:
                partial.append((cell, row))
        if partial:
            ids, values = zip(*partial)
            cells = np.concatenate((cells, ids))
            integral = np.vstack((integral, values))
    if not cells.size or not np.isclose(integral.sum(), np.prod(span), rtol=1e-8, atol=0):
        raise ValueError("Automatic DGTD feed extends outside the mesh or intersects a conductor")
    return cells, integral
