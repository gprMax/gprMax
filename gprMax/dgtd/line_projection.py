"""Project finite-radius axial currents without cutting the tetrahedral mesh."""

import numpy as np
from scipy.special import roots_legendre

from .feed import _check_walls, line_dimensions, square_bounds
from .geometry import control_points, geometry_basis, jacobians, map_points, quadrature
from .line_circuit import Correction, profile


def _contacts(op, hull, candidates, axis, a, b, radius, tol):
    """Verify that each complete disk lies on a flat PEC end face.

    The edges incident to just one cap triangle delimit its exterior or a hole.
    Test their distances to the centre as well as inclusion of the centre.
    """
    side = np.arange(3) != axis
    basis = geometry_basis(op.geometry_order)
    i, f = np.where(op.plus[candidates, :, 0] == -1)
    if not len(i):
        return False
    cells = candidates[i]
    z = hull[cells[:, None], basis.faces[f], axis]
    for end in (a, b):
        on = (abs(z - end[axis]) <= tol).all(axis=1)
        if not on.any():
            return False
        offsets = np.array([np.delete(np.arange(4), k) for k in range(4)])
        ids = op.tets[cells[on, None], offsets[f[on]]]
        xy = (op.vertices[ids] - end)[:, :, side]
        uv = np.linalg.solve(
            (xy[:, 1:] - xy[:, :1]).transpose(0, 2, 1), -xy[:, :1].transpose(0, 2, 1)
        )
        if not (
            (uv.min(axis=(1, 2)) > -1e-10) & (uv.sum(axis=(1, 2)) < 1 + 1e-10)
        ).any():
            return False
        edges = np.sort(ids[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        edges, counts = np.unique(edges, axis=0, return_counts=True)
        e = (op.vertices[edges[counts == 1]] - end)[:, :, side]
        delta = e[:, 1] - e[:, 0]
        t = np.clip(-(e[:, 0] * delta).sum(axis=1) / (delta**2).sum(axis=1), 0, 1)
        if np.any(np.linalg.norm(e[:, 0] + t[:, None] * delta, axis=1) < radius - tol):
            return False
    return True


def _smooth(op, cells, a, b, axis, radius, ratio):
    """Integrate the smooth taper cell by cell, including the volume Jacobians.

    Between PEC caps no active tetrahedron cuts the end of the axial support
    inside the disk. The only interior break is at the C2 radial cutoff.
    """
    bary, weights = quadrature(3, 23)
    basis = op.ref.basis(bary)
    values = np.zeros((len(cells), op.n))
    radial = profile(ratio)[0]
    for first in range(0, len(cells), 32):
        group = cells[first : first + 32]
        points = map_points(op, group, bary)
        u = np.sum(((points - a)[:, :, np.arange(3) != axis] / radius) ** 2, axis=2)
        active = (
            (u < 1) & (points[:, :, axis] > a[axis]) & (points[:, :, axis] < b[axis])
        )
        density = np.where(active, radial(np.minimum(u, 1.0)), 0.0) / (
            np.pi * radius**2
        )
        metric = abs(np.linalg.det(jacobians(op, group, bary)))
        values[first : first + 32] = (weights * metric * density) @ basis
    return values


def _rays(a, axis, radius, ratio, count):
    """Polar disk quadrature in squared radius. Each ray carries a fraction of I."""
    u, w = roots_legendre(count)
    u, w = (1 + u) / 2, w / 2
    if ratio is not None:
        w *= profile(ratio)[0](u)
    angles = (np.arange(4 * count) + 0.5) * (np.pi / (2 * count))
    points = np.tile(a, (len(u) * len(angles), 1))
    points[:, np.arange(3) != axis] += radius * (
        np.sqrt(u[:, None, None]) * np.stack((np.cos(angles), np.sin(angles)), axis=1)
    ).reshape(-1, 2)
    return points, np.repeat(w / len(angles), len(angles))


def _affine(op, cells, axis, length, points, weights):
    """Clip each axial ray in barycentric coordinates. Integrate each piece exactly."""
    z, w = roots_legendre(op.spec.order // 2 + 1)
    values = np.zeros((len(cells), op.n))
    width = np.arange(3) != axis
    bounds = op.xyz[cells][:, :, width]
    lower, upper = bounds.min(axis=1), bounds.max(axis=1)
    for i, cell in enumerate(cells):
        inside = ((points[:, width] >= lower[i]) & (points[:, width] <= upper[i])).all(
            axis=1
        )
        if not inside.any():
            continue
        x = (points[inside] - op.xyz[cell, 0]) @ op.inverse[cell].T
        x = np.column_stack((1 - x.sum(axis=1), x))
        slope = op.inverse[cell, :, axis]
        slope = np.r_[-slope.sum(), slope]
        cut = np.divide(-x, slope, out=np.zeros_like(x), where=slope != 0)
        start = cut.max(axis=1, where=slope > 0, initial=0.0)
        stop = cut.min(axis=1, where=slope < 0, initial=length)
        valid = (stop > start) & ~np.any((slope == 0) & (x < 0), axis=1)
        if valid.any():
            half = (stop[valid] - start[valid]) / 2
            s = start[valid, None] + half[:, None] * (z + 1)
            bary = x[valid, None, :] + s[:, :, None] * slope
            scale = (weights[inside][valid] * half)[:, None] * w
            values[i] = scale.ravel() @ op.ref.basis(bary.reshape(-1, 4))
    return values


def _mapped(op, cells, axis, length, points, weights):
    """Locate the physical quadrature directly on genuinely non-affine elements."""
    from .field_monitors import FieldLocator

    locator = FieldLocator(op, cells)
    result = np.zeros((len(cells), op.n))
    z, w = roots_legendre(32)
    for t, weight in zip(z, w):
        x = points.copy()
        x[:, axis] += (t + 1) * length / 2
        ids, bary = locator.coordinates(x)
        if np.any(ids < 0):
            raise ValueError("DGTD line extends outside the mesh. Use a fitted gap.")
        scale = length / 2 * weight * weights
        np.add.at(
            result, np.searchsorted(cells, ids), scale[:, None] * op.ref.basis(bary)
        )
    return result


def project_line(op, obj, axis, a, b, frequency):
    """Return the reciprocal weak load and, for two flat electrodes, its local circuit."""
    length = b[axis] - a[axis]
    records = getattr(op.spec, "terminal_columns", ())
    if records:
        dimensions = next(
            (row[2:] for row in records if row[:2] == (tuple(a), tuple(b))), None
        )
        if dimensions is None:
            raise ValueError("DGTD feed endpoints changed after mesh preparation")
        radius, support = dimensions
    else:
        radius, support = line_dimensions(frequency, length, np.inf, obj.radius)
    tol = 1e-10 * length + 64 * np.finfo(float).eps * max(abs(a).max(), abs(b).max())
    hull = control_points(op, slice(op.physical_count))
    lower, upper = hull.min(axis=1), hull.max(axis=1)

    def region(width):
        bounds = square_bounds(a, b, axis, 2 * width)
        near = ((upper > bounds[0] + tol) & (lower < bounds[1] - tol)).all(axis=1)
        return bounds, np.flatnonzero(near)

    bounds, cells = region(max(radius, support))
    compensate = _contacts(op, hull, cells, axis, a, b, max(radius, support), tol)
    # A gated hard source disconnects at stop. It cannot leave an inductor in series.
    if getattr(obj, "resistance", None) == 0 and getattr(obj, "stop", None) is not None:
        compensate = False
    if not compensate:
        support = radius
        bounds, cells = region(radius)
    if not len(cells):
        raise ValueError("DGTD feed extends outside the domain")
    _check_walls(op, hull, cells, *bounds, tol)
    if compensate and radius >= support:
        raise ValueError(
            "Insufficient room for finite-radius compensation. Use a fitted gap."
        )
    ratio = radius / support if compensate else None
    integral = None
    if compensate:
        integral = _smooth(op, cells, a, b, axis, support, ratio)
        if np.isclose(integral.sum(), length, rtol=1e-5, atol=0):
            integral *= length / integral.sum()
        else:
            integral = None  # Coarse elements can miss a narrow radial profile.
    if integral is None:
        count = max(24, min(96, int(np.ceil(5 * np.cbrt(len(cells))))))
        points, weights = _rays(a, axis, support, ratio, count)
        mapped = op.curved is not None and np.any(op.curved.lookup[cells] >= 0)
        integral = (_mapped if mapped else _affine)(
            op, cells, axis, length, points, weights
        )
    if not np.isclose(integral.sum(), length, rtol=1e-8, atol=0):
        raise ValueError("DGTD feed extends outside the mesh or intersects a conductor")
    active = np.any(integral != 0, axis=1)
    cells, integral = cells[active], integral[active]
    metadata = dict(
        FeedModel="finite_radius",
        FeedRadius=radius,
        FeedArea=np.pi * radius**2,
        FeedRadiusAutomatic=obj.radius == "auto",
        FeedSupportRadius=support,
        FeedBounds=bounds,
        FeedCompensation="foster" if compensate else "direct",
    )
    correction = None
    if compensate:
        if (
            np.unique(op.bulk.law_ids[cells]).size != 1
            or op.bulk.special[cells].any()
            or op.medium[cells, 2:4].any()
        ):
            raise ValueError(
                "A compensated DGTD line needs one lossless isotropic medium. Use a fitted gap."
            )
        ie, im = op.medium[cells[0], :2]
        correction = Correction.build(radius, support, length, 1 / ie, 1 / im)
        metadata.update(
            FeedSeriesL=correction.series_l,
            FeedParallelL=correction.parallel_l,
            FeedParallelC=correction.parallel_c,
        )
    return cells, integral, bounds, metadata, correction
