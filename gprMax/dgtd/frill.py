"""A reciprocal, one-sided magnetic aperture feed on a fitted PEC wall."""

from dataclasses import dataclass

import numpy as np

from .field_monitors import FieldLocator
from .geometry import mass_matrices


@dataclass
class Frill:
    inner: float
    outer: float
    rows: tuple


def _wire(solids, point, axis):
    """Find a positive-going PEC monopole terminating on the feed plane."""
    normal = np.eye(3)[axis]
    radii = []
    for kind, params in solids:
        if kind != "ThinWire" and not (kind == "Cylinder" and params["material_id"] == "pec"):
            continue
        a, b = np.asarray([params["p1"], params["p2"]], float)
        if b[axis] < a[axis]:
            a, b = b, a
        if (
            np.allclose(a, point, rtol=0, atol=1e-11)
            and b[axis] > a[axis]
            and np.allclose(b - a, normal * (b - a)[axis], rtol=0, atol=1e-11)
        ):
            radii.append(float(params["radius" if kind == "ThinWire" else "r"]))
    if len(radii) != 1:
        raise ValueError(
            "A DGTD magnetic frill needs one axial ThinWire or PEC Cylinder starting at p1"
        )
    return radii[0]


def _trace(locator, points, axis):
    """Only sample faces of the planar PEC wall on the antenna side."""
    op = locator.op
    index, cells, bary = locator.containing(points)
    faces = (
        (op.plus[cells, :, 0] == -1)
        & np.isin(op.wall[cells, :, 0], (0, -1))
        & (bary < 1e-9)
        & (op.faces[cells, :, axis] < -1 + 1e-8)
    )
    use = faces.any(axis=1)
    samples, first = np.unique(index[use], return_index=True)
    if len(samples) != len(points):
        raise ValueError(
            "The full magnetic-frill annulus must be on a fitted PEC wall facing the antenna"
        )
    rows = np.flatnonzero(use)[first]
    return cells[rows], bary[rows], faces[rows].argmax(axis=1)


def aperture(op, obj):
    """Build the normalized coax current projection and its magnetic mass dual.

    I = integral H_phi / (rho log(b/a)) dS, which is exact for coax TEM.
    The load sees V = 2 V_inc - Z I. Project Z I and lift its transpose so
    that the existing matched-line update adds exactly V I to field power.
    """
    from .native_ports import _row

    axis = "xyz".find(obj.polarisation.lower())
    point, z = np.asarray(obj.point, float), float(obj.zcoax)
    if axis < 0 or len(obj.polarisation) != 1 or not np.isfinite(z) or z <= 0:
        raise ValueError("A DGTD magnetic frill needs positive zcoax and x, y or z polarization")
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("A DGTD magnetic frill needs a finite position")
    key = (*point, axis, z)
    if key in op.frills:
        return op.frills[key]
    scale = op.spec.length_scale
    a = scale * _wire(op.antenna_solids, (point - op.spec.origin) / scale, axis)
    u, v = (axis + 1) % 3, (axis + 2) % 3
    locator = FieldLocator(op)
    sample, _, _ = _trace(locator, point[None, :] + 1.001 * a * np.eye(3)[[u]], axis)
    impedance = op.medium[sample[0], 4]
    log_ratio = 2 * np.pi * z / impedance
    if log_ratio >= np.log(np.ptp(op.xyz[:, :, u]) / a):
        raise ValueError("Magnetic-frill annulus exceeds the DGTD mesh")
    b = a * np.exp(log_ratio)
    # Tensor-product quadrature in polar coordinates. The radius in the
    # surface Jacobian cancels the reciprocal radius of the magnetic sheet.
    x, w = np.polynomial.legendre.leggauss(20)
    theta = 2 * np.pi * (np.arange(128) + 0.5) / 128
    radial = np.zeros((len(theta), 3))
    radial[:, u], radial[:, v] = np.cos(theta), np.sin(theta)
    radii = a + 0.5 * (1 + x) * (b - a)
    points = point + (radii[:, None, None] * radial).reshape(-1, 3)
    cells, bary, faces = _trace(locator, points, axis)
    unique, index = np.unique(cells, return_inverse=True)
    if (
        op.bulk.special[unique].any()
        or op.medium[unique, 2:4].any()
        or not np.all(op.bulk.law_ids[unique] == op.bulk.law_ids[sample[0]])
    ):
        raise ValueError("A magnetic-frill aperture needs a uniform, lossless isotropic dielectric")
    weights = (z * np.pi * (b - a) / (len(theta) * log_ratio)) * w
    tangent = np.cross(np.eye(3)[axis], radial)
    data = (weights[:, None, None] * tangent).reshape(-1, 3)
    projection = np.zeros((len(unique), op.n, 3))
    np.add.at(projection, index, op.ref.basis(bary)[:, :, None] * data[:, None, :])
    dual = np.linalg.solve(mass_matrices(op, unique), projection) * op.medium[unique, 1, None, None]
    ids = 6 * (op.n * unique[:, None, None] + np.arange(op.n)[None, :, None]) + np.arange(3, 6)
    beta = np.sum(projection * dual)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("Unresolved magnetic-frill aperture")
    rows = unique, b - a, _row(ids, projection, op.size), _row(ids, dual, op.size), beta
    # Center the PEC flux on each driven face. The magnetic lift prescribes
    # the tangential E trace and uses the interior H for the return current.
    # An upwind PEC flux would also dissipate |E_t|²/eta at the aperture.
    op.wall[cells, faces, 0] = -1
    op.frills[key] = Frill(a, b, rows)
    return op.frills[key]
