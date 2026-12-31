"""Paired DG traces on fitted rectangular Huygens surfaces."""

import numpy as np

from .geometry import face_geometry, geometry_basis, quadrature


def accumulator_bytes(sums):
    """Count sums, plus the equally sized compensation buffer on Metal."""
    return sums.size * sums.dtype.itemsize * (2 if sums.dtype == np.float32 else 1)


def surface_planes(surface):
    """Yield each active rectangle with its label and outward orientation."""
    lo, hi = np.asarray([surface.lower_bound, surface.upper_bound], dtype=float)
    labels = {a + suffix for a in "xyz" for suffix in ("0", "max")}
    if (
        lo.shape != (3,)
        or not np.all(np.isfinite([lo, hi]))
        or not np.all(hi > lo)
        or not set(surface.omit_faces) < labels
        or len(set(surface.omit_faces)) != len(surface.omit_faces)
    ):
        raise ValueError("Invalid DGTD NTFF box bounds or omitted faces")
    for axis, name in enumerate("xyz"):
        for sign, bound, suffix in ((-1, lo, "0"), (1, hi, "max")):
            label = name + suffix
            if label not in surface.omit_faces:
                a, b = lo.copy(), hi.copy()
                a[axis] = b[axis] = bound[axis]
                yield label, axis, sign, a, b


def _opposite(op, elements, faces, tol, label):
    """Check connectivity, permutation and the whole polynomial face map."""
    nodes = op.plus[elements, faces]
    other = nodes[:, 0] // op.n
    if (
        np.any((other < 0) | (other >= op.physical_count) | (other == elements))
        or np.any(nodes // op.n != other[:, None])
    ):
        raise ValueError(
            f"DGTD {label} requires two physical neighbours away from walls, "
            "coupling interfaces and ports"
        )
    local = nodes % op.n
    powers = op.ref.powers[local]
    opposite = (powers.sum(axis=1) == 0)
    if np.any(opposite.sum(axis=1) != 1):
        raise ValueError(f"Invalid DGTD face-node pairing on {label}")
    right_face = opposite.argmax(axis=1)
    if not np.allclose(
        op.faces[elements, faces, :3], -op.faces[other, right_face, :3], atol=1e-8, rtol=0
    ):
        raise ValueError(f"DGTD neighbours on {label} must be on opposite sides")
    right = op.ref.faces[right_face]
    left = elements[:, None] * op.n + op.ref.faces[faces]
    perm = np.argsort(local, axis=1)
    if (
        np.any(np.take_along_axis(local, perm, axis=1) != right)
        or np.any(op.plus[other, right_face] != np.take_along_axis(left, perm, axis=1))
    ):
        raise ValueError(f"Non-reciprocal DGTD face-node pairing on {label.removeprefix('NTFF face ')}")

    # Each local vertex must have the corresponding barycentric index on
    # the neighbour. This also checks the permutation of higher-order nodes.
    corners = op.ref.triangle.nodes.argmax(axis=0)
    vertices = powers[:, corners].argmax(axis=-1)
    if np.any(np.take_along_axis(powers, vertices[:, None, :], axis=2) != op.ref.triangle.powers):
        raise ValueError(f"Incorrect DGTD face-node permutation on {label}")
    if getattr(op, "geometry_nodes", None) is None:
        left_map = op.xyz[elements[:, None], geometry_basis(1).faces[faces]]
        right_map = op.xyz[other[:, None], vertices]
    else:
        ref = geometry_basis(op.geometry_order)
        left_map = op.geometry_nodes[elements[:, None], ref.faces[faces]]
        bary = np.eye(4)[vertices]
        right_map = ref.basis(ref.triangle.nodes @ bary) @ op.geometry_nodes[other]
    if not np.allclose(left_map, right_map, atol=tol, rtol=0):
        raise ValueError(f"Noncoincident DGTD face maps on {label}")
    return other


def rectangle_traces(op, axis, sign, a, b, bary, weights, tol, label):
    """Pair both sides of a fitted interior rectangle in one face-node order."""
    xyz = op.xyz[: op.physical_count]
    # Only inspect the inside orientation. Omitted faces need not
    # delimit a closed set of tetrahedra (e.g. a feed through a cut).
    distance = sign * (xyz[:, :, axis] - a[axis])
    on = abs(distance) <= tol
    k = np.flatnonzero((on.sum(axis=1) == 3) & (distance.min(axis=1) < -tol))
    f = distance[k].argmin(axis=1)
    vertices = xyz[k[:, None], geometry_basis(1).faces[f]]
    mask = np.all((vertices >= a - tol) & (vertices <= b + tol), axis=(1, 2))
    k, f = k[mask], f[mask]
    other = _opposite(op, k, f, tol, label)
    points, normal, jac = face_geometry(op, k, f, bary)
    outward = sign * np.eye(3)[axis]
    if (
        not np.allclose(normal, outward, atol=1e-8, rtol=0)
        or np.any((points < a - tol) | (points > b + tol))
    ):
        raise ValueError(f"DGTD {label} must be planar with outward normals")
    area = jac * weights
    covered, expected = area.sum(), np.delete(b - a, axis).prod()
    if not np.isclose(covered, expected, rtol=1e-8, atol=0):
        raise ValueError(
            f"DGTD mesh covers {covered:g} of {expected:g} m² on {label}. "
            "Remesh with all active rectangles as conforming interior surfaces."
        )
    return k, f, other, points, outward, area


class FacePairs:
    """A single owner for each face, with both sides in the same nodal order."""

    def __init__(self, op, surface):
        degree = max(6, 2 * op.ref.order + 2 * (getattr(op, "geometry_order", 1) - 1))
        bary, weights = quadrature(2, degree)
        xyz = op.xyz[: op.physical_count]
        extent = np.subtract(surface.upper_bound, surface.lower_bound)
        tol = max(np.max(extent) * 1e-9, np.max(np.abs(xyz)) * 1e-14)
        positions, areas, normals, owners, neighbours, local = [], [], [], [], [], []
        for label, axis, sign, a, b in surface_planes(surface):
            k, f, other, points, outward, area = rectangle_traces(
                op, axis, sign, a, b, bary, weights, tol, f"NTFF face {label}"
            )
            positions.append(points)
            normals.append(np.broadcast_to(outward, points.shape))
            areas.append(area)
            owners.append(k)
            neighbours.append(other)
            local.append(f)
        self.inside = np.concatenate(owners)
        self.outside = np.concatenate(neighbours)
        self.faces = np.concatenate(local)
        self.rows = np.repeat(np.arange(len(self.inside), dtype=np.int32), len(bary))
        self.xyz = np.concatenate(positions).reshape(-1, 3)
        self.normals = np.ascontiguousarray(np.concatenate(normals).reshape(-1, 3))
        self.area = np.concatenate(areas).ravel()
        self.interpolation = op.ref.triangle.basis(bary)
        self.basis = np.tile(self.interpolation, (len(self.inside), 1))
        self.nodes = np.stack(
            [
                self.inside[:, None] * op.n + op.ref.faces[self.faces],
                op.plus[self.inside, self.faces],
            ],
            axis=1,
        ).astype(np.int32)

    def ksir_rule(self, op):
        """Average the two scalar traces and their derivatives along the *same* n."""
        from .geometry import reference_points
        from .ksir import normal_weights

        basis, gradient = [], []
        for elements in (self.inside, self.outside):
            owners = elements[self.rows]
            b = op.ref.basis(reference_points(op, owners, self.xyz))
            basis.append(b)
            gradient.append(normal_weights(op, owners, self.xyz, b, self.normals))
        cells = np.column_stack((self.inside, self.outside))
        nodes = cells[..., None] * op.n + np.arange(op.n)
        return nodes, np.hstack(basis) * 0.5, np.hstack(gradient) * 0.5

    def impedance(self, op, medium):
        """Frequency-dependent local wave impedance in the engineering convention."""
        if medium is None:
            return np.array([[op.medium[self.inside[0], 4]]]), np.zeros(len(self.inside), int)
        from scipy.constants import epsilon_0, mu_0

        axis = "xyz".index(medium.axis)
        positions = self.xyz[:, axis].reshape(len(self.inside), -1)
        layers = np.searchsorted(-np.asarray(medium.interfaces), -positions)
        if np.any(layers != layers[:, :1]):
            raise ValueError("DGTD NTFF face straddles a declared layer interface")
        # Principal square root gives positive real impedance for passive layers.
        z = np.sqrt(mu_0 * medium.relative_permeability / (epsilon_0 * medium.relative_permittivity))
        if not np.all(np.isfinite(z) & (z.real > 0)):
            raise ValueError("DGTD NTFF requires finite passive layer impedances")
        return z, layers[:, 0]


class Flux:
    """Compile oriented pairs into two sums and two differences per tangential vector.

    Per output row the four indices gather the two limits of the mean field,
    then the two limits of the jump field. A signed one-based material index
    encodes the orientation of the mean. The jump always uses inside minus
    outside, including on a lower face.
    """

    def __init__(self, indices, codes, penalty, subgrid):
        self.indices = np.ascontiguousarray(indices.reshape(-1, 4), dtype=np.int32)
        self.codes = np.ascontiguousarray(codes.ravel(), dtype=np.int32)
        # Coupled subgrids use a centered trace on the host observation
        # clock. A zero jump coefficient keeps the resident DFT shared.
        self.trace = "centered" if subgrid else "upwind"
        self.penalty = np.zeros_like(penalty[:1]) if subgrid else penalty
        self.sign = np.sign(self.codes) * 0.5
        self.material = abs(self.codes) - 1

    @classmethod
    def surface(cls, pairs, z, layers, *, subgrid):
        normals = pairs.normals.reshape(len(pairs.inside), -1, 3)[:, 0]
        axis, sign = abs(normals).argmax(axis=1), normals.sum(axis=1)
        u, v = (axis + 1) % 3, (axis + 2) % 3
        mean = np.column_stack((3 + v, 3 + u, v, u))
        jump = np.column_stack((u, v, u + 3, v + 3))
        base = 6 * pairs.nodes.transpose(0, 2, 1)[:, :, None, :]
        indices = np.concatenate([base + c[:, None, :, None] for c in (mean, jump)], axis=3)
        # n x H_avg - jump(E_t)/(2Z), -n x E_avg - Z jump(H_t)/2
        orientation = sign[:, None] * [-1, 1, 1, -1]
        coeff = orientation * (2 * layers[:, None] + [1, 1, 2, 2])
        codes = np.repeat(coeff[:, None, :], pairs.nodes.shape[2], axis=1)
        penalty = -0.5 * np.stack((1 / z, z), axis=-1).reshape(len(z), -1)
        return cls(indices, codes, penalty, subgrid)

    @classmethod
    def contour(cls, edges, tm, z, *, subgrid):
        """Scalar and signed tangential field with t = w × n in a cyclic basis.

        TM uses E_w* = avg(E_w) - Z jump(H_t)/2 and
        H_t* = avg(H_t) - jump(E_w)/(2Z). The dual TE pair has plus signs.
        """
        indices, codes = [], []
        for edge in edges:
            t = edge.transverse
            sign = edge.tangent[t]
            a, b = (0, t + 1) if tm else (2, t)
            scalar, transverse = (3 * edge.ids + c for c in (a, b))
            tangential_jump = transverse if sign > 0 else transverse[::-1]
            indices.append(np.stack((
                np.concatenate((scalar, tangential_jump)),
                np.concatenate((transverse, scalar)),
            ), axis=0).transpose(2, 3, 0, 1))
            codes.append(np.broadcast_to([1, 2 * sign], (*edge.ids.shape[1:], 2)))
        penalty = np.array([[-0.5 * z, -0.5 / z] if tm else [0.5 / z, 0.5 * z]])
        return cls(np.concatenate(indices), np.concatenate(codes), penalty, subgrid)

    def sample(self, fields):
        values = np.asarray(fields).reshape(-1)[self.indices]
        avg = (values[:, 0] + values[:, 1]) * self.sign
        jump = values[:, 2] - values[:, 3]
        return avg + self.penalty[:, self.material] * jump


def cartesian(samples, trace):
    """Interpolate four tangential components and expand to Cartesian J and M."""
    nodal = samples.reshape(-1, len(trace.pairs.inside), trace.n, 4)
    normals = trace.pairs.normals
    axis = abs(normals).argmax(axis=1)
    u, v = (axis + 1) % 3, (axis + 2) % 3
    components = np.column_stack((u, v, u + 3, v + 3))
    data = np.zeros((len(nodal), len(axis), 6), dtype=nodal.dtype)
    for row, values in zip(data, nodal):
        projected = trace.pairs.interpolation @ values
        row[np.arange(len(axis))[:, None], components] = projected.reshape(-1, 4)
    return trace.images.reflect(data)
