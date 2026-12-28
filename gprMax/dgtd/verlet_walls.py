"""Local midpoint surface impedances for a DGTD subgrid."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .geometry import face_geometry, mass_matrices


def bind_walls(backend, op, state, rhs, step, backing, layers):
    """Bind the implicit magnetic part separately from the centered PEC trace."""
    mask = op.wall[:, :, 0] > 0
    for offset in np.unique(op.wall[:, :, 0][mask]):
        if offset not in op.dynamic_laws and op.wall_coeff[offset] == 0:
            mask &= op.wall[:, :, 0] != offset
    walls = []
    if backing:
        overlap = mask & backing.active[:, None]
        if overlap.any():
            layer = VerletWalls(backend, op, state, rhs, step, overlap, layers)
            # Include the wall prediction in the upwind jump inside the
            # backing. Commit its history only after the corrected curl.
            backing.wall_trial = layer
            walls.append(layer)
            mask &= ~overlap
    if mask.any():
        walls.append(VerletWalls(backend, op, state, rhs, step, mask))
    return walls


def _tangents(normal):
    axis = np.eye(3)[np.argmin(abs(normal), axis=-1)]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    return np.stack((u, np.cross(normal, u)), axis=-2)


@dataclass
class WallMaps:
    """Instantaneous impedances, sample indices and packed history updates."""

    impedance: np.ndarray
    rows: np.ndarray | None
    coefficients: np.ndarray
    size: int


def wall_maps(coefficients, dynamic, offsets, step):
    """One trapezoidal state-space map per distinct fitted law."""
    impedance = coefficients[offsets].copy()
    rows, maps, size = [], [], 0
    for offset in np.unique(offsets):
        if offset not in dynamic:
            continue
        law = dynamic[offset]
        discrete = law.discretise(step)
        ids = np.flatnonzero(offsets == offset)
        impedance[ids] = discrete.Z0
        rows.append(
            np.column_stack(
                (ids, np.full(len(ids), len(maps)), size + law.order * np.arange(len(ids)))
            )
        )
        size += len(ids) * law.order
        maps.extend([law.order, *discrete.L / discrete.Z0, *discrete.G, *discrete.F.ravel()])
    if max(size, len(maps)) > np.iinfo(np.int32).max:
        raise ValueError("DGTD surface impedance history exceeds the kernel index range")
    indices = np.vstack(rows).astype(np.int32) if rows else None
    return WallMaps(impedance, indices, np.asarray(maps), size)


def _magnetic_response(op, elements, half, layers):
    """Inverse magnetic mass, including the local loss and stretch solves."""
    inverse = op.bulk.inverse_mass(elements)[:, 3:]
    sm = np.array([[m.sm for m in axes] for axes in op.bulk.axes])
    gamma = sm[op.bulk.groups[elements]] * inverse
    mass = inverse / (1 + half * gamma)
    if not layers:
        return mass, []
    histories = []
    identity = np.eye(op.n)
    response = mass[:, :, None, None] * identity
    for layer in layers:
        _, i, j = np.intersect1d(elements, layer.elements, assume_unique=True, return_indices=True)
        if not len(i):
            continue
        # The axial filter maps an added curl by I + w D. The transverse
        # filter uses its inverse. The impedance solve sees this same map.
        transverse = layer.transverse[j]
        response[i] = mass[i, :, None, None] * transverse[:, None]
        axis = layer.axis
        response[i, axis] = mass[i, axis, None, None] * (identity + half * layer.damping[j])
        # v' equals the stretched rate transversely and the free rate
        # axially. Undo the material solve before correcting this history.
        scale = 2 * half * op.medium[elements[i], 1, None] / mass[i]
        maps = scale[:, :, None, None] * identity
        maps[:, axis] = scale[:, axis, None, None] * transverse
        local = np.arange(op.n)
        component = np.arange(3)
        rows = (6 * j[:, None] + 3 + component)[:, :, None] * op.n + local
        columns = (op.n * i[:, None] + local)[:, None, :] * 3 + component[:, None]
        correction = sparse.coo_matrix(
            (
                maps.ravel(),
                (
                    np.broadcast_to(rows[:, :, :, None], maps.shape).ravel(),
                    np.broadcast_to(columns[:, :, None, :], maps.shape).ravel(),
                ),
            ),
            shape=(layer.q.size, 3 * op.n * len(elements)),
        ).tocsr()
        correction.eliminate_zeros()
        histories.append((layer.q, correction))
    return response, histories


def _local_response(op, count, faces, axes, scale, mass, impedance, half):
    """Condense all impedance faces of each tetrahedron together.

    P extracts two tangential H components and L is the reciprocal
    magnetic lift. In this basis q = -n x H has the same coordinates as
    P H. A wall voltage v adds -L v to the free magnetic rate. Thus
    (Z0^-1 + w P L) v = P(H + w r) + L_wall x / Z0.
    """
    n = 3 * op.n
    m = count * 2 * op.nf
    axis = axes.reshape(-1, count, 2, 3)
    local_faces = faces.reshape(-1, count)
    coefficients = impedance.reshape(-1, m)
    blocks = np.empty((len(mass), n, m))
    # Bound setup scratch even for P4 surfaces with multiple faces per tet.
    for first in range(0, len(mass), 256):
        part = slice(first, first + 256)
        f, t = local_faces[part], axis[part]
        trace = np.eye(op.n)[op.ref.faces[f]]
        p = np.einsum("kfqj,kfac->kfqajc", trace, t).reshape(-1, m, n)
        if mass.ndim == 2:
            lift = np.einsum("kfjq,kfac,kc,kf->kjcfqa", op.ref.lift[f], t, mass[part], scale[part])
        else:
            lift = np.einsum(
                "kcij,kfjq,kfac,kf->kicfqa",
                mass[part],
                op.ref.lift[f],
                t,
                scale[part],
                optimize=True,
            )
        lift = lift.reshape(-1, n, m)
        system = half * (p @ lift)
        ids = np.arange(m)
        system[:, ids, ids] += 1 / coefficients[part]
        blocks[part] = -lift @ np.linalg.inv(system)
    idx = np.arange(len(mass) + 1, dtype=np.int32)
    return sparse.bsr_matrix((blocks, idx[:-1], idx), shape=(n * len(mass), m * len(mass)))


def _mapped_response(op, elements, faces, counts, mass, z, half):
    """Pair every physical wall quadrature sample with its mass-adjoint lift.

    Eliminate the wall variables in the volume space. This keeps the dense
    factorization at 3*n even on tetrahedra with several curved wall faces.
    """
    c = op.curved
    owners = np.repeat(elements, counts[elements])
    _, normal, area = face_geometry(op, owners, faces, c.bary)
    axes = _tangents(normal)
    weights = area * c.weights
    indices = 6 * (owners[:, None] * op.n + op.ref.faces[faces])[:, :, None] + 3 + np.arange(3)
    values = np.einsum("qj,kqac->kqajc", c.trace, axes)
    columns = np.broadcast_to(indices[:, None, None], values.shape)
    trace = sparse.csr_matrix(
        (values.ravel(), columns.ravel(), np.arange(0, values.size + 1, 3 * op.nf)),
        shape=(len(z), op.size),
    )
    trace.eliminate_zeros()
    blocks = []
    start = 0
    for count in np.unique(counts[elements]):
        select = np.flatnonzero(counts[elements] == count)
        n, m = 3 * op.n, count * c.nq * 2
        output = np.empty((len(select), n, m))
        for first in range(0, len(select), 32):
            ids = select[first : first + 32]
            sl = slice(start, start + count * len(ids))
            nodes = np.eye(op.n)[op.ref.faces[faces[sl]]]
            basis = c.trace @ nodes
            p = np.einsum("kqj,kqac->kqajc", basis, axes[sl]).reshape(-1, m, n)
            weighted = p * (weights[sl][..., None] * z.reshape(-1, c.nq, 2)[sl]).reshape(-1, m, 1)
            inv = np.linalg.inv(mass_matrices(op, elements[ids]))
            lift = np.einsum("kij,kmjc->kicm", inv, weighted.reshape(-1, m, op.n, 3))
            if mass.ndim == 2:
                lift *= mass[ids, None, :, None]
            else:
                lift = np.einsum("kcij,kjcm->kicm", mass[ids], lift)
            lift = lift.reshape(-1, n, m)
            output[first : first + len(ids)] = -np.linalg.solve(np.eye(n) + half * (lift @ p), lift)
            start = sl.stop
        idx = np.arange(len(select) + 1, dtype=np.int32)
        blocks.append(
            sparse.bsr_matrix((output, idx[:-1], idx), shape=(n * len(select), m * len(select)))
        )
    return sparse.block_diag(blocks, format="csr"), trace


class MidpointWall:
    """Sample, solve and commit passive boundary rows on a magnetic shear.

    The same state-space kernels serve edge samples in 2D and paired tangential
    face samples in 3D. Each magnetic field row occurs only once in indices.
    """

    def __init__(self, backend, state, rhs, indices, half, response, trace, maps, corrections=()):
        current, delta = backend.zeros(trace.shape[0]), backend.zeros(response.shape[0])
        self.observe = backend.matrix(trace, state, current)
        self.increment = backend.matrix(half * trace, rhs, current, bias=current)
        self.solve = backend.matrix(response, current, delta)
        self.lift = backend.ab_kernel(
            "add_indexed", len(indices), "PPP", backend.buffer(indices), delta, rhs
        )
        self.correct = [backend.matrix(mat, delta, q, bias=q) for q, mat in corrections]
        self.history = self.memory = None
        if maps.size:
            self.history = backend.zeros(maps.size)
            self.memory = backend.ab_kernel(
                "verlet_wall",
                len(maps.rows),
                "PPPPPi",
                backend.buffer(maps.rows),
                backend.buffer(maps.coefficients),
                current,
                self.history,
                backend.zeros(maps.size),
            )

    def apply(self, commit=True):
        self.observe()
        self.increment()
        if self.memory:
            self.memory(0)
        self.solve()
        self.lift()
        if commit:
            for action in self.correct:
                action()
            if self.memory:
                self.observe()
                self.increment()
                self.memory(1)


class VerletWalls(MidpointWall):
    """A magnetic shear with a passive, possibly dynamic, wall voltage."""

    def __init__(self, backend, op, state, rhs, step, mask, layers=()):
        counts = mask.sum(axis=1)
        elements = np.flatnonzero(counts)
        elements = elements[np.argsort(counts[elements], kind="stable")]
        local, faces = np.nonzero(mask[elements])
        owners = elements[local]
        mapped = op.curved is not None and np.any(op.curved.lookup[elements] >= 0)
        offsets = np.repeat(op.wall[owners, faces, 0], 2 * (op.curved.nq if mapped else op.nf))
        laws = {offset: pair[0] for offset, pair in op.dynamic_laws.items()}
        maps = wall_maps(op.wall_coeff, laws, offsets, step)
        z = maps.impedance
        half = 0.5 * step
        mass, corrections = _magnetic_response(op, elements, half, layers)
        if mapped:
            response, trace = _mapped_response(op, elements, faces, counts, mass, z, half)
        else:
            response, trace = self._affine_response(op, elements, faces, counts, mass, z, half)
        indices = (
            (6 * (elements[:, None, None] * op.n + np.arange(op.n)[:, None]) + 3 + np.arange(3))
            .astype(np.int32)
            .ravel()
        )
        super().__init__(backend, state, rhs, indices, half, response, trace, maps, corrections)

    @staticmethod
    def _affine_response(op, elements, faces, counts, mass, z, half):
        owners = np.repeat(elements, counts[elements])
        geometry = op.faces[owners, faces]
        axes = _tangents(geometry[:, :3])
        blocks = []
        for count in np.unique(counts[elements]):
            selected = counts[owners] == count
            blocks.append(
                _local_response(
                    op,
                    count,
                    faces[selected],
                    axes[selected],
                    geometry[selected, 3].reshape(-1, count),
                    mass[counts[elements] == count],
                    z.reshape(len(faces), -1)[selected],
                    half,
                )
            )
        response = sparse.block_diag(blocks, format="csr")
        response.eliminate_zeros()
        nodes = owners[:, None] * op.n + op.ref.faces[faces]
        columns = 6 * nodes[:, :, None, None] + 3 + np.arange(3)
        shape = (len(owners), op.nf, 2, 3)
        trace = sparse.csr_matrix(
            (
                np.broadcast_to(axes[:, None], shape).ravel(),
                np.broadcast_to(columns, shape).ravel(),
                np.arange(0, 3 * (len(z) + 1), 3),
            ),
            shape=(len(z), op.size),
        )
        trace.eliminate_zeros()
        return response, trace
