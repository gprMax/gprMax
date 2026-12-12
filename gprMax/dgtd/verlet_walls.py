"""Local midpoint surface impedances for a DGTD subgrid."""

import numpy as np
from scipy import sparse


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
            backing.trial[1].append(lambda: layer.apply(commit=False))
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


def _wall_maps(op, offsets, step):
    """One trapezoidal state-space map per distinct fitted law."""
    impedance = op.wall_coeff[offsets].copy()
    rows, maps, size = [], [], 0
    for offset in np.unique(offsets):
        if offset not in op.dynamic_laws:
            continue
        law = op.dynamic_laws[offset][0]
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
    return impedance, np.vstack(rows).astype(np.int32) if rows else None, np.asarray(maps), size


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


class VerletWalls:
    """A magnetic shear with a passive, possibly dynamic, wall voltage."""

    def __init__(self, backend, op, state, rhs, step, mask, layers=()):
        counts = mask.sum(axis=1)
        elements = np.flatnonzero(counts)
        elements = elements[np.argsort(counts[elements], kind="stable")]
        local, faces = np.nonzero(mask[elements])
        owners = elements[local]
        geometry = op.faces[owners, faces]
        axes = _tangents(geometry[:, :3])
        offsets = np.repeat(op.wall[owners, faces, 0], 2 * op.nf)
        z, rows, maps, size = _wall_maps(op, offsets, step)
        half = 0.5 * step
        mass, corrections = _magnetic_response(op, elements, half, layers)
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
        current, delta = backend.zeros(len(z)), backend.zeros(response.shape[0])
        self.observe = backend.matrix(trace, state, current)
        self.increment = backend.matrix(half * trace, rhs, current, bias=current)
        self.solve = backend.matrix(response, current, delta)
        indices = (
            (6 * (elements[:, None, None] * op.n + np.arange(op.n)[:, None]) + 3 + np.arange(3))
            .astype(np.int32)
            .ravel()
        )
        self.lift = backend.ab_kernel(
            "add_indexed", len(indices), "PPP", backend.buffer(indices), delta, rhs
        )
        self.correct = [backend.matrix(mat, delta, q, bias=q) for q, mat in corrections]
        self.history = self.memory = None
        if size:
            self.history = backend.zeros(size)
            self.memory = backend.ab_kernel(
                "verlet_wall",
                len(rows),
                "PPPPPi",
                backend.buffer(rows),
                backend.buffer(maps),
                current,
                self.history,
                backend.zeros(size),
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
