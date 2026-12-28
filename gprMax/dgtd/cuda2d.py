"""Resident triangular DGTD loads and field observers for PyCUDA."""

import numpy as np
from scipy import sparse


def bind_pilot(backend, state, pilot):
    """Accumulate the peak physical gradient or divergence on each P1 triangle."""
    op = pilot.op
    if op.n != 3 or state.size < op.size:
        raise ValueError("A planar refinement pilot requires three field nodes per triangle")
    scores = backend.zeros(op.k)
    sample = backend.ab_kernel(
        "tri2d_pilot", op.k, "PiPPiP",
        state, int(state.dtype == np.float32),
        backend.buffer(pilot.length[:, None, None] * pilot.transform),
        backend.buffer(np.sqrt(op.inverse_mass)),
        op.vector[0] if pilot.method == "divergence" else -1,
        scores,
    )
    return scores, sample


class FieldView:
    """Expand an hp field only when an observer needs the full nodal space."""

    def __init__(self, backend, state, prolong=None):
        self.backend, self.state = backend, state
        self.expand = None
        if prolong is not None:
            self.state = backend.zeros(prolong.shape[0])
            self.expand = backend.matrix(prolong, state, self.state)
        self.mixed = int(self.state.dtype == np.float32)

    def bind_energy(self, op):
        backend = self.backend
        terms = backend.zeros(op.size)
        evaluate = backend.ab_kernel(
            "tri2d_energy", op.size, "PiiPPP",
            self.state, self.mixed, op.n, backend.buffer(op.mass),
            backend.buffer(op.inverse_mass), terms,
        )

        def energy(fields):
            if self.expand is not None:
                self.expand()
            evaluate()
            return backend.gpuarray.sum(terms).get().item()

        return energy

    def interpolate_snapshot(self, cells, weights, components, *, stride):
        if stride != 3:
            raise ValueError("A planar DGTD snapshot requires three active components")
        if self.expand is not None:
            self.expand()
        backend = self.backend
        output = np.empty((len(components), len(cells)))
        ids = backend.buffer(np.asarray(components, np.int32))
        for start in range(0, len(cells), 65536):
            tile = slice(start, start + 65536)
            count = len(cells[tile])
            out = backend.zeros(count * len(components))
            backend.ab_kernel(
                "tri2d_snapshot", out.size, "PiPPPiiP",
                self.state, self.mixed, backend.buffer(np.asarray(cells[tile], np.int32)),
                backend.buffer(np.asarray(weights[tile], np.float64)),
                ids, count, weights.shape[1], out,
            )()
            output[:, tile] = out.get().reshape(len(components), count)
        return output


def _wave(backend, wave):
    """Combine coincident contour corners before applying the scaled lift."""
    rows, lifts, locations = zip(*wave.lifts)
    dofs, local = np.unique(np.concatenate(rows), return_inverse=True)
    points = np.concatenate([x.ravel() for x in locations])
    lift = sparse.block_diag(lifts, format="coo")
    node, component = divmod(lift.col, 3)
    if wave.profile is None:
        samples = backend.zeros(len(points))
        sample = backend.ab_kernel(
            "tri2d_wave", len(points), "PPidddPdd",
            backend.buffer(points), backend.buffer(wave.table), len(wave.table),
            wave.dt, wave.start, wave.stop - wave.start, samples,
        )
        columns = node
    else:
        profile = wave.profile
        samples = backend.zeros(profile.trace[0].size)
        sample = backend.ab_kernel(
            "tri2d_table", samples.size, "PPidPdd",
            backend.buffer(profile.arrival), backend.buffer(profile.trace),
            len(profile.trace), wave.dt, samples,
        )
        columns = 2 * points[node] + wave.components[component]
    matrix = sparse.coo_matrix(
        (lift.data * wave.field[component], (local[lift.row], columns)),
        shape=(len(dofs), samples.size),
    ).tocsr()
    return dofs, matrix, samples, sample


def _port(backend, port):
    signals = port.drive_signals.T
    samples = backend.zeros(signals.shape[1])
    sample = backend.ab_kernel(
        "tri2d_table", samples.size, "PPidPdd",
        0, backend.buffer(signals), len(signals), port.dt, samples,
    )
    return port.dofs, sparse.csr_matrix(port.drive_basis.T), samples, sample


class IncidentLoads:
    """Share each retarded or modal table across RK stages, AB tiers and Verlet shears."""

    def __init__(self, backend, op, sources, restriction=None):
        from .ports2d import Ports2D
        from .waves2d import Waves2D

        self.backend = backend
        self.loads = []
        for source in sources:
            if isinstance(source, Ports2D):
                loads = (_port(backend, p) for p in source.modal if p.drive_signals is not None)
            elif isinstance(source, Waves2D):
                loads = (_wave(backend, wave) for wave in source.waves)
            else:
                raise TypeError(f"Unsupported CUDA DGTD source {type(source).__name__}")
            for dofs, matrix, samples, sample in loads:
                scale = op.inverse_mass[dofs // (3 * op.n), dofs % 3]
                matrix = matrix.multiply(scale[:, None]).tocsr()
                if restriction is not None:
                    # R acts on physical rows before selection of a compact AB tier.
                    matrix = restriction[:, dofs] @ matrix
                    dofs = np.flatnonzero(np.diff(matrix.indptr))
                    matrix = matrix[dofs]
                matrix.eliminate_zeros()
                self.loads.append((dofs, matrix, samples, sample, isinstance(source, Waves2D)))

    def bind(self, rhs, line=None, *, ids=None, active=None, step=0.0):
        backend = self.backend
        actions = []
        for dofs, matrix, samples, sample, wave in self.loads:
            if ids is not None:
                _, keep, dest = np.intersect1d(dofs, ids, assume_unique=True, return_indices=True)
            else:
                keep = slice(None) if active is None else active[dofs]
                dest = dofs[keep]
            rows = matrix[keep]
            if not rows.nnz:
                continue
            lift = backend.ab_kernel(
                "tri2d_lift", len(dest), "PPPPPP",
                backend.buffer(np.asarray(dest, np.int32)), *backend.csr_buffers(rows), samples, rhs,
            )
            actions.append((sample, lift, step if wave else 0.0))

        def inject(time, interval=None, *, ab=False):
            if line is not None:
                line(time, interval, ab=ab)
            for sample, lift, width in actions:
                sample(time - width / 2, width)
                lift()

        return inject if actions else line
