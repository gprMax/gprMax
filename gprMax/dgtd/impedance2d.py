"""Quadrature and passive time-domain wall operators for triangular DGTD."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .verlet_walls import MidpointWall, wall_maps


@dataclass
class EdgeSamples:
    """Paired trace and mass-inverted lift on one local edge of several cells."""

    cells: np.ndarray
    names: np.ndarray
    trace: np.ndarray
    lift: np.ndarray


def collect_samples(op, face, basis, tangent, lift):
    """Sample the oriented trace in the same physical rule as the curl.

    Let t run counterclockwise along a triangle and w point out of plane.
    Current q = -n x H is -H.t along w in TM and H.w along t in TE.
    Thus the product E_t q always represents power leaving the retained cell.
    """
    pairs = [
        (k, name)
        for (k, f), name in op.walls.items()
        if f == face and name in op.wall_models and (op.centered or op.wall_models[name].order)
    ]
    if not pairs:
        return
    cells, names = map(np.asarray, zip(*pairs))
    unit = np.ones((len(cells), len(basis), 1))
    if op.tm:
        electric, current = unit, -tangent[cells]
    else:
        electric, current = tangent[cells], unit
    if op.centered:
        # Verlet uses the PEC curl and solves for a wall voltage in Faraday.
        observe = feedback = current
    else:
        # The upwind flux has already included the direct resistance D.
        # Preserve w = E_t + Z q. The correction from Cx adds +Cx/(Z+D)
        # to Ampere and -Z Cx/(Z+D) to the current equation.
        z = op.medium[cells, 4, None, None]
        observe = np.concatenate((electric, z * current), axis=2)
        feedback = np.concatenate((electric, -z * current), axis=2)
    inverse = op.inverse_mass[cells, -observe.shape[2] :]
    shape = len(cells), len(basis), -1
    phi = basis @ np.eye(op.n)[op.ref.faces[face]]
    trace = np.einsum("qj,kqc->kqjc", phi, observe).reshape(shape)
    scaled = feedback * inverse[:, None]
    lifted = np.einsum("kjq,kqc->kqjc", lift[cells], scaled).reshape(shape)
    op.wall_samples.append(EdgeSamples(cells, names, trace, lifted))


def wall_rates(op):
    """Bound the explicit characteristic pole rates on each owning triangle."""
    rates = np.zeros(op.k)
    for group in op.wall_samples:
        for name in np.unique(group.names):
            law = op.wall_models[name]
            ids = group.cells[group.names == name]
            for z in np.unique(op.medium[ids, 4]):
                cells = ids[op.medium[ids, 4] == z]
                closed = law.A - np.outer(law.B, law.C) / (z + law.D)
                roots = np.linalg.eigvals(closed)
                if np.any(roots.real >= 0):
                    raise ValueError(f"Unstable characteristic termination for {name!r}")
                rates[cells] = np.maximum(rates[cells], abs(roots).max())
    return rates


def _trace_matrix(values, ids, size):
    """Assemble a local sample operator on the global interleaved field."""
    count = values.shape[0] * values.shape[1]
    rows = np.arange(count).reshape(*values.shape[:2], 1)
    rows, cols = np.broadcast_arrays(rows, ids[:, None, :])
    result = sparse.csr_matrix((values.ravel(), (rows.ravel(), cols.ravel())), shape=(count, size))
    result.eliminate_zeros()
    return result


def explicit_histories(op):
    """Return field and auxiliary blocks for E_t = D q + C x and x' = A x + B q.

    The outgoing characteristic w fixes q* = (w - C x)/(Z+D). Each edge side
    and quadrature point owns an independent state on its triangle's clock.
    """
    feedback, drive, generator, owners = [], [], [], []
    for sample in op.wall_samples:
        nq = sample.trace.shape[1]
        for name in np.unique(sample.names):
            used = sample.names == name
            cells = sample.cells[used]
            law = op.wall_models[name]
            ids = cells[:, None] * (op.n * 3) + np.arange(op.n * 3)
            trace = _trace_matrix(sample.trace[used], ids, op.size)
            lift = _trace_matrix(sample.lift[used], ids, op.size).T
            scale = sparse.diags(np.repeat(1 / (op.medium[cells, 4] + law.D), nq))
            identity = sparse.eye(trace.shape[0])
            b = sparse.kron(identity, law.B[:, None], format="csr") @ scale
            c = sparse.kron(identity, law.C[None], format="csr")
            feedback.append(lift @ scale @ c)
            drive.append(b @ trace)
            generator.append(sparse.kron(identity, law.A, format="csr") - b @ c)
            owners.append(np.repeat(cells, nq * law.order))
    history = sparse.hstack((sparse.vstack(drive), sparse.block_diag(generator)), format="csr")
    return sparse.hstack(feedback, format="csr"), history, np.concatenate(owners)


def bind_midpoint(op, backend, state, rhs, step):
    """Condense all impedance edges touching the same cell into one magnetic kick.

    P extracts q, L is its mass-adjoint lift including the Ohmic midpoint
    denominator. For a half kick width h, set a = h/2. The correction to the
    free magnetic rate solves
        (I + a L Z0 P) delta = -L Z0 [P(H + a r_free) + C_mid x / Z0].
    Prescribed electric rows and other magnetic rows are unchanged.
    """
    samples = op.wall_samples
    cells, names, trace, lift = (
        np.concatenate([getattr(s, key) for s in samples])
        for key in ("cells", "names", "trace", "lift")
    )
    # Group cells by number of wall edges for independent small dense solves.
    counts = np.bincount(cells, minlength=op.k)
    order = np.lexsort((cells, counts[cells]))
    cell_ids = cells[order]
    elements = cell_ids[np.r_[True, np.diff(cell_ids) != 0]]
    nq, n = trace.shape[1:]
    half = 0.5 * step
    models, offsets = np.unique(names[order], return_inverse=True)
    laws = [op.wall_models[name] for name in models]
    dynamic = {i: law for i, law in enumerate(laws) if law.order}
    coeff = np.array([law.D for law in laws])
    maps = wall_maps(coeff, dynamic, np.repeat(offsets, nq), step)
    magnetic = np.flatnonzero([name.startswith("H") for name in op.components])
    nodes = elements[:, None] * op.n + np.arange(op.n)
    indices = (3 * nodes[:, :, None] + magnetic).reshape(len(elements), n).astype(np.int32)
    sample_ids = np.repeat(indices, counts[elements], axis=0)
    observation = _trace_matrix(trace[order], sample_ids, state.size)
    blocks = []
    for count in np.unique(counts[elements]):
        selected = counts[cell_ids] == count
        group = elements[counts[elements] == count]
        m = nq * count
        p = trace[order[selected]].reshape(-1, m, n)
        lz = lift[order[selected]].reshape(-1, m, n).transpose(0, 2, 1)
        lz *= maps.impedance.reshape(-1, nq)[selected].reshape(-1, 1, m)
        loss = np.tile(op.gamma[group][:, magnetic], (1, op.n))
        lz /= 1 + half * loss[:, :, None]
        result = -np.linalg.solve(np.eye(n) + half * (lz @ p), lz)
        ptr = np.arange(len(group) + 1, dtype=np.int32)
        shape = n * len(group), m * len(group)
        blocks.append(sparse.bsr_matrix((result, ptr[:-1], ptr), shape=shape))
    response = sparse.block_diag(blocks, format="csr")
    response.eliminate_zeros()
    return MidpointWall(backend, state, rhs, indices.ravel(), half, response, observation, maps)
