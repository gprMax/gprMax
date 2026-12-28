"""Metal bindings for triangular DGTD sources and centered subgrid updates."""

import numpy as np
from scipy import sparse

from .plane_wave import _metal_incident


def _destinations(op, dofs, ids, active):
    """Select physical rows and map them to their position in the current RHS."""
    physical = dofs
    if getattr(op, "hp", None) is not None and op.hp.storage == "compact":
        from .hp2d import protected_dofs

        dofs = protected_dofs(op, dofs)
    if ids is not None:
        _, keep, dest = np.intersect1d(dofs, ids, assume_unique=True, return_indices=True)
    else:
        keep = slice(None) if active is None else active[dofs]
        dest = dofs[keep]
    selected = physical[keep]
    inverse = op.inverse_mass[selected // (3 * op.n), selected % 3]
    return keep, dest, inverse


def _port(backend, op, port, rhs, ids, active):
    keep, dest, inverse = _destinations(op, port.dofs, ids, active)
    if not len(dest):
        return None
    basis = port.drive_basis[:, keep] * inverse
    signals = port.drive_signals
    rank, samples = signals.shape
    if max(signals.size, basis.size) > np.iinfo(np.int32).max:
        raise ValueError("DGTD modal drive exceeds Metal index range")
    cache = backend.modal_tables
    if port not in cache:
        cache[port] = backend.buffer(signals.T)
    apply = backend.kernel(
        "planar_port",
        len(dest),
        backend.buffer(dest),
        backend.buffer(basis),
        cache[port],
        rhs,
        len(dest),
        rank,
        samples,
    )

    def inject(time):
        index, fraction = divmod(time / port.dt, 1.0)
        if 0 <= index < samples:
            apply(int(index), fraction)

    return inject


def _wave(backend, op, wave, rhs, ids, active, step):
    # Contract the fixed polarization once. Merge coincident rows at contour
    # corners so each output has a single writer, including for skew incidence.
    rows, lifts, delays = zip(*wave.lifts)
    dofs, local = np.unique(np.concatenate(rows), return_inverse=True)
    keep, dest, inverse = _destinations(op, dofs, ids, active)
    if not len(dest):
        return None
    delay = np.concatenate([d.ravel() for d in delays])
    lift = sparse.block_diag(lifts, format="coo")
    node, component = divmod(lift.col, 3)
    if wave.profile is None:
        columns, width = node, len(delay)
    else:
        columns = 2 * delay[node] + wave.components[component]
        width = wave.profile.trace[0].size
    projected = sparse.coo_matrix(
        (lift.data * wave.field[component], (local[lift.row], columns)),
        shape=(len(dofs), width),
    ).tocsr()
    matrix = projected[keep].multiply(inverse[:, None]).tocsr()
    matrix.eliminate_zeros()
    stage = _metal_incident(backend, wave, delay, matrix, dest, rhs)

    def inject(time):
        stage(time - step / 2, step)

    return inject


def bind_sources(backend, op, rhs, sources, *, lines=None, ids=None, active=None, step=0.0, restriction=None):
    """Bind only the source rows owned by this RK stage, AB tier or Verlet shear."""
    from .ports2d import Ports2D
    from .waves2d import Waves2D

    actions = []
    line = (
        lines.bind(backend, op, rhs, ids=ids, active=active, step=step, restriction=restriction)
        if lines and lines.loads else None
    )
    for source in sources:
        if isinstance(source, Ports2D):
            for port in source.modal:
                if port.drive_signals is not None:
                    actions.append(_port(backend, op, port, rhs, ids, active))
        elif isinstance(source, Waves2D):
            for wave in source.waves:
                actions.append(_wave(backend, op, wave, rhs, ids, active, step))
        else:
            raise TypeError(f"Unsupported Metal DGTD source {type(source).__name__}")
    actions = tuple(action for action in actions if action is not None)

    def inject(time, interval=None, *, ab=False):
        if line is not None:
            line(time, interval, ab=ab)
        for action in actions:
            action(time)

    return inject if actions or line is not None else None
