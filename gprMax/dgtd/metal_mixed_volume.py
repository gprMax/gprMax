"""Affine Maxwell faces and volume rates for mixed-storage DGTD on Apple GPUs."""

import numpy as np


def bind_faces(
    backend, count, n, nf, elements, nodes, plus, geometry, medium, walls, law,
    state, trace, flux, history, scratch,
):
    """Load binary32 RK traces directly for static, standalone affine faces.

    The impedance sum is constant per face. Precompute its reciprocal once
    on the CPU so the shader needs only binary64 additions and products.
    The volume dispatch consumes the flux before synchronizing with the host.
    """
    other = plus.reshape(-1, nf)[:, 0]
    wall = walls.reshape(-1, 3)
    if np.any(other < -2) or wall[:, 1].any():
        raise ValueError("Direct mixed Metal traces require static standalone faces")
    z = medium.reshape(-1, 5)[:, 4]
    far = np.zeros(len(other))
    interior = other >= 0
    far[interior] = z[other[interior] // n]
    impedance = (other == -1) & (wall[:, 0] >= 0)
    far[impedance] = law[wall[impedance, 0]]
    reciprocal = 1.0 / (np.repeat(z, 4) + far)
    dispatch = backend.metal.kernel(
        "mixed_tet_faces32", count, backend.metal.buffer(elements), backend.metal.buffer(nodes),
        backend.metal.buffer(plus), backend.table(geometry), backend.table(medium),
        backend.metal.buffer(wall[:, 0]), backend.table(reciprocal),
        backend.view(state), backend.view(flux),
    )

    def evaluate(stage):
        if stage != 5:  # Static faces have no end-of-RK wall state to commit.
            dispatch()

    return evaluate


def bind_volume(backend, count, n, nf, elements, diff, lift, inverse, medium, state, flux, rhs):
    """Bind one RK or AB tier, loading field values at their stored precision.

    For direct RK the preceding face kernel fills the shared flux. For
    double working fields and AB interval means the host supplies it.
    Return to the host only when the rate is ready for PML and sources.
    """
    evaluate = backend.metal.kernel(
        "mixed_tet_volume32" if state.dtype == np.float32 else "mixed_tet_volume",
        3 * count,
        backend.metal.buffer(elements),
        backend.table(diff),
        backend.table(lift),
        backend.table(inverse),
        backend.table(medium),
        backend.view(state),
        backend.view(flux),
        backend.view(rhs),
    )

    def volume():
        evaluate()
        backend.sync()

    return volume
