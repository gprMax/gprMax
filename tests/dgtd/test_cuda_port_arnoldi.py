"""Numerical contracts for the native DGTD refined Arnoldi iteration."""

import numpy as np
import pytest
from scipy import linalg, sparse

from gprMax.dgtd.cuda_port_basis import ArnoldiBasis
from gprMax.dgtd.cuda_port_modes import _refined_ritz
from gprMax.dgtd.cuda_port_sparse import ShiftedSolve


def test_refinement_minimizes_the_extended_residual():
    # The projected eigenpair alone misses the last two rows of the relation.
    h = np.array([[4, 3j, 0], [0, 2, 1], [0, 0, 1], [1, 1j, 0], [0, 2, 0]], complex)
    values, y = _refined_ritz(h, 1)
    assert values[0] == pytest.approx(4)
    shifted = h - values[0] * np.eye(*h.shape)
    error = linalg.norm(shifted @ y)
    assert linalg.norm(y) == pytest.approx(1)
    assert error == pytest.approx(linalg.svdvals(shifted)[-1])
    assert error < linalg.norm(shifted[:, 0])


def test_interleaved_equal_moduli_preserve_both_polarizations():
    # Ordering by distance from the shift can separate copies of one root.
    h = np.diag([1, -1, 1 - 1e-14]).astype(complex)
    values, vectors = _refined_ritz(h, 3)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(3), atol=1e-13)
    np.testing.assert_allclose(h @ vectors, vectors * values, atol=2e-14)


@pytest.mark.gpu
@pytest.mark.parametrize("deflated, shape", [(0, (66, 64)), (1, (65, 64)), (2, (2, 2))])
def test_device_block_arnoldi_relation(gpu_device, deflated, shape):
    from pycuda import driver

    context = driver.Device(gpu_device).make_context()
    try:
        n = 257
        diagonal = np.ones(n) if deflated == 2 else np.arange(1, n + 1) + 0.2j
        a = sparse.diags(diagonal, format="csc", dtype=complex)
        rows = sparse.eye(n, format="csr")
        rng = np.random.default_rng(12)
        initial = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
        if deflated == 1:
            initial[:, 0] = np.eye(n, 1)[:, 0]  # Already invariant, second seed must keep expanding.
        seeds, _ = linalg.qr(initial, mode="economic")
        with ShiftedSolve(a) as factor:
            basis = ArnoldiBasis(rows, factor)
            h = basis.expand(seeds.T, 64)
            assert h.shape == shape
            q = basis.q[: h.shape[0]].get().T
            np.testing.assert_allclose(q.conj().T @ q, np.eye(len(h)), atol=1e-13)
            np.testing.assert_allclose(q @ h, q[:, : h.shape[1]] / diagonal[:, None], atol=1e-13)
            _, y = _refined_ritz(h, 2)
            np.testing.assert_allclose(basis.lift(y), q[:, : h.shape[1]] @ y, atol=1e-13)
            loads, fields = basis.recover_trials(y)
            np.testing.assert_allclose(fields * diagonal[:, None], loads.get().T, atol=1e-13)
            del basis
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
@pytest.mark.parametrize("n", [24, 201])
def test_nearest_port_roots(gpu_device, n, monkeypatch):
    """A Yee shift can lie between the desired modes on a constrained cut."""
    import pycuda.driver as driver

    import gprMax.config as config
    from gprMax.dgtd.cuda_port_modes import solve_port_modes

    monkeypatch.setattr(config, "sim_config", None, raising=False)
    a = sparse.diags(np.arange(1, n + 2), format="lil", dtype=complex)
    a[-1, 10] = 2j
    a = a.tocsc()
    b = sparse.diags(np.r_[np.ones(n), 0.0], format="csc")
    context = driver.Device(gpu_device).make_context()
    try:
        values, fields = solve_port_modes(a, b, n, 10.6, 3, 1e-8, nearest=True)
    finally:
        context.pop()
        context.detach()
    np.testing.assert_allclose(values, [11, 10, 12], atol=1e-10)
    np.testing.assert_allclose(a @ fields, (b @ fields) * values, atol=1e-8)
