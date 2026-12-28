"""Exercise sparse solves, deflation and device lifetime for Metal port modes."""

import numpy as np
import pytest
from scipy import linalg, sparse

from gprMax.dgtd.metal_port_modes import ArnoldiBasis, _read, metal_context
from gprMax.dgtd.port_modes import _refined_ritz, solver_context

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("metal_dgtd_device")]


def test_metal_port_context_is_scoped_to_bank():
    with pytest.raises(RuntimeError, match="probe"):
        with solver_context(["cpu", "metal"]), metal_context() as first:
            with metal_context() as nested:
                assert nested is first
            raise RuntimeError("probe")
    with metal_context() as second:
        assert first is not second


@pytest.mark.parametrize("deflated, shape", [(0, (66, 64)), (1, (65, 64)), (2, (2, 2))])
def test_metal_block_arnoldi_relation(deflated, shape):
    n = 257
    diagonal = np.ones(n) if deflated == 2 else np.arange(1, n + 1) + 0.2j
    a = sparse.diags(diagonal, format="csc", dtype=complex)
    rows = sparse.eye(n, format="csr")
    rng = np.random.default_rng(12)
    initial = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
    if deflated == 1:
        initial[:, 0] = np.eye(n, 1)[:, 0]
    seeds, _ = linalg.qr(initial, mode="economic")
    with metal_context() as gpu:
        basis = ArnoldiBasis(gpu, rows, a)
        h = basis.expand(seeds.T, 64)
        assert h.shape == shape
        q = _read(basis.q, (len(h), n)).T
        np.testing.assert_allclose(q.conj().T @ q, np.eye(len(h)), atol=1e-13)
        np.testing.assert_allclose(q @ h, q[:, : h.shape[1]] / diagonal[:, None], atol=1e-13)
        _, y = _refined_ritz(h, 2)
        loads, fields = basis.recover_trials(y)
        np.testing.assert_allclose(basis.restart_vectors(loads), q[:, : len(y)] @ y, atol=1e-13)
        np.testing.assert_allclose(
            fields * diagonal[:, None], basis.restart_vectors(loads), atol=1e-13
        )


@pytest.mark.integration
@pytest.mark.slow
def test_metal_mode_and_time_domain_contexts(tmp_path):
    """Compare CPU and Metal mode setups with the same Metal time stepper."""
    from tests.dgtd.test_probes_and_studies import _coupled_guide

    options = dict(method="lts-verlet", geometry_only=False, order=2, metal=True)
    expected = _coupled_guide(tmp_path, **options)
    actual = _coupled_guide(tmp_path, mode_solver="metal", **options)
    for observed, reference in zip(actual, expected):
        np.testing.assert_allclose(
            observed, reference, rtol=5e-5, atol=5e-5 * np.max(abs(reference))
        )
