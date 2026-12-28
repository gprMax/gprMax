"""Compare opt-in scalar and constrained vector CUDA solves to FDTD's CPU modes."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

import gprMax.config as config
from gprMax.eigenmode_tracking import field_products, parse_port_options
from gprMax.fdfd_eigenmode_solver.fdfd_2d_mode_solver import FDFD_2D_mode_solver
from tests.fdfd_eigenmode_solver.test_fdfd_1d_mode_solver import _solver


def test_hash_port_mode_solver_option():
    tail, options = parse_port_options(("auto", "mode_solver=cuda", "matched=true"))
    assert tuple(tail) == ("auto",)
    assert options["mode_solver"] == "cuda"
    assert options["matched"]


@pytest.fixture
def cuda_context(monkeypatch, gpu_device):
    import pycuda.driver as driver

    monkeypatch.setattr(
        config,
        "sim_config",
        SimpleNamespace(
            general={"solver": "cpu"},
            em_consts={"c": c, "e0": epsilon_0, "m0": mu_0, "z0": mu_0 * c},
        ),
    )
    context = driver.Device(gpu_device).make_context()
    try:
        yield
        assert driver.Context.get_current() == context
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
def test_cuda_tracking_overlaps(cuda_context):
    rng = np.random.default_rng(10)
    left, right = [
        rng.normal(size=(modes, 16384, 2)).view(complex).reshape((modes, -1)).T
        for modes in (32, 36)
    ]
    np.testing.assert_allclose(
        field_products(left, right, "cuda"), left.conj().T @ right, rtol=1e-11, atol=1e-11
    )


@pytest.mark.gpu
@pytest.mark.parametrize("polarization, count", [("TE", 4), ("TM", 4), ("TM", 1)])
def test_scalar_modes_cuda_match_cpu(cuda_context, polarization, count):
    # The default TM boundary has a pole exactly at the material shift.
    # With one requested mode, less accurate extra Arnoldi candidates
    # should not invalidate the converged pole.
    cpu, cuda = [
        _solver(polarization, n=512, dt=0.04 / 512, mode_index=count - 1, mode_solver=backend)
        for backend in ("cpu", "cuda")
    ]
    cpu.solve()
    cuda.solve()
    np.testing.assert_allclose(cuda.operator_neff, cpu.operator_neff, atol=1e-10)
    np.testing.assert_allclose(
        abs(cpu.eigenvectors.conj().T @ cuda.eigenvectors), np.eye(count), atol=1e-8
    )


@pytest.mark.gpu
@pytest.mark.parametrize("nu, nv", [(8, 6), (13, 10)])
def test_vector_static_constraint_cuda_matches_cpu(cuda_context, nu, nv):
    # One interior PEC E edge leaves a live H sample. Exercise both the
    # small direct and larger Arnoldi cases with a nonempty static block.
    eu = np.full((nu, nv + 1), 2 - 0.2j)
    ev = np.full((nu + 1, nv), 2 - 0.2j)
    ew = np.full((nu + 1, nv + 1), 2 - 0.2j)
    eu[:, [0, -1]] = np.inf
    ev[[0, -1], :] = np.inf
    ew[:, [0, -1]] = np.inf
    ew[[0, -1], :] = np.inf
    eu[3, 3] = np.inf
    cpu, cuda = [
        FDFD_2D_mode_solver(
            20e9, 1e-3, 1e-3, 1, eu, ev, ew,
            np.ones_like(ev), np.ones_like(eu), np.ones((nu, nv)),
            mode_solver=backend,
        )
        for backend in ("cpu", "cuda")
    ]
    for solver in (cpu, cuda):
        solver.calculate_diagnostics = True
        solver.solve()
    np.testing.assert_allclose(cuda.operator_neff, cpu.operator_neff, atol=1e-10)
    np.testing.assert_allclose(abs(cuda.Hv), abs(cpu.Hv), atol=1e-9)
    assert np.max(cuda.eigenpair_residuals) < 1e-9
    assert np.max(cuda.field_residuals) < 1e-9
