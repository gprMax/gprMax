"""Compare opt-in scalar and constrained vector GPU solves to FDTD's CPU modes."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

import gprMax.config as config
from gprMax.eigenmode_tracking import field_products, parse_port_options
from gprMax.fdfd_eigenmode_solver.fdfd_2d_mode_solver import FDFD_2D_mode_solver
from tests.fdfd_eigenmode_solver.test_fdfd_1d_mode_solver import _solver


@pytest.mark.parametrize("backend", ["cuda", "metal"])
def test_hash_port_mode_solver_option(backend):
    tail, options = parse_port_options(("auto", f"mode_solver={backend}", "matched=true"))
    assert tuple(tail) == ("auto",)
    assert options["mode_solver"] == backend
    assert options["matched"]


@pytest.fixture(params=["cuda", "metal"])
def backend(request, monkeypatch):
    monkeypatch.setattr(
        config,
        "sim_config",
        SimpleNamespace(
            general={"solver": "cpu"},
            em_consts={"c": c, "e0": epsilon_0, "m0": mu_0, "z0": mu_0 * c},
        ),
    )
    if request.param == "metal":
        metal = pytest.importorskip("Metal")
        if metal.MTLCreateSystemDefaultDevice() is None:
            pytest.skip("No Apple Metal device available")
        yield "metal"
        return

    gpu_device = request.getfixturevalue("gpu_device")
    import pycuda.driver as driver

    context = driver.Device(gpu_device).make_context()
    try:
        yield "cuda"
        assert driver.Context.get_current() == context
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
def test_gpu_tracking_overlaps(backend):
    rng = np.random.default_rng(10)
    left, right = [
        rng.normal(size=(modes, 16384, 2)).view(complex).reshape((modes, -1)).T
        for modes in (32, 36)
    ]
    np.testing.assert_allclose(
        field_products(left, right, backend), left.conj().T @ right, rtol=1e-11, atol=1e-11
    )


@pytest.mark.gpu
@pytest.mark.parametrize("polarization, count", [("TE", 4), ("TM", 4), ("TM", 1)])
def test_scalar_modes_gpu_match_cpu(backend, polarization, count):
    # The default TM boundary has a pole exactly at the material shift.
    # With one requested mode, less accurate extra Arnoldi candidates
    # should not invalidate the converged pole.
    cpu, device = [
        _solver(polarization, n=512, dt=0.04 / 512, mode_index=count - 1, mode_solver=solver)
        for solver in ("cpu", backend)
    ]
    cpu.solve()
    device.solve()
    np.testing.assert_allclose(device.operator_neff, cpu.operator_neff, atol=1e-10)
    np.testing.assert_allclose(
        abs(cpu.eigenvectors.conj().T @ device.eigenvectors), np.eye(count), atol=1e-8
    )


@pytest.mark.gpu
@pytest.mark.parametrize("nu, nv", [(8, 6), (13, 10)])
def test_vector_static_constraint_gpu_matches_cpu(backend, nu, nv):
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
    cpu, device = [
        FDFD_2D_mode_solver(
            20e9, 1e-3, 1e-3, 1, eu, ev, ew,
            np.ones_like(ev), np.ones_like(eu), np.ones((nu, nv)),
            mode_solver=solver,
        )
        for solver in ("cpu", backend)
    ]
    for solver in (cpu, device):
        solver.calculate_diagnostics = True
        solver.solve()
    np.testing.assert_allclose(device.operator_neff, cpu.operator_neff, atol=1e-10)
    np.testing.assert_allclose(abs(device.Hv), abs(cpu.Hv), atol=1e-9)
    assert np.max(device.eigenpair_residuals) < 1e-9
    assert np.max(device.field_residuals) < 1e-9


@pytest.mark.gpu
@pytest.mark.parametrize("shape", ["circular", "coax"])
def test_projected_device_modes_across_cutoff(backend, shape):
    from tests.fdfd_eigenmode_solver.test_fdfd_2d_mode_solver import _check_ritz_guide

    _check_ritz_guide(shape, backend)
