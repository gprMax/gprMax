"""TE10 benchmark from Fig. 1 of Shen, Zha & Podilchak,
'CUDA-Accelerated Refined Arnoldi Solver for Periodic Electromagnetic Structures'.

For the uniform guide the axial dependence is known, so solve the transverse
mixed FEM pencil and check its propagation constant against waveguide theory.
"""

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0
from scipy.optimize import linear_sum_assignment

from gprMax.dgtd.reference import Simplex
from gprMax.dgtd.vector_modes import ApertureFEM

WIDTH = 0.020
EPSILON_R = 2.25 - 0.02j
FREQUENCIES = np.linspace(8e9, 12e9, 9)


def _guide(order):
    # A 20 x 10 mm PEC enclosure. Split each 1.43 mm square into two triangles.
    x, y = np.linspace(0, WIDTH, 15), np.linspace(0, 0.010, 8)
    points = np.array([(u, v) for u in x for v in y])
    ids = np.arange(len(points)).reshape(len(x), len(y))
    a = ids[:-1, :-1].ravel()
    b, d = a + len(y), a + 1
    faces = np.vstack((np.column_stack((a, b, d)), np.column_stack((b, b + 1, d))))
    epsilon = EPSILON_R.real * epsilon_0
    medium = np.tile([1 / epsilon, 1 / mu_0, 0, 0, np.sqrt(mu_0 / epsilon)], (len(faces), 1))

    def tensors(frequency):
        # The prescribed complex permittivity is constant across the nine solves.
        shape = len(faces), 3
        return np.full(shape, epsilon_0 * EPSILON_R), np.full(shape, mu_0)

    return ApertureFEM(
        points, faces, medium, Simplex(order, 2).nodes, order=order, frequency_tensors=tensors
    )


def _sweep(order, mode_solver):
    fem = _guide(order)
    beta, samples = [], []
    for hz in FREQUENCIES:
        frame = fem.solve(hz, 4, residual_tolerance=1e-8, mode_solver=mode_solver)
        assert np.max(frame.residual) < 1e-8
        beta.append(frame.beta.copy())
        if hz in (9e9, 10e9, 11e9):
            samples.append(fem.track(frame, samples[0] if samples else None))
    low, truth, high = samples
    error, profiles = fem.ritz(low, high, [0], 10e9)
    assert error < 1e-7
    for profile, reference in zip(profiles[0], truth.fields()):
        assert np.linalg.norm(profile-reference[0]) < 1e-7 * np.linalg.norm(reference[0])
    beta = np.asarray(beta)
    k = 2 * np.pi * FREQUENCIES / c
    exact = np.sqrt(k**2 * EPSILON_R - (np.pi / WIDTH) ** 2)
    # Check attenuation separately. Its much smaller magnitude can hide a
    # wrong sign or loss model in a relative complex-norm comparison.
    tolerance = 6e-4 if order == 1 else 1e-6
    np.testing.assert_allclose(beta[:, 0].real, exact.real, rtol=tolerance, atol=0)
    np.testing.assert_allclose(-beta[:, 0].imag, -exact.imag, rtol=tolerance, atol=0)
    return beta


@pytest.mark.parametrize("order", [1, 2])
def test_dielectric_guide_against_theory(order):
    _sweep(order, "cpu")


@pytest.mark.gpu
@pytest.mark.parametrize("order", [1, 2])
def test_cuda_dielectric_guide_against_theory_and_cpu(order, gpu_device, monkeypatch):
    import pycuda.driver as driver

    import gprMax.config as config

    monkeypatch.setattr(config, "sim_config", None, raising=False)
    reference = _sweep(order, "cpu")
    previous = driver.Context.get_current()
    context = driver.Device(gpu_device).make_context()
    try:
        actual = _sweep(order, "cuda")
        assert driver.Context.get_current() == context
    finally:
        context.pop()
        context.detach()
    assert driver.Context.get_current() == previous
    # Match each root once. TE20 and TE01 have the same exact cutoff.
    for measured, expected in zip(actual, reference):
        rows, cols = linear_sum_assignment(abs(measured[:, None] - expected))
        np.testing.assert_allclose(measured[rows], expected[cols], rtol=1e-7, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("order", [1, 2])
def test_metal_dielectric_guide_against_theory_and_cpu(order, metal_dgtd_device):
    from gprMax.dgtd.metal_port_modes import metal_context

    reference = _sweep(order, "cpu")
    with metal_context():
        actual = _sweep(order, "metal")
    for measured, expected in zip(actual, reference):
        rows, cols = linear_sum_assignment(abs(measured[:, None] - expected))
        np.testing.assert_allclose(measured[rows], expected[cols], rtol=1e-7, atol=0)
