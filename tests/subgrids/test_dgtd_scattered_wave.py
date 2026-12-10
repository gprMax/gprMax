"""Contrast-current sign, arrival time and zero-background limit."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

from gprMax.subgrids.dgtd.scattered_wave import ScatteredRickerPlaneWave


def model():
    op = SimpleNamespace(
        k=2,
        n=4,
        ref=SimpleNamespace(nodes=np.eye(4)),
        xyz=np.array([[[0, 0, 0], [0.012, 0, 0], [0, 0.012, 0], [0, 0, 0.012]]] * 2),
        medium=np.array([[1 / epsilon_0, 1 / mu_0, 0, 0, 0], [1 / (4 * epsilon_0), 1 / mu_0, 0, 0, 0]]),
        plus=np.zeros((2, 4, 3), int),
    )
    pml = SimpleNamespace(node_ids=np.arange(4))
    return op, pml


def test_incident_derivative_drives_only_dielectric_ez():
    src = ScatteredRickerPlaneWave(3.5e9, (0, 0, 0), 0.55e-9)
    op, pml = model()
    rhs = np.zeros((2, 4, 6))
    t = 0.51e-9
    h = 1e-15

    def pulse(time):
        u = np.pi * src.frequency * (time - src.delay - op.xyz[1, :, 0] / c)
        return (1 - 2 * u * u) * np.exp(-u * u)

    src.bind(op, rhs.ravel(), epsilon_0, mu_0, pml)(t)
    expected = np.zeros_like(rhs)
    expected[1, :, 2] = -0.75 * (pulse(t + h) - pulse(t - h)) / (2 * h)
    np.testing.assert_allclose(rhs, expected, rtol=2e-9)


def test_contrast_in_pml_is_rejected():
    op, pml = model()
    pml.node_ids = np.array([7])
    drive = ScatteredRickerPlaneWave(3.5e9, (0, 0, 0), 0.55e-9)
    with pytest.raises(ValueError, match="inside the vacuum PML"):
        drive.bind(op, np.zeros(48), epsilon_0, mu_0, pml)


def test_scattered_pec_trace_cancels_incident_tangent_at_each_node():
    op, pml = model()
    op.nf = 3
    op.ref.faces = np.array([np.delete(np.arange(4), i) for i in range(4)])
    op.plus[0] = -1
    op.wall = np.zeros((2, 4, 3), dtype=int)
    op.faces = np.zeros((2, 4, 4))
    normal = np.ones(3) / np.sqrt(3)
    op.faces[0, 0, :3] = normal
    pml.thickness = np.zeros((2, 3))
    src = ScatteredRickerPlaneWave(3.5e9, (0, 0, 0), 0.55e-9)
    trace, prescribe = src.boundary_trace(op, np, pml)
    prescribe(src.delay)
    x = op.xyz[0, op.ref.faces[0], 0]
    phase = np.pi * src.frequency * x / c
    incident = ((1 - 2 * phase**2) * np.exp(-phase**2))[:, None] * [0, 0, 1]
    total = trace.reshape(-1, 3) + incident
    np.testing.assert_allclose(np.cross(normal, total), 0, atol=1e-15)
    np.testing.assert_allclose(trace.reshape(-1, 3) @ normal, 0, atol=1e-15)
    np.testing.assert_array_equal(op.plus[0, 0], [-3, -4, -5])
    assert np.all(op.plus[0, 1:] == -1)
