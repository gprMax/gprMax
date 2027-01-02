"""Check the binary64 Maxwell rate before any mixed-storage stage rounding."""

import numpy as np
import pytest

from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.lts import TierMaxwell
from gprMax.dgtd.metal import Metal

from .test_dgtd import _two_tets


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("degree,centered", [(1, False), (3, True), (6, False)])
def test_mixed_direct_affine_faces(metal_dgtd_device, degree, centered):
    """A material jump, PMC and static impedance all read FP32 traces directly."""
    from gprMax.dgtd.metal_mixed import MixedMetal

    op = _two_tets(degree, "pec", eps0=1.23, mu0=2.71)
    op.medium[0, 4] *= 1.6
    op.medium[:, 2:4] = [[0.30, 0.13], [0.01, 0.09]]
    exterior = op.plus[:, :, 0] == -1
    op.wall[exterior, 0] = 1
    op.wall_coeff = np.array([0.0, 0.74])
    op.plus[0, exterior[0], :] = -2
    if centered:
        op.wall[:, :, 0] = -1
    initial = np.random.default_rng(4).normal(size=op.size).astype(np.float32)
    expected = np.empty(op.size)
    expected_flux = np.zeros(24 * op.k * op.nf)
    OpenMP(1).maxwell(op, initial.astype(float), np.zeros(1), expected_flux, expected)()

    metal = Metal.standalone(op, metal_dgtd_device)
    backend = MixedMetal(metal, 1)
    state, rhs = backend.mixed_fields(op.size), backend.zeros(op.size)
    flux = backend.zeros(expected_flux.size)
    state[:] = initial
    backend.maxwell(op, state, backend.zeros(1), flux, rhs)()
    assert {"mixed_tet_faces32", "mixed_tet_volume32"} <= metal.pipelines.keys()
    np.testing.assert_array_equal(state, initial)
    np.testing.assert_allclose(flux, expected_flux, rtol=2e-14, atol=1e-14)
    np.testing.assert_allclose(rhs, expected, rtol=5e-13, atol=2e-12)


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("degree", [1, 3, 6])
def test_mixed_tet_volume_on_selected_cells(metal_dgtd_device, degree):
    """Match the CPU curl and flux lift on a whole RK mesh and one active AB tier."""
    from gprMax.dgtd.metal_mixed import MixedMetal

    op = _two_tets(degree, "pec", eps0=1.23, mu0=2.71)
    op.medium[:, 2:4] = [[0.30, 0.13], [0.01, 0.09]]
    # AB interval means are full precision, even though saved fields are rounded.
    initial = np.random.default_rng(42).normal(size=op.size)
    reference = np.empty_like(initial)
    OpenMP(1).maxwell(op, initial, np.zeros(1), np.zeros(24 * op.k * op.nf), reference)()
    assert np.linalg.norm(reference) > 0

    metal = Metal.standalone(op, metal_dgtd_device)
    backend = MixedMetal(metal, 1)
    state, rhs = backend.zeros(op.size), backend.zeros(op.size)
    flux, trace = backend.zeros(24 * op.k * op.nf), backend.zeros(1)
    state[:] = initial
    backend.maxwell(op, state, trace, flux, rhs)()
    assert "mixed_tet_volume" in metal.pipelines
    np.testing.assert_allclose(rhs, reference, rtol=5e-13, atol=2e-12)

    tier = TierMaxwell(backend, op, flux, rhs, [backend.zeros(1) for _ in range(2)])
    rhs[:] = -100.0
    for action in tier.bind(np.array([1], np.int32), state, trace, 0.001):
        action()
    start = 6 * op.n
    np.testing.assert_array_equal(rhs[:start], -100.0)
    np.testing.assert_allclose(rhs[start:], reference[start:], rtol=5e-13, atol=2e-12)


@pytest.mark.gpu
@pytest.mark.integration
def test_coupled_binary64_tier_and_backing(metal_dgtd_device):
    """The backing predictor restores the endpoint and corrects its damping."""
    from gprMax.dgtd.metal_coupled64 import CoupledMetal
    from gprMax.dgtd.native_pml import VerletBacking

    op = _two_tets(3, "pec")
    op.medium[1, 2:4] = [0.125, 0.75]
    selected = np.array([1], np.int32)
    rng = np.random.default_rng(87)
    fields = rng.normal(size=op.size)
    rate = rng.normal(size=op.size)
    backend = CoupledMetal(Metal.standalone(op, metal_dgtd_device), 1)
    state, rhs = backend.zeros(op.size), backend.zeros(op.size)
    state[:], rhs[:] = fields, rate
    action = VerletBacking._swap(backend, op, selected, state, rhs)
    for magnetic in (0, 1):
        component = slice(3 * magnetic, 3 * magnetic + 3)
        change = np.zeros_like(fields)
        change.reshape(op.k, op.n, 6)[1, :, component] = rate.reshape(op.k, op.n, 6)[1, :, component] / 8
        action(magnetic, 0.125)
        np.testing.assert_array_equal(state, fields + change)
        action(magnetic, 0.0)
        np.testing.assert_array_equal(state, fields)
        np.testing.assert_allclose(rhs, rate + op.medium[1, magnetic + 2] * change, atol=1e-15, rtol=1e-15)
        rhs[:] = rate
