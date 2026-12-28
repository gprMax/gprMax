"""Metal Maxwell fluxes, dynamic walls and element-local RK/AB updates."""

import numpy as np
import pytest

from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.lts import TierMaxwell
from gprMax.dgtd.metal import Metal
from gprMax.dgtd.operator import DGOperator
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from tests.dgtd.test_curved_maxwell import _mesh, _trajectory
from tests.dgtd.test_dgtd import _nonmatching_box, _two_tets

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


@pytest.mark.parametrize("order,geometry,centered", [(2, 2, False), (3, 3, False), (4, 3, True)])
def test_metal_curved_tiers(metal_dgtd_device, order, geometry, centered):
    """An affine cell touches a curved air/glass pair with unequal local steps."""
    wall = SurfaceImpedanceModel("wall", A=[[-4.0, 1.0], [0.0, -30000.0]], B=[2.0, 0.4], C=[0.8, 1.0], D=0.3)
    op = _mesh(order, geometry, "pec" if centered else wall, centered)
    reference = _trajectory(OpenMP(1), op)
    actual = _trajectory(Metal.standalone(op, metal_dgtd_device), op)
    if not centered:
        assert np.linalg.norm(reference[1]) > 0
    # Unit-scale initial fields, two RK startup histories and 12 fine AB updates.
    for expected, result in zip(reference, actual):
        np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-5, atol=5e-6)


@pytest.mark.parametrize("boundary", ["pec", "pmc"])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
def test_metal_affine_flux_dissipates_jump_energy(metal_dgtd_device, boundary, order):
    """An upwind jump dissipates energy, even with ideal exterior reflectors."""
    op = _two_tets(order, boundary)
    rng = np.random.default_rng(422)
    initial = rng.standard_normal(op.size)
    expected = np.empty_like(initial)
    OpenMP(1).maxwell(op, initial, np.zeros(1), np.zeros(24 * op.k * op.nf), expected)()
    backend = Metal.standalone(op, metal_dgtd_device)
    rhs = backend.zeros(op.size)
    backend.maxwell(op, backend.buffer(initial), backend.zeros(1), None, rhs)()
    rate = rhs.get().reshape(op.k, op.n, 6)
    # P5/P6 lifted fluxes can cancel to zero even with rates of order 1e3.
    # Bound both the relative norm and the residual at those individual nodes.
    atol = 1e-5 if order <= 4 else 2 * np.finfo(np.float32).eps * np.max(abs(expected))
    np.testing.assert_allclose(rate.ravel(), expected, rtol=1e-5, atol=atol)
    assert np.linalg.norm(rate.ravel() - expected) < 1e-6 * np.linalg.norm(expected)
    # The mesh has unit Jacobians, permittivities and permeabilities.
    energy_rate = np.sum(initial.reshape(rate.shape) * (op.ref.mass @ rate))
    assert energy_rate < 0


def test_metal_tier_preserves_untouched_yee_rows(metal_dgtd_device):
    """The backing corrector may touch a disjoint subset next to a Yee boundary."""
    mesh, grid, spec = _nonmatching_box(2)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    op.wall[0, :, 0] = -1
    group = np.array([0, 3, 5], np.int32)
    rng = np.random.default_rng(447)
    initial = rng.standard_normal(op.size)
    trace = rng.standard_normal(3 * op.nf * len(op.yee))
    expected = np.empty_like(initial)
    OpenMP(1).maxwell(op, initial, trace, np.zeros(24 * op.k * op.nf), expected)()
    backend = Metal.standalone(op, metal_dgtd_device)
    rhs = backend.buffer(np.full(op.size, -123.0))
    tier = TierMaxwell(backend, op, None, rhs, [backend.zeros(1) for _ in range(2)])
    for action in tier.bind(group, backend.buffer(initial), backend.buffer(trace), 0.001):
        action()
    rate = rhs.get().reshape(op.k, -1)
    np.testing.assert_array_equal(rate[[1, 2, 4]], -123.0)
    np.testing.assert_allclose(rate[group], expected.reshape(rate.shape)[group], rtol=1e-5, atol=1e-5)
