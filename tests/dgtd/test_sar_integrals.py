"""Closed-form checks of DG electric loss on clipped physical tetrahedra."""

from math import factorial
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from gprMax.dgtd.geometry import geometry_basis
from gprMax.dgtd.sar_cubes import cubical_averages
from gprMax.dgtd.sar_integrals import CubeIntegrals


def _affine(order):
    ref = geometry_basis(order)
    xyz = np.eye(4)[:, 1:][None]
    op = SimpleNamespace(ref=ref, xyz=xyz, inverse=np.eye(3)[None], curved=None)
    return SimpleNamespace(op=op, elements=np.array([0]), sigma=np.ones((1, 1, 1)))


@pytest.mark.parametrize("p", range(1, 7))
def test_polynomial_power_on_a_cut_and_an_interior_cube(p):
    monitor = _affine(p)
    op = monitor.op
    # Two copies with opposite orientation and different loss coefficients.
    op.xyz = np.stack([op.xyz[0], op.xyz[0, [0, 2, 1, 3]]]).astype(np.float32)
    op.inverse = op.xyz[:, 1:]  # The permutation matrices are self-inverse.
    monitor.elements = np.array([1, 0])
    monitor.sigma = np.zeros((3, 2, 3))
    monitor.sigma[0, :, 0] = [2, 4]
    monitor.sigma[1, :, 2] = [3, 5]
    field = np.zeros((3, 2, op.ref.count, 3), complex)
    x, y, z = np.moveaxis(op.ref.nodes @ op.xyz[monitor.elements], -1, 0)
    field[0, ..., 0] = y**p + 1j * z**p
    field[1, ..., 2] = 1 + 1j * x
    field[1, ..., 1] = 100  # Lossless direction
    field[2] = np.nan
    cube = CubeIntegrals(
        monitor, field, np.array([1j, 2, np.nan]), np.array([True, True, False])
    )
    rows = np.array([0, 1, 0, 1])
    lower = np.array([[0.2, 0, 0], [0.1, 0.1, 0.1], [1, 0, 0], [0, 0, 0]])
    upper = lower + np.array([1.0, 0.2, 1.0, 1.0])[:, None]
    # x >= 0.2 cuts off a simplex of length 0.8. The small box lies inside.
    volume = np.array([0.8**3 / 6, 0.2**3, 0.0, 1 / 6])
    np.testing.assert_allclose(cube.measure(rows, lower, upper), volume, atol=1e-15)
    power = cube.power(rows, lower, upper)
    moment = factorial(2 * p) / factorial(2 * p + 3)
    box_integral = 0.2**2 * (0.3 ** (2 * p + 1) - 0.1 ** (2 * p + 1)) / (2 * p + 1)
    expected = [2 * 0.8 ** (2 * p + 3) * moment, 4 * box_integral, 0.0, 4 * moment]
    np.testing.assert_allclose(power[:, 0], expected, rtol=2e-12)
    # Mean x and x² on a unit tetrahedron are 1/4 and 1/10 respectively.
    mean_x2 = [0.2**2 + 0.4 * 0.8 / 4 + 0.8**2 / 10, 0.2**2 + 0.2**2 / 12, 0, 0.1]
    np.testing.assert_allclose(
        power[:, 1], [6, 10, 6, 10] * volume * (1 + np.array(mean_x2)), rtol=2e-12
    )
    assert np.all(power[:, 2] == 0)


def _mapped(order, map_z):
    monitor = _affine(2)
    op = monitor.op
    op.curved = SimpleNamespace(lookup=np.array([0]))
    op.geometry_order = order
    op.geometry_nodes = geometry_basis(order).nodes[:, 1:][None].copy()
    points = op.geometry_nodes[0]
    points[:, 2] = map_z(points[:, 0], points[:, 2])
    field = np.zeros((1, 1, op.ref.count, 3), complex)
    field[0, 0, :, 0] = 1 + 1j * op.ref.nodes[:, 1]
    monitor.sigma[0] = 2
    return CubeIntegrals(monitor, field, np.ones(1), np.array([True]))


@pytest.mark.parametrize("q", (2, 3))
def test_curved_metric_for_full_and_cut_tetrahedra(q):
    # The physical map stretches z by a factor depending on x.
    integral = _mapped(q, lambda x, z: z * (1 + 0.3 * x ** (q - 1)))
    upper = np.array([[0.42, 2, 2], [1.0, 2, 2]])
    lower = np.zeros_like(upper)
    rows = np.array([0, 0])
    x = Polynomial([0, 1])
    area = (1 - x) ** 2 / 2 * (1 + 0.3 * x ** (q - 1))
    np.testing.assert_allclose(
        integral.measure(rows, lower, upper), area.integ()(upper[:, 0]), rtol=2e-13
    )
    expected = (area * (1 + x**2)).integ()(upper[:, 0])
    np.testing.assert_allclose(
        integral.power(rows, lower, upper)[:, 0], expected, rtol=2e-13
    )


@pytest.mark.parametrize("q", (2, 3))
def test_cube_intersecting_only_the_bowed_surface(q):
    # The entire cube is below all four corners of the physical tetrahedron.
    x = Polynomial([0, 1])
    bow = 0.2 * x * (1 - x) * (1 + (q - 2) * x)
    integral = _mapped(q, lambda x, z: z - bow(x))
    # Also check the complementary box for conservation across the cut.
    lower = np.array([[-0.1, -0.1, -1.21], [-0.1, -0.1, -0.01]])
    upper = lower + 1.2
    rows = np.array([0, 0])
    # At each x the clipped depth is bow(x)-0.01 within its positive roots.
    depth = bow - 0.01
    interval = [r for r in depth.roots() if 0 < r < 1]
    area = depth * (1 - x) - depth**2 / 2
    expected_volume = np.diff(area.integ()(interval))[0]
    expected_power = np.diff((area * (1 + x**2)).integ()(interval))[0]
    volume = integral.measure(rows, lower, upper)
    power = integral.power(rows, lower, upper)
    assert volume[0] == pytest.approx(expected_volume, rel=0.005)
    assert power[0, 0] == pytest.approx(expected_power, rel=0.005)
    assert volume.sum() == pytest.approx(1 / 6, rel=2e-13)
    assert power.sum() == pytest.approx(1 / 6 + 1 / 60, rel=2e-13)


@pytest.mark.parametrize("q", (2, 3))
def test_curved_mass_is_monotone_during_cube_search(q):
    # The cut map must remain fixed while bisection moves the cube walls.
    integral = _mapped(q, lambda x, z: z + 0.04 * x * (1 - x ** (q - 1)))
    half_width = np.array([0.04, 0.08, 0.10, 0.11, 0.110000001, 0.13, 0.25, 0.5, 1.0])[
        :, None
    ]
    centre = np.array([0.1, 0.1, 0.1])
    rows = np.zeros(len(half_width), dtype=int)
    volume = integral.measure(rows, centre - half_width, centre + half_width)
    assert np.all(np.diff(volume) > 0)
    assert volume[-1] == pytest.approx(1 / 6)


@pytest.mark.parametrize("q", (2, 3))
def test_curved_cube_search_preserves_uniform_sar(q):
    # A vertical shear bows the faces but preserves the volume exactly.
    integral = _mapped(q, lambda x, z: z + 0.04 * x * (1 - x ** (q - 1)))
    op = integral.op
    op.physical_count = 1
    op.geometry_nodes *= 0.02
    op.xyz *= 0.02
    op.inverse /= 0.02
    volume = 0.02**3 / 6
    monitor = SimpleNamespace(
        op=op,
        sigma=integral.sigma,
        elements=integral.elements,
        measure=np.array([volume]),
        density=np.array([1000.0]),
        averaging_masses=(0.0001,),
    )
    (result,) = cubical_averages(
        monitor,
        np.ones_like(integral.electric),
        np.ones(1),
        np.array([True]),
        np.array([[3 * volume]]),
    )
    own = result.orientation > 0
    assert (result.orientation == 7).any()
    assert (own & (result.orientation < 7)).any()
    np.testing.assert_allclose(result.averaging_mass[own], 0.0001, rtol=1e-9)
    np.testing.assert_allclose(result.sar[own], 0.003, rtol=1e-10)
