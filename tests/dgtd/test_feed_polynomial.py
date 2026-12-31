"""Reference fields and radial approximation for a prismatic DGTD gap."""

import numpy as np
import pytest
from numpy.polynomial.chebyshev import chebval

from testing.validation.feed_polynomial import lateral_neighbors, polygon_field, radial_span_ratio


@pytest.mark.parametrize("frequency", [3, 7, 11])
def test_cavity_field_matching_and_volume_voltage(frequency):
    """Check continuity, regularity, the PEC wall and the voltage integral."""
    from testing.validation.cylindrical_feed import (
        CAVITY_RADIUS, DECAY_RATE, FEED_RADIUS, LENGTH, analytical_solution,
    )

    s = DECAY_RATE + 2j * np.pi * frequency * 1e9
    a = FEED_RADIUS
    samples, weights = np.polynomial.legendre.leggauss(16)
    radii = a * (1 + samples) / 2
    reference, fields = analytical_solution(
        s, [0, np.nextafter(a, 0), a, CAVITY_RADIUS, *radii]
    )
    ez, h = np.array(fields).T
    np.testing.assert_allclose(fields[1], fields[2], rtol=1e-12)
    assert abs(h[0]) < 1e-12
    assert abs(ez[3]) < 1e-10
    np.testing.assert_allclose(-LENGTH * np.dot(weights, radii * ez[4:]) / a, reference, rtol=1e-12)


def test_only_lateral_face_neighbors_are_promoted():
    # The first neighbour shares the end cap, the last only an edge.
    tet = np.array([[0, 1, 2, 3], [2, 1, 0, 4], [3, 5, 2, 1], [2, 3, 6, 7]])
    z = np.array([0, 0, 0, 1, -1, 1, 0, 1])
    inside = np.array([True, False, False, False])
    mask = lateral_neighbors(tet, inside, z)
    np.testing.assert_array_equal(mask, [False, False, True, False])


@pytest.mark.parametrize("order", range(1, 7))
def test_relative_radial_error_equioscillates(order):
    limit = 0.01
    span = radial_span_ratio(order, limit)
    # Take a=1. The signed error 1-rP(r) is a scaled Chebyshev
    # polynomial, with value one at r=0 and p+2 alternating extrema.
    x = np.cos(np.arange(order + 2) * np.pi / (order + 1))
    coefficients = [0] * (order + 1) + [1]
    residual = chebval(x, coefficients) / chebval(-1 - 2 / span, coefficients)
    np.testing.assert_allclose(abs(residual), limit)
    assert np.all(residual[1:] * residual[:-1] < 0)
    r = 1 + (x + 1) * span / 2
    poly = np.polynomial.Polynomial.fit(r, (1 - residual) / r, order)
    np.testing.assert_allclose(1 - r * poly(r), residual, atol=1e-12)


def test_square_field_matches_integrated_biot_savart():
    # Independent tensor quadrature, with all targets away from the source.
    points, weights = np.polynomial.legendre.leggauss(24)
    sources = points[:, None] + 1j * points
    z = np.array([2, 3j, -2 - 1.5j])
    exact = np.sum(
        (weights[:, None] * weights) / (z[:, None, None] - sources), axis=(1, 2)
    ) / 4
    square = np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j])
    np.testing.assert_allclose(polygon_field(z, square), exact, atol=1e-13)
    assert np.isfinite(polygon_field(square, square)).all()


def test_polygon_approaches_round_column():
    z = np.array([0, 0.3 - 0.2j, 2j, 2 + 1j])
    corners = np.exp(2j * np.pi * np.arange(256) / 256)
    exact = z.conj() / np.maximum(1, abs(z)**2)
    np.testing.assert_allclose(polygon_field(z, corners), exact, rtol=1.1e-4, atol=1e-13)
