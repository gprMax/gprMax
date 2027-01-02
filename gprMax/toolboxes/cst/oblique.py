"""CST taper of an unprojected sketch on a straight, oblique guide."""

import math

import numpy as np

from gprMax.cad import occ
from gprMax.cad.profiles import bernstein, bezier, nodes


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _section(points):
    degree = points.shape[1] - 1
    poles = np.linalg.solve(bernstein(nodes(degree), degree), points)
    return occ.wire(bezier(row) for row in poles)


class InclinedTaper:
    """Work in the original sketch plane with the guide start at (0, 0, 0).

    For each side, measure the angle of travel in the plane perpendicular
    to that edge. An unprojected circle has a different growth rate in
    every radial direction. A twist also changes the direction of travel
    at each point of a side.
    """

    def __init__(self, axis, tangent, slope, rate):
        self.axis = axis
        self.tangent = tangent
        self.slope = slope
        self.rate = math.radians(rate)

    def _offset(self, points, outward, distance):
        velocity = self.tangent + self.rate * np.cross(self.tangent, points)
        across = _dot(velocity, outward)
        rise = abs(velocity @ self.axis)
        length2 = rise**2 + across**2
        if np.any(rise < 1.0e-10):
            raise ValueError("Parallel sweep direction in a tapered sketch")
        # With no motion parallel to the side this is the difference
        # between the slopes of the guide and the tapered wall. Retain
        # the full length of travel when there is a component along it.
        speed = np.linalg.norm(velocity, axis=-1)
        factor = rise / np.sqrt(length2) - self.slope * speed * across / length2
        if np.any(factor <= 1.0e-10):
            raise ValueError("CST taper turns an oblique side back on itself")
        return distance * self.slope / factor, velocity, across / length2

    def _iterate(self, initial, update):
        """A rotating offset changes its own tangent. Solve in the sketch plane."""
        for _ in range(20):
            result = update(initial)
            if not self.rate or np.max(np.abs(result - initial)) < occ.TOL * 0.1:
                return result
            initial = result
        raise ValueError("Oblique sweep taper did not converge. Use a final STEP export")

    def circle(self, pivot, radius, u, distance, origin, matrix):
        v = np.cross(self.axis, u)
        angle = (np.arange(4)[:, None] + nodes(10)) * (np.pi / 2)
        out = np.cos(angle)[..., None] * u + np.sin(angle)[..., None] * v
        side = np.cross(self.axis, out)
        points = pivot + radius * out

        def advance(current):
            offset, velocity, ratio = self._offset(current, out, distance)
            # Follow the normal in the plane transverse to travel and
            # project the moving rim back into the sketch plane.
            move = out + side * (_dot(velocity, side) * ratio)[..., None]
            return points + move * offset[..., None]

        ring = self._iterate(points, advance)
        if np.any(_dot(ring - pivot, out) <= occ.TOL):
            raise ValueError("CST taper collapses the oblique circle")
        return _section(origin + ring @ matrix.T)

    def polygon(self, points, distance, origin, matrix):
        edges = np.roll(points, -1, axis=0) - points
        out = np.cross(edges, self.axis)
        out /= np.linalg.norm(out, axis=1)[:, None]
        prior = np.roll(out, 1, axis=0)
        cosine = _dot(prior, out)

        def advance(current):
            d = self._offset(current, out, distance)[0]
            p = self._offset(current, prior, distance)[0]
            # Intersect neighbouring supporting lines at unequal offsets.
            bisector = (out + prior) * ((d + p) / (1 + cosine))[:, None]
            difference = (out - prior) * ((d - p) / np.maximum(1 - cosine, 1e-14))[:, None]
            return points + 0.5 * (bisector + difference)

        corners = self._iterate(points, advance)
        ends = np.roll(corners, -1, axis=0)
        if np.any(_dot(ends - corners, edges) <= 0):
            raise ValueError("CST taper collapses an oblique side")
        if not self.rate:
            return occ.polygon(origin + corners @ matrix.T)
        # Under twist a straight side bows between its end points.
        samples = corners[:, None, :] + (ends - corners)[:, None, :] * nodes(5)[None, :, None]
        outward = out[:, None, :]

        def bow(current):
            offset = self._offset(current, outward, distance)[0]
            actual = _dot(current - points[:, None, :], outward)
            return current + outward * (offset - actual)[..., None]

        sides = self._iterate(samples, bow)
        sides[:, 0], sides[:, -1] = corners, ends
        return _section(origin + sides @ matrix.T)
