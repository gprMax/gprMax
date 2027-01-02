"""Curves in the parameter space of cylindrical CST targets."""

import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Line

from gprMax.cad import occ
from gprMax.cad.operations.projection import fit_surface

from .profiles import Curve
from .topology import endpoints


class Wrap:
    """Measure distances along chords, then project radially to the target.

    CST 2024.5 Wrap starts its chord grid opposite the cylinder's reference
    direction. An odd count therefore puts the reference halfway along a
    chord. Bend and FlexBend instead use continuous arc length.
    """

    def __init__(self, model, p, face, frame):
        direction = p.text("wrapdirection").lower()
        if not model.local or direction not in ("u", "v"):
            raise ValueError("CST Wrap requires a local WCS and a u or v direction")
        surface = BRepAdaptor_Surface(face)
        cylinder = surface.Cylinder()
        self.radius = cylinder.Radius()
        height = surface.LastVParameter() - surface.FirstVParameter()
        # Empirical CST 2024.5 transition rule. The coefficient was measured
        # by bracketing changes in the seam angle for several aspect ratios.
        self.count = max(26, math.ceil(142.376486 * math.sqrt(self.radius / height) - 0.1))
        self.step = math.tau / self.count
        self.pitch = 2 * self.radius * math.sin(self.step / 2)
        basis = frame.axes.T @ model.frame.axes
        u, _, w = frame.relative(model.frame.origin)
        if (
            abs(basis[2, 2]) < 1 - 1e-10
            or self.radius - w <= occ.TOL
            or (abs(u) > occ.TOL and max(abs(basis[0, :2])) < 1 - 1.0e-10)
        ):
            raise ValueError("Oblique, offset CST Wrap needs the final STEP assembly")
        # Anchor the WCS origin at its radial projection onto the cylinder.
        radial = -frame.axes[:, 2]
        axes = cylinder.Position()
        self.angle = math.atan2(radial @ axes.YDirection().Coord(), radial @ axes.XDirection().Coord())
        start = self.angle - math.atan2(u, self.radius - w)
        n = math.floor((start + math.pi) / self.step)
        a = start + math.pi - n * self.step
        fraction = math.sin(a) / (math.sin(a) + math.sin(self.step - a))
        self.anchor = u
        self.offset = u + (n + fraction) * self.pitch

    def coordinates(self, samples):
        u, v, _ = samples.T
        n, f = np.divmod((self.offset - u) / self.pitch, 1.0)
        theta = n * self.step + np.arctan2(f * math.sin(self.step), 1 - f + f * math.cos(self.step))
        return np.column_stack((theta - math.pi - self.angle, v))

    def edge(self, edge, surface):
        return fit_surface(edge, surface, self.coordinates, self.radius, max(occ.TOL, self.radius * 1e-6))

    def curve(self, item, surface):
        """Retain both original endpoint IDs when a line crosses the wrapping seam."""
        bounds = occ.bounds(occ.compound(item.edges))
        period = self.pitch * self.count
        if np.ptp(bounds[:, 0]) >= period:
            raise ValueError("CST Wrap requires a curve spanning less than a full turn")
        seam = self.offset - (self.count // 2 + 2) * self.pitch
        seam += period * math.ceil((bounds[0, 0] - seam) / period)
        if len(item.edges) == 1 and BRepAdaptor_Curve(item.edges[0]).GetType() == GeomAbs_Line:
            a, b = endpoints(item.edges[0])
            if bounds[0, 0] + occ.TOL < seam < bounds[1, 0] - occ.TOL:
                middle = a + (b - a) * (seam - a[0]) / (b[0] - a[0])
                parts = [occ.line(a, middle), occ.line(middle, b)]
                # The fragment on the side of the projected WCS origin
                # keeps the old edge number, even if traversal is reversed.
                ids = {1: 0, 2: 1} if (a[0] - seam) * (self.anchor - seam) > 0 else {1: 1, 2: 0}
                return Curve(
                    [self.edge(part, surface) for part in parts],
                    source="wrap",
                    edge_ids=ids,
                    vertex_ids={1: (0, 0), 2: (1, 1), 3: (1, 0)},
                )
        crossing = bounds[0, 0] + occ.TOL < seam < bounds[1, 0] - occ.TOL
        return Curve([self.edge(e, surface) for e in item.edges], edited=crossing, source="wrap")
