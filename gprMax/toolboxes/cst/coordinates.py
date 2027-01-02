"""CST working coordinate frames and reference picks. Coordinates are in mm."""

from dataclasses import dataclass, field

import numpy as np

# Enumerated with Pick.Get{Vertex,Edge,Face}IdFromPoint on an asymmetric brick.
BRICK_VERTICES = ((1, 0, 1), (1, 1, 1), (0, 1, 1), (0, 0, 1), (1, 1, 0), (1, 0, 0), (0, 0, 0), (0, 1, 0))
BRICK_EDGES = ((1, 2), (2, 3), (3, 4), (4, 1), (5, 6), (6, 7), (7, 8), (8, 5), (4, 7), (1, 6), (3, 8), (2, 5))
# Oriented contour starts for picked extrusions, measured on all six faces.
BRICK_LOOPS = ((1, 2, 3, 4), (5, 6, 7, 8), (4, 7, 6, 1), (3, 8, 7, 4), (2, 5, 8, 3), (1, 6, 5, 2))
BRICK_FACES = ((2, 1), (2, 0), (1, 0), (0, 0), (1, 1), (0, 1))


def brick_pick(solid, method, index):
    """Position of an unmodified global brick pick in millimetres."""

    def vertex(i):
        return np.where(BRICK_VERTICES[i - 1], solid.hi, solid.lo) * 1000

    if index > 0:
        if method == "pickcenterpointfromid" and index <= 6:
            axis, sign = BRICK_FACES[index - 1]
            centre = np.array(solid.centre) * 1000
            centre[axis] = (solid.lo, solid.hi)[sign][axis] * 1000
            return centre
        if method == "pickmidpointfromid" and index <= 12:
            a, b = BRICK_EDGES[index - 1]
            return (vertex(a) + vertex(b)) / 2
        if method in ("pickendpointfromid", "pickendpoint") and index <= 8:
            return vertex(index)
    raise ValueError(f"Invalid CST {method} {index} for {solid.name}")


@dataclass
class EdgePick:
    """A directed line in global mm, optionally bound to a particular model edge."""

    points: np.ndarray
    solid: str | None = None
    index: int | None = None


@dataclass(frozen=True)
class SolidFrame:
    """An attached solid coordinate system in global metres.

    Each column of the basis follows one of the original u, v, w axes
    through subsequent affine transforms, including reflections.
    """

    origin: tuple
    basis: tuple

    def transformed(self, matrix, offset):
        origin = matrix @ self.origin + offset / 1000
        return SolidFrame(tuple(origin), tuple(map(tuple, matrix @ self.basis)))


@dataclass
class Frame:
    """The columns of axes are the global u, v, w unit vectors."""

    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))
    reference_u: np.ndarray | None = None

    def point(self, coords):
        return self.origin + self.axes @ coords

    def relative(self, point):
        return self.axes.T @ (point - self.origin)

    def copy(self):
        return Frame(
            self.origin.copy(), self.axes.copy(), None if self.reference_u is None else self.reference_u.copy()
        )

    def attached(self):
        return SolidFrame(tuple(self.origin / 1000), tuple(map(tuple, self.axes)))

    def transformed(self, matrix, offset):
        """Anchor points transform their normal first, then project the u vector."""
        result = Frame(matrix @ self.origin + offset)
        result.orient(matrix @ self.axes[:, 2], matrix @ self.axes[:, 0])
        return result

    def define(self, *, normal=None, u=None):
        """SetNormal and SetUVector specify independent global directions.

        Retain the requested u vector. In the effective working frame CST
        projects it into the plane perpendicular to the specified normal.
        """
        from gprMax.cad.occ import unit

        w = self.axes[:, 2] if normal is None else unit(normal)
        reference = self.reference_u if self.reference_u is not None else self.axes[:, 0]
        if u is not None:
            reference = unit(u)
        direction = reference
        if np.linalg.norm(np.cross(w, reference)) < 1e-10:
            direction = np.eye(3)[np.argmin(abs(w))]
        self.orient(w, direction)
        self.reference_u = reference.copy()

    def orient(self, normal, u=None):
        from gprMax.cad.occ import unit
        from gprMax.cad.wcs import basis_vectors

        w = unit(normal)
        if u is None:
            u = self.axes[:, 0]
            if abs(u @ w) > 1 - 1e-10:
                # When the x direction is normal, preserve the old y axis.
                u = np.cross(self.axes[:, 1], w)
        self.axes = basis_vectors(w, u)
        self.reference_u = None
