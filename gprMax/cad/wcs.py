"""Explicit right-handed working coordinates for CAD construction."""

from dataclasses import dataclass

import numpy as np


def basis_vectors(normal, u):
    """Orthonormalise u against the specified normal as in the CST WCS."""
    from .occ import unit

    w = unit(normal)
    u = unit(u)
    cross = np.cross(w, u)
    if np.linalg.norm(cross) < 1e-12:
        raise ValueError("The WCS u direction and normal cannot be parallel")
    v = unit(cross)
    return np.column_stack((np.cross(v, w), v, w))


def coordinates(values, *, planar=False):
    """Validate an individual point or an array of points along the last axis."""
    values = np.asarray(values, dtype=float)
    if planar and values.shape[-1:] == (2,):
        values = np.concatenate((values, np.zeros((*values.shape[:-1], 1))), axis=-1)
    if values.shape[-1:] != (3,) or not np.isfinite(values).all():
        raise ValueError("Expected finite xyz coordinates")
    return values


@dataclass(frozen=True, init=False)
class WCS:
    """Local u, v, w axes in global coordinates. Lengths are in metres.

    The normal fixes w. Project the supplied u direction onto its plane,
    then choose v so that u cross v is w. Operations return new frames.
    """

    origin: tuple
    basis: tuple

    def __init__(self, origin=(0, 0, 0), *, normal=(0, 0, 1), u=None):
        from .occ import unit, xyz

        if u is None:
            w = unit(normal)
            u = (1, 0, 0) if abs(w[0]) < 1 - 1e-10 else np.cross((0, 1, 0), w)
        object.__setattr__(self, "origin", tuple(xyz(origin)))
        object.__setattr__(self, "basis", tuple(map(tuple, basis_vectors(normal, u))))

    @classmethod
    def from_points(cls, origin, along_u, in_plane):
        """Use the first point as origin, the second along u and the third on the +v side."""
        from .occ import unit, xyz

        origin = xyz(origin)
        u = unit(xyz(along_u) - origin)
        normal = np.cross(u, unit(xyz(in_plane) - origin))
        if np.linalg.norm(normal) < 1e-12:
            raise ValueError("A WCS needs three non-collinear points")
        return cls(origin, normal=normal, u=u)

    @classmethod
    def from_frame(cls, frame):
        """Use an imported anchor or a rigid, right-handed solid frame."""
        axes = np.asarray(frame.basis, dtype=float)
        if (
            axes.shape != (3, 3)
            or not np.allclose(axes.T @ axes, np.eye(3), rtol=0, atol=1e-10)
            or np.linalg.det(axes) < 0
        ):
            raise ValueError("A WCS requires an orthonormal right-handed frame")
        return cls(frame.origin, normal=axes[:, 2], u=axes[:, 0])

    @property
    def u(self):
        return np.asarray(self.basis)[:, 0]

    @property
    def v(self):
        return np.asarray(self.basis)[:, 1]

    @property
    def w(self):
        return np.asarray(self.basis)[:, 2]

    def point(self, uvw):
        """Convert local positions to global xyz. A pair lies on the uv plane."""
        return self.origin + self.vector(uvw)

    def vector(self, uvw):
        """Convert displacements or directions without translating by the origin."""
        return coordinates(uvw, planar=True) @ np.asarray(self.basis).T

    def relative(self, xyz):
        """Express global positions in local coordinates."""
        return (coordinates(xyz) - self.origin) @ self.basis

    def moved(self, vector, *, local=True):
        """Displace the origin along local axes or, with local=False, global axes."""
        from .occ import xyz

        delta = self.vector(vector) if local else xyz(vector)
        return WCS(self.origin + delta, normal=self.w, u=self.u)

    def rotated(self, axis, angle):
        """Turn the frame about u, v, w or a local vector by an angle in degrees."""
        from .occ import rotation

        if isinstance(axis, str):
            if axis.lower() not in ("u", "v", "w"):
                raise ValueError("Expected a local WCS axis u, v or w")
            axis = np.eye(3)["uvw".index(axis.lower())]
        axes = self.basis @ rotation(axis, angle)
        return WCS(self.origin, normal=axes[:, 2], u=axes[:, 0])

    def place(self, body):
        """Place geometry defined in local coordinates into the global model."""
        return body.transformed(matrix=self.basis, translation=self.origin)
