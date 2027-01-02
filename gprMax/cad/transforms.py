"""Common right-handed transformations for solids and entire assemblies."""

import numpy as np


def rotation_matrix(axis=None, angle=None, *, angles=None, order="xyz"):
    """Compose rotations about fixed global axes, in the requested order."""
    from . import occ

    if angles is None:
        if axis is None or angle is None or not np.isfinite(float(angle)):
            raise ValueError("Supply axis and a finite angle, or three angles")
        if isinstance(axis, str):
            if axis.lower() not in ("x", "y", "z"):
                raise ValueError("Expected an x, y, z axis or a direction vector")
            axis = np.eye(3)["xyz".index(axis.lower())]
        return occ.rotation(axis, float(angle))
    if angle is not None or axis is not None:
        raise ValueError("Use either axis and angle or angles")
    values = np.asarray(angles, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Expected three finite x, y, z angles in degrees")
    if sorted(order) != list("xyz"):
        raise ValueError("Rotation order must be a permutation of xyz")
    matrix = np.eye(3)
    for name in order:
        i = "xyz".index(name)
        matrix = occ.rotation(np.eye(3)[i], values[i]) @ matrix
    return matrix


def pivot(about, bounds):
    """Use one pivot for all parts, including non-physical markers."""
    if not isinstance(about, str):
        from . import occ

        return occ.xyz(about)
    if about == "origin":
        return np.zeros(3)
    if about == "bbox":
        return np.mean(bounds, axis=0)
    raise ValueError("Expected 'origin', 'bbox' or a point in metres for about")


class Placement:
    """Operations shared by a single body and a collection of placed bodies."""

    def rotate(self, axis=None, angle=None, *, angles=None, order="xyz", about="origin"):
        """Rotate a copy about a pivot in metres. Angles are in degrees."""
        matrix = rotation_matrix(axis, angle, angles=angles, order=order)
        return self.transformed(matrix=matrix, origin=pivot(about, self.bounds))

    def translate(self, vector):
        """Translate a copy by a global displacement in metres."""
        return self.transformed(translation=vector)

    def voxelize(self, resolution, *, origin=None, shape=None, supersample=1):
        """Sample on a Cartesian grid in metres, optionally with fixed bounds."""
        from .voxelization.grid import voxelize

        return voxelize(self, resolution, origin=origin, shape=shape, supersample=supersample)

    def write_stl(self, path, *, unit="mm", deflection=None):
        """Write a binary STL. The default file coordinate unit is mm."""
        from .io.exchange import write_stl

        return write_stl(self, path, unit=unit, deflection=deflection)

    def show(self, *, ax=None, opacity=None):
        """Draw this geometry with equal axis scales and return the Matplotlib axes."""
        from .visualization import show

        return show(self, ax=ax, opacity=opacity)
