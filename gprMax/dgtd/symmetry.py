"""Standalone DGTD symmetry walls and image completion of fitted Huygens boxes."""

from copy import copy

import numpy as np

from gprMax.ntff.closures import ResolvedKSIRClosure, SymmetryPlane
from gprMax.ntff.interface import CARTESIAN_OUTPUTS
from gprMax.user_objects.cmds_multiuse import SymmetryBoundary


def prepare(mesh, spec, objects):
    """Give the flux solver and the HDF5 mesh the same physical wall labels."""
    declarations = [obj for obj in objects if isinstance(obj, SymmetryBoundary)]
    if not declarations:
        return mesh, ()
    names = list(map(str, mesh["tri_names"]))
    groups = mesh["tri_group"].copy()
    count = mesh.get("physical_count", len(mesh["tet"]))
    xyz = mesh["vertices"][mesh["tet"][:count]]
    bounds = (xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1)))
    tol = 1e-10 * np.max(bounds[1] - bounds[0])
    # Auxiliary guides can overlap an exterior in physical coordinates.
    # They are not part of the reduced physical volume.
    limit = mesh.get("preview_counts", (0, 0, len(groups), 0))[2]
    if "virtual_guides" in mesh and "preview_counts" not in mesh:
        physical = np.isin(mesh["tri"], np.unique(mesh["tet"][:count])).all(axis=1)
    else:
        physical = np.arange(len(groups)) < limit
    triangles = mesh["tri"]
    higher = mesh.get("tri10", mesh.get("tri6"))
    planes = []
    for obj in declarations:
        face, kind = obj.kwargs.get("face"), obj.kwargs.get("type")
        if face not in obj.VALID_FACES or kind not in obj.VALID_TYPES:
            raise ValueError("DGTD SymmetryBoundary needs a box face and type 'pec' or 'pmc'")
        axis = "xyz".index(face[0])
        if any(p.axis == axis for p in planes):
            raise ValueError("DGTD permits at most one symmetry plane per axis")
        coordinate = bounds[int(face.endswith("max"))][axis]
        on = abs(mesh["vertices"][:, axis] - coordinate) <= tol
        selected = physical & on[triangles].all(axis=1)
        if not selected.any() or (
            higher is not None and not on[higher[selected[: len(higher)]]].all()
        ):
            raise ValueError(f"DGTD symmetry boundary {face} needs a planar mesh face")
        for index in np.unique(groups[selected]):
            law = spec.boundaries.get(names[index], names[index])
            if law not in ("pec", "pmc"):
                raise ValueError(
                    "A DGTD symmetry boundary cannot replace an impedance or interface"
                )
            if spec.geometry is not None and law != kind:
                raise ValueError("Imported DGTD mesh walls must match the declared symmetry type")
        if spec.geometry is None:
            if kind not in names:
                names.append(kind)
            groups[selected] = names.index(kind)
        planes.append(SymmetryPlane(face, axis, coordinate, kind))
    mesh = dict(mesh, tri_group=groups, tri_names=np.asarray(names))
    if "preview_counts" in mesh:
        mesh["preview_counts"] = (*mesh["preview_counts"][:3], len(names))
    return mesh, tuple(planes)


def disable_pml(thickness, planes):
    if not planes:
        return thickness
    result = np.array(thickness, dtype=float, copy=True).reshape(2, 3)
    for plane in planes:
        result[int(plane.face.endswith("max")), plane.axis] = 0.0
    return result.ravel()


def write_metadata(group, planes):
    if planes:
        group.attrs.update(
            symmetry_plane_faces=np.asarray([p.face for p in planes], dtype="S5"),
            symmetry_plane_types=np.asarray([p.boundary_type for p in planes], dtype="S3"),
            symmetry_plane_coordinates=[p.coordinate for p in planes],
        )


class Completion:
    """Reflect the patch geometry once, then apply component parity to each trace."""

    def __init__(self, surface, planes, medium):
        bounds = np.asarray([surface.lower_bound, surface.upper_bound], dtype=float)
        tol = 1e-10 * np.max(bounds[1] - bounds[0])
        touched = tuple(
            p
            for p in planes
            if abs(bounds[int(p.face.endswith("max")), p.axis] - p.coordinate) <= tol
        )
        self.active = bool(touched)
        self.physical = self.completed = surface
        self.count = 1
        if not touched:
            return
        if surface.omit_faces:
            raise ValueError("A symmetry-completed DGTD surface cannot also omit faces")
        if medium is not None and any(p.face[0] == medium.axis for p in touched):
            raise ValueError("A symmetry plane must be perpendicular to layered NTFF interfaces")
        omitted = tuple(p.face for p in touched)
        self.closure = closure = ResolvedKSIRClosure("symmetry", omitted, touched, True, True)
        self.physical = copy(surface)
        self.physical.omit_faces = omitted
        self.completed = copy(surface)
        for p in touched:
            side = int(p.face.endswith("max"))
            bounds[side, p.axis] = 2 * p.coordinate - bounds[1 - side, p.axis]
        self.completed.lower_bound, self.completed.upper_bound = bounds
        self.count = closure.image_count
        self.parity = np.asarray(
            [
                [image.parity for image in closure.component_images(component)]
                for component in CARTESIAN_OUTPUTS
            ],
            dtype=np.int8,
        ).T

    def geometry(self, trace):
        if self.active:
            images = self.closure.component_images("Ex")
            positions, normals = zip(
                *(image.transform(trace.xyz, trace.normals) for image in images)
            )
            trace.xyz, trace.normals = np.concatenate(positions), np.concatenate(normals)
            trace.area = np.tile(trace.area, self.count)

    def reflect(self, values):
        # The normal and gradient transform together. Their scalar product
        # therefore has precisely the same parity as the field component.
        if not self.active:
            return values
        return np.concatenate([values * parity for parity in self.parity], axis=-2)

    def write(self, group):
        if self.active:
            write_metadata(group, self.closure.symmetry_planes)
            group.attrs.update(
                closure="symmetry",
                symmetry_image_count=self.count,
                omitted_faces=self.closure.omitted_faces,
            )
