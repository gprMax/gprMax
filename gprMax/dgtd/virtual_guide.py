"""Extrude a tagged DG aperture into a topologically separate, PML-terminated guide."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class Guide:
    elements: np.ndarray
    reference: tuple
    spacing: float
    length: int
    pml: int
    clearance: int


def write_guide_ranges(group, op):
    """Identify auxiliary tetrahedra within the solved mesh for visualization."""
    for number, guide in op.virtual_guides.items():
        port = group.create_group(f"virtual_guides/port{number}")
        port.attrs.update(
            first_tetrahedron=int(guide.elements[0]),
            tetrahedra=len(guide.elements),
            axial_layers=guide.length,
            pml_layers=guide.pml,
            layer_spacing_m=guide.spacing,
        )


def configurations(objects):
    ports = {o.kwargs["port"]: o.kwargs for o in objects if type(o).__name__ == "EigenmodePort"}
    guides = {}
    for obj in objects:
        if type(obj).__name__ != "VirtualWaveguide":
            continue
        spec = obj.specification()
        port = spec.port
        if port not in ports or port in guides:
            raise ValueError(f"DG VirtualWaveguide requires a unique existing port, got {port}")
        if "pml_backing" in ports[port]:
            raise ValueError("Choose either VirtualWaveguide or physical pml_backing for one port")
        if spec.profile_id is not None:
            raise ValueError(
                "DG VirtualWaveguide uses its native Cartesian PML; named Yee PML profiles are unavailable"
            )
        guides[port] = (ports[port], spec.length_cells, spec.pml_cells, spec.source_clearance_cells)
    return guides


def _aperture(mesh, physical_count, port):
    corners = np.asarray([port["p1"], port["p2"]], dtype=float)
    if corners.shape != (2, 3) or not np.isfinite(corners).all():
        raise ValueError("A virtual port requires two finite corners")
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    normals = np.flatnonzero(lo == hi)
    if len(normals) != 1 or port["direction"] not in ("+", "-"):
        raise ValueError("A virtual port requires an axis-aligned aperture and signed direction")
    axis = normals[0]
    sign = 1 if port["direction"] == "+" else -1
    tol = np.max(hi - lo) * 1e-8
    tet = mesh["tet"][:physical_count]
    xyz = mesh["vertices"][tet]
    on = ((xyz >= lo - tol) & (xyz <= hi + tol)).all(axis=2)
    owner = np.flatnonzero((on.sum(axis=1) == 3) & ((xyz[:, :, axis] - lo[axis]) * sign > tol).any(axis=1))
    if not len(owner):
        raise ValueError("VirtualWaveguide needs a conformal port plane on the device side")
    faces = np.argmin(on[owner], axis=1)
    triangles = tet[owner][on[owner]].reshape(-1, 3)
    return owner, faces, triangles, axis, sign, lo, hi, tol


def attach_virtual_guides(mesh, spec, objects):
    """Append conformal prism splits and record the one face per prism shared with the device.

    Auxiliary coordinates can overlay physical coordinates. Only the reference
    face is connected, and a physical rear trace on that cut is capped by PEC.
    """
    configurations_by_port = configurations(objects)
    if not configurations_by_port:
        return
    physical_count = mesh["physical_count"] = len(mesh["tet"])
    original_tri = mesh["tri"]
    original_labels = mesh["tri_group"]
    guides = mesh["virtual_guides"] = {}
    seams = mesh["virtual_seams"] = {}
    names = list(map(str, mesh["tri_names"]))
    if "pec" not in names:
        names.append("pec")
    pec = names.index("pec")
    mesh["tri_names"] = np.array(names)
    for number, (port, length, pml, clearance) in configurations_by_port.items():
        owners, faces, triangles, axis, sign, lo, hi, tol = _aperture(mesh, physical_count, port)
        # Sorting global vertices gives both adjacent prisms the same side diagonal.
        base = np.sort(triangles, axis=1)
        ids, local = np.unique(base, return_inverse=True)
        local = local.reshape(-1, 3)
        edges, counts = np.unique(base[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=0, return_counts=True)
        if np.any(counts > 2):
            raise ValueError("Nonmanifold virtual port aperture")
        rim = edges[counts == 1]
        rim_ids = set(map(tuple, rim))
        rim_laws = defaultdict(set)
        vertices = mesh["vertices"]
        for triangle, group in zip(original_tri, original_labels):
            xyz = vertices[triangle]
            if np.max(sign * (xyz[:, axis] - lo[axis])) <= tol:
                continue
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edge = tuple(sorted((triangle[a], triangle[b])))
                if edge in rim_ids and spec.boundaries.get(names[group], names[group]) not in ("interface", "yee"):
                    rim_laws[edge].add(group)
        side_labels = []
        for edge in rim:
            labels = rim_laws[tuple(edge)]
            plane = np.arange(3) != axis
            points = vertices[edge][:, plane]
            border = (np.abs(points - lo[plane]) < tol).all(axis=0) | (np.abs(points - hi[plane]) < tol).all(axis=0)
            if len(labels) > 1 or (not labels and not border.any()):
                raise ValueError("Virtual port perimeter must follow a conductor wall or an aperture edge")
            side_labels.append(next(iter(labels), pec))
        rim = np.searchsorted(ids, rim)
        spacing = float(np.median(np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)))
        offset = np.eye(3)[axis] * (-sign * spacing)
        first = len(vertices)
        layers = first + np.arange(length * len(ids)).reshape(length, -1)
        new_xyz = vertices[ids] + np.arange(1, length + 1)[:, None, None] * offset
        mesh["vertices"] = np.concatenate((vertices, new_xyz.reshape(-1, 3)))
        tets, walls, groups = [], [], []
        lower = ids
        start = len(mesh["tet"])
        for upper in layers:
            a, b, c = lower[local].T
            d, e, f = upper[local].T
            tets.extend((np.column_stack((a, b, c, f)), np.column_stack((a, b, e, f)), np.column_stack((a, d, e, f))))
            x, y = lower[rim].T
            u, v = upper[rim].T
            walls.extend((np.column_stack((x, y, v)), np.column_stack((x, u, v))))
            groups.extend((side_labels, side_labels))
            lower = upper
        walls.append(lower[local])
        groups.append(np.full(len(base), pec))
        mesh["tri"] = np.concatenate([mesh["tri"], *walls])
        mesh["tri_group"] = np.concatenate([mesh["tri_group"], *groups])
        mesh["tet"] = np.concatenate([mesh["tet"], *tets])
        mesh["tet_group"] = np.r_[mesh["tet_group"], np.tile(mesh["tet_group"][owners], 3 * length)]
        for i, (face, k) in enumerate(zip(base, owners)):
            key = tuple(face)
            if key in seams:
                raise ValueError("VirtualWaveguide apertures overlap")
            seams[key] = (k, start + i)
        guides[number] = Guide(
            np.arange(start, len(mesh["tet"])), (owners, faces, triangles), spacing, length, pml, clearance
        )
