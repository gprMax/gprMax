"""Extrude a tagged DG aperture into a topologically separate, PML-terminated guide."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations_with_replacement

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
        port = group.create_group(f"matched_guides/port{number}")
        port.attrs.update(
            first_tetrahedron=int(guide.elements[0]),
            tetrahedra=len(guide.elements),
            axial_layers=guide.length,
            pml_layers=guide.pml,
            layer_spacing_m=guide.spacing,
        )


def reject_legacy_guide(obj):
    """Keep the legacy FDTD declaration out of all DGTD input paths."""
    from gprMax.user_objects.cmds_multiuse import VirtualWaveguide

    if not isinstance(obj, VirtualWaveguide):
        return
    raise ValueError(
        "VirtualWaveguide is FDTD-only and will be removed in gprMax 5.0. In DGTD use "
        "EigenmodePort(..., matched=True) or put the guide settings in matched={...}."
    )


def matched_ports(objects):
    """Yield port declarations that own an auxiliary guide."""
    from gprMax.user_objects.cmds_multiuse import EigenmodePort

    ports = set()
    for obj in objects:
        reject_legacy_guide(obj)
        if isinstance(obj, EigenmodePort):
            number = obj.kwargs["port"]
            if number in ports:
                raise ValueError(f"Duplicate DGTD EigenmodePort number {number}")
            ports.add(number)
            if obj.matched:
                yield obj


def configurations(objects):
    guides = {}
    for owner in matched_ports(objects):
        spec = owner.matched
        guides[spec.port] = (owner.kwargs, spec.length_cells, spec.pml_cells, spec.source_clearance_cells)
    return guides


def _aperture(mesh, physical_count, port):
    corners = np.asarray([port["p1"], port["p2"]], dtype=float)
    if corners.shape != (2, 3) or not np.isfinite(corners).all():
        raise ValueError("A matched port requires two finite corners")
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    normals = np.flatnonzero(lo == hi)
    if len(normals) != 1 or port["direction"] not in ("+", "-"):
        raise ValueError("A matched port requires an axis-aligned aperture and signed direction")
    axis = normals[0]
    sign = 1 if port["direction"] == "+" else -1
    tol = np.max(hi - lo) * 1e-8
    tet = mesh["tet"][:physical_count]
    xyz = mesh["vertices"][tet]
    on = ((xyz >= lo - tol) & (xyz <= hi + tol)).all(axis=2)
    owner = np.flatnonzero((on.sum(axis=1) == 3) & ((xyz[:, :, axis] - lo[axis]) * sign > tol).any(axis=1))
    if not len(owner):
        raise ValueError("A matched port needs a conformal port plane on the device side")
    faces = np.argmin(on[owner], axis=1)
    triangles = tet[owner][on[owner]].reshape(-1, 3)
    return owner, faces, triangles, axis, sign, lo, hi, tol


def _extrude_geometry(mesh, owners, faces, ids, layers, offset, lo, hi, tol):
    """Extend the full aperture map through each conformal prism split.

    Project each Lagrange node onto the aperture using the corner columns.
    Oblique edges and internal triangular faces follow the same transverse
    geometry as the aperture, including the nodes along curved conductors.
    """
    from .geometry import geometry_basis

    degree = 3 if "tet20" in mesh else 2
    ref = geometry_basis(degree)
    tet = mesh[f"tet{ref.count}"]
    xyz = mesh["vertices"]
    base = np.unique(tet[owners[:, None], ref.faces[faces]])
    if np.any((xyz[base] < lo - tol) | (xyz[base] > hi + tol)):
        raise ValueError("High-order matched port nodes must lie in the planar aperture")

    # Represent a barycentric node by a sorted tuple of corner IDs with
    # repetitions. For example, (a, a, b) is one third of the way from a to b.
    def keys(points):
        ordered = np.sort(np.ascontiguousarray(points), axis=-1)
        return ordered.view(np.dtype((np.void, degree * ordered.dtype.itemsize)))[..., 0]

    levels = np.vstack((ids, layers))
    column = np.empty(len(xyz), dtype=int)
    height = np.empty(len(xyz), dtype=int)
    column[levels] = ids
    height[levels] = np.arange(len(levels))[:, None]
    positions = np.array(list(combinations_with_replacement(range(4), degree)))
    columns = mesh["tet"][owners[:, None, None], positions[ref.faces[faces]]]
    codes = keys(columns)
    key_map = np.empty(len(xyz), dtype=codes.dtype)
    key_map[tet[owners[:, None], ref.faces[faces]]] = codes
    base = base[np.argsort(key_map[base])]
    lookup = key_map[base]

    # At integer levels reuse corner nodes previously appended by the
    # linear extrusion. Supply all other nodes once per fractional level.
    nodes = np.full((degree * len(layers) + 1, len(base)), -1, dtype=int)
    nodes[0] = base
    nodes[degree::degree, np.searchsorted(lookup, key_map[ids])] = layers
    h, c = np.nonzero(nodes < 0)
    nodes[h, c] = len(xyz) + np.arange(len(h))
    new_xyz = xyz[base[c]] + (h[:, None] / degree) * offset
    mesh["vertices"] = np.concatenate((xyz, new_xyz))
    for key_in, basis in (("tet", ref), ("tri", ref.triangle)):
        key_out = f"{key_in}{basis.count}"
        cells = mesh[key_in][len(mesh[key_out]) :]
        tuples = list(combinations_with_replacement(range(cells.shape[1]), degree))
        corners = cells[:, tuples]
        pos = np.searchsorted(lookup, keys(column[corners]))
        extended = nodes[height[corners].sum(axis=2), pos]
        mesh[key_out] = np.concatenate((mesh[key_out], extended))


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
            raise ValueError("Nonmanifold matched port aperture")
        # A sheet crossing the aperture has a triangle on either side of
        # its trace. Extend it through the launch section just like a rim.
        aperture_edges = set(map(tuple, edges))
        rim_laws = defaultdict(set)
        vertices = mesh["vertices"]
        for triangle, group in zip(original_tri, original_labels):
            xyz = vertices[triangle]
            if np.max(sign * (xyz[:, axis] - lo[axis])) <= tol:
                continue
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edge = tuple(sorted((triangle[a], triangle[b])))
                if edge in aperture_edges and spec.boundaries.get(names[group], names[group]) not in ("interface", "yee"):
                    rim_laws[edge].add(group)
        rim = edges[(counts == 1) | np.array([tuple(edge) in rim_laws for edge in edges])]
        side_labels = []
        for edge in rim:
            labels = rim_laws[tuple(edge)]
            plane = np.arange(3) != axis
            points = vertices[edge][:, plane]
            border = (np.abs(points - lo[plane]) < tol).all(axis=0) | (np.abs(points - hi[plane]) < tol).all(axis=0)
            if len(labels) > 1 or (not labels and not border.any()):
                raise ValueError("Matched port perimeter must follow a conductor wall or an aperture edge")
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
        if "tet10" in mesh or "tet20" in mesh:
            _extrude_geometry(mesh, owners, faces, ids, layers, offset, lo, hi, tol)
        for i, (face, k) in enumerate(zip(base, owners)):
            key = tuple(face)
            if key in seams:
                raise ValueError("Matched port apertures overlap")
            seams[key] = (k, start + i)
        guides[number] = Guide(
            np.arange(start, len(mesh["tet"])), (owners, faces, triangles), spacing, length, pml, clearance
        )
