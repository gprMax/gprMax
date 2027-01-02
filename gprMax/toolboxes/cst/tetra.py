"""CST tetrahedral Mesh View and M3T fields from a standalone DGTD solution."""

import struct
from itertools import combinations
from xml.etree import ElementTree as xml

import numpy as np

from gprMax.dgtd import MAX_FIELD_ORDER
from gprMax.dgtd.reference import ReferenceTet

from .native import (
    element,
    field_metadata,
    frequency_index,
    numbers,
    tree_item,
    volume_vector,
    write_xml,
)


def _surfaces(project, vertices, cells, volumes, sheets=None):
    """Assign oriented exterior and material interface facets to the original bodies."""
    # Positive orientation. Keep just one copy of each material interface.
    faces = cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, first, owner, count = np.unique(
        np.sort(faces, axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    last = np.zeros(len(first), int)
    np.maximum.at(last, owner.ravel(), np.arange(len(faces)))
    selected = first[(count == 1) | (volumes[first // 4] != volumes[last // 4])]
    adjacent = volumes[selected // 4]
    faces = faces[selected]
    if sheets is not None and len(sheets):
        # Sheet triangles can have the same dielectric on both sides.
        faces = np.vstack([faces, sheets])
        adjacent = np.r_[adjacent, np.zeros(len(sheets), dtype=int)]
        _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces, adjacent = faces[unique], adjacent[unique]
    xyz = vertices[faces]
    centres = xyz.mean(axis=1)
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    ids = np.zeros(len(faces), int)
    reverse = np.zeros(len(faces), bool)
    indices = {name: i for i, name in enumerate(project.solids)}
    for box in project.ordered_solids():
        i = indices[box.name]
        inside = (
            (centres >= np.array(box.lo) - 1e-10) & (centres <= np.array(box.hi) + 1e-10)
        ).all(1)
        if box.geometry:
            indices_in_box = np.flatnonzero(inside)
            if len(indices_in_box):
                vertices_in_box, inverse = np.unique(faces[inside], return_inverse=True)
                on = box.geometry.contains(vertices[vertices_in_box], surface=True, tolerance=1e-9)
                match = indices_in_box[on[inverse.reshape(-1, 3)].all(axis=1)]
                ids[match] = 6 * i + 1
                uid = 6 * len(project.solids) + i + 2
                reverse[match] = adjacent[match] != uid
            continue
        if box.kind != "brick":
            radial = xyz - box.centre
            if box.axis is not None:
                radial[:, :, box.axis] = 0
            radii = np.linalg.norm(radial, axis=2)
            for r, sign in ((box.radius, 1), (box.inner_radius, -1)):
                if r:
                    match = inside & (abs(radii - r) < 1e-9).all(axis=1)
                    ids[match] = 6 * i + 1 + (0 if box.axis != 0 else 2)
                    reverse[match] = sign * (normals[match] * radial[match].mean(axis=1)).sum(axis=1) < 0
            if box.axis is not None:
                inside &= ((radii <= box.radius + 1e-9) & (radii >= box.inner_radius - 1e-9)).all(axis=1)
        for j in range(3):
            if box.kind != "brick" and box.axis != j:
                continue
            for side, bound in enumerate((box.lo[j], box.hi[j])):
                match = inside & (np.abs(xyz[:, :, j] - bound) < 1e-10).all(1)
                ids[match] = 6 * i + 2 * j + 1 + side
                reverse[match] = normals[match, j] * (2 * side - 1) < 0
    faces[reverse] = faces[reverse, ::-1]
    return faces, ids


def _slim(path, vertices, faces, groups, cells, volumes):
    """The SLIM node, triangle and tetrahedron records use zero-based connectivity."""
    header = (
        "SLIM\nformat binary_little_endian 1.4:0 \n"
        f"element node {len(vertices)}\n"
        "property float64 x\nproperty float64 y\nproperty float64 z\nproperty int32 uid\n"
        "element edge 0\n"
        "property uint32 node_index0\nproperty uint32 node_index1\nproperty int32 uid\n"
        f"element triangle {len(faces)}\n"
        "property uint32 node_index0\nproperty uint32 node_index1\n"
        "property uint32 node_index2\nproperty int32 uid\n"
        f"element tetrahedron {len(cells)}\n"
        "property uint32 node_index0\nproperty uint32 node_index1\n"
        "property uint32 node_index2\nproperty uint32 node_index3\nproperty int32 uid\nend\n"
    )
    nodes = np.zeros(len(vertices), dtype=[("xyz", "<f8", 3), ("uid", "<i4")])
    nodes["xyz"] = vertices
    with path.open("wb") as out:
        out.write(header.encode("ascii"))
        out.write(nodes.tobytes())
        out.write(np.column_stack((faces, groups)).astype("<i4").tobytes())
        out.write(np.column_stack((cells, volumes)).astype("<i4").tobytes())


def _mesh_info(path, face_count, cell_count):
    """Map geometric entity IDs to physical objects for CST's Mesh View.

    Index 0 is reserved for unassigned geometry. There are no source objects
    in this display mesh. The port modes have separate aperture meshes.
    """
    lines = []

    def section(name, *rows):
        lines.extend(("// " + name, "// " + "^" * len(name), *rows, ""))

    section(
        "CST Tetrahedral High Frequency slim mesh related information, Version no.:",
        "1.3",
    )
    section('Geometric coord "zero" tolerance threshold:', "1e-05")
    section(
        "Model entity count: Vertices, Edges, Faces, Cells:",
        f"0 0 {face_count} {cell_count}",
    )
    section(
        "Physical Object counts (#Obj3D,#Obj2D,#Obj1D,#Obj0D):",
        f"{cell_count + 1} {face_count + 1} 1 1",
    )
    section("Number of Ports (Ports are a subset of Object2D list):", "0")
    section(
        "Object3D GroupID, #UIDs  <immediately followed by> list of UIDs:",
        "0 0",
        *(f"{i} 1\n{face_count + i}" for i in range(1, cell_count + 1)),
    )
    section(
        "Object2D GroupID, UID(s):",
        "0 0",
        *(f"{i} {i}" for i in range(1, face_count + 1)),
    )
    section("Object1D GroupID, #UIDs  <immediately followed by> list of UIDs:", "0 0")
    section("Object0D, UID:", "0 0")
    path.write_text("\n".join(lines), encoding="ascii", newline="\n")


def _background(gex, uid):
    """CST skips field samples on tets without a visible volume in model.gex."""
    shapes = gex.find("Components")
    materials = gex.find("Materials")
    if not any(material.get("name") == "Vacuum" for material in materials):
        vacuum = element(materials, "Material", name="Vacuum", priority=1)
        element(vacuum, "Drawstyle", color="0 1 1", transparency=1, linestrength=1)
    shape = element(
        shapes,
        "Shape",
        name=r"Components\gprMax:background",
        id=len(shapes) + 1,
        visible=1,
        material="Vacuum",
        line_material="",
    )
    element(shape, "MeshGroup0D", list="")
    element(shape, "MeshGroup1D", list="")
    faces = element(shape, "MeshGroup2D")
    for group in ("Pos", "Neg", "DS"):
        element(faces, group, list="")
    element(shape, "MeshGroup3D", list=uid)


def write_tetrahedra(directory, project, dgtd):
    """Retain the mesh of the simulation domain. Exclude auxiliary port guides."""
    n = int(dgtd.attrs["physical_tetrahedra"])
    if dgtd.attrs["geometry_order"] != 1:
        raise ValueError("CST export requires linear tetrahedral geometry")
    indices, cells = np.unique(dgtd["tet"][:n], return_inverse=True)
    vertices = dgtd["vertices"][:][indices]
    cells = cells.reshape(n, 4)
    xyz = vertices[cells]
    flip = np.linalg.det(xyz[:, 1:] - xyz[:, :1]) < 0
    cells[flip] = cells[flip][:, [1, 0, 2, 3]]
    scale = project.length_scale
    centre = xyz.mean(axis=1)
    names = dgtd["tet_names"].asstr()[:][dgtd["tet_group"][:n]]
    background = 6 * len(project.solids) + 1
    volumes = np.full(n, background)
    gex = xml.parse(directory / "model.gex").getroot()
    shapes = gex.find("Components")
    from gprMax.dgtd.bulk import axis_ids
    from .materials import material_assignments

    assignments = material_assignments(project)
    groups = {name: i for i, name in enumerate(project.solids)}
    for box in project.ordered_solids():
        if box.dimension < 3:
            continue
        i = groups[box.name]
        material = assignments.get(box.material, {})
        label = material.get("material_id", "free_space" if box.material.lower() == "vacuum" else box.material)
        if "material_ids" in material:
            label = axis_ids(material["material_ids"])
        match = (names == label) & (centre >= box.lo).all(1) & (centre <= box.hi).all(1)
        if box.geometry and match.any():
            match[match] = box.geometry.contains(centre[match])
        elif box.kind in ("cylinder", "sphere"):
            delta = centre - box.centre
            if box.axis is not None:
                delta[:, box.axis] = 0
            r = np.linalg.norm(delta, axis=1)
            match &= (r <= box.radius) & (r >= box.inner_radius)
        volumes[match] = background + i + 1
    for i, shape in enumerate(shapes, 1):
        uid = background + i
        if np.any(volumes == uid):
            shape.find("MeshGroup3D").set("list", str(uid))
    if np.any(volumes == background):
        _background(gex, background)
    sheets = None
    if "tri" in dgtd and any(s.dimension == 2 or s.hybrid for s in project.solids.values()):
        tris = dgtd["tri"][:]
        valid = np.isin(tris, indices).all(axis=1)
        sheets = np.searchsorted(indices, tris[valid])
    faces, groups = _surfaces(project, vertices, cells, volumes, sheets)
    _slim(directory / "3d.slim", vertices / scale, faces, groups, cells, volumes)
    _mesh_info(directory / "meshrelated.info", 6 * len(project.solids), 1 + len(project.solids))
    gex.find("GeometryFile").set("filename", "3d.slim")
    gex.find("MeshType").set("type", "TETRAHEDRAL")
    lo, hi = vertices.min(axis=0) / scale, vertices.max(axis=0) / scale
    for i, a in enumerate("xyz"):
        if project.symmetry[a] != "none":
            element(gex.find("Symmetries"), "Symmetry" + a.upper(), distance=lo[i])
            lo[i] = 2 * lo[i] - hi[i]
    bounds = dict(min=numbers(lo), max=numbers(hi))
    gex.find("SimulationDomain").attrib.update(bounds)
    write_xml(directory / "model.gex", gex)
    mesh_settings = (
        "Solver type\nFrequency domain solver\nMesh type\nTetrahedral\n"
        "IsIgnoreLossyMetals\n0\nIsIgnoreLossyDielectrics\n0\n"
        "IsIgnoreLossyMetalsForWires\n0\nIsThinWireModel\n0\nIsZeroWireRadius\n0\n"
    )
    (directory / "Model.mss").write_text(mesh_settings, encoding="ascii", newline="\r\n")
    return bounds, flip


def _parity(project, field, rex, bounds):
    parity = np.zeros((3, 3), dtype=int)
    sym = element(rex, "Symmetries")
    mid = (np.fromstring(bounds["min"], sep=" ") + np.fromstring(bounds["max"], sep=" ")) / 2
    for j, a in enumerate("xyz"):
        law = project.symmetry[a]
        if law == "none":
            continue
        parity[j] = 1 if (law == "magnetic") == (field == "E") else -1
        parity[j, j] *= -1
        element(
            sym,
            "Symmetry" + a.upper(),
            type=" ".join("mirror" if x == 1 else "inverted" for x in parity[j]),
            offset=numbers(mid[j] * np.eye(3)[j]),
        )
    return parity


def _sample_matrix(nodes):
    """Ten CST samples per linear tetrahedron, corners then lexicographic edges."""
    ref = next(
        (
            ReferenceTet(k)
            for k in range(1, MAX_FIELD_ORDER + 1)
            if (k + 1) * (k + 2) * (k + 3) == 6 * len(nodes)
        ),
        None,
    )
    if ref is None or not np.allclose(ref.nodes, nodes):
        raise ValueError("Unexpected DGTD tetrahedron sampling basis")
    corners = np.eye(4)
    samples = np.vstack(
        (corners, [(corners[i] + corners[j]) / 2 for i, j in combinations(range(4), 2)])
    )
    return ref.basis(samples), ref.basis(samples[:, [1, 0, 2, 3]])


def write_fields(directory, project, volume, geometry, excitation):
    """Write element-local vector samples. Do not merge tangential DG traces."""
    bounds, flip = geometry
    n = len(flip)
    mesh = volume["tetrahedra"]
    ids = mesh["element_id"][:]
    basis, reversed_basis = _sample_matrix(mesh["barycentric"][:])
    entries = []
    for field in "EH":
        for hz in project.frequencies(field.lower() + "field"):
            index = frequency_index(volume["frequency"][:], hz)
            data = volume_vector(mesh, field, index)
            if not np.isfinite(data).all():
                raise ValueError("Nonfinite DGTD tetrahedral spectrum")
            values = np.zeros((n, 10, 3), complex)
            values[ids] = basis @ data
            turned = flip[ids]
            values[ids[turned]] = reversed_basis @ data[turned]
            f = hz / project.frequency_scale
            title = f"{field.lower()}-field (f={f:.13g})"
            name = f"{title}_{excitation}.m3t"
            label = f"{title} [{excitation}]"
            rex, groups = field_metadata(label, field, f, bounds)
            parity = _parity(project, field, rex, bounds)
            header = bytearray(247)
            struct.pack_into(
                "<4iH14id",
                header,
                0,
                20111107,
                -1,
                int(field == "H"),
                1,
                1,
                102,
                2,
                n,
                3,
                10,
                *parity.ravel(),
                hz,
            )
            struct.pack_into("<i", header, 154, 1)
            struct.pack_into("<i", header, 171, -1)
            with (directory / name).open("wb") as out:
                out.write(header)
                for part in (values.real, values.imag):
                    out.write(part.astype("<f4").tobytes())
            frame = element(groups, "Frame", index=0)
            element(frame, "FieldResultFile", filename=name, type="m3t")
            write_xml(directory / (name + ".rex"), rex)
            entries.append(
                tree_item(
                    field + "FIELD3D_TET",
                    rf"2D/3D Results\{field}-Field\{label}",
                    name,
                    name + ".rex",
                )
            )
    return entries
