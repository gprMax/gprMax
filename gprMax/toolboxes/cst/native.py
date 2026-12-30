"""CST 2025 result metadata, Cartesian display grid and geometry overlay.

Coordinates in the binary mesh are metres. The geometry overlay, REX plot
settings and GEX mesh planes use project length units. All files are made
from the evaluated model and the DGTD output in a fresh result directory.
"""

import struct
from itertools import product
from xml.etree import ElementTree as xml

import numpy as np


def numbers(values):
    return " ".join(f"{x:.16g}" for x in values)


def element(parent, tag, **attrs):
    return xml.SubElement(parent, tag, {key: str(value) for key, value in attrs.items()})


def write_xml(path, root):
    xml.indent(root)
    xml.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)


def tree_item(kind, path, *files):
    """One native result with its dependencies in Model.res."""
    for value in (path, *files):
        if any(c in value for c in "\r\n\0"):
            raise ValueError("Invalid character in a CST result name")
    return [
        f"type=s:{kind}",
        "problemclass=s::8:1000",
        "visibility=s:visible",
        "creation=s:external",
        "lifetime=s:rebuild",
        "result=s:1",
        f"treepath=s:{path}",
        *(f"files=s:{f}" for f in files),
        "",
    ]


def _database(values):
    # Only the viewer's Cartesian result type selectors belong here. A solved
    # project's Model.db also contains unrelated run and machine settings.
    data = bytearray(struct.pack("<II", 20050606, len(values)))
    for key, value in values.items():
        name = key.encode("ascii") + b"\0"
        nested = isinstance(value, dict)
        data += struct.pack("<I", len(name)) + name
        data += struct.pack("<iii", 1 if nested else 3, 15, -1)
        data += _database(value) if nested else struct.pack("<ii", 0, value)
    return data


def write_mesh(path, axes, port_axis=None):
    header = struct.pack("<8i", 20080423, 0 if port_axis is None else 2, *map(len, axes), 0, 0, 0)
    path.write_bytes(header + np.concatenate(axes).astype("<f8").tobytes())


def write_slim(path, vertices, triangles, groups):
    """A linear triangle mesh with one material face identifier per triangle."""
    header = (
        "SLIM\nformat binary_little_endian 1.4:0 \n"
        f"element node {len(vertices)}\n"
        "property float64 x\nproperty float64 y\nproperty float64 z\nproperty int32 uid\n"
        f"element triangle {len(triangles)}\n"
        "property uint32 node_index0\nproperty uint32 node_index1\n"
        "property uint32 node_index2\nproperty int32 uid\nend\n"
    )
    nodes = np.zeros(len(vertices), dtype=[("xyz", "<f8", 3), ("uid", "<i4")])
    nodes["xyz"] = vertices
    cells = np.column_stack((triangles, groups)).astype("<i4")
    path.write_bytes(header.encode("ascii") + nodes.tobytes() + cells.tobytes())


def geometry(directory, project, axes):
    """Build the same physical boxes as the input, including the unsolved half."""
    scale = project.length_scale
    gex = xml.Element("MetaGeometryFile", version="20200202", creator="gprMax")
    components = element(gex, "Components")
    points, faces, ids = [], [], []
    for i, box in enumerate(project.solids.values(), 1):
        shape = element(
            components,
            "Shape",
            name="Components\\" + box.name,
            id=i,
            visible=1,
            material=box.material,
            line_material="",
        )
        element(shape, "MeshGroup0D", list="")
        element(shape, "MeshGroup1D", list="")
        surfaces = element(shape, "MeshGroup2D")
        groups = np.arange(6 * (i - 1) + 1, 6 * i + 1)
        element(surfaces, "Pos", list=numbers(groups))
        element(surfaces, "Neg", list="")
        element(surfaces, "DS", list="")
        element(shape, "MeshGroup3D", list="")
        first = len(points)
        points.extend(product(*zip(box.lo, box.hi)))
        for uid, (a, b, c, d) in zip(
            groups,
            (
                (0, 1, 3, 2),
                (4, 6, 7, 5),
                (0, 4, 5, 1),
                (2, 3, 7, 6),
                (0, 2, 6, 4),
                (1, 5, 7, 3),
            ),
        ):
            faces.extend(np.array([[a, b, c], [a, c, d]]) + first)
            ids.extend([uid, uid])
    write_slim(directory / "3d.slm", np.asarray(points) / scale, faces, ids)
    materials = element(gex, "Materials")
    for i, name in enumerate(dict.fromkeys(b.material for b in project.solids.values()), 1):
        material = element(materials, "Material", name=name, priority=i)
        colour = "0.8 0.8 0.8" if name.lower() == "pec" else "1 0.5 0"
        element(material, "Drawstyle", color=colour, transparency=0, linestrength=1)
    element(gex, "Groups")
    bounds = dict(min=numbers(a[0] / scale for a in axes), max=numbers(a[-1] / scale for a in axes))
    element(gex, "SimulationDomain", **bounds)
    element(gex, "MeshType", type="HEX")
    grid = element(gex, "HexMesh")
    element(grid, "Dimensions", **{"n" + k: len(v) for k, v in zip("xyz", axes)})
    for a, v in zip("XYZ", axes):
        element(grid, "MeshPlanes" + a, values=numbers(v / scale))
    for a, v in zip("XYZ", axes):
        element(grid, "SnappingPlanes" + a, values=f"0 {len(v)-1}")
    element(gex, "Symmetries")
    element(gex, "UnitCell")
    element(
        gex,
        "GeometryFile",
        filename="3d.slm",
        type="slim",
        scale_factor_to_meter=scale,
        subdomain_id="",
    )
    write_xml(directory / "model.gex", gex)
    return bounds


def write_metadata(directory, project, axes):
    if project.solver == "HF Frequency Domain":
        flags = dict(AllRunSolverTypes=262181, CalculationType=102, DefaultMeshType=2)
    else:
        flags = dict(AllRunSolverTypes=262177, CalculationType=100, DefaultMeshType=0)
    (directory / "Model.db").write_bytes(_database({"objdata": {"GlobalParameter": flags}}))
    write_mesh(directory / "Model.msh", axes)
    # No split edges or grid adapters on the rectangular postprocessing grid.
    spi = b"Version 5\n" + b"".join(
        key + b":\n" + bytes(12) for key in (b"nSplitB", b"nAdapterB", b"nSplitE", b"nAdapter")
    )
    (directory / "Model.spi").write_bytes(
        spi + b"NDiv:\n" + bytes(4) + b"SplitB:\nAdapterB:\nSplitE:\nGrad:\nAdapterE:\nDiv:\n"
    )
    return geometry(directory, project, axes)


def field_metadata(label, field, frequency, bounds, frames=1, plane=None):
    """Create the viewer metadata shared by phase-resolved modes and volume fields."""
    mode = plane is not None
    root = xml.Element("MetaResultFile", version="20211011", creator="gprMax DGTD")
    element(root, "MetaGeometryFile", filename="" if mode else "model.gex", lod=1)
    unit = "V" if field == "E" else "A"
    units = f"&U:{unit}^1.:m^-1" if mode else f"&U:{unit}^1.:s^1.:m^-1"
    element(
        root,
        "SimulationProperties",
        fieldname=label,
        frequency=frequency,
        encoded_unit=units,
        fieldtype=field + "-Field",
        fieldscaling="PEAK",
        dB_Amplitude=20,
    )
    element(root, "ResultDataType", vector=1, complex=1, timedomain=0, frequencymap=int(mode))
    element(root, "SimulationDomain", **bounds)
    plot = element(
        root,
        "PlotSettings",
        Plot=1 if mode else 4,
        ignore_symmetry=0,
        deformation=0,
        enforce_culling=0,
        integer_values=0,
        combine="CombineNone",
        default_arrow_type="ARROWS",
        default_scaling="NONE",
    )
    if mode:
        element(plot, "Plane", normal=numbers(plane[0]), distance=plane[1])
    element(root, "Source", type="SOLVER")
    element(element(root, "SpecialMaterials"), "Background", type="NORMAL")
    for name in (
        "SupplementalMesh",
        "AuxGeometryFile",
        "AuxResultFile",
        "FieldFreeNodes",
        "SurfaceFieldCoefficients",
        "UnitCell",
        "SubVolume",
        "Units",
        "ProjectUnits",
        "TimeSampling",
        "LocalAxes",
        "MeshViewSettings",
    ):
        element(root, name)
    if mode:
        element(root, "WaveguidePort")
    groups = element(
        root,
        "ResultGroups",
        num_steps=frames,
        transformation="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1",
        process_mesh_group=0,
    )
    element(groups, "SharedDataWith")
    return root, groups


def volume_vector(group, field, index):
    """Read one frequency from the Cartesian or element-local DGTD components."""
    return np.stack([group[field + axis][index] for axis in "xyz"], axis=-1)


def write_volume(directory, project, volume, bounds, excitation, mesh):
    """Write a complex, node-centred CST Result3D object for each requested field."""
    axes = [volume[a][:] for a in "xyz"]
    entries = []
    for field in "EH":
        for hz in project.frequencies(field.lower() + "field"):
            index = frequency_index(volume["frequency"][:], hz)
            data = volume_vector(volume, field, index)
            data[~volume["valid"][:]] = 0
            # The native viewer mirrors CST symmetry planes. Extra cells
            # outside the requested DFT region carry no measured field.
            offsets = [int(np.searchsorted(m, a[0])) for a, m in zip(axes, mesh)]
            padding = [(k, len(m) - len(a) - k) for k, a, m in zip(offsets, axes, mesh)]
            data = np.pad(data, padding + [(0, 0)])
            if not np.isfinite(data).all():
                raise ValueError("Invalid near-field samples")
            f = hz / project.frequency_scale
            label = f"{field.lower()}-field (f={f:.13g})"
            filename = f"{label}_{excitation}"
            label += f" [{excitation}]"
            # Result3D.Initialize with complex vectors saves six flat component
            # arrays in ReXYZ, ImXYZ order. x varies fastest in each array.
            n = data.size // 3
            header = bytearray(608)
            struct.pack_into("<7i", header, 0, -100, -1, n, n, n, int(field == "H"), 1)
            struct.pack_into("<d", header, 208, hz)
            with (directory / (filename + ".m3d")).open("wb") as stream:
                stream.write(header)
                for component in (data.real, data.imag):
                    stream.write(component.transpose(3, 2, 1, 0).astype("<f4").tobytes())
            rex, groups = field_metadata(label, field, f, bounds)
            frame = element(groups, "Frame", index=0)
            element(frame, "FieldResultFile", filename=filename + ".m3d", type="m3d")
            write_xml(directory / (filename + "_m3d.rex"), rex)
            entries.append(
                tree_item(
                    field + "FIELD3D",
                    rf"2D/3D Results\{field}-Field\{label}",
                    filename + ".m3d",
                    filename + "_m3d.rex",
                )
            )
    return entries


def frequency_index(frequencies, hz):
    matches = np.flatnonzero(np.isclose(frequencies, hz, rtol=1e-13, atol=0))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one DGTD field at {hz:g} Hz")
    return matches[0]
