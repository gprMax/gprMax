"""BRep and triangulated geometry exchange for standalone CAD."""

from pathlib import Path

import numpy as np

from ..geometry import CADGeometry


def read_brep(path):
    """Read an OpenCASCADE BRep file whose coordinates are in millimetres."""
    from .. import occ

    return CADGeometry.from_shape(occ.load(Path(path).read_bytes()))


def write_brep(body, path):
    """Save exact millimetre geometry, without a tessellation or material data."""
    from .. import occ

    path = Path(path)
    data = occ.dump(body.shape())
    with path.open("xb") as stream:
        stream.write(data)
    return path


def _scale(unit):
    if unit not in {"m", "mm", "um"}:
        raise ValueError("STL coordinates need a unit of m, mm or um")
    return {"m": 1, "mm": 1e-3, "um": 1e-6}[unit]


def write_stl(model, path, *, unit="mm", deflection=None):
    """Write a binary triangle mesh in the specified coordinate unit."""
    bodies = [model] if isinstance(model, CADGeometry) else model.parts.values()
    triangles = []
    for body in bodies:
        if body.dimension < 2:
            continue
        vertices, indices = body.tessellate(deflection=deflection)
        triangles.append(vertices[indices] / _scale(unit))
    if not triangles:
        raise ValueError("STL export needs a solid or sheet")
    points = np.concatenate(triangles)
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if not len(points) or np.any(lengths == 0):
        raise ValueError("Cannot export an empty or degenerate mesh")
    records = np.zeros(len(points), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    records["n"] = normals / lengths[:, None]
    records["v"] = points
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(f"gprMax CAD ({unit})".encode().ljust(80, b" "))
        stream.write(len(points).to_bytes(4, "little"))
        stream.write(records.tobytes())
    return path


def read_stl(path, *, unit="mm"):
    """Sew an STL triangulation into faceted geometry. Use closed, manifold meshes."""
    from OCP.StlAPI import StlAPI_Reader
    from OCP.TopoDS import TopoDS_Shape

    from .. import occ

    shape = TopoDS_Shape()
    if not StlAPI_Reader().Read(shape, str(path)):
        raise ValueError(f"Cannot read STL {path}")
    factor = _scale(unit) * 1000
    if factor != 1:
        shape = occ.transform(shape, np.eye(3) * factor)
    result = occ.sew_faces(list(occ.parts(shape, "Face")))
    return CADGeometry.from_shape(result)
