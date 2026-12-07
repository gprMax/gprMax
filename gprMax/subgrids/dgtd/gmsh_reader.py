"""Extract labelled affine elements using an isolated Gmsh session."""

import json
import sys
from pathlib import Path

import numpy as np


def _match_rectangular_faces(gmsh, spacing, labels):
    """Impose one segment per Yee edge, followed by transfinite triangles."""
    for _, tag in gmsh.model.getPhysicalGroups(2):
        if gmsh.model.getPhysicalName(2, tag) not in labels:
            continue
        for face in gmsh.model.getEntitiesForPhysicalGroup(2, tag):
            curves = gmsh.model.getBoundary([(2, face)], oriented=False)
            if len(curves) != 4:
                raise ValueError(
                    "match_yee requires four straight CAD edges on each coupling surface"
                )
            for _, curve in curves:
                ends = gmsh.model.getBoundary([(1, curve)], oriented=False)
                if len(ends) != 2 or gmsh.model.getType(1, curve) != "Line":
                    raise ValueError("match_yee requires straight sides")
                a, b = [gmsh.model.getValue(0, point, []) for _, point in ends]
                cells = np.abs(b - a) / spacing
                if np.count_nonzero(cells > 1e-8) != 1 or not np.allclose(
                    cells, np.rint(cells), atol=1e-8, rtol=0
                ):
                    raise ValueError(
                        "DGTD coupling edges must span whole Yee cells along a coordinate axis"
                    )
                gmsh.model.mesh.setTransfiniteCurve(curve, int(round(cells.max())) + 1)
            gmsh.model.mesh.setTransfiniteSurface(face, "AlternateLeft")


def extract(path, spacing=None, labels=(), export=None):
    import gmsh

    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.open(str(path))
        if path.suffix.lower() == ".geo":
            if spacing is not None:
                _match_rectangular_faces(gmsh, np.asarray(spacing), labels)
            gmsh.model.mesh.generate(3)
        node_ids, coordinates, _ = gmsh.model.mesh.getNodes()
        permutation = np.argsort(node_ids)
        ordered_ids = node_ids[permutation]
        result = {"vertices": coordinates.reshape(-1, 3)[permutation]}
        for dim, kind, width, key in ((3, 4, 4, "tet"), (2, 2, 3, "tri")):
            blocks, labels, names = [], [], []
            for _, entity in gmsh.model.getEntities(dim):
                types, _, nodes = gmsh.model.mesh.getElements(dim, entity)
                if not len(types):
                    continue
                groups = gmsh.model.getPhysicalGroupsForEntity(dim, entity)
                if dim == 2 and not len(groups):
                    continue  # Volume connectivity identifies ordinary material interfaces.
                if len(groups) != 1:
                    raise ValueError(
                        f"Gmsh entity ({dim}, {entity}) needs one named physical group"
                    )
                name = gmsh.model.getPhysicalName(dim, groups[0])
                if not name or list(types) != [kind]:
                    raise ValueError(
                        f"DGTD requires named linear tetrahedra and triangles, got {name!r}, {types}"
                    )
                if name not in names:
                    names.append(name)
                block = np.searchsorted(ordered_ids, nodes[0]).reshape(-1, width)
                blocks.append(block)
                labels.append(np.full(len(block), names.index(name), dtype=np.int32))
            if not blocks:
                raise ValueError(f"Gmsh mesh has no named {key} elements")
            result[key] = np.vstack(blocks)
            result[key + "_group"] = np.concatenate(labels)
            result[key + "_names"] = np.array(names)
        result["gmsh_version"] = np.array(gmsh.__version__)
        if export is not None:
            gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
            gmsh.option.setNumber("Mesh.Binary", 1)
            gmsh.write(str(export))
        return result
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    np.savez(sys.argv[2], **extract(Path(sys.argv[1]), **json.loads(sys.argv[3])))
