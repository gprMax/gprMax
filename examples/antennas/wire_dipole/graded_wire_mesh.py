"""An independent radial mesh for the wire-dipole cases, in mm."""

import numpy as np
from scipy.spatial import Delaunay


def wire_mesh(pattern=False):
    """Fit twelve flat facets around the wire and grade the surrounding vacuum."""
    # Three chords per quadrant. In the larger domain, the Huygens box
    # reaches 22 mm from the wire and the PML starts at 30 mm.
    centre = 40 if pattern else 25
    offset = 10 if pattern else 0
    angle = np.linspace(0, np.pi / 2, 4)
    points = [[0.0, 0.0]]
    for radius in (0.23, 0.47, 1.0, 2.15, 4.7, 9.0):
        points.extend(zip(radius * np.cos(angle), radius * np.sin(angle)))
    squares = (15, 22, 26, 30, 35, 40) if pattern else (15, 20, 25)
    for side in squares:
        axis = np.linspace(0, side, round(side / 7) + 1)
        points.extend((side, x) for x in axis)
        points.extend((x, side) for x in axis[:-1])
    xy = np.round(points, 10)
    # A shared vertex order makes neighbouring prisms choose the same face diagonal.
    triangles = np.sort(Delaunay(xy).simplices, axis=1)
    inside = triangles[:, 0] == 0
    if inside.sum() != 3:
        raise ValueError("Expected three triangles in the wire quadrant")

    end = np.array(
        [0, 5, 10, 15, 20, 26, 31, 34, 35, 36, 39]
        if pattern else [0, 5, 10, 16, 21, 24, 25, 26, 29]
    )
    middle = np.r_[np.linspace(29, 96, 10)[1:], 99, 100, 101, 102, np.linspace(105, 171, 10)[:-1]]
    z = np.r_[end, middle + offset, 200 + 2 * offset - end[::-1]]
    xyz = np.array([[x + centre, y + centre, height] for height in z for x, y in xy])
    tetrahedra, materials = [], []
    for layer, (bottom, top) in enumerate(zip(z, z[1:])):
        midpoint = (bottom + top) / 2 - offset
        arm = 25 < midpoint < 100 or 101 < midpoint < 175
        # Excise the conductors. Keep the 1 mm space between the two ends.
        use = ~inside if arm else np.ones(len(triangles), dtype=bool)
        a, b, c = (triangles[use] + layer * len(xy)).T
        d, e, f = a + len(xy), b + len(xy), c + len(xy)
        group = 1 + inside[use] * (100 < midpoint < 101)
        for cell in ((a, b, c, f), (a, b, e, f), (a, d, e, f)):
            tetrahedra.append(np.column_stack(cell))
            materials.append(group)
    tet = np.concatenate(tetrahedra)
    vertices = xyz[tet]
    flip = np.linalg.det(vertices[:, 1:] - vertices[:, :1]) < 0
    tet[flip] = tet[flip][:, [1, 0, 2, 3]]

    # Exterior faces occur once. Only the two symmetry cuts carry PMC labels.
    faces = np.concatenate([np.delete(tet, i, axis=1) for i in range(4)])
    faces, count = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    faces = faces[count == 1]
    pmc = np.any(np.all(xyz[faces, :2] == centre, axis=1), axis=1)
    return xyz, faces, 3 + pmc, tet, np.concatenate(materials)


def write_wire_mesh(path, pattern=False):
    """Write a Gmsh 2.2 mesh with named walls and a vacuum terminal group."""
    xyz, faces, walls, cells, materials = wire_mesh(pattern)
    with path.open("w") as stream:
        stream.write(
            '$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n4\n'
            '3 1 "free_space"\n3 2 "feed_gap"\n2 3 "pec"\n2 4 "pmc"\n'
            '$EndPhysicalNames\n$Nodes\n'
        )
        print(len(xyz), file=stream)
        for index, position in enumerate(xyz, 1):
            print(index, *position, file=stream)
        print("$EndNodes\n$Elements", file=stream)
        print(len(faces) + len(cells), file=stream)
        for index, (face, tag) in enumerate(zip(faces + 1, walls), 1):
            print(index, 2, 2, tag, tag, *face, file=stream)
        for index, (cell, tag) in enumerate(zip(cells + 1, materials), len(faces) + 1):
            print(index, 4, 2, tag, tag, *cell, file=stream)
        print("$EndElements", file=stream)
