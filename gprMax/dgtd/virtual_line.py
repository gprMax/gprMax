"""Auxiliary triangular guide strips attached to a planar DGTD line port."""

from dataclasses import dataclass

import numpy as np

from .traces2d import port_line
from .virtual_guide import configurations


@dataclass
class LineGuide:
    elements: np.ndarray
    spacing: float
    length: int
    pml: int
    clearance: int
    axis: int
    sign: int
    origin: float
    rims: tuple[str, str]


def line_guides(objects, mode):
    """Resolve the reference cuts before building or reusing the mesh."""
    ports = {o.kwargs["port"]: o for o in objects if type(o).__name__ == "EigenmodePort"}
    result = {}
    for number, (options, length, pml, clearance) in configurations(objects).items():
        if options.get("open_aperture") or "launch_offset" in options:
            raise ValueError(
                "A virtual line guide requires a closed port and sets its launch offset"
            )
        a, b, sign = port_line(ports[number], mode)
        result[number] = tuple(a), tuple(b), sign, length, pml, clearance
    return result


def _reference(mesh, lower, upper, sign, physical):
    """Find and order all geometry nodes of each device-side aperture edge."""
    a, b = np.array(lower), np.array(upper)
    axis = np.flatnonzero(a == b)[0]
    t = 1 - axis
    tol = 1e-9 * (b[t] - a[t])
    xy = mesh.points[mesh.tri[:physical]]
    on = ((xy >= a - tol) & (xy <= b + tol)).all(axis=2)
    owners, faces = np.nonzero(
        (on.sum(axis=1)[:, None] == 2) & ~on & (sign * (xy[..., axis] - a[axis]) > tol)
    )
    if not len(owners):
        raise ValueError("VirtualWaveguide requires a conformal device-side port edge")
    nodes = mesh.tri_nodes[owners][mesh.bary.T[faces] < 1e-10].reshape(len(owners), -1)
    points = mesh.points[nodes]
    if not np.allclose(points[..., axis], a[axis], rtol=0, atol=tol):
        raise ValueError("A virtual port needs a straight line aperture")
    nodes = np.take_along_axis(nodes, points[..., t].argsort(axis=1), axis=1)
    order = mesh.points[nodes[:, 0], t].argsort()
    nodes, owners = nodes[order], owners[order]
    if (
        np.any(nodes[1:, 0] != nodes[:-1, -1])
        or abs(mesh.points[nodes[0, 0], t] - a[t]) > tol
        or abs(mesh.points[nodes[-1, -1], t] - b[t]) > tol
    ):
        raise ValueError("A virtual line aperture must have a complete, conformal partition")
    rims = []
    for end in (nodes[0, 0], nodes[-1, -1]):
        # Ignore the wall being replaced, and any wall on the disconnected rear side.
        side = (mesh.edge == end).any(axis=1)
        forward = sign * (mesh.points[mesh.edge, axis] - a[axis])
        tags = set(mesh.edge_group[side & (forward.max(axis=1) > tol)])
        if len(tags) != 1 or "yee" in tags:
            raise ValueError("A virtual line guide needs a unique physical wall at each rim")
        rims.append(tags.pop())
    return axis, owners, nodes, tuple(rims)


def attach_virtual_lines(mesh):
    """Repeat each mapped edge through a split strip, reusing all Q1–Q3 nodes.

    Only the seam shares vertex IDs with physical cells. Auxiliary coordinates
    can overlap physical coordinates or those of a different guide.
    """
    physical = mesh.physical_count
    q = mesh.geometry_order
    w = mesh.spec.mode.invariant_axis
    uv = [(w + 1) % 3, (w + 2) % 3]
    for number, (a, b, sign, length, pml, clearance) in mesh.spec.virtual_lines.items():
        axis, owners, nodes, rims = _reference(mesh, a, b, sign, physical)
        spacing = float(np.median(np.ptp(mesh.points[nodes, 1 - axis], axis=1)))
        # Integer lattice of the geometry nodes. All fractional layers use
        # the same nonuniform transverse map as the physical reference.
        base = np.r_[nodes[:, :-1].ravel(), nodes[-1, -1]]
        layers = q * length
        ids = len(mesh.vertices) + np.arange(layers * len(base)).reshape(layers, -1)
        ids = np.vstack((base, ids))
        added = np.tile(mesh.vertices[base], (layers, 1, 1))
        added[..., uv[axis]] -= sign * (spacing / q) * np.arange(1, layers + 1)[:, None]
        mesh.vertices = np.vstack((mesh.vertices, added.reshape(-1, 3)))
        mesh.points = np.ascontiguousarray(mesh.vertices[:, uv])

        # First triangle touches the device, second touches the far end.
        # Flip the split if necessary to give both triangles positive area.
        corners = np.array([[[0, 0], [0, 1], [1, 1]], [[0, 0], [1, 1], [1, 0]]])
        if sign * (1 - 2 * axis) < 0:
            corners = corners[:, [0, 2, 1]]
        offsets = np.rint(q * (mesh.bary @ corners)).astype(int)
        h, j = np.indices((length, len(nodes)))
        origin = q * np.stack((h, j), axis=-1)
        index = origin[:, :, None, None] + offsets
        tri = ids[index[..., 0], index[..., 1]].reshape(-1, len(mesh.bary))
        start = len(mesh.tri)
        for i, edge in enumerate(nodes[:, [0, -1]]):
            key = tuple(sorted(edge))
            if key in mesh.virtual_seams:
                raise ValueError("VirtualWaveguide apertures overlap")
            mesh.virtual_seams[key] = (owners[i], start + 2 * i)
        mesh.tri_nodes = np.vstack((mesh.tri_nodes, tri))
        copied = np.tile(np.repeat(owners, 2), length)
        mesh.tri_group = np.r_[mesh.tri_group, mesh.tri_group[copied]]
        if mesh.physical_groups is not None:
            mesh.physical_groups = np.r_[mesh.physical_groups, mesh.physical_groups[copied]]

        local = np.r_[0, q, 1:q]
        edge_index = q * np.arange(length)[:, None] + local
        cap = q * np.arange(len(nodes))[:, None] + local
        mesh.edge_nodes = np.vstack(
            (mesh.edge_nodes, ids[edge_index, 0], ids[edge_index, -1], ids[-1, cap])
        )
        labels = [rims[0]] * length + [rims[1]] * length + ["pec"] * len(nodes)
        mesh.edge_group = np.concatenate((mesh.edge_group, labels))
        mesh.virtual_guides[number] = LineGuide(
            np.arange(start, len(mesh.tri)),
            spacing,
            length,
            pml,
            clearance,
            axis,
            sign,
            a[axis],
            rims,
        )
