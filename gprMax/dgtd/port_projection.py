"""Transfer polynomial port traces between matching or independent launch planes."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .coupling import _clip, _quadrature


def _barycentric(points, vertices):
    uv = (points - vertices[0]) @ np.linalg.inv(vertices[1:] - vertices[0])
    return np.column_stack((1 - uv.sum(axis=1), uv))


def _matching(source, target, ref):
    """A virtual extension only permutes triangles and their local vertices."""
    if len(source) != len(target):
        return None
    ids = cKDTree(source.mean(1)).query(target.mean(1))[1]
    if len(np.unique(ids)) != len(ids):
        return None
    d = np.linalg.norm(target[:, :, None] - source[ids, None, :], axis=-1)
    if d.min(axis=2).max() > 1e-10 * np.ptp(source.reshape(-1, 2), axis=0).max():
        return None
    # Reorder target barycentric powers into the local source vertex order.
    perm = d.argmin(axis=1)
    if np.any(np.sort(perm, axis=1) != np.arange(3)):
        return None
    indices = np.empty((len(ids), ref.count), int)
    lookup = {tuple(a): i for i, a in enumerate(ref.powers)}
    for order in np.unique(perm, axis=0):
        indices[np.all(perm == order, axis=1)] = [lookup[tuple(a)] for a in ref.powers[:, order]]
    return lambda field: field[ids[:, None], indices], (np.arange(len(ids)), ids)


def trace_projection(op, source_faces, target_faces, axes):
    """Return the L2 transfer and all positive-area (target,source) intersections."""
    ref = op.ref.triangle
    source = op.vertices[source_faces][:, :, axes]
    target = op.vertices[target_faces][:, :, axes]
    matched = _matching(source, target, ref)
    if matched is not None:
        return matched

    def area(triangles):
        return np.abs(np.linalg.det(triangles[:, 1:] - triangles[:, :1])).sum() / 2

    if not np.isclose(area(source), area(target), rtol=1e-8, atol=0):
        raise ValueError("Port launch and reference planes must have the same cross section")

    # Integrate the cross-mass matrix over a common refinement. A target
    # triangle can straddle several discontinuous source traces.
    centres = source.mean(axis=1)
    tree = cKDTree(centres)
    radius = np.linalg.norm(source - centres[:, None], axis=2).max()
    quad, weight = _quadrature(2 * ref.order)
    inv_mass = np.linalg.inv(ref.mass)
    blocks, rows, cols = [], [], []
    for i, vertices in enumerate(target):
        centre = vertices.mean(axis=0)
        candidates = tree.query_ball_point(centre, radius + np.linalg.norm(vertices - centre, axis=1).max())
        coverage = 0.0
        for j in candidates:
            polygon = _barycentric(source[j], vertices)
            for axis in range(3):
                polygon = _clip(polygon, axis, 0.0, 1)
            block = np.zeros_like(ref.mass)
            area = 0.0
            for k in range(1, len(polygon) - 1):
                tri = np.array([polygon[0], polygon[k], polygon[k + 1]])
                jac = abs(np.linalg.det(tri))
                if jac < 1e-14:
                    continue
                bary = quad @ tri
                other = _barycentric(bary @ vertices, source[j])
                block += (ref.basis(bary).T * weight) @ ref.basis(other) * jac
                area += jac
            if area:
                coverage += area
                blocks.append(inv_mass @ block)
                rows.append(i)
                cols.append(j)
        if abs(coverage - 1) > 1e-8:
            raise ValueError("Port launch and reference planes must have the same cross section")
    rows, cols = np.asarray(rows), np.asarray(cols)
    local = np.arange(ref.count)
    i, j = np.broadcast_arrays(
        rows[:, None, None] * ref.count + local[None, :, None],
        cols[:, None, None] * ref.count + local[None, None, :],
    )
    projection = coo_matrix(
        (np.ravel(blocks), (i.ravel(), j.ravel())), shape=(len(target) * ref.count, len(source) * ref.count)
    ).tocsr()

    def evaluate(field):
        return (projection @ field.reshape(-1, field.shape[-1])).reshape(len(target), ref.count, -1)

    return evaluate, (rows, cols)
