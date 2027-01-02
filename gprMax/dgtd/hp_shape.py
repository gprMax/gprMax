"""Simplex footprint and shape checks shared by the solver and isolated Gmsh workers."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree


def _cavities(cells, common, dim):
    """Partition a triangulation at faces present in both meshes."""
    adjacent = defaultdict(list)
    for cell in cells:
        for face in combinations(cell, dim):
            adjacent[face].append(cell)
    remaining = set(cells)
    regions = {}
    while remaining:
        region = [remaining.pop()]
        hull = set()
        for cell in region:
            for face in combinations(cell, dim):
                if face in common or len(adjacent[face]) == 1:
                    hull.add(face)
                else:
                    for neighbor in adjacent[face]:
                        if neighbor in remaining:
                            remaining.remove(neighbor)
                            region.append(neighbor)
        regions[frozenset(hull)] = region
    return regions


def replacements(original, generated):
    """Undo flips only in closed cavities with identical exterior faces and nodes.

    Both arrays refer to the same fixed CAD interior vertices. Missing
    faces at the edge of the patch prevent a match with the new mesh.
    """
    old = {tuple(sorted(c)): i for i, c in enumerate(original)}
    new = {tuple(sorted(c)): i for i, c in enumerate(generated)}
    before, after = old.keys() - new.keys(), new.keys() - old.keys()
    if not before or not after:
        return [], []
    dim = original.shape[1] - 1

    def faces(cells):
        return {f for c in cells for f in combinations(c, dim)}

    common = faces(before) & faces(after)
    left = _cavities(before, common, dim)
    right = _cavities(after, common, dim)
    remove, restore = [], []
    for hull in left.keys() & right.keys():
        if {i for c in left[hull] for i in c} != {i for c in right[hull] for i in c}:
            continue
        remove.extend(new[c] for c in right[hull])
        restore.extend(old[c] for c in left[hull])
    return sorted(remove), sorted(restore)


def _restore(mesh, bulk, tag, kind, tags, points, embedded, element_ids, cells):
    """Restore just this CAD entity's reference cavities before elevation."""
    region = bulk.entities == tag
    original = embedded[bulk.connectivity[region[bulk.connectivity].all(1)]]
    if not len(original):
        return 0
    patch = np.flatnonzero(np.isin(cells, embedded[region]).all(1))
    remove, restore = replacements(original, cells[patch])
    if not remove:
        return 0
    new = original[restore]
    # Match the entity orientation even on a reversed planar CAD face.
    x = points[np.vstack((cells[:1], new))]
    sign = np.linalg.det(x[:, 1:] - x[:, :1])
    flip = (sign[1:] * sign[0]) < 0
    new[flip, :2] = new[flip, 1::-1]
    mesh.removeElements(points.shape[1], tag, element_ids[patch[remove]])
    mesh.addElementsByType(tag, kind, [], tags[new].ravel())
    return len(new)


def footprint(corners, active, points, limits, ceiling):
    """Lower the supported degree for every pilot or reference centre enclosed.

    The search ball contains the entire affine simplex. Use barycentric
    coordinates to discard centres outside it, including those across a wall.
    Only centres capable of tightening the current limit need a search.
    """
    low = limits < ceiling[active].max(initial=0)
    if not low.any():
        return
    points, limits = points[low], limits[low]
    tree = cKDTree(points)
    ids = np.flatnonzero(active)
    for start in range(0, len(ids), 1024):
        cells = ids[start : start + 1024]
        x = corners[cells]
        origin = x.mean(axis=1)
        radius = np.linalg.norm(x - origin[:, None], axis=2).max(axis=1)
        hits = tree.query_ball_point(origin, radius * (1 + 1e-10))
        rows = np.repeat(np.arange(len(cells)), [len(row) for row in hits])
        if not len(rows):
            continue
        near = np.concatenate(hits).astype(np.intp, copy=False)
        inverse = np.linalg.inv(x[:, 1:] - x[:, :1])
        bary = np.einsum("ni,nij->nj", points[near] - x[rows, 0], inverse[rows])
        inside = (bary.min(axis=1) >= -1e-10) & (bary.sum(axis=1) <= 1 + 1e-10)
        np.minimum.at(ceiling, cells[rows[inside]], limits[near[inside]])


def _gradients(x):
    """Barycentric gradients, one row per corner. Their norms are inverse altitudes."""
    inverse = np.linalg.inv(x[:, 1:] - x[:, :1]).swapaxes(1, 2)
    return np.concatenate((-inverse.sum(1, keepdims=True), inverse), axis=1)


def _rate(g, weights):
    """Dimensionless step / limit and derivative weights for the active bound."""
    norm = np.linalg.norm(g, axis=2)
    rate = weights[..., 0] * norm.sum(1)
    coeff = np.broadcast_to(weights[..., :1], norm.shape).copy()
    if weights.shape[-1] > 1:
        # The AB3 trace bound weights faces in decreasing order of inverse altitude.
        order = np.argsort(-norm, axis=1)
        trace = np.sum(
            np.take_along_axis(norm, order, axis=1) * weights[..., 1:], axis=1
        )
        selected = np.where((trace > rate)[:, None], weights[..., 1:], coeff)
        np.put_along_axis(coeff, order, selected, axis=1)
        rate = np.maximum(rate, trace)
    return rate, coeff / norm


def _edges(x):
    a, b = np.tril_indices(x.shape[1], -1)
    delta = x[:, a] - x[:, b]
    return a, b, delta, np.linalg.norm(delta, axis=2)


def edge_caps(x, reference, pilot, nominal, interval):
    """Estimate the longest supported edge and the minimum degree needed to resolve it.

    Only the affine mesh is available here. The solver rechecks the actual
    material, polynomial degree, curved geometry and integration schedule.
    """
    centers, limits, lengths = reference
    samples, degrees = pilot
    length = _edges(x)[-1].max(1)
    active = length > nominal * interval
    required = np.full(len(x), nominal, dtype=np.int32)
    if not active.any():
        return None, required
    origin = x[active].mean(1)
    near = (
        cKDTree(centers)
        .query(origin, k=min(8, len(centers)))[1]
        .reshape(len(origin), -1)
    )
    support = cKDTree(samples).query(origin)[1]
    ceiling = np.full(len(x), nominal, dtype=np.int32)
    ceiling[active] = np.minimum(limits[near[:, 0]], degrees[support])
    footprint(x, active, centers, limits, ceiling)
    footprint(x, active, samples, degrees, ceiling)
    caps = np.full(len(x), np.inf)
    budget = np.maximum(interval, lengths[near].max(1) / nominal)
    caps[active] = budget * ceiling[active]
    required[active] = np.clip(
        np.ceil(length[active] / budget), nominal, ceiling[active]
    )
    return caps, required


def _penalty(x, weights, caps=None):
    """Squared excess over the clock and resolution targets with a little slack."""
    g = _gradients(x)
    rate, coeff = _rate(g, weights)
    excess = np.maximum(rate - 0.99, 0)
    # Moving corner i by dx applies the affine map I + dx g_i^T.
    # Its inverse transpose changes g_j by -g_i (dx . g_j) to first order.
    jac = -(g @ g.swapaxes(1, 2)) @ (g * coeff[:, :, None])
    value = 0.5 * (excess @ excess)
    grad = jac * excess[:, None, None]
    if caps is not None:
        a, b, delta, lengths = _edges(x)
        limit = caps[:, None]
        error = np.maximum(lengths / limit - 0.995, 0)
        value += 0.5 * np.sum(error**2)
        force = delta * (error / (lengths * limit))[:, :, None]
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            grad[:, u] += force[:, i]
            grad[:, v] -= force[:, i]
    return value, grad


def relocate(points, cells, free, weights, caps=None):
    """Adjust only free corners of failing simplices, checking all incident cells.

    Return indices and new coordinates without mutating the original mesh.
    The unit of length is the CAD unit for both coordinates and weights.
    """
    g = _gradients(points[cells])
    rate, _ = _rate(g, weights)
    bad = rate > 1
    if caps is not None:
        bad |= _edges(points[cells])[-1].max(axis=1) > caps
    ids = np.unique(cells[bad])
    ids = ids[free[ids]]
    if not len(ids):
        return ids, points[ids]

    from scipy.optimize import minimize

    incident = np.isin(cells, ids).any(axis=1)
    if weights.ndim == 2:
        weights = weights[incident]
    if caps is not None:
        caps = caps[incident]
    patch = cells[incident]
    vertices, local = np.unique(patch, return_inverse=True)
    patch = local.reshape(patch.shape)
    moving = np.searchsorted(vertices, ids)
    x = points[vertices].copy()
    start = x[moving].copy()
    # Bound each displacement by the smallest incident inradius r.
    # Then ||sum dx_i g_i^T|| <= max ||dx_i|| / r < 1 in every
    # simplex, so no intermediate affine map can reverse orientation.
    radius = 1 / np.linalg.norm(g[incident], axis=2).sum(1)
    scale = np.full(len(vertices), np.inf)
    np.minimum.at(scale, patch, radius[:, None])
    scale = scale[moving, None]

    def cost(y):
        x[moving] = start + y.reshape(start.shape) * scale
        value, grad = _penalty(x[patch], weights, caps)
        total = np.zeros_like(x)
        np.add.at(total, patch, grad)
        return value, (scale * total[moving]).ravel()

    bound = 0.95 / np.sqrt(points.shape[1])
    result = minimize(
        cost,
        np.zeros(start.size),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-bound, bound)] * start.size,
        options={"maxiter": 24},
    )
    if not np.isfinite(result.x).all():
        return ids[:0], start[:0]
    x[moving] = start + result.x.reshape(start.shape) * scale
    after, _ = _rate(_gradients(x[patch]), weights)
    # A short altitude may require several inradius-bounded moves. Reject
    # regressions here and leave the hard clock check to the assembled solver.
    if after.max() > max(1.0, rate[incident].max()):
        return ids[:0], start[:0]
    return ids, x[moving]


def improve(mesh, bulk, axis):
    """Apply bulk shape corrections without moving embedded points or CAD boundaries."""
    dim, kind = (3, 4) if axis is None else (2, 2)
    axes = [i for i in range(3) if i != axis]
    tags, xyz, _ = mesh.getNodes()
    order = np.argsort(tags)
    tags = tags[order]
    xyz = xyz.reshape(-1, 3)[order]
    points = xyz[:, axes]
    embedded = None
    if bulk.vertices is not None:
        distance, ids = cKDTree(xyz).query(bulk.vertices)
        tol = 128 * np.finfo(float).eps * np.max(np.abs(xyz))
        if np.all(distance <= tol) and len(np.unique(ids)) == len(ids):
            embedded = ids
    centers, limits, lengths = bulk.reference
    samples, degrees = bulk.pilot
    reference = centers[:, axes], limits, lengths
    pilot = samples[:, axes], degrees
    free = np.zeros(len(points), dtype=bool)
    count = restored = 0
    for tag, shape in bulk.shape.items():
        element_ids, connectivity = mesh.getElementsByType(kind, tag)
        cells = np.searchsorted(tags, connectivity).reshape(-1, dim + 1)
        if not len(cells):
            continue
        if embedded is not None:
            n = _restore(
                mesh, bulk, tag, kind, tags, points, embedded, element_ids, cells
            )
            if n:
                restored += n
                _, connectivity = mesh.getElementsByType(kind, tag)
                cells = np.searchsorted(tags, connectivity).reshape(-1, dim + 1)
        interior, _, _ = mesh.getNodes(dim, tag, returnParametricCoord=False)
        inside = np.searchsorted(tags, interior)
        free[inside] = True
        weights = np.asarray(shape["weights"])
        changed = np.zeros(len(points), bool)
        # Moving a corner can bring a rough sample into a neighbouring
        # simplex. Refresh the spatial bounds between small, safe steps.
        for _ in range(8):
            caps, required = edge_caps(
                points[cells], reference, pilot, shape["nominal"], shape["interval"]
            )
            # A large cell may require a higher degree even after every
            # discretionary promotion is removed. Price that degree's CFL.
            local = weights[required - shape["nominal"]]
            ids, moved = relocate(points, cells, free, local, caps)
            if not len(ids) or np.array_equal(points[ids], moved):
                break
            points[ids] = moved
            changed[ids] = True
        free[inside] = False
        ids = np.flatnonzero(changed)
        xyz[np.ix_(ids, axes)] = points[ids]
        for i in ids:
            mesh.setNode(int(tags[i]), xyz[i], [])
        count += len(ids)
    return {"hp_relocated_vertices": count, "hp_restored_cells": restored}
