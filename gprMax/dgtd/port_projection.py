"""Transfer polynomial port traces between matching or independent launch planes."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .coupling import _clip, _quadrature
from .reference import Simplex, bernstein


def _derivatives(ref):
    """Derivatives of simplex interpolation functions in barycentric coordinates."""
    d = np.zeros((3, ref.count, ref.count))
    for i in range(3):
        ids = np.flatnonzero(ref.powers[:, i])
        powers = ref.powers[ids].copy()
        powers[:, i] -= 1
        d[i][:, ids] = ref.order * bernstein(ref.nodes, powers)
    return d @ ref.coeff


_TRACES = {6: Simplex(2, 2), 10: Simplex(3, 2)}
_GRAD = {k: _derivatives(v) for k, v in _TRACES.items()}


def curved_nodes(vertices, geometry):
    """Discard roundoff-sized distortions on an affine plane."""
    if geometry is not None:
        if (
            geometry.shape not in ((len(vertices), 6, 2), (len(vertices), 10, 2))
            or not np.isfinite(geometry).all()
        ):
            raise ValueError("Expected six or ten finite geometry nodes per aperture triangle")
        ref = _TRACES[geometry.shape[1]]
        tol = np.ptp(vertices.reshape(-1, 2), axis=0).max() * 1e-12
        if np.max(abs(geometry[:, ref.nodes.argmax(0)] - vertices)) > tol:
            raise ValueError("Aperture geometry corners disagree with the trace")
        if np.max(abs(geometry - ref.nodes @ vertices)) > tol:
            return geometry
    return None


def triangle_map(nodes, bary):
    """Evaluate a planar isoparametric map and its two physical tangent rows."""
    ref = _TRACES[nodes.shape[-2]]
    grad = _GRAD[ref.count]
    basis = ref.basis(bary)
    local = nodes - nodes[..., :1, :]
    jac = np.stack([basis @ ((grad[i] - grad[0]) @ local) for i in (1, 2)], axis=-2)
    return basis @ nodes, jac


def triangle_locations(nodes, query):
    """Invert the curved map on candidate faces for planar query points."""
    shape = query.shape[:-1]
    flat = query.reshape(-1, 2)
    # Bernstein control points bound the image even beyond a chord.
    ref = _TRACES[nodes.shape[1]]
    vertices = nodes[:, ref.nodes.argmax(0)]
    centers = vertices.mean(axis=1)
    hull = ref.coeff @ nodes
    r = np.max(np.linalg.norm(hull - centers[:, None], axis=-1), axis=1)
    cells = np.full(len(flat), -1)
    bary = np.zeros((len(flat), 3))
    for j, hits in enumerate(cKDTree(flat).query_ball_point(centers, r * (1 + 1e-10))):
        if not hits:
            continue
        ids = np.asarray(hits)
        ids = ids[cells[ids] < 0]
        if not len(ids):
            continue
        xy = flat[ids]
        trial = _barycentric(xy, vertices[j])
        ok = np.zeros(len(ids), bool)
        for _ in range(10):
            mapped, jac = triangle_map(nodes[j], trial)
            diff = xy - mapped
            ok = abs(diff).max(axis=1) < 1e-12 * r[j]
            active = ~ok & (abs(np.linalg.det(jac)) > 1e-12 * r[j] ** 2) & (trial.min(axis=1) > -2)
            if not active.any():
                break
            trial[active, 1:] += np.einsum("ij,ijk->ik", diff[active], np.linalg.inv(jac[active]))
            trial[active, 0] = 1 - trial[active, 1:].sum(axis=1)
        keep = ok & (trial.min(axis=1) >= -1e-9)
        cells[ids[keep]], bary[ids[keep]] = j, trial[keep]
    return cells.reshape(shape), bary.reshape(*shape, 3)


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


def _curved_projection(source, target, ref):
    """Integrate a nonmatching reference trace in the launch-plane metric."""
    # Integrate in both directions so even the tiniest source or target
    # triangle contributes its own quadrature points to the fit.
    bary, wt = _quadrature(4 * ref.order + 12)
    # Also probe just inside each edge to detect thin material overlaps
    # between the integration points. These probes carry no weight.
    t = np.linspace(0, 1, 9)
    edge = np.column_stack((t, 1 - t, np.zeros_like(t)))
    probes = np.vstack([np.roll(edge, i, axis=1) for i in range(3)])
    samples = np.vstack([bary, (1 - 3e-7) * probes + 1e-7])

    def locate(mesh, other):
        xy, jac = triangle_map(mesh, samples)
        ids, at = triangle_locations(other, xy)
        if (ids[:, : len(wt)] < 0).any():
            raise ValueError(
                "Uncovered curved launch plane. Use a VirtualWaveguide for an extruded cut."
            )
        return np.abs(np.linalg.det(jac[:, : len(wt)])) * wt, ids, at[:, : len(wt)]

    weight, cells, at = locate(target, source)
    source_w, reverse, back = locate(source, target)
    if not np.isclose(weight.sum(), source_w.sum(), rtol=1e-6, atol=0):
        raise ValueError(
            "Curved port cuts must have the same cross section. Use a VirtualWaveguide for an extruded cut."
        )
    phi = ref.basis(bary)
    gram = (phi.T * weight[:, None]) @ phi
    blocks, rows, cols = [], [], []
    for i, owners in enumerate(cells[:, : len(wt)]):
        sample = ref.basis(at[i])
        for j in np.unique(owners):
            mask = owners == j
            blocks.append((phi[mask].T * weight[i, mask]) @ sample[mask])
            rows.append(i)
            cols.append(j)
    for j, owners in enumerate(reverse[:, : len(wt)]):
        sample = ref.basis(back[j])
        for i in np.unique(owners):
            mask = owners == i
            test = sample[mask].T * source_w[j, mask]
            gram[i] += test @ sample[mask]
            blocks.append(test @ phi[mask])
            rows.append(i)
            cols.append(j)
    # Use the same combined measure on both sides of the normal equations
    # to reproduce every field representable on both meshes exactly.
    blocks = np.linalg.inv(gram)[rows] @ blocks
    transfer, pairs = _transfer(ref, len(source), len(target), rows, cols, blocks)

    def edge_pairs(owners):
        hits = owners[:, len(wt) :]
        i, p = np.nonzero(hits >= 0)
        return np.column_stack((i, hits[i, p]))

    overlaps = np.vstack((np.column_stack(pairs), edge_pairs(cells), edge_pairs(reverse)[:, ::-1]))
    rows, cols = np.unique(overlaps, axis=0).T

    # An unsplit quadrature across source jumps can miss their exact mean.
    # Restore that moment independently on each connected overlap component,
    # so no field is transferred between disjoint conductors or materials.
    n = len(target) + len(source)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols + len(target))), shape=(n, n))
    count, groups = connected_components(graph, directed=False)
    out, src = np.split(groups, [len(target)])

    def mean(weights, regions):
        mass = weights @ phi
        area = np.bincount(regions, weights=mass.sum(axis=1))
        measure = mass / area[regions, None]
        q = np.arange(measure.size)
        return coo_matrix(
            (measure.ravel(), (np.repeat(regions, ref.count), q)), shape=(count, len(q))
        ).tocsr()

    src_mean = mean(source_w, src)
    dst_mean = mean(weight, out)

    def evaluate(field):
        result = transfer(field)
        components = field.shape[-1]
        correction = src_mean @ field.reshape(-1, components) - dst_mean @ result.reshape(
            -1, components
        )
        return result + correction[out, None, :]

    return evaluate, (rows, cols)


def trace_projection(
    op, source_faces, target_faces, axes, source_geometry=None, target_geometry=None
):
    """Return the L2 transfer and its active (target, source) intersections."""
    ref = op.ref.triangle
    source = op.vertices[source_faces][:, :, axes]
    target = op.vertices[target_faces][:, :, axes]
    matched = _matching(source, target, ref)
    first, last = curved_nodes(source, source_geometry), curved_nodes(target, target_geometry)
    if first is not None or last is not None:
        geometry_ref = _TRACES[(first if first is not None else last).shape[1]]
        if source_geometry is None:
            source_geometry = geometry_ref.nodes @ source
        if target_geometry is None:
            target_geometry = geometry_ref.nodes @ target
        if matched is not None and source_geometry.shape == target_geometry.shape:
            transfer, _ = _matching(source, target, geometry_ref)
            tol = np.ptp(source.reshape(-1, 2), axis=0).max() * 1e-10
            if np.max(abs(transfer(source_geometry) - target_geometry)) <= tol:
                return matched
        return _curved_projection(source_geometry, target_geometry, ref)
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
    return _transfer(ref, len(source), len(target), rows, cols, blocks)


def _transfer(ref, nsource, ntarget, rows, cols, blocks):
    rows, cols = np.asarray(rows), np.asarray(cols)
    local = np.arange(ref.count)
    i, j = np.broadcast_arrays(
        rows[:, None, None] * ref.count + local[None, :, None],
        cols[:, None, None] * ref.count + local[None, None, :],
    )
    projection = coo_matrix(
        (np.ravel(blocks), (i.ravel(), j.ravel())), shape=(ntarget * ref.count, nsource * ref.count)
    ).tocsr()

    def evaluate(field):
        return (projection @ field.reshape(-1, field.shape[-1])).reshape(ntarget, ref.count, -1)

    return evaluate, (rows, cols)
