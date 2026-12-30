"""Find straight path crossings on quadratic and cubic isoparametric elements."""

from functools import lru_cache

import numpy as np
from numpy.polynomial import polynomial

from .reference import Simplex, bernstein


@lru_cache(None)
def _subdivision(order):
    """Bernstein restriction matrices for the four midpoint subtriangles."""
    ref = Simplex(order, 2)
    a, b, c = np.eye(3)
    d, e, f = (a + b) / 2, (b + c) / 2, (c + a) / 2
    children = np.array([[a, d, f], [d, b, e], [f, e, c], [d, e, f]])
    return ref.coeff @ bernstein(ref.nodes @ children, ref.powers)


def _edge_cuts(nodes, tol):
    """All roots of the transverse polynomial on a mapped edge."""
    t = np.linspace(0, 1, len(nodes))
    coeff = np.linalg.solve(polynomial.polyvander(t, len(t) - 1), nodes)
    transverse = nodes[:, 1:]
    axis = np.max(abs(transverse), axis=0).argmax()
    if np.max(abs(transverse[:, axis])) <= tol:
        # A coincident regular edge is monotone along the segment.
        return nodes[[0, -1], 0]
    roots = polynomial.polyroots(coeff[:, 1 + axis])
    usable = roots.real[(abs(roots.imag) <= 1e-9) & (roots.real >= -tol) & (roots.real <= 1 + tol)]
    points = polynomial.polyval(usable, coeff).T
    return points[np.all(abs(points[:, 1:]) <= tol, axis=1), 0]


def _face_cuts(ref, nodes, tol):
    """Isolate ray hits by discarding subpatches whose convex hull misses the line."""
    controls = ref.coeff @ nodes
    if np.any(controls[:, 1:].min(0) > tol) or np.any(controls[:, 1:].max(0) < -tol):
        return ()
    # Projected rank one includes flat faces containing the path. Only
    # intersections with their bounding edges delimit the shared trace.
    if np.linalg.svd(controls[:, 1:], compute_uv=False)[-1] <= tol:
        return np.concatenate([
            _edge_cuts(nodes[ref.powers[:, edge] == 0], tol) for edge in range(3)
        ])
    children = _subdivision(ref.order)
    patches = controls[None]
    cuts = []
    for _ in range(64):
        if not len(patches):
            return cuts
        low, high = patches.min(axis=1), patches.max(axis=1)
        keep = (low[:, 0] <= 1) & (high[:, 0] >= 0)
        keep &= (low[:, 1:] <= 0).all(axis=1) & (high[:, 1:] >= 0).all(axis=1)
        # A grazing hit on a rotated face leaves many narrow subpatches
        # whose axis-aligned bounds straddle the ray. Also test a separating
        # axis normal to the longest projected direction of each patch.
        uv = patches[:, :, 1:]
        span = uv - uv[:, :1]
        longest = np.argmax(np.sum(span**2, axis=2), axis=1)
        direction = span[np.arange(len(span)), longest]
        side = uv[:, :, 0] * direction[:, 1, None] - uv[:, :, 1] * direction[:, 0, None]
        keep &= (side.min(axis=1) <= 0) & (side.max(axis=1) >= 0)
        done = keep & (high[:, 0] - low[:, 0] < 5e-13)
        cuts.extend((low[done, 0] + high[done, 0]) / 2)
        patches = patches[keep & ~done]
        if len(patches) > 512:
            raise ValueError("Cannot isolate a grazing DG segment on a curved face")
        patches = (children @ patches[:, None]).reshape(-1, ref.count, 3)
    raise ValueError("DG segment intersection exceeds the resolution of the mapped face")


def mapped_cuts(op, ends):
    """Return parameters along the leg, with all coordinates scaled by its length."""
    dim = ends.shape[1]
    delta = ends[1] - ends[0]
    length = np.linalg.norm(delta)
    if not length or op.geometry_nodes is None:
        return []
    q = op.geometry_order
    ref = Simplex(q, dim)
    if dim == 3:
        if op.curved is None:
            return []
        candidates = op.curved.ids
    else:
        candidates = np.arange(op.physical_count)
    candidates = candidates[candidates < op.physical_count]
    controls = ref.coeff @ op.geometry_nodes[candidates]
    near = (controls.min(axis=1) <= ends.max(axis=0)).all(axis=1)
    near &= (controls.max(axis=1) >= ends.min(axis=0)).all(axis=1)
    # Ports and current-loop legs are axis aligned. Use subtraction before
    # scaling so even a very short translated segment retains its origin.
    axis = np.argmax(abs(delta))
    order = [axis, *(i for i in range(dim) if i != axis)]
    face = Simplex(q, dim - 1)
    cuts = []
    for cell in candidates[near]:
        x = (op.geometry_nodes[cell] - ends[0])[:, order] / length
        x[:, 0] *= np.sign(delta[axis])
        tol = 1e-12 * max(1.0, abs(x).max())
        for j in range(dim + 1):
            nodes = x[ref.powers[:, j] == 0]
            cuts.extend(_edge_cuts(nodes, tol) if dim == 2 else _face_cuts(face, nodes, tol))
    return cuts
