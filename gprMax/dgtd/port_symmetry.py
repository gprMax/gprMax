"""Finite planar point groups of a DG aperture and its triangular mesh."""

import re
from dataclasses import dataclass
from math import gcd, isqrt

import numpy as np
from scipy.spatial import cKDTree

from .coupling import _quadrature
from .port_projection import _TRACES, triangle_locations, triangle_map


def symmetry_order(value):
    """Validate a finite planar group and return its rotational order."""
    if value is None:
        return 0
    if isinstance(value, str):
        if value == "auto":
            return None
        if value in ("C1", "Cs"):
            return 1
        match = re.fullmatch(r"C([1-9][0-9]*)v?", value)
        if match and int(match[1]) >= 2:
            return int(match[1])
    raise ValueError("DGTD symmetry must be 'auto', None, 'C1', 'Cs', 'Cn' or 'Cnv' (n >= 2)")


@dataclass(frozen=True, eq=False)
class PlanarGroup:
    """Generators contain a physical matrix and an optional triangle permutation."""

    order: int = 1
    turn: tuple | None = None
    mirror: tuple | None = None

    @property
    def name(self):
        if self.order == 0:
            return "none"
        if self.order == 1 and self.mirror is not None:
            return "Cs"
        return f"C{self.order}" + ("v" if self.mirror is not None else "")

    @property
    def mirror_angle(self):
        if self.mirror is None:
            return np.nan
        matrix = self.mirror[0]
        return np.arctan2(matrix[1, 0], matrix[0, 0]) / 2

    def harmonic_tolerance(self, m):
        """Bound leakage on a nonmatching mesh by the rotation character separation."""
        return min(0.2, 0.5 * abs(np.sin(2 * np.pi * m / self.order)))


def _rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    matrix = np.array([[c, -s], [s, c]])
    matrix[abs(matrix) < 1e-14] = 0
    return matrix


class ApertureSymmetry:
    """Test rotations and reflections on the conducting outline and on the mesh.

    Coordinates are already scaled by the aperture extent. Only a bijection of
    the vertices and connectivity counts as discrete mesh symmetry. An exact
    rim can still support polarization channels on a nonsymmetric interior mesh.
    """

    tolerance = 1e-9

    def __init__(
        self, xy, triangles, edges, boundary_mask, walls, requested, edge_nodes=None, centres=None
    ):
        self.required = symmetry_order(requested)
        self.requested = requested
        self.aperture = self.mesh_group = PlanarGroup(0)
        self.triangles = triangles
        self._samples = {}
        self.turns = []
        self.mirrors = []
        if self.required == 0:
            return
        rim = edges[boundary_mask]
        ids = np.unique(rim)
        self.center = xy[ids].mean(axis=0)
        self.xy = xy - self.center
        self.tree = cKDTree(self.xy)
        self.mids = None
        if edge_nodes is not None:
            self.mids = {tuple(edge): mid - self.center for edge, mid in zip(edges, edge_nodes)}
            self.mids.update({(b, a): nodes[::-1] for (a, b), nodes in self.mids.items()})
        boundary = {}
        for edge in map(tuple, rim):
            law = walls.get(edge)
            boundary[edge] = getattr(law, "model_hash", law)
        cells = {tuple(row): i for i, row in enumerate(np.sort(triangles, axis=1))}
        radius = np.linalg.norm(self.xy[ids], axis=1)
        outer = ids[radius.max() - radius <= self.tolerance]
        angles = np.arctan2(*self.xy[outer].T[::-1])

        rim_tree = cKDTree(self.xy[ids])

        def mapping(matrix):
            dist, nearest = rim_tree.query(self.xy[ids] @ matrix.T)
            if dist.max() > self.tolerance or len(np.unique(nearest)) != len(ids):
                return None
            rim_map = dict(zip(ids, ids[nearest]))
            for (a, b), law in boundary.items():
                other = tuple(sorted((rim_map[a], rim_map[b])))
                if other not in boundary or boundary[other] != law:
                    return None
                if (
                    self.mids is not None
                    and np.linalg.norm(self.mids[a, b] @ matrix.T - self.mids[rim_map[a], rim_map[b]])
                    > self.tolerance
                ):
                    return None
            mapped = None
            dist, perm = self.tree.query(self.xy @ matrix.T)
            if dist.max() <= self.tolerance and len(np.unique(perm)) == len(xy):
                rows = np.sort(perm[triangles], axis=1)
                indices = np.array([cells.get(tuple(row), -1) for row in rows])
                if indices.min() >= 0:
                    mapped = indices
                    if self.mids is not None and not self._map_edges(matrix, edges, perm[edges]):
                        mapped = None
                    if (
                        centres is not None
                        and np.max(
                            abs(
                                (centres - self.center) @ matrix.T
                                - (centres[indices] - self.center)
                            )
                        )
                        > self.tolerance
                    ):
                        mapped = None
            return matrix, mapped

        # A nonzero vertex has an orbit of length n. Enumerating divisors also
        # finds subgroups when a mesh or material breaks a higher rim symmetry.
        # Prefer a mesh-preserving mirror closest to the local u axis.
        # Sorting by line angle also makes this independent of rim numbering.
        angles = np.sort(angles)
        test_mirrors = requested in ("auto", "Cs") or requested.endswith("v")
        for angle in (angles if test_mirrors else ()):
            match = mapping(_rotation(angle + angles[0]) @ np.diag([1.0, -1.0]))
            if match is not None:
                self.mirrors.append(match)

        def mirror_priority(entry):
            angle = np.arctan2(entry[0][1, 0], entry[0][0, 0]) / 2
            return entry[1] is None, round(abs(angle), 12), -angle

        self.mirrors.sort(key=mirror_priority)
        orbit = len(outer) if self.required is None else gcd(len(outer), self.required)
        divisors = set()
        for i in range(1, isqrt(orbit) + 1):
            if orbit % i == 0:
                divisors.update((i, orbit // i))
        for n in sorted(divisors - {1}, reverse=True):
            turn = mapping(_rotation(2 * np.pi / n))
            if turn is not None:
                self.turns.append((n, turn))
        if self.required is not None:
            has_turn = self.required == 1 or any(n == self.required for n, _ in self.turns)
            needs_mirror = requested == "Cs" or requested.endswith("v")
            if not has_turn or (needs_mirror and not self.mirrors):
                raise ValueError(f"Port outline and wall laws do not support {requested} symmetry")

    @property
    def physical(self):
        return self.aperture.order

    @property
    def mesh(self):
        return self.mesh_group.order

    def _map_edges(self, matrix, edges, perm):
        left = np.array([self.mids[pair] for pair in map(tuple, edges)])
        right = np.array([self.mids[pair] for pair in map(tuple, perm)])
        return np.max(abs(left @ matrix.T - right)) <= self.tolerance

    def _interfaces(self, eps, mu):
        """Oriented sides of each material jump, including all conducting rims."""
        tri = self.triangles.copy()
        vertices = self.xy[tri]
        reverse = np.linalg.det(vertices[:, 1:] - vertices[:, :1]) < 0
        tri[reverse] = tri[reverse, ::-1]
        owner = {(a, b): i for i, (x, y, z) in enumerate(tri) for a, b in ((x, y), (y, z), (z, x))}
        labels = np.hstack((eps, mu))
        return {
            (a, b): i
            for (a, b), i in owner.items()
            if (b, a) not in owner or not np.array_equal(labels[i], labels[owner[b, a]])
        }

    def _map_interfaces(self, matrix, sides):
        # Conformal material boundaries can be symmetric even when the
        # triangles on either side have different connectivity.
        endpoints = np.asarray(list(sides))
        dist, perm = self.tree.query(self.xy[endpoints] @ matrix.T)
        if dist.max() > self.tolerance:
            return None
        rotated = perm
        if np.linalg.det(matrix) < 0:
            perm = perm[:, ::-1]
        target = np.array([sides.get(tuple(pair), -1) for pair in perm])
        if target.min() < 0:
            return None
        if self.mids is not None and not self._map_edges(matrix, endpoints, rotated):
            return None
        return np.array(list(sides.values())), target

    def check(self, eps, mu):
        """Check tensors at each frequency, including rotated principal axes."""
        if self.required == 0:
            return
        uniform = all(np.all(x == x[:1]) for x in (eps, mu))
        sides = None

        def matches_materials(entry):
            nonlocal sides
            matrix, perm = entry
            if uniform:
                source_ids = target_ids = slice(0, 1)
            elif perm is not None:
                source_ids, target_ids = slice(None), perm
            else:
                if sides is None:
                    sides = self._interfaces(eps, mu)
                matched = self._map_interfaces(matrix, sides)
                if matched is None:
                    return False
                source_ids, target_ids = matched
            for values in (eps, mu):
                source, target = values[source_ids], values[target_ids]
                # R D R^T = D' iff R D = D' R, including off-diagonal terms.
                if not np.allclose(
                    matrix * source[:, None, :2], target[:, :2, None] * matrix, rtol=1e-11, atol=1e-12
                ):
                    return False
                if not np.allclose(source[:, 2], target[:, 2], rtol=1e-11, atol=1e-12):
                    return False
            return True

        # A material can preserve just a mirror, just a rotation, or both.
        # Choose generators independently for the physical and discrete groups.
        results = {}

        def select(mesh_only):
            def allowed(op):
                if mesh_only and op[1] is None:
                    return False
                key = tuple(op[0].flat)
                if key not in results:
                    results[key] = matches_materials(op)
                return results[key]

            order, turn = next(((n, op) for n, op in self.turns if allowed(op)), (1, None))
            mirror = next((op for op in self.mirrors if allowed(op)), None)
            return PlanarGroup(order, turn, mirror)

        self.aperture = select(False)
        self.mesh_group = select(True)
        if self.required and self.aperture.name != self.requested:
            raise ValueError(f"Port material tensors do not support {self.requested} symmetry")

    def samples(self, fem, degree):
        """Physical points centred on the symmetry axis and integration weights."""
        bary, wt = _quadrature(degree)
        if fem.geometry is None:
            return bary, bary @ self.xy[self.triangles], fem.area[:, None] * wt
        points, jac = triangle_map(fem.geometry - self.center, bary)
        return bary, points, np.abs(np.linalg.det(jac)) * wt / 2

    def sample_fields(self, fem, generator, fields):
        """Evaluate F(x) and F(G^-1 x) in the same physical L2 metric."""
        matrix, _ = generator
        key = tuple(matrix.flat)
        if key not in self._samples:
            self._samples[key] = self._action_samples(fem, generator)
        data = self._samples[key]
        if data is None:
            return None
        cells, base, shape = data
        if cells.ndim == 1:
            return base @ fields, shape @ fields[:, cells]
        moved = np.einsum("fqi,mfqid->mfqd", shape, fields[:, cells])
        return base @ fields, moved

    def _action_samples(self, fem, generator):
        matrix, perm = generator
        tri = self.xy[self.triangles]
        if perm is not None:
            # Pull the trace nodes back by their local vertex permutation.
            # The physical mass includes the exact DG face geometry.
            cells = np.argsort(perm)
            distance = np.linalg.norm((tri @ matrix)[:, :, None] - tri[cells, None, :], axis=-1)
            orders, lookup = np.unique(distance.argmin(axis=1), axis=0, return_inverse=True)
            bary = fem.bary[:, orders].transpose(1, 0, 2)
            pullback = fem.trace.basis(bary) @ fem.to_nodes
            root_mass = np.linalg.cholesky(fem.mass).swapaxes(-1, -2)
            return cells, root_mass, root_mass @ pullback[lookup.reshape(-1)]

        # On a nonmatching mesh, integrate at points inside the triangles so
        # a discontinuous DG trace is sampled from the correct element.
        degree = 2 * fem.trace.order
        if fem.geometry is not None:
            degree += 2 * (_TRACES[fem.geometry.shape[1]].order - 1)
        points, xy, wt = self.samples(fem, degree)
        query = xy @ matrix
        if fem.geometry is None:
            from matplotlib.tri import Triangulation

            inverse = np.linalg.inv(tri[:, 1:] - tri[:, :1])
            finder = Triangulation(*self.xy.T, triangles=self.triangles.copy()).get_trifinder()
            cells = finder(*query.transpose(2, 0, 1))
            uv = np.einsum("fqi,fqij->fqj", query - tri[cells, 0], inverse[cells])
            bary = np.concatenate([1 - uv.sum(-1, keepdims=True), uv], -1)
        else:
            cells, bary = triangle_locations(fem.geometry - self.center, query)
        if np.any(cells < 0):
            return None
        weight = np.sqrt(wt)[..., None]
        return (
            cells,
            weight * (fem.trace.basis(points) @ fem.to_nodes),
            weight * (fem.trace.basis(bary) @ fem.to_nodes),
        )

    def harmonic(self, fem, electric, group, *, repeated):
        """Identify conjugate rotation characters on a two-mode electric span."""
        n = group.order
        # Only a dihedral doublet justifies grouping mesh-split roots. A
        # cyclic group can supply conjugate characters within a repeated root.
        if n < 3 or (group.mirror is None and not repeated):
            return None
        sampled = self.sample_fields(fem, group.turn, electric)
        if sampled is None:
            return None
        original, moved = sampled
        e = original.reshape(2, -1).T
        r = (moved @ group.turn[0].T).reshape(2, -1).T
        q, upper = np.linalg.qr(e)
        if np.linalg.cond(upper) > 1e8:
            return None
        r = r @ np.linalg.inv(upper)
        action = q.conj().T @ r
        angles = np.sort(np.angle(np.linalg.eigvals(action)))
        theta = 2 * np.pi / n
        m = round(angles[-1] / theta)
        if m <= 0 or 2 * m >= n or np.max(abs(angles - [-m * theta, m * theta])) > 0.2 * theta:
            return None
        if np.linalg.norm(r - q @ action, ord=2) > group.harmonic_tolerance(m):
            return None
        return m
