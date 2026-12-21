"""Determine rotational symmetry of a DG port independently of its modal gaps."""

import re

import numpy as np
from scipy.spatial import cKDTree

from .coupling import _quadrature
from .port_projection import triangle_locations, triangle_map


def symmetry_order(value):
    if value is None:
        return 0
    if isinstance(value, str):
        if value == "auto":
            return None
        match = re.fullmatch(r"C([1-9][0-9]*)v", value)
        if match and int(match[1]) >= 2:
            return int(match[1])
    raise ValueError("DGTD symmetry must be 'auto', None or a finite group such as 'C4v' or 'C16v'")


def _rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    matrix = np.array([[c, -s], [s, c]])
    matrix[abs(matrix) < 1e-14] = 0
    return matrix


class ApertureSymmetry:
    """Test the generators of Cnv on the conducting outline and on the mesh.

    Coordinates are already scaled by the aperture extent. Only a bijection of
    the vertices and connectivity counts as discrete mesh symmetry. An exact
    rim can still support polarization channels on a nonsymmetric interior mesh.
    """

    tolerance = 1e-9

    def __init__(
        self, xy, triangles, edges, counts, walls, requested, edge_nodes=None, centres=None
    ):
        self.required = symmetry_order(requested)
        self.physical = self.mesh = 0
        self.triangles = triangles
        self._samples = {}
        self.groups = []
        if self.required == 0:
            return
        rim = edges[counts == 1]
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

        def mapping(matrix):
            dist, perm = self.tree.query(self.xy @ matrix.T)
            if dist[ids].max() > self.tolerance or len(np.unique(perm[ids])) != len(ids):
                return None
            for a, b in boundary:
                other = tuple(sorted((perm[a], perm[b])))
                if other not in boundary or boundary[other] != boundary[a, b]:
                    return None
                if (
                    self.mids is not None
                    and np.linalg.norm(self.mids[a, b] @ matrix.T - self.mids[perm[a], perm[b]])
                    > self.tolerance
                ):
                    return None
            mapped = None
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
        mirrors = []
        for angle in angles:
            match = mapping(_rotation(angle + angles[0]) @ np.diag([1.0, -1.0]))
            if match is not None:
                mirrors.append(match)
        for n in range(len(outer), 1, -1):
            if len(outer) % n or (self.required and self.required % n):
                continue
            turn = mapping(_rotation(2 * np.pi / n))
            if turn is not None and mirrors:
                self.groups.append((n, turn, mirrors))
        if self.required and not any(n == self.required for n, *_ in self.groups):
            raise ValueError(f"Port outline and wall laws do not support C{self.required}v symmetry")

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

        def compatible(entry):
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

        self.physical = self.mesh = 1
        for n, turn, mirrors in self.groups:
            if not compatible(turn):
                continue
            for mirror in mirrors:
                if self.physical >= n and (turn[1] is None or mirror[1] is None):
                    continue
                if compatible(mirror):
                    self.physical = max(n, self.physical)
                    if turn[1] is not None and mirror[1] is not None:
                        self.mesh = n
                        break
            if self.mesh > 1:
                break
        if self.required and self.physical != self.required:
            raise ValueError(
                f"Port material tensors or triangulation do not support C{self.required}v symmetry"
            )

    def samples(self, fem, degree):
        """Physical points centred on the symmetry axis and integration weights."""
        bary, wt = _quadrature(degree)
        if fem.geometry is None:
            return bary, bary @ self.xy[self.triangles], fem.area[:, None] * wt
        points, jac = triangle_map(fem.geometry - self.center, bary)
        return bary, points, np.abs(np.linalg.det(jac)) * wt / 2

    def _rotation_samples(self, fem):
        """Sample E(x) and R E(R^-1 x) strictly inside the reference triangles."""
        from matplotlib.tri import Triangulation

        rot = _rotation(2 * np.pi / self.physical)
        points, xy, wt = self.samples(fem, 2 * fem.order)
        query = xy @ rot
        if fem.geometry is None:
            tri = self.xy[self.triangles]
            inverse = np.linalg.inv(tri[:, 1:] - tri[:, :1])
            finder = Triangulation(*self.xy.T, triangles=self.triangles.copy()).get_trifinder()
            cells = finder(*query.transpose(2, 0, 1))
            uv = np.einsum("fqi,fqij->fqj", query - tri[cells, 0], inverse[cells])
            bary = np.concatenate([1 - uv.sum(-1, keepdims=True), uv], -1)
        else:
            cells, bary = triangle_locations(fem.geometry - self.center, query)
        if np.any(cells < 0):
            return None
        shape = fem.trace.basis(bary) @ fem.to_nodes
        weight = np.sqrt(wt)[..., None]
        return rot, cells, fem.trace.basis(points) @ fem.to_nodes, shape, weight

    def harmonic(self, fem, electric):
        """Return m only for a verified two-dimensional action of the generator."""
        n = self.physical
        if n < 3:
            return None
        if n not in self._samples:
            self._samples[n] = self._rotation_samples(fem)
        data = self._samples[n]
        if data is None:
            return None
        rot, cells, base, shape, weight = data
        e = (weight * (base @ electric)).reshape(2, -1).T
        transformed = np.einsum("fqi,mfqid->mfqd", shape, electric[:, cells]) @ rot.T
        r = (weight * transformed).reshape(2, -1).T
        q, upper = np.linalg.qr(e)
        if np.linalg.cond(upper) > 1e8:
            return None
        r = r @ np.linalg.inv(upper)
        action = q.conj().T @ r
        angles = np.sort(np.angle(np.linalg.eigvals(action)))
        theta = 2 * np.pi / n
        m = int(round(angles[-1] / theta))
        if m <= 0 or 2 * m >= n or np.max(abs(angles - [-m * theta, m * theta])) > 0.2 * theta:
            return None
        if np.linalg.norm(r - q @ action, ord=2) > min(0.2, 0.5 * abs(np.sin(m * theta))):
            return None
        return m
