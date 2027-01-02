"""Power-conserving exchange between a triangular DG mesh and a planar Yee grid."""

import numpy as np

from gprMax.grid.coordinates import domain_origin
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.sparse import diags

from .bulk import pole_matrices
from .coupling import YeeCoupling, _field_indices, _Triplets
from .matching2d import matching_candidates
from .reference import Simplex
from .yee_storage2d import YeeStorage2D, trace_transform


def _overlaps(start, stop, nodes, quad, weights):
    """Yield edge parameters, Yee coordinates and lengths in cell units.

    A straight Q2 or Q3 edge can have a nonlinear parametrization. Split
    at the preimages of Yee nodes and integrate the polynomial product
    (including the line Jacobian) in the triangle's reference coordinate.
    """
    low, high = sorted((start, stop))
    if np.allclose(nodes, np.linspace(start, stop, len(nodes)), rtol=0, atol=1e-8):
        mapping = Polynomial([start, stop - start])
    else:
        nodes = nodes.copy()
        nodes[0], nodes[-1] = start, stop
        parameters = np.linspace(0, 1, len(nodes))
        mapping = Polynomial(
            np.linalg.solve(np.vander(parameters, len(nodes), increasing=True), nodes)
        )
    speed = mapping.deriv()

    def parameter(position):
        if position == start or position == stop:
            return float(position == stop)
        if mapping.degree() == 1:
            return (position - start) / (stop - start)
        return brentq(lambda x: mapping(x) - position, 0, 1)

    left = parameter(low)
    for i in range(int(np.floor(low)), int(np.ceil(high))):
        right = parameter(min(high, i + 1))
        x = (left + right + (right - left) * quad) / 2
        jacobian = (right - left) * speed(x)
        if np.any(jacobian <= 0):
            raise ValueError("Nonmonotone 'yee' boundary segment")
        yield i, x, mapping(x), weights * jacobian / 2
        left = right


class YeeCoupling2D(YeeCoupling):
    """Tangential E trace and its mass adjoint, per unit invariant length.

    The shared variables are axial E at vertices for TM and tangential E
    on edges for TE. Magnetic samples touching those variables advance on
    the fine clock. Their exterior curl is split off for the host exchange.
    """

    def __init__(self, op, grid):
        spec = op.spec
        self.active_axes = op.axes[:2]
        self.tm = op.mode.polarisation == "TM"
        self.requested_profile = spec.interface_matching
        if not len(op.yee):
            raise ValueError("A 2D DGTD subgrid needs four exterior sides tagged 'yee'")

        axes = list(self.active_axes)
        dl = np.asarray(grid.dl)[axes]
        self.origin = domain_origin(grid)[axes]
        corners = (op.xyz[: op.physical_count] - self.origin) / dl
        bounds = np.array([corners.min((0, 1)), corners.max((0, 1))])
        if not np.allclose(bounds, np.rint(bounds), atol=1e-8, rtol=0):
            raise ValueError("DGTD outer rectangle must lie on Yee grid lines")
        self.lo, self.hi = np.zeros(3, dtype=int), np.ones(3, dtype=int)
        self.lo[axes], self.hi[axes] = np.rint(bounds).astype(int)
        start = np.array([grid.pmls["thickness"][a + "0"] for a in "xyz"])
        stop = grid.size - [grid.pmls["thickness"][a + "max"] for a in "xyz"]
        for axis in axes:
            if self.lo[axis] - 1 < start[axis] or self.hi[axis] + 1 > stop[axis]:
                raise ValueError(
                    "DGTD needs one exterior Yee cell before each in-plane boundary or PML"
                )
        background = self._background(grid, op)
        self.electric_poles = pole_matrices(background)
        if self.layer is None and not self._same_face_medium(op, background):
            raise ValueError(
                "2D DGTD needs the same material properties and electric poles on both "
                "sides of every coupling edge"
            )
        edges, mass, lift = self._trace_matrices(op, corners, dl)
        self.edge_ids = _field_indices(edges, grid.Ex.shape)
        eps = self._electric_storage(grid, background, op.bulk.eps0)
        # A corner vertex touches one DG and three exterior cells. Every
        # other shared electric sample has half its dual area in the DG box.
        area = dl.prod()
        fraction = np.full(len(edges), 0.5)
        if self.tm:
            coords = np.asarray(edges)[:, 1:][:, axes]
            corner = ((coords == self.lo[axes]) | (coords == self.hi[axes])).all(axis=1)
            fraction[corner] = 0.75
        self.e_mass = eps * area * fraction
        hkeys, fraction = self._magnetic_samples(edges)
        self.h_ids = _field_indices(hkeys, grid.Hx.shape)
        mu = self._magnetic_storage(grid, background, op.bulk.mu0)
        self.h_mass = mu * area * fraction
        self._split_faraday(edges, hkeys, grid, mu)
        if self.layer is None:
            candidates, reason = matching_candidates(spec, dl, grid.dt, background)
        else:
            candidates, reason = self.layer.matching(self.requested_profile)
        self._select_storage(grid, candidates, reason, start, stop, YeeStorage2D)
        if self.storage is not None:
            # Change both halves of Faraday before taking its mass adjoint.
            # The same trace map must appear in the DG lift and feedback.
            self.e_mass /= self.storage.e.rate_scale(self.edge_ids)
            scale = self.storage.h.rate_scale(self.h_ids)
            self.h_mass /= scale
            magnetic = diags(scale)
            self.faraday_shared = (magnetic @ self.faraday_shared).tocsr()
            self.faraday_exterior = (magnetic @ self.faraday_exterior).tocsr()
            if self.matching.weight:
                transform = trace_transform(self, edges, self.matching.weight)
                mass, lift = mass @ transform, lift @ transform
        inverse = diags(-1 / self.e_mass)
        self.curl = (inverse @ self.faraday_shared.T @ diags(self.h_mass)).tocsr()
        self.feedback = (inverse @ mass.T).tocsr()
        self.omega = self._exchange_filter(lift, grid.dt)
        self.magnetic_lift = lift
        self.sample_e = self._samples(op, grid, magnetic=False)
        self.sample_h = self._samples(op, grid, magnetic=True)

    def _trace_matrices(self, op, corners, dl):
        """Integrate each intersection once, using the same integral both ways."""
        u, v, w = op.axes
        edges = {}
        mass, lift = _Triplets(), _Triplets()
        coverage = {}
        # Corner coordinates are in Yee cells. Snap roundoff at shared nodes.
        close = abs(corners - np.rint(corners)) < 1e-8
        corners[close] = np.rint(corners[close])
        q = op.geometry_order
        geometry = Simplex(q, 2)
        quad, weights = leggauss((op.ref.order + 2 * q + 1) // 2)
        for k, face in op.yee:
            a, b = (face + 1) % 3, (face + 2) % 3
            start, end = corners[k, [a, b]]
            d = int(np.argmin(abs(end - start)))
            t = 1 - d
            axis, tangent = op.axes[d], op.axes[t]
            # Positive triangles have interior to the left of directed a -> b.
            normal = (1 - 2 * d) * np.sign(end[t] - start[t])
            side = int((self.hi if normal > 0 else self.lo)[axis])
            ids = np.flatnonzero(geometry.powers[:, face] == 0)
            ids = ids[np.argsort(geometry.powers[ids, b])]
            coords = (op.geometry_nodes[k, ids] - self.origin) / dl
            if np.any(abs(coords[:, d] - side) > 1e-8) or normal == 0:
                raise ValueError("Each 'yee' edge must face outwards on a rectangle side")
            low, high = sorted((start[t], end[t]))
            if op.spec.match_yee and (low != int(low) or high != low + 1):
                raise ValueError("match_yee requires one DG edge per Yee interval")
            # The lifting term is -n x E. Only one magnetic component is
            # driven per side: Ht for TM, and Hw for TE.
            h = 1 + t if self.tm else 2
            sign = normal * (1 - 2 * d) * (1 if self.tm else -1)
            nodes = 3 * (k * op.n + np.arange(op.n)) + h
            coverage.setdefault((axis, side), []).append((low, high))
            for i, x, p, length in _overlaps(start[t], end[t], coords[:, t], quad, weights):
                bary = np.zeros((len(p), 3))
                bary[:, a], bary[:, b] = 1 - x, x
                trace = np.column_stack((i + 1 - p, p - i)) if self.tm else np.ones((len(p), 1))
                cross = (op.ref.basis(bary).T * length) @ trace
                cross *= sign * dl[t]
                cell = np.zeros(3, dtype=int)
                cell[axis], cell[w] = side, op.mode.live_index
                columns = []
                for offset in range(trace.shape[1]):
                    cell[tangent] = i + offset
                    key = (w if self.tm else tangent, *cell)
                    columns.append(edges.setdefault(key, len(edges)))
                mass.append(nodes[:, None], columns, cross)
                scaled = op.inverse_mass[k, h] * (op.mass_inverse[k] @ cross)
                lift.append(nodes[:, None], columns, scaled)
        for axis, tangent in ((u, v), (v, u)):
            for side in (self.lo[axis], self.hi[axis]):
                end = self.lo[tangent]
                for low, high in sorted(coverage.get((axis, side), ())):
                    if abs(low - end) > 1e-8:
                        raise ValueError("The 'yee' edges must cover all four sides exactly once")
                    end = high
                if abs(end - self.hi[tangent]) > 1e-8:
                    raise ValueError("The 'yee' edges must cover all four sides exactly once")
        shape = (op.k * op.n * 3, len(edges))
        return list(edges), mass.csr(shape), lift.csr(shape)

    def _magnetic_samples(self, edges):
        """Count exterior cells contributing to each magnetic dual area."""
        unit = np.eye(3, dtype=int)
        axes = list(self.active_axes)
        lo, hi = self.lo[axes], self.hi[axes]

        def outside(cell):
            return int(np.any(cell[axes] < lo) or np.any(cell[axes] >= hi))

        weights = {}
        for c, *coords in edges:
            for axis in axes:
                if c == axis:
                    continue
                h = 3 - c - axis
                for cell in (np.array(coords), coords - unit[axis]):
                    fraction = outside(cell)
                    if self.tm:
                        # Normal H on the rectangle has half a dual area.
                        fraction = (fraction + outside(cell - unit[h])) / 2
                    if fraction:
                        weights[h, *cell] = fraction
        return list(weights), np.array(list(weights.values()))

    def _samples(self, op, grid, magnetic):
        """Sample the live interior Yee locations. Fields in holes stay zero."""
        axes = list(self.active_axes)
        keys, points, channels = [], [], []
        for channel, name in enumerate(op.components):
            if (name[0] == "H") != magnetic:
                continue
            component = "xyz".index(name[1])
            offset = np.eye(3)[component, axes] / 2
            if magnetic:
                offset = 0.5 - offset
            ranges = [
                np.arange(self.lo[a] + (delta == 0), self.hi[a]) for a, delta in zip(axes, offset)
            ]
            uv = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 2)
            coords = np.full((len(uv), 3), op.mode.live_index, dtype=int)
            coords[:, axes] = uv
            keys.extend((component, *cell) for cell in coords)
            points.extend(self.origin + (uv + offset) * np.asarray(grid.dl)[axes])
            channels.extend([channel] * len(uv))
        ids = _field_indices(keys, grid.Ex.shape)
        matrix = _Triplets()
        if keys:
            cells, bary = op.locate(np.asarray(points))
            rows = np.flatnonzero(cells >= 0)
            cols = (
                3 * (cells[rows, None] * op.n + np.arange(op.n)) + np.asarray(channels)[rows, None]
            )
            matrix.append(rows[:, None], cols, op.ref.basis(bary[rows]))
        return ids, matrix.csr((len(ids), op.k * op.n * 3))
