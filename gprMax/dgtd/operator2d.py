"""Planar nodal Maxwell DG. The three active fields are interleaved per node.

Use cyclic (u, v, w) with w invariant. Both polarizations reduce to a scalar
S and an in-plane vector V. The scalar equation contains sign * curl(V),
and the vector equation contains sign * (-d_v S, d_u S). The sign is +1
for TM (S=Ew), -1 for TE (S=Hw). Assemble once in physical SI coordinates.
"""

from dataclasses import replace
from functools import cached_property

import numpy as np
from scipy.sparse import coo_matrix

from gprMax.impedance_surfaces import SurfaceImpedanceModel

from . import MAX_FIELD_ORDER, SUBGRID_INTEGRATORS
from .bulk import BulkMedia
from .geometry import quadrature
from .impedance2d import collect_samples, wall_rates
from .port_projection import triangle_locations, triangle_map
from .reference import Simplex, bernstein


class ReferenceTri(Simplex):
    """Nodal derivatives and counterclockwise edge nodes opposite each vertex."""

    def __init__(self, order):
        if not 1 <= order <= MAX_FIELD_ORDER:
            raise ValueError(f"DGTD triangular order must be in [1, {MAX_FIELD_ORDER}]")
        super().__init__(order, 2)
        self.edge = Simplex(order, 1)
        self.faces = np.array(
            [
                [
                    np.flatnonzero((self.powers[:, f] == 0) & (self.powers[:, (f + 2) % 3] == j))[0]
                    for j in range(order + 1)
                ]
                for f in range(3)
            ]
        )
        partial = np.zeros((3, self.count, self.count))
        for axis in range(3):
            used = self.powers[:, axis] > 0
            powers = self.powers[used].copy()
            powers[:, axis] -= 1
            partial[axis][:, used] = order * bernstein(self.nodes, powers)
        self.derivative = (partial[1:] - partial[0]) @ self.coeff
        self.lift = np.stack(
            [
                np.linalg.solve(self.mass, np.eye(self.count)[:, ids] @ self.edge.mass)
                for ids in self.faces
            ]
        )


def _topology(mesh):
    """Pair reversed local edges. Explicit interior walls split the two traces."""
    tags = {tuple(sorted(edge)): tag for edge, tag in zip(mesh.edge, mesh.edge_group)}
    seams = getattr(mesh, "virtual_seams", {})
    pending = {}
    plus = np.full((len(mesh.tri), 3), -1, dtype=np.int32)
    other = np.zeros_like(plus)
    walls = {}
    for k, tri in enumerate(mesh.tri):
        for f in range(3):
            a, b = tri[(f + 1) % 3], tri[(f + 2) % 3]
            key = (min(a, b), max(a, b))
            label = tags.get(key)
            if key in seams:
                if label == "yee":
                    raise ValueError("A matched aperture cannot replace a Yee coupling edge")
                if k not in seams[key]:
                    walls[k, f] = "pec"  # Cap the disconnected physical rear trace.
                    continue
                label = None
            if label is not None and label != "interface":
                walls[k, f] = label
            elif key in pending:
                j, g = pending.pop(key)
                plus[k, f], plus[j, g] = j, k
                other[k, f], other[j, g] = g, f
            else:
                pending[key] = k, f
    if pending:
        key = next(iter(pending))
        raise ValueError(f"Missing or unsupported DGTD edge condition {tags.get(key)!r} on {key}")
    return plus, other, walls


def _impedances(walls, boundaries, wall_models):
    """Resolve the scalar laws and reduce exact ideal limits before assembly."""
    models = dict(wall_models)
    for model in boundaries.values():
        if isinstance(model, SurfaceImpedanceModel):
            if model.ID in models and models[model.ID].model_hash != model.model_hash:
                raise ValueError(f"Conflicting DGTD impedance definitions for {model.ID!r}")
            models[model.ID] = model
    if reserved := models.keys() & {"pec", "pmc", "yee", "interface"}:
        raise ValueError(f"Reserved DGTD boundary names for impedance: {sorted(reserved)}")
    used = {}
    for edge, name in walls.items():
        if name in ("pec", "pmc", "yee"):
            continue
        model = models.get(name)
        if not isinstance(model, SurfaceImpedanceModel) or model.allow_active:
            raise ValueError(f"Unknown or active DGTD impedance on {name!r}")
        used[name] = model
        if model.is_pmc:
            walls[edge] = "pmc"
        elif not model.order and model.D == 0:
            walls[edge] = "pec"
    return used


def _geometry(mesh):
    ref = Simplex(mesh.geometry_order, 2)
    # Gmsh and the nodal basis enumerate corners and high-order points differently.
    distance = abs(ref.nodes[:, None] - mesh.bary).max(axis=-1)
    if distance.min(axis=1).max() > 1e-9:
        raise ValueError("Invalid reference coordinates in the triangle mesh")
    return mesh.points[mesh.tri_nodes[:, distance.argmin(axis=1)]]


class DGOperator2D:
    """Physical mass, wave speeds, topology and sparse weak curl including fluxes."""

    def __init__(self, mesh, spec, materials, wall_models, eps0, mu0):
        self.spec, self.mesh, self.mode = spec, mesh, spec.mode
        w = self.mode.invariant_axis
        u, v = (w + 1) % 3, (w + 2) % 3
        self.axes = u, v, w
        self.tm = self.mode.polarisation == "TM"
        self.sign = 1 if self.tm else -1
        self.scalar, self.vector = (0, (1, 2)) if self.tm else (2, (0, 1))
        ids = [w, 3 + u, 3 + v] if self.tm else [u, v, 3 + w]
        self.components = tuple("EH"[i // 3] + "xyz"[i % 3] for i in ids)
        self.ref = ReferenceTri(spec.order)
        self.k, self.n = len(mesh.tri), self.ref.count
        self.size = self.k * self.n * 3
        self.geometry_order = mesh.geometry_order
        self.xyz = mesh.points[mesh.tri]
        self.physical_count = getattr(mesh, "physical_count", self.k)
        self.virtual_guides = getattr(mesh, "virtual_guides", {})
        self.geometry_nodes = _geometry(mesh)
        self.uv = self.map(self.ref.nodes)[0]
        self.plus, self.other, self.walls = _topology(mesh)
        self.wall_models = _impedances(self.walls, spec.boundaries, wall_models)
        self.yee = [edge for edge, tag in self.walls.items() if tag == "yee"]
        self.centered = spec.time_integrator in SUBGRID_INTEGRATORS
        self.pml_nodes = np.zeros((self.k, self.n), bool)
        self.pml_interior = None

        # Physical group names have already been resolved by the mesh reader.
        names, groups = np.unique(mesh.tri_group, return_inverse=True)
        self.bulk = BulkMedia(
            {"tet_group": groups.ravel(), "tet_names": names},
            replace(spec, materials={}),
            materials,
            eps0,
            mu0,
        )
        self.medium = self.bulk.medium
        self.inverse_mass = self.bulk.inverse_mass(np.arange(self.k))[:, ids]
        losses = np.array(
            [[axis.se for axis in axes] + [axis.sm for axis in axes] for axes in self.bulk.axes]
        )
        self.gamma = self.inverse_mass * losses[self.bulk.groups][:, ids]
        self.impedance = self.medium[:, 4] if self.tm else 1 / self.medium[:, 4]
        # Assembly also supplies the physical masses, perimeter and wall samples.
        _ = self.curl
        self.wall_rate = wall_rates(self) if self.wall_samples and not self.centered else None
        self.dt_limits = self.element_step_limits()
        self.dt_limit = self.dt_limits.min()
        if not np.isfinite(self.dt_limit) or self.dt_limit <= 0:
            raise ValueError("Invalid time step on DGTD triangle mesh")

    def map(self, bary, cells=slice(None)):
        """Return coordinates and reference tangent rows at common barycentric points."""
        if self.geometry_order == 1:
            xyz = self.xyz[cells]
            jac = xyz[:, 1:] - xyz[:, :1]
            return bary @ xyz, np.broadcast_to(jac[:, None], (len(xyz), len(bary), 2, 2))
        return triangle_map(self.geometry_nodes[cells], bary)

    def locate(self, uv):
        """Return a containing triangle (-1 for a hole) and barycentric coordinates."""
        if self.geometry_order == 1:
            # The same bounded Newton search is exact for a degree-elevated line.
            return triangle_locations(Simplex(2, 2).nodes @ self.xyz[: self.physical_count], np.asarray(uv))
        return triangle_locations(self.geometry_nodes[: self.physical_count], np.asarray(uv))

    def edge_geometry(self, face, coordinate):
        """Return edge positions, arc metric and unit CCW tangent at points in [0, 1]."""
        bary = np.zeros((len(coordinate), 3))
        a, b = (face + 1) % 3, (face + 2) % 3
        bary[:, a], bary[:, b] = 1 - coordinate, coordinate
        points, jac = self.map(bary)
        tangent = (np.eye(3)[b, 1:] - np.eye(3)[a, 1:]) @ jac
        metric = np.linalg.norm(tangent, axis=-1)
        if np.any(metric <= 0):
            raise ValueError("Degenerate mapped DG edge")
        return points, metric, tangent / metric[..., None]

    def _volume(self):
        """Integrate mapped mass and test-function times physical trial derivatives."""
        ref = self.ref
        if self.geometry_order == 1 and ref.order >= 5:
            # For an affine cell the metric is constant. Use the exact
            # simplex mass and avoid a (cell, quadrature, node) workspace
            # and a dense mass inversion per cell at high field order.
            jac = self.xyz[:, 1:] - self.xyz[:, :1]
            det = np.linalg.det(jac)
            if np.any(det <= 0) or not np.isfinite(det).all():
                raise ValueError("Nonpositive Jacobian on a DGTD triangle")
            self.mass = det[:, None, None] * ref.mass
            self.mass_inverse = np.linalg.inv(ref.mass) / det[:, None, None]
            return np.einsum("kai,imn->akmn", np.linalg.inv(jac), ref.derivative)

        bary, weight = quadrature(2, 2 * (ref.order + self.geometry_order))
        basis = ref.basis(bary)
        _, jac = self.map(bary)
        det = np.linalg.det(jac)
        if self.geometry_order > 1:
            # A mapping can fold at a vertex outside the interior quadrature rule.
            _, node_jac = self.map(self.mesh.bary)
            if not np.all(np.linalg.det(node_jac) > 0):
                raise ValueError("Nonpositive Jacobian at a triangle geometry node")
        if np.any(det <= 0) or not np.isfinite(det).all():
            raise ValueError("Nonpositive Jacobian on a DGTD triangle")
        self.mass = basis.T @ ((det * weight)[..., None] * basis)
        self.mass_inverse = np.linalg.inv(self.mass)
        # Adjugate cancels the determinant in the physical derivative.
        ds, dt = basis @ ref.derivative
        gradient = []
        for a, sign in ((1, 1), (0, -1)):
            physical = jac[..., 1, a, None] * ds - jac[..., 0, a, None] * dt
            gradient.append(sign * self.mass_inverse @ (basis.T @ (weight[:, None] * physical)))
        return gradient

    @cached_property
    def curl(self):
        """Assemble the common-order curl, which hp can drop after projection."""
        self.wall_samples = []
        du, dv = self._volume()
        scalar, (u, v) = self.scalar, self.vector
        node = np.arange(self.k * self.n, dtype=np.int32).reshape(self.k, self.n)

        try:
            from gprMax.cython.dgtd_assembly import CurlRows

            builder = CurlRows(self.k, self.n, self.ref.order + 1)
            add = builder.add
        except (ImportError, OverflowError):
            # Source-only installations and matrices requiring 64-bit
            # indices can still use SciPy's coordinate assembly.
            builder = None
            rows, cols, values = [], [], []

            def add(block, column_nodes, out, source):
                k, i, j = np.nonzero(block)
                rows.append(3 * node[k, i] + out)
                cols.append(3 * column_nodes[k, j] + source)
                values.append(block[k, i, j])

        for component, matrix in ((u, -self.sign * dv), (v, self.sign * du)):
            add(matrix, node, scalar, component)
            add(matrix, node, component, scalar)

        self.perimeter = np.zeros(self.k)
        rule, weights = quadrature(1, 2 * (self.ref.order + self.geometry_order) + 2)
        basis = self.ref.edge.basis(rule)
        for f, face in enumerate(self.ref.faces):
            _, metric, tangent = self.edge_geometry(f, rule[:, 1])
            self.perimeter += metric @ weights
            neighbor = self.plus[:, f]
            right = np.maximum(neighbor, 0)
            other = self.ref.faces[self.other[:, f], ::-1]
            columns = node[right[:, None], other]
            lift = self.mass_inverse[:, :, face] @ basis.T
            lift *= (metric * weights)[:, None, :]
            if self.wall_models:
                collect_samples(self, f, basis, tangent, lift)
            flux = self._flux(f, tangent, right)
            for (out, source), coefficient in flux.items():
                if not np.any(coefficient):
                    continue
                block = (lift * coefficient[:, None, :]) @ basis
                add(-block, node[:, face], out, source)
                block[neighbor < 0] = 0
                add(block, columns, out, source)
        if builder is not None:
            return builder.finish()
        matrix = coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.size, self.size),
        ).tocsr()
        matrix.eliminate_zeros()
        return matrix

    def _flux(self, face, tangent, right):
        """Map jumps (exterior minus interior) to the signed scalar/vector fluxes.

        A boundary has zero exterior data. Project out only the constrained
        tangential component. The impedance penalty vanishes for centered Verlet.
        """
        zl, zr = self.impedance, self.impedance[right]
        ss, sv = 1 / (zl + zr), zr / (zl + zr)
        vs, vv = zl / (zl + zr), zl * zr / (zl + zr)
        for k in np.flatnonzero(self.plus[:, face] < 0):
            tag = self.walls[k, face]
            if tag in self.wall_models and not self.centered:
                # Preserve the outgoing E_t + Z q with E_t* = D q*.
                # TE swaps the scalar and vector roles of E and H.
                z, d = self.medium[k, 4], self.wall_models[tag].D
                a, b = 1 / (z + d), d / (z + d)
                direct = (a, b, z * a, z * b)
                ss[k], sv[k], vs[k], vv[k] = direct if self.tm else direct[::-1]
                continue
            # The centered shear supplies the impedance voltage separately.
            electric = tag != "pmc"
            if electric == self.tm:
                ss[k], sv[k], vs[k], vv[k] = 1 / zl[k], 0, 1, 0
            else:
                ss[k], sv[k], vs[k], vv[k] = 0, 1, 0, zl[k]
        if self.centered:
            ss[:] = vv[:] = 0
            inside = self.plus[:, face] >= 0
            sv[inside] = vs[inside] = 0.5
        s = self.scalar
        blocks = {(s, s): ss[:, None]}
        for i, a in enumerate(self.vector):
            t = tangent[:, :, i]
            blocks[s, a] = self.sign * sv[:, None] * t
            blocks[a, s] = self.sign * vs[:, None] * t
            for j, b in enumerate(self.vector):
                blocks[a, b] = vv[:, None] * t * tangent[:, :, j]
        return blocks

    def element_step_limits(self, damping=0.0):
        """Trace mass relative to cell mass bounds wave and dissipative rates."""
        speed = np.sqrt(self.medium[:, 0] * self.medium[:, 1])
        area = self.mass.sum(axis=(1, 2))
        # Inradius = 2A/L. The degree-dependent edge trace constant on the
        # unit triangle is (p+1)(p+2). Account for local metric distortion.
        hp = getattr(self, "hp", None)
        p = self.ref.order if hp is None else hp.orders
        rate = speed * self.perimeter / (2 * area) * ((p + 1) * (p + 2) / 2)
        if self.geometry_order > 1:
            _, jac = self.map(quadrature(2, 2 * self.geometry_order)[0])
            rate *= 2 * area / np.linalg.det(jac).min(axis=1)
        rate += self.gamma.max(axis=1) + self.bulk.rate + damping
        if self.wall_rate is not None:
            rate += self.wall_rate
        return self.spec.courant / rate

    def energy(self, fields):
        """Electromagnetic field energy in joules per invariant metre."""
        return 0.5 * np.sum(fields * (self.mass @ fields) / self.inverse_mass[:, None, :])
