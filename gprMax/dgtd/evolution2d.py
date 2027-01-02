"""Local dispersive histories and Cartesian PML for the planar Maxwell system."""

import numpy as np
from scipy import sparse

from .bulk import pole_matrices
from .geometry import quadrature
from .pml_profiles import Profiles, slabs
from .reference import Simplex


def pml_profile(op, objects, thickness, *, virtual_only=False):
    """Set the active layers and return stretch rates in 1/s for clock selection."""
    widths = np.array(thickness, dtype=float, copy=True).reshape(2, 3)
    op.pml_profiles = profiles = Profiles(objects)
    op.pml_slabs = [] if virtual_only else slabs(objects, profiles, op.mode)
    u, v, w = op.axes
    widths[:, w] = 0
    lo, hi = np.asarray(op.spec.bounds)[:, [u, v]]
    for i, axis in enumerate((u, v)):
        total = widths[:, axis].sum()
        if total >= hi[i] - lo[i]:
            raise ValueError(
                f"Opposing 2D PMLs must leave a physical interior. The {'xyz'[axis]} layers "
                f"total {total:g} m for a span of {hi[i] - lo[i]:g} m. Choose smaller "
                "PMLThickness(thickness_m=...) values in metres or supply Discretisation "
                "to convert cell counts with a known spacing."
            )
    op.pml_interior = (lo + widths[0, [u, v]], hi - widths[1, [u, v]])
    op.pml_widths = widths
    for slab in op.pml_slabs:
        slab.fit(op, op.pml_interior)
    # Reversed profiles can peak inside a cut triangle. Bound them for the
    # standalone clock, but return actual nodal values for coupled guides.
    points = op.uv
    curved = not virtual_only and op.geometry_order > 1 and widths.any()
    if curved:
        # Include a curved edge that crosses the entrance between field nodes.
        # The Bernstein control points enclose the mapped triangle.
        points = Simplex(op.geometry_order, 2).coeff @ op.geometry_nodes
    rates = _stretch_rates(op, points, np.arange(op.k), nodal=True, bound=not virtual_only)
    if curved:
        rates = np.broadcast_to(rates.max(axis=1, keepdims=True), op.uv.shape)
    op.pml_nodes = np.any(rates > 0, axis=-1)
    return widths, rates


def check_pml_mesh(op, widths):
    """Catch entirely unresolved outer strips on fixed or size-limited meshes."""
    if not widths.any():
        return
    bounds = np.asarray(op.spec.bounds)
    for side, axis in zip(*np.nonzero(widths)):
        width = widths[side, axis]
        tol = 1e-8 * (bounds[1, axis] - bounds[0, axis])
        xyz = op.xyz[: op.physical_count, :, op.axes.index(axis)]
        distance = abs(xyz - bounds[side, axis])
        wall = np.count_nonzero(distance <= tol, axis=1) >= 2
        if wall.any() and not np.any(distance[wall].max(axis=1) <= width + tol):
            raise ValueError(
                f"DGTD PML on {'xyz'[axis]}{side} ({width:g} m) contains no complete "
                "triangle adjoining the outer boundary. This under-resolved layer can "
                "amplify fields. Refine the mesh at that boundary, fit mesh edges at "
                "the PML entrance or increase PMLThickness(thickness_m=...)."
            )


def _stretch_rates(op, uv, cells, *, nodal=False, bound=False):
    """Sample the physical, slab and matched-guide profiles at common points."""
    rates = np.zeros_like(uv)
    lo, hi = np.asarray(op.spec.bounds)[:, op.axes[:2]]
    # Integral of a cubic taper across one layer gives an amplitude decay
    # exp(-8) at normal incidence in vacuum, before the return journey.
    c = 1 / np.sqrt(op.bulk.eps0 * op.bulk.mu0)
    for i, axis in enumerate(op.axes[:2]):
        for side, distance in enumerate((uv[..., i] - lo[i], hi[i] - uv[..., i])):
            d = op.pml_widths[side, axis]
            if d:
                rates[..., i] += op.pml_profiles.default.rates(
                    1 - distance / d, 32 * c / d, nodal=nodal, bound=bound
                )
    for slab in op.pml_slabs:
        rows = np.isin(cells, slab.cells)
        rates[rows, :, slab.axis] = slab.rates(uv[rows], 32 * c / slab.width, bound=bound)
    # The auxiliary coordinates can coincide with physical PML. Stretch
    # each guide only along its own propagation axis, measured from its seam.
    rates[cells >= op.physical_count] = 0
    for number, guide in op.virtual_guides.items():
        rows, axis = np.isin(cells, guide.elements), guide.axis
        depth = guide.sign * (guide.origin - uv[rows, :, axis])
        d = guide.pml * guide.spacing
        onset = (guide.length - guide.pml) * guide.spacing
        rates[rows, :, axis] = op.pml_profiles.port(number).rates(
            (depth - onset) / d, 32 * c / d, nodal=nodal, bound=bound
        )
    return rates


def _stretch_matrices(op, rates, cells):
    """Yield physical L2 projections of d_u, d_v and d_u d_v in bounded batches.

    A diagonal matrix of nodal samples need not dissipate energy in the DG
    mass inner product. Integrate the weighted mass with positive weights,
    including on triangles that straddle the entrance to the layer.
    """
    q = op.geometry_order
    degree = op.ref.order
    if op.pml_interior is not None:
        degree = q * max([3] + [profile.order for profile in op.pml_profiles.by_id.values()])
    # Two basis functions, the product of two profiles and the Jacobian.
    bary, weight = quadrature(2, 2 * (op.ref.order + degree + q - 1))
    basis = op.ref.basis(bary)
    batch = max(1, min(256, 65536 // len(bary)))
    for start in range(0, len(cells), batch):
        part = cells[start : start + batch]
        uv, jac = op.map(bary, part)
        det = np.linalg.det(jac)
        if not np.all(det > 0):
            raise ValueError("Nonpositive Jacobian in a 2D DGTD PML triangle")
        if op.pml_interior is None:
            # Direct assembly from a prescribed nodal profile.
            d = np.maximum(basis @ rates[part], 0)
        else:
            d = _stretch_rates(op, uv, part)

        def project(values):
            weighted = (det * weight * values)[..., None] * basis
            return op.mass_inverse[part] @ (basis.T @ weighted)

        yield part, project(d[..., 0]), project(d[..., 1]), project(d.prod(axis=2))


class Evolution2D:
    """Assemble dX/dt = AX + drive with only the required auxiliary rows.

    X begins with the interleaved three-component nodal fields. Every history
    inherits the time step of the triangle owning its field degree of freedom.
    """

    def __init__(self, op, rates):
        self.op = op
        self.inverse = np.broadcast_to(op.inverse_mass[:, None], (op.k, op.n, 3))
        self.space = None
        if getattr(op, "hp", None) is not None and op.hp.active:
            from .hp2d import PlanarSpace

            self.space = PlanarSpace(op)
            owner = self.space.owner
            curl = self.space.restrict @ op.curl @ self.space.prolong
            inverse = op.inverse_mass[owner]
            loss = op.gamma[owner].ravel()
        else:
            owner = np.repeat(np.arange(op.k, dtype=np.int32), op.n)
            curl = op.curl.copy()
            inverse = self.inverse
            loss = np.broadcast_to(op.gamma[:, None], self.inverse.shape).ravel()
        # Scale the private CSR rows directly. Sparse broadcasting would
        # first build a full coordinate matrix for every candidate.
        scale = inverse.ravel()
        chunk = 32768
        for start in range(0, len(scale), chunk):
            ptr = curl.indptr[start : start + chunk + 1]
            factors = np.repeat(scale[start : start + chunk], np.diff(ptr))
            curl.data[ptr[0] : ptr[-1]] *= factors
        curl.sort_indices()
        self.blocks = []
        self.owners = [np.repeat(owner, 3)]
        self.size = self.field_size = len(self.owners[0])
        if op.wall_samples:
            from .impedance2d import explicit_histories

            feedback, history, owners = explicit_histories(op)
            if self.space is not None:
                feedback, history = self.space.walls(feedback, history)
            curl = sparse.hstack((curl, feedback), format="csr")
            self.blocks.append(history)
            self.owners.append(owners)
            self.size += len(owners)
        field = curl - sparse.diags(loss, shape=curl.shape) if np.any(loss) else curl
        self.blocks.insert(0, field)
        self.entries = []
        self.history_slices = [slice(self.field_size, self.size)] if self.size > self.field_size else []
        self._pml(rates, curl)
        first = self.size
        self._poles()
        if self.size > first:
            self.history_slices.append(slice(first, self.size))
        # Avoid copying a full trial matrix just to stack one block.
        matrix = (
            self.blocks[0] if len(self.blocks) == 1 else sparse.vstack(self.blocks, format="csr")
        )
        matrix.resize(self.size, self.size)
        if self.entries:
            rows, columns, data = (np.concatenate(v) for v in zip(*self.entries))
            matrix += sparse.coo_matrix((data, (rows, columns)), shape=matrix.shape)
        matrix.sort_indices()
        self.matrix = matrix
        self.owners = np.concatenate(self.owners)
        del self.blocks, self.entries

    def _allocate(self, field, initial=None):
        self.owners.append(self.owners[0][field])
        ids = np.arange(self.size, self.size + len(field), dtype=np.int32)
        self.size += len(field)
        if initial is None:
            initial = sparse.csr_matrix((len(field), self.blocks[0].shape[1]))
        self.blocks.append(initial)
        return ids

    def _add(self, rows, columns, value):
        if np.any(value):
            self.entries.append((rows, columns, np.broadcast_to(value, rows.shape)))

    def _add_blocks(self, rows, columns, blocks):
        cell, i, j = np.nonzero(blocks)
        self._add(rows[cell, i], columns[cell, j], blocks[cell, i, j])

    def _pml(self, rates, curl):
        # With stretches a_i=1+d_i/s, tangential component i sees a_i/a_j
        # times its curl. The axial component sees 1/(a_u a_v). As in 3D,
        # integrate the product directly so swapping u and v is immaterial.
        op = self.op
        cells = np.flatnonzero(op.pml_nodes.any(axis=1))
        if not len(cells):
            return
        for part, du, dv, product in _stretch_matrices(op, rates, cells):
            # PML triangles retain their full local basis under hp refinement.
            offsets = part * op.n if self.space is None else self.space.offsets[part]
            nodes = offsets[:, None] + np.arange(op.n)
            for comp, di, dj in zip(op.vector, (du, dv), (dv, du)):
                field = 3 * nodes + comp
                aux = self._allocate(field.ravel(), curl[field.ravel()]).reshape(field.shape)
                self._add_blocks(aux, aux, -dj)
                self._add_blocks(field, aux, di - dj)

            # v' = curl - (D_u + D_v) v - w, w' = D_uv v. Only corners need w.
            field = 3 * nodes + op.scalar
            aux = self._allocate(field.ravel(), curl[field.ravel()]).reshape(field.shape)
            corner = product.any(axis=(1, 2))
            history = self._allocate(field[corner].ravel()).reshape(-1, op.n)
            self._add_blocks(history, aux[corner], product[corner])
            for row in (aux, field):
                self._add_blocks(row, aux, -du - dv)
                self._add(row[corner].ravel(), history.ravel(), -1)

    def _poles(self):
        op = self.op
        for group, axes in enumerate(op.bulk.axes):
            cells = np.flatnonzero(op.bulk.groups == group)
            for i, component in enumerate(op.components):
                if not component.startswith("E"):
                    continue
                material = axes["xyz".index(component[1])]
                for pe, pp, pu, ue, up, uu in pole_matrices(material):
                    if self.space is None:
                        nodes = (cells[:, None] * op.n + np.arange(op.n)).ravel()
                    else:
                        nodes = self.space.nodes(cells, op.n)
                    field = 3 * nodes + i
                    p = self._allocate(field)
                    u = self._allocate(field) if pu else None
                    for column, dp, du in ((field, pe, ue), (p, pp, up), (u, pu, uu)):
                        if column is not None:
                            self._add(p, column, dp)
                            self._add(field, column, -dp)
                            if u is not None:
                                self._add(u, column, du)

    def drive(self, forcing, sources, time):
        """Apply integrated electric and magnetic forcing to physical rows."""
        if self.space is None:
            rhs = forcing[: self.op.size].reshape(self.inverse.shape)
        else:
            if not hasattr(self, "_full_rhs"):
                self._full_rhs = np.empty(self.inverse.shape)
            rhs = self._full_rhs
        rhs.fill(0)
        for source in sources:
            source.add(rhs, time)
        rhs *= self.inverse
        if self.space is not None:
            forcing[: self.field_size] = self.space.restrict @ rhs.ravel()
