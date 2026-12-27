"""Local dispersive histories and Cartesian PML for the planar Maxwell system."""

import numpy as np
from scipy import sparse

from .bulk import pole_matrices
from .pml_profiles import Profiles, slabs
from .traces2d import port_line


def pml_profile(op, objects, thickness, *, virtual_only=False):
    """Return nodal stretch rates in 1/s. Stretch only the two physical axes."""
    from gprMax.user_objects.cmds_multiuse import EigenmodePort

    widths = np.array(thickness, dtype=float, copy=True).reshape(2, 3)
    op.pml_profiles = profiles = Profiles(objects)
    op.pml_slabs = [] if virtual_only else slabs(objects, profiles, op.mode)
    u, v, w = op.axes
    widths[:, w] = 0
    for obj in objects:
        if not virtual_only and isinstance(obj, EigenmodePort) and "pml_backing" in obj.kwargs:
            a, b, sign = port_line(obj, op.mode)
            axis = (u, v)[np.flatnonzero(a == b)[0]]
            side = int(sign < 0)
            widths[side, axis] = max(widths[side, axis], obj.kwargs["pml_backing"])
    lo, hi = np.asarray(op.spec.bounds)[:, [u, v]]
    if np.any(widths[:, [u, v]].sum(axis=0) >= hi - lo):
        raise ValueError("Opposing 2D PMLs must leave a physical interior")
    op.pml_interior = (lo + widths[0, [u, v]], hi - widths[1, [u, v]])
    rates = np.zeros_like(op.uv)
    # Integral of a cubic taper across one layer gives an amplitude decay
    # exp(-8) at normal incidence in vacuum, before the return journey.
    c = 1 / np.sqrt(op.bulk.eps0 * op.bulk.mu0)
    for i, axis in enumerate((u, v)):
        for side, distance in enumerate((op.uv[..., i] - lo[i], hi[i] - op.uv[..., i])):
            d = widths[side, axis]
            if d:
                rates[..., i] += profiles.default.rates(1 - distance / d, 32 * c / d, nodal=True)
    for slab in op.pml_slabs:
        slab.fit(op, op.pml_interior)
        rates[slab.cells, :, slab.axis] = slab.rates(op.uv[slab.cells], 32 * c / slab.width)
    # The auxiliary coordinates can coincide with physical PML. Stretch
    # each guide only along its own propagation axis, measured from its seam.
    rates[op.physical_count:] = 0
    for number, guide in op.virtual_guides.items():
        cells, axis = guide.elements, guide.axis
        depth = guide.sign * (guide.origin - op.uv[cells, :, axis])
        d = guide.pml * guide.spacing
        onset = (guide.length - guide.pml) * guide.spacing
        rates[cells, :, axis] = profiles.port(number).rates(
            (depth - onset) / d, 32 * c / d, nodal=True
        )
    op.pml_nodes = np.any(rates > 0, axis=-1)
    return widths, rates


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
            curl = op.curl
            inverse = self.inverse
            loss = np.broadcast_to(op.gamma[:, None], self.inverse.shape).ravel()
        curl = curl.multiply(inverse.ravel()[:, None]).tocsr()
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
        self.blocks.insert(0, curl - sparse.diags(loss, shape=curl.shape))
        self.entries = []
        self._pml(rates, curl)
        self._poles()
        matrix = sparse.vstack(self.blocks, format="csr")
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

    def _pml(self, rates, curl):
        # Laplace stretches a_i=1+d_i/s. Tangential component i sees a_i/a_j
        # times its curl. The axial component sees 1/(a_u a_v), implemented
        # by cascading two first-order filters so d_u=d_v remains regular.
        nodes = np.flatnonzero(self.op.pml_nodes)
        if not len(nodes):
            return
        d = rates.reshape(-1, 2)[nodes].T
        if self.space is not None:
            # PML triangles retain their original local nodes and clocks.
            cells, local = divmod(nodes, self.op.n)
            nodes = self.space.offsets[cells] + local
        for i, comp in enumerate(self.op.vector):
            field = 3 * nodes + comp
            aux = self._allocate(field, curl[field])
            self._add(aux, aux, -d[1 - i])
            self._add(field, aux, d[i] - d[1 - i])
        field = 3 * nodes + self.op.scalar
        first = self._allocate(field, curl[field])
        second = self._allocate(field, curl[field])
        for row in (first, second, field):
            self._add(row, first, -d[0])
        for row in (second, field):
            self._add(row, second, -d[1])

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
