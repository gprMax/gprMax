"""Mixed-degree triangle clocks and standalone Maxwell field storage.

The full operator is assembled on the common upper-degree space. Each
neighbour uses the same physical edge rule, including on curved edges.
P interpolates each local polynomial onto that space. R is its adjoint
in the physical mass inner product. Thus R A P applies the shared flux
with an independent mass lift on each side, and preserves the centered
and upwind energy identities. Only the reduced operator is time stepped.
"""

from functools import cached_property

import numpy as np
from scipy import sparse


def protected_dofs(op, dofs):
    """Locate full-degree wave and port rows in a packed triangular volume."""
    cells, local = divmod(dofs, 3 * op.n)
    if (op.hp.orders[cells] != op.spec.order).any():
        raise ValueError("DGTD incident traces require full-degree triangles")
    return 3 * op.hp.offsets[cells] + local


def pin_terminal_clocks(op, objects, strides):
    """Include each full voltage gap in the fine tier before comparing mesh costs."""
    if strides is None:
        return
    from gprMax.user_objects.cmds_multiuse import VoltageSource

    from .voltage2d import terminal_rows

    for obj in objects:
        if isinstance(obj, VoltageSource):
            strides[terminal_rows(op, obj)[0]] = 1


class PlanarSpace:
    """Compact field indexing with element-local material histories."""

    def __init__(self, op):
        self.op = op
        hp = op.hp
        self.offsets = hp.offsets
        counts = np.diff(self.offsets)
        self.owner = np.repeat(np.arange(op.k, dtype=np.int32), counts)
        self.size = 3 * len(self.owner)
        self.prolong = sparse.kron(hp.prolongation, sparse.eye(3), format="csr")
        if np.any(op.pml_nodes.any(axis=1) & (counts != op.n)):
            raise ValueError("Every 2D hp PML triangle must retain the full field order")

    @cached_property
    def restrict(self):
        return sparse.kron(self.op.hp.restriction, sparse.eye(3), format="csr")

    def release_assembly(self, *, incident):
        """Free host assembly matrices after binding all source and terminal rows."""
        del self.op.curl, self.op.hp.matrices
        if not incident:
            del self.restrict

    def nodes(self, cells, max_nodes):
        """Packed node indices of all triangles sharing a material law."""
        indices = self.offsets[cells, None] + np.arange(max_nodes)
        return indices[indices < self.offsets[cells + 1, None]]

    def walls(self, feedback, history):
        """Each dynamic wall still owns one history per physical quadrature point."""
        n = self.prolong.shape[0]
        history = sparse.hstack((history[:, :n] @ self.prolong, history[:, n:]), format="csr")
        return self.restrict @ feedback, history

    def terminals(self, terminals):
        """Use the projected gap average and its mass dual on the active nodes."""
        for i, (obj, rows) in enumerate(terminals.gaps):
            cells, length, voltage, lift, _ = rows
            voltage = (voltage @ self.prolong).tocsr()
            lift = (lift @ self.restrict.T).tocsr()
            beta = float((voltage @ lift.T)[0, 0])
            if not np.isfinite(beta) or beta <= 0:
                raise ValueError("Unresolved 2D hp voltage terminal")
            terminals.gaps[i] = (obj, (cells, length, voltage, lift, beta))
