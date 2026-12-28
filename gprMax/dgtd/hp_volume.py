"""Packed GPU fields and low-storage histories for mixed-degree tetrahedra."""

import numpy as np


class PackedVolume:
    """Address native nodal values in cell order, with six fields per node.

    Only the sparse input/output rows touch the common high-order grid.
    Avoid building global sparse transfer matrices, including at export.
    """

    def __init__(self, op):
        self.hp = op.hp
        self.order = op.spec.order
        self.size = int(self.hp.offsets[-1]) * 6
        self.widths = np.diff(self.hp.offsets)
        if op.curved is not None:
            raise ValueError("Packed DGTD volumes require affine elements")

    def starts(self, cells):
        if np.any(self.widths[cells] != self.hp.n):
            raise ValueError("DGTD PML and incident-wave elements require the maximum degree")
        return self.hp.offsets[cells].astype(np.int32)

    def nodes(self, mask):
        """Node IDs of a possibly noncontiguous material/time tier."""
        return np.flatnonzero(np.repeat(mask, self.widths))

    def row(self, row, *, lift=False):
        """Restrict an observation as v B or a source as (R v.T).T."""
        from .hp import transfer
        from .native_ports import _row

        nodes, comp = divmod(row.indices, 6)
        cells, local = divmod(nodes, self.hp.n)
        degree = self.hp.orders[cells]
        start = 6 * self.hp.offsets[cells] + comp
        same = degree == self.order
        indices = [start[same] + 6 * local[same]]
        data = [row.data[same]]
        for p in np.unique(degree[~same]):
            active = degree == p
            B, R = transfer(3, int(p), self.order)
            coeff = (R.T if lift else B)[local[active]]
            indices.append((start[active, None] + 6 * np.arange(B.shape[1])).ravel())
            data.append((row.data[active, None] * coeff).ravel())
        return _row(np.concatenate(indices), np.concatenate(data), self.size)

    def expand(self, state, first, stop):
        """Interpolate a bounded slice of packed cells for legacy field readers."""
        from .hp import transfer

        offsets = self.hp.offsets[first:stop]
        degrees = self.hp.orders[first:stop]
        result = np.empty((len(offsets), self.hp.n, 6), dtype=state.dtype)
        for p in np.unique(degrees):
            active = degrees == p
            B = None if p == self.order else transfer(3, int(p), self.order)[0]
            n = self.hp.n if B is None else B.shape[1]
            values = state.reshape(-1, 6)[offsets[active, None] + np.arange(n)]
            result[active] = values if B is None else B @ values
        return result

    def write(self, group, state):
        k = len(self.widths)
        fields = group.create_dataset(
            "final_fields",
            shape=(k, self.hp.n, 6),
            dtype=state.dtype,
            compression="gzip",
            shuffle=True,
        )
        chunk = max(fields.chunks[0], (65536 // self.hp.n // fields.chunks[0]) * fields.chunks[0])
        for first in range(0, k, chunk):
            stop = min(first + chunk, k)
            values = self.expand(state, first, stop)
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite interpolated DGTD field")
            fields[first:stop] = values


class PackedStages:
    """Compact just the histories when other kernels require expanded fields."""

    def __init__(self, backend, op, state, rhs):
        hp = op.hp
        n = op.n
        rules = np.zeros((op.k, 4), dtype=np.int32)
        rules[:, 0] = hp.offsets[:-1]
        rules[:, 1] = np.diff(hp.offsets)
        tables = []
        count = 0
        for block in hp.blocks:
            ids, B, R = block.cells, block.B, block.R
            if count + B.size + R.size > np.iinfo(np.int32).max:
                raise ValueError("DGTD hp transfer table exceeds the GPU index range")
            rules[ids, 2] = count
            rules[ids, 3] = count + B.size
            if R.ndim == 3:
                rules[ids, 3] += np.arange(len(ids)) * B.size
            tables.extend((B.ravel(), R.ravel()))
            count += B.size + R.size
        self.backend, self.n = backend, n
        self.size = int(hp.offsets[-1]) * 6
        self.full = op.size
        self.tables = (n, backend.buffer(rules), backend.buffer(np.concatenate(tables)), state)
        self.table_bytes = rules.nbytes + state.dtype.itemsize * count
        self.rhs = rhs

    def _update(self, elements, first, second):
        size = 6 * self.n
        return self.backend.ab_kernel(
            "hp_update",
            self.full if elements is None else size * elements.size,
            "iPPPPPPPddd",
            *self.tables,
            0 if elements is None else elements,
            self.rhs,
            first,
            second,
            block_size=size,
        )

    def rk(self):
        return self._update(None, self.backend.zeros(self.size), 0)

    def ab(self, mean):
        past = self.backend.zeros(self.size), self.backend.zeros(self.size)

        def predict(ids, ratio=1, *, cells=False):
            count = ids.size * (6 * self.n if cells else 1)
            return self.backend.ab_kernel(
                "hp_predict",
                count,
                "iPPPPPPPiii",
                *self.tables,
                *past,
                mean,
                ids,
                int(cells),
                ratio,
            )

        def tier(group):
            elements = self.backend.buffer(group)
            update = self._update(elements, *past)
            return predict(elements, cells=True), lambda dt: update(0.0, 1.0, dt)

        return predict, tier
