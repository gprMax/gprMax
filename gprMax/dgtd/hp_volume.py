"""Packed CUDA histories for a mixed-degree tetrahedral volume.

The flux, material and observation kernels address one expanded state. The
low-storage RK residual and both AB sample arrays only need the active
polynomial coefficients. The update kernel restricts rates to those
coefficients and interpolates the increment to the common nodal grid.
"""

import numpy as np


class PackedStages:
    """Share read-only transfer tables across RK startup and all AB tiers."""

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
                raise ValueError("DGTD hp transfer table exceeds CUDA index range")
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
        self.table_bytes = rules.nbytes + 8 * count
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
