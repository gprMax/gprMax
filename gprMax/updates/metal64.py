"""Binary64 Yee curls on Metal with host access to coherent field storage."""

import numpy as np

from gprMax.dgtd.metal import Metal, _Field


class Metal64(Metal):
    """One ordered GPU queue per hybrid grid, including matched auxiliary grids."""

    def __init__(self, op, device, queue, storage, options):
        super().__init__(op, device, queue, storage, options)
        self.fields = {}
        self.wall = None
        self.modal = None

    def allocate(self, grid):
        """Allocate before the first receiver, precursor or guide binds the fields."""
        shape = tuple(int(n) + 1 for n in (grid.nx, grid.ny, grid.nz))
        for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            field = self.zeros(int(np.prod(shape)))
            self.fields[name] = field
            setattr(grid, name, field.get().reshape(shape))

    def sync(self):
        self.submit()
        self.queue.synchronise()

    def zeros(self, size):
        words = super().zeros(2 * size)
        return _Field(self, words.buffer, (size,), dtype=np.float64)

    def buffer(self, array):
        values = np.asarray(array)
        if values.dtype.kind == "f":
            bits = np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)
            raw = super().buffer(bits)
            return _Field(self, raw.buffer, raw.shape, dtype=np.float64)
        return super().buffer(values)

    def bind_wall(self, grid):
        """Split output and convergence must see the new wall histories."""
        if self.wall is None and getattr(grid, "impedance_surfaces", None) is not None:
            from .metal_impedance64 import Impedance64

            self.wall = Impedance64(self, grid)

    def bind_modal(self, grid):
        """Refresh source sheets after a study switches the active port or modes."""
        self.modal = None
        if grid.eigenmodesources or grid.eigenmodeports:
            from .metal_modal64 import Modal64

            self.modal = Modal64(self, grid)

    def bind(self, updates):
        grid = updates.grid
        self.bind_wall(grid)
        self.bind_modal(grid)
        bulk = updates.bulk_coefficients
        shape = (grid.nx, grid.ny, grid.nz)
        count = int(grid.Ex.size)
        if count > np.iinfo(np.int32).max:
            raise ValueError("Hybrid Metal Yee field exceeds the per-component index range")
        self.ids = ids = self.buffer(bulk.ID)
        self.curls = []
        for electric, coefficients in ((False, bulk.updatecoeffsH), (True, bulk.updatecoeffsE)):
            coeff = self.buffer(coefficients)
            actions = []
            for c in range(3):
                mode = updates.mode2d
                if mode >= 0 and ((mode % 3 == c) != (electric == (mode < 3))):
                    continue
                a, b = (c + 1) % 3, (c + 2) % 3
                target, source = ("E", "H") if electric else ("H", "E")
                actions.append(self.kernel(
                    "yee_curl64", count, ids, coeff, self.fields[target + "xyz"[c]],
                    self.fields[source + "xyz"[b]], self.fields[source + "xyz"[a]],
                    *map(int, shape), c, int(electric), int(mode >= 0),
                ))
            self.curls.append(actions)

    def curl(self, electric):
        for dispatch in self.curls[int(electric)]:
            dispatch()
        self.sync()
