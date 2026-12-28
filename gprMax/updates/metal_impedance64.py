"""Binary64 Metal kernels for split Faraday rows and sparse Yee impedance edges."""

import numpy as np


def _addresses(rows, trace, shape):
    """Encode the three dense fields followed by their independent side samples."""
    stride = np.prod(shape)
    values = rows[:, 0].astype(np.int64) * stride + np.ravel_multi_index(rows[:, 1:4].T, shape)
    if trace is not None:
        extra = trace >= 0
        values[extra] = 3 * stride + trace[extra]
    return values.astype(np.uint64)


class Impedance64:
    """Share the CPU boundary layout with the emulated binary64 edge solve.

    The CPU applies the same aperture holds and linear PML and modal corrections
    as in a CPU solve. In particular it needs the live states in original order.
    """

    def __init__(self, device, grid):
        self.grid, self.device = grid, device
        self.system = wall = grid.impedance_surfaces
        self.magnetic = self.electric = None
        self.states = {}
        if not wall.edge_count:
            return
        if wall.edge_runtime.dtype != np.float64:
            raise ValueError("Binary64 Metal impedance kernels require double-precision fields")
        split = wall.split
        # Keep the previous buffers alive until all live views have moved.
        # The system outlives an update object on geometry-fixed scans.
        storage = []

        def shared(owner, name):
            values = getattr(owner, name)
            field = device.buffer(values)
            storage.append(field.buffer)
            shared_values = field.get().reshape(values.shape)
            setattr(owner, name, shared_values)
            if values.size:
                self.states[id(shared_values)] = field
            return field

        state_y = shared(wall, "state_y")
        state_p = shared(wall, "state_p")
        extra_e = extra_h = device.zeros(1)
        if split is not None:
            extra_e = shared(split, "extra_e")
            extra_h = shared(split, "extra_h")
        wall._metal64_storage = storage

        fields = [device.fields[name] for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")]
        stride = np.uint64(grid.Ex.size).tobytes()
        if split is not None:
            targets, factors, sources, weights = split.magnetic_plan(grid)
            if len(targets):
                self.magnetic = device.kernel(
                    "split_magnetic64", len(targets), stride,
                    device.buffer(targets.astype(np.uint64)), device.buffer(factors),
                    device.buffer(sources.astype(np.uint64)), device.buffer(weights),
                    extra_e, extra_h, *fields,
                )
        e = _addresses(wall.edge_info, split.edge_trace if split else None, grid.Ex.shape)
        h = _addresses(wall.h_info, split.h_trace if split else None, grid.Ex.shape)
        # Only the two offsets delimiting an edge's polarization poles are
        # needed. A nondispersive edge simply visits the empty range.
        offsets = wall.pole_offsets
        if not offsets.size:
            offsets = np.zeros(wall.edge_count + 1, np.int32)
        self.electric = device.kernel(
            "impedance_electric64", wall.edge_count, stride,
            device.buffer(e), device.buffer(wall.edge_info[:, 4:8]),
            device.buffer(wall.edge_runtime), device.buffer(h), device.buffer(wall.h_weight),
            device.buffer(wall.port_info),
            device.buffer(np.column_stack((wall.port_g_over_Z0, wall.port_inv_Z0))),
            device.buffer(wall.model_info), device.buffer(np.column_stack((wall.model_f, wall.model_q))),
            state_y, device.buffer(offsets), device.buffer(wall.pole_coeffs), state_p,
            extra_e, extra_h, *fields,
        )

    def convergence_state(self, values):
        """Return the shared binary64 field for a convergence integral."""
        return self.states.get(id(values))

    def update_magnetic(self):
        """Apply the transpose curl of the secondary traces before magnetic PML."""
        if self.magnetic is not None:
            self.magnetic()
            self.device.sync()

    def _advance(self, grid):
        self.electric()
        self.device.sync()

    def update(self):
        """Advance held electric edges and histories after all electric sources."""
        if self.electric is not None:
            self.system.update(self.grid, advance=self._advance)
