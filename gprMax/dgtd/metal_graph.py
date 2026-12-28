"""Indirect DGTD dispatch with bounded, time-dependent Metal inputs."""

import numpy as np


class DriveTable:
    """Bind the changing scalar arguments to one GPU-resident row.

    Each replay copies a fresh row before the indirect commands read it. The
    command queue orders writes to the row, so the CPU never overwrites values
    still being read by an earlier step.
    """

    def __init__(self, backend, values, total, width):
        self.backend, self.values, self.total = backend, values, total
        self.width = width
        self.capacity = min(total, 256, (1 << 18) // width)
        self.row = backend.zeros(width)
        self.select = backend.kernel("dgtd_select_drive", width, self.row)
        self.index = self.slots = 0

    def bind(self, name, args):
        count = {"native_port_lift": 1, "native_network_midpoint": 2}.get(name, 0)
        if not count:
            return args
        start = self.slots
        self.slots += count
        if self.slots > self.width:
            raise RuntimeError("Too many Metal DGTD replay parameters")
        return tuple(self.row[i : i + 1] for i in range(start, self.slots)) + args[count:]

    def load(self):
        offset = self.index % self.capacity
        if not offset:
            end = min(self.index + self.capacity, self.total)
            values = np.array([self.values(i) for i in range(self.index, end)], float)
            self.block = self.backend.buffer(values)
        self.select(self.block, offset * self.width)
        self.index += 1


def driven(backend, action, values, total):
    """Record a stationary schedule, patching prescribed scalar slots at replay."""
    if total < 2 or not backend.indirect:
        return None
    table = None
    if values is not None:
        width = len(values(0))
        if not 0 < width <= 16384:
            return None
        table = DriveTable(backend, values, total, width)
    backend.drive_table = table
    try:
        execute = backend.capture(lambda _: action(), 1)
    finally:
        backend.drive_table = None
    if table is None:
        return execute
    if table.slots != table.width:
        raise RuntimeError("Inconsistent number of Metal DGTD replay parameters")

    def replay():
        table.load()
        execute()

    return replay
