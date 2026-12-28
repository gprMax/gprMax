"""Planar voltage terminals using power-conjugate distributed gap currents."""

from functools import partial

import numpy as np

from gprMax.ntff.interface import validate_identifier

from .native_ports import _lift, _Lumped
from .terminal import terminal_rows


class VoltageTerminals:
    """Fine-clock loads shared by RK4, multirate AB and centered subgrids."""

    def __init__(self, op, objects, waveforms, dt, steps):
        self.op, self.waveforms, self.dt, self.steps = op, waveforms, dt, steps
        self.gaps, self.bound, self.hard, self.resistive = [], [], [], []
        used, ids = set(), set()
        for obj in objects:
            if type(obj).__name__ != "VoltageSource":
                continue
            name = obj.id if obj.id is not None else f"port{len(self.gaps) + 1}"
            validate_identifier("voltage-source port ID", name)
            if name in ids:
                raise ValueError(f"Duplicate DG voltage-source port ID {name!r}")
            ids.add(name)
            rows = terminal_rows(op, obj)
            if used.intersection(rows[3].indices):
                raise ValueError("Each 2D voltage terminal needs its own gap and polarisation")
            used.update(rows[3].indices)
            self.gaps.append((obj, rows))

    def __bool__(self):
        return bool(self.gaps)

    def assign_fast_elements(self, strides):
        """Pin all parts of each gap before exporting the per-cell clocks."""
        if strides is not None:
            for _, rows in self.gaps:
                strides[rows[0]] = 1

    def bind(self, backend, state, rhs, h):
        for number, (obj, rows) in enumerate(self.gaps, 1):
            # State also contains local histories or Yee boundary traces.
            for row in rows[2:4]:
                row.resize((1, state.size))
            port = _Lumped(
                obj,
                number,
                self.op,
                backend,
                state,
                rhs,
                self.dt,
                self.steps,
                self.waveforms,
                h,
                True,
                rows=rows,
            )
            port.current_offset = 0.5 * h if self.op.centered and not port.R else 0.0
            self.bound.append(port)
            if port.R:
                # Integrate the rank-one RC relaxation exactly for each half
                # step. This avoids a mesh-dependent stiffness restriction.
                gain = -np.expm1(-0.5 * h * port.beta / port.R) / port.beta
                add = _lift(backend, state, port.lift, port.projection.values, gain)
                self.resistive.append((port, add, gain))
            else:
                self.hard.append(port)

    def relax(self, time):
        for port, add, gain in self.resistive:
            port.projection.project()
            add(gain * port.voltage(time))

    def constrain(self, time):
        for port in self.hard:
            port.impose(time)

    def bind_stage(self, backend, rhs, ids=None):
        """Project dV/dt after the free curl, including other external loads."""
        actions = []
        for port in self.hard:
            if ids is None:
                actions.append(port.stage)
            else:
                projection = backend.matrix(port.voltage_row[:, ids], rhs, port.free.values)
                add = _lift(backend, rhs, port.lift[:, ids], port.free.values, 1 / port.beta)
                actions.append(partial(port.stage, constraint=(projection, add)))

        def stage(time):
            for action in actions:
                action(time)

        return stage

    def sample(self, iteration):
        for port in self.bound:
            time = iteration * self.dt
            port.sample(iteration, time)
            if port.current_offset:
                # A coupled hard source takes its reaction current from
                # the midpoint of the next fine electric drift.
                port.pending_sample = (iteration, time + port.current_offset)

    def write(self, h5, count):
        times = np.arange(count) * self.dt
        for port in self.bound:
            port.write(h5, times)
            attrs = h5[port.name].attrs
            attrs.update(Mode2D=self.op.mode.mode, InvariantLength_m=1.0)
            if "P2" not in port.geometry:
                attrs["GapArea_m2"] = self.op.mass[port.elements].sum()
