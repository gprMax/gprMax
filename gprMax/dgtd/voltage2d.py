"""Planar voltage terminals using power-conjugate distributed gap currents."""

from functools import partial

import numpy as np
from scipy import sparse

from gprMax.ntff.interface import validate_identifier

from .native_ports import _lift, _Lumped
from .terminal import terminal_rows, validate_support


class VoltageTerminals:
    """Fine-clock loads shared by RK4, multirate AB and centered subgrids."""

    def __init__(self, op, objects, waveforms, dt, steps):
        self.op, self.waveforms, self.dt, self.steps = op, waveforms, dt, steps
        self.gaps, self.bound, self.hard, self.resistive = [], [], [], []
        ids = set()
        for obj in objects:
            if type(obj).__name__ != "VoltageSource":
                continue
            name = obj.id if obj.id is not None else f"port{len(self.gaps) + 1}"
            validate_identifier("voltage-source port ID", name)
            if name in ids:
                raise ValueError(f"Duplicate DG voltage-source port ID {name!r}")
            ids.add(name)
            self.gaps.append((obj, terminal_rows(op, obj)))
        validate_support(op, [(obj, obj.resistance == 0) for obj, _ in self.gaps])

    def __bool__(self):
        return bool(self.gaps)

    def assign_fast_elements(self, strides):
        """Pin all parts of each gap before exporting the per-cell clocks."""
        if strides is not None:
            for _, rows in self.gaps:
                strides[rows[0]] = 1

    def bind(self, backend, state, rhs, h):
        self.relaxation_step = h / 2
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
                self.resistive.append(port)
            else:
                self.hard.append(port)
        if self.resistive:
            self._bind_relaxation(backend, state)

    def _bind_relaxation(self, backend, state):
        # Integrate the coupled RC relaxation for all finite branches.
        # In resistance-scaled coordinates the voltage-rate matrix is
        # symmetric positive semidefinite, even for coincident point loads.
        ports = self.resistive
        voltage = sparse.vstack([p.voltage_row for p in ports], format="csr")
        lift = sparse.vstack([p.lift for p in ports], format="csr")
        inv = 1 / np.sqrt([p.R for p in ports])
        matrix = inv[:, None] * (voltage @ lift.T).toarray() * inv
        rates, vectors = np.linalg.eigh(matrix)
        gains = np.full(len(ports), self.relaxation_step)
        positive = rates > 0
        gains[positive] = -np.expm1(-self.relaxation_step * rates[positive]) / rates[positive]
        basis = inv[:, None] * vectors
        self.transfer = (basis * gains) @ basis.T
        free = backend.zeros(len(ports))
        self.observe = backend.matrix(sparse.csr_matrix(self.transfer) @ voltage, state, free)
        self.inject = [
            _lift(backend, state, p.lift, free[i : i + 1], 1.0) for i, p in enumerate(ports)
        ]

    def relax(self, time):
        if self.resistive:
            step = self.relaxation_step
            self.observe()
            drive = [p.midpoint_voltage(time, step) for p in self.resistive]
            for add, current in zip(self.inject, self.transfer @ drive):
                add(current)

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
