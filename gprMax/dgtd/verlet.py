"""Sources and power-conjugate terminals on the fine clock of a DGTD subgrid."""

import numpy as np
from scipy import sparse

from .native_ports import _lift, _row


class VerletSources:
    """Integrate prescribed jumps over each magnetic or electric shear.

    Count half steps as integers. One fast step advances the magnetic
    clock twice and the electric clock once, even in a nested composition.
    """

    def __init__(self, ports, incident, runtime, dipoles=()):
        self.modal = ports.modal if ports else ()
        self.electric_drives = [*incident, *(d for d in dipoles if not d.magnetic)]
        self.magnetic_drives = [*incident, *(d for d in dipoles if d.magnetic)]
        self.h = runtime.dt
        self.host_dt = runtime.host_dt
        self.halves = 4 * runtime.steps
        self.index = 0
        self.backing = runtime.backing

    def clock(self, index):
        host, fine = divmod(index, self.halves)
        return host * self.host_dt + fine * (self.h / 2)

    def replay_drives(self, first, count):
        """Point-current amplitudes in magnetic, electric, magnetic launch order."""
        row = []
        for index in range(first, first + count):
            start, middle = self.clock(2 * index), self.clock(2 * index + 1)
            row.extend(source.drive(start, self.h / 2) for source in self.magnetic_drives)
            row.extend(source.drive(start, self.h) for source in self.electric_drives)
            row.extend(source.drive(middle, self.h / 2) for source in self.magnetic_drives)
        return row

    def _drive(self, drives, start, step):
        for wave in drives:
            wave.stage(start, step)
        for port in self.modal:
            port.stage(start + 0.5 * step)

    def magnetic(self):
        if self.backing:
            self.backing.apply(1)
        self._drive(self.magnetic_drives, self.clock(self.index), self.h / 2)
        self.index += 1

    def electric(self):
        if self.backing:
            self.backing.apply(0)
        self._drive(self.electric_drives, self.clock(self.index - 1), self.h)


class VerletTerminals:
    """Solve the gap and material equations at the same electric midpoint.

    The bulk solve first produces the open-circuit field rate r. A current
    into a load changes it to r - L I. The gap voltage rate is therefore
    F - B I, with F = V r and B = V L. Hard constraints prescribe the
    endpoint voltage. Finite resistors and pole networks use midpoint
    voltages. Only the small time-independent load matrices live on the host.
    """

    def __init__(self, ports, dt, steps_per_host=1):
        self.ports, self.dt = ports, dt
        self.steps_per_host = steps_per_host
        self.index, self.time = 0, 0.0
        self.instantaneous = []
        self.responses = {p: p.lift.copy() for p in ports.lumped + ports.networks}
        self.corrections = {p: [] for p in self.responses}

    def material(self, ids, params, aux, instant):
        """Modify the current lift by the inverse local midpoint denominator.

        A field rate correction changes the midpoint E by h/2 times that
        correction. Apply its contribution to both states of every pole,
        including when the gap spans multiple constitutive laws.
        """
        for port, lift in self.responses.items():
            _, i, j = np.intersect1d(lift.indices, ids, assume_unique=True, return_indices=True)
            if not i.size:
                continue
            lift.data[i] *= params[2]
            slopes = params[3::3]
            if slopes.size:
                rows = np.arange(slopes.size)[:, None] * len(ids) + j
                values = 0.5 * self.dt**2 * slopes[:, None] * lift.data[i]
                self.corrections[port].append((aux, _row(rows, values, aux.size)))
        if self.ports.needs_rate:
            self.instantaneous.append(instant)

    def bind(self, backend, state, rhs):
        def feedback(port, current):
            rows = [(rhs, self.responses[port]), *self.corrections[port]]
            return [_lift(backend, array, row, current, 1.0) for array, row in rows if row.nnz]

        if self.ports.lumped:
            # Finite resistors can overlap. Eliminate all such voltages
            # together, before any current changes the free field rate.
            lumped = self.ports.lumped
            v = sparse.vstack([p.voltage_row for p in lumped], format="csr")
            lifts = sparse.vstack([self.responses[p] for p in lumped], format="csr")
            w = self.dt * np.array([0.5 if p.R else 1 for p in lumped])
            matrix = np.diag([p.R for p in lumped]) + w[:, None] * (v @ lifts.T).toarray()
            self.inverse = np.linalg.inv(matrix)
            self.free = backend.zeros(len(lumped))
            self.observe = backend.matrix(sparse.csr_matrix(self.inverse) @ v, state, self.free)
            self.increment = backend.matrix(
                sparse.csr_matrix(self.inverse * w) @ v, rhs, self.free, bias=self.free
            )
            self.inject = [feedback(port, self.free[i : i + 1]) for i, port in enumerate(lumped)]
        self.networks = []
        for port in self.ports.networks:
            beta = (port.voltage_row @ self.responses[port].T)[0, 0]
            port.bind_verlet(backend, beta)
            self.networks.append((port, feedback(port, port.current)))

    def clock(self, index):
        host, fine = divmod(index, self.steps_per_host)
        return host * self.ports.dt + fine * self.dt

    def replay_drives(self, first, count):
        """Midpoint inputs in launch order, including pole corrections."""
        row = []
        for index in range(first, first + count):
            start, end = self.clock(index), self.clock(index+1)
            if self.ports.lumped:
                for lifts, drive in zip(self.inject, self.lumped_drive(start, end)):
                    row.extend([drive] * len(lifts))
            for port, lifts in self.networks:
                row.extend(port.midpoint_drive(start, end))
                row.extend([0.] * len(lifts))
        return row

    def lumped_drive(self, start, end):
        middle = 0.5 * (start + end)
        return self.inverse @ [
            (2 if p.tl else 1) * (p.midpoint_voltage(middle, end - start) if p.R else p.voltage(end))
            for p in self.ports.lumped
        ]

    def step(self):
        # A terminal acts on E only. Consecutive magnetic half kicks can
        # share a curl without skipping a voltage or network update.
        self.index += 1
        end = self.clock(self.index)
        self.advance(self.time, end)
        self.time = end

    def advance(self, start, end):
        if self.ports.lumped:
            self.observe()
            self.increment()
            drive = self.lumped_drive(start, end)
            for p, rows, u in zip(self.ports.lumped, self.inject, drive):
                if p.R or p.start <= end <= p.stop:
                    for add in rows:
                        add(u)
        # Networks have disjoint gaps or orthogonal polarizations.
        for port, rows in self.networks:
            port.verlet(start, end)
            for add in rows:
                add(0.0)

    def sample(self, time, incident):
        """Recover instantaneous currents without advancing any stored state."""
        for wave in incident:
            wave.stage(time)
        for update in self.instantaneous:
            update()
        for port in self.ports.hard:
            port.stage(time)
        for port in self.ports.networks:
            if port.output:
                port.stage(time, 0.0, 0.0, 0.0)
