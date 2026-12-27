"""Planar voltage terminals using power-conjugate distributed gap currents."""

from functools import partial

import numpy as np

from gprMax.ntff.interface import validate_identifier

from .monitors2d import _point
from .native_ports import _lift, _Lumped, _row
from .port_projection import triangle_locations
from .reference import Simplex


def terminal_rows(op, obj):
    """V = -L <E> and its transpose lifted by the physical electric mass.

    Use a one-metre extrusion along the invariant direction. For an in-plane
    field, L spans the actual gap in the polarization direction. A transverse
    magnetic source spans the unit extrusion and imposes volts per metre.
    """
    component = "E" + obj.polarisation.lower()
    if component not in op.components:
        raise ValueError(f"VoltageSource {component} is inactive in {op.mode.mode}")
    i = op.components.index(component)
    uv = _point(op, obj.point)[list(op.axes[:2])]
    if obj.gap is None:
        cells, _ = op.locate(uv[None])
        if cells[0] < 0:
            raise ValueError("2D DGTD VoltageSource lies outside the meshed plane")
    else:
        names = getattr(op.mesh, "physical_groups", None)
        if names is None:
            names = op.mesh.tri_group
        cells = np.flatnonzero(np.asarray(names[: op.physical_count]) == obj.gap)
        if not len(cells):
            raise ValueError(f"Unknown 2D DGTD voltage gap {obj.gap!r}")
        nodes = op.geometry_nodes[cells]
        if op.geometry_order == 1:
            nodes = Simplex(2, 2).nodes @ op.xyz[cells]
        if triangle_locations(nodes, uv[None])[0][0] < 0:
            raise ValueError("VoltageSource p1 must lie within its named 2D gap")
    if op.pml_nodes[cells].any():
        raise ValueError("A 2D DGTD voltage gap cannot enter a PML")
    length = 1.0 if op.tm else float(np.ptp(op.geometry_nodes[cells, :, i]))
    integrals = op.mass[cells].sum(axis=1)
    scale = -length / integrals.sum()
    indices = 3 * (cells[:, None] * op.n + np.arange(op.n)) + i
    weights = scale * integrals
    lift = np.broadcast_to(scale * op.inverse_mass[cells, None, i], weights.shape)
    return (
        cells,
        length,
        _row(indices, weights, op.size),
        _row(indices, lift, op.size),
        float(np.sum(weights * lift)),
    )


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
            h5[port.name].attrs.update(
                Mode2D=self.op.mode.mode,
                InvariantLength_m=1.0,
                GapArea_m2=self.op.mass[port.elements].sum(),
            )
