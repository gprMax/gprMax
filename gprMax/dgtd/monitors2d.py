"""Line-current loads and physical-coordinate sampling on triangular DG meshes."""

from copy import copy

import numpy as np

from gprMax.user_objects import cmds_multiuse as multi
from gprMax.user_objects.cmds_output import Snapshot

from .field_monitors import FieldSnapshot, array_points, components
from .point_sources import stepped_objects as stepped_objects


def _point(op, xyz):
    point = np.array(xyz, dtype=float, copy=True)
    w = op.axes[2]
    if point.shape != (3,):
        raise ValueError("DGTD requires an xyz point")
    if np.isposinf(point[w]):
        point[w] = op.spec.bounds[0][w]
    if not np.isfinite(point).all():
        raise ValueError("Only the invariant coordinate can be inf")
    return point


def _source_cells(op, uv):
    """Distribute one integrated load over all traces sharing this physical point."""
    cells, bary = op.locate(uv[None])
    cell = cells[0]
    if cell < 0:
        raise ValueError("DGTD line source is outside the meshed plane")
    active = bary[0] > 1e-9
    if active.all():
        return cells, bary
    corners = op.mesh.tri[cell, active]
    ids = np.flatnonzero(np.isin(op.mesh.tri, corners).sum(axis=1) == len(corners))
    local = np.zeros((len(ids), 3))
    for vertex, value in zip(corners, bary[0, active]):
        local[op.mesh.tri[ids] == vertex] = value
    if len(np.unique(op.bulk.law_ids[ids])) != 1:
        raise ValueError("A DGTD line source cannot lie on a material interface")
    if np.any((op.plus[ids] < 0) & (local == 0)):
        raise ValueError("A DGTD line source cannot lie on a wall")
    return ids, local


class LineSources:
    """Weak unit-area delta loads before multiplication by inverse epsilon or mu."""

    def __init__(self, op, objects, waveforms, dt):
        self.dt = dt
        self.loads = []
        for obj in objects:
            if not isinstance(obj, (multi.HertzianDipole, multi.MagneticDipole)):
                continue
            prefix = "E" if isinstance(obj, multi.HertzianDipole) else "H"
            name = prefix + obj.polarisation
            if name not in op.components:
                raise ValueError(f"{name} is inactive in {op.mode.mode}")
            if obj.waveform_id not in waveforms:
                raise ValueError(f"Unknown line-source waveform {obj.waveform_id!r}")
            point = _point(op, obj.point)
            uv = point[list(op.axes[:2])]
            ids, bary = _source_cells(op, uv)
            if op.pml_interior is not None:
                lower, upper = op.pml_interior
                if np.any(uv < lower) or np.any(uv > upper):
                    raise ValueError("A DGTD line source enters the PML")
            weight = np.einsum("kij,kj->ki", op.mass_inverse[ids], op.ref.basis(bary)) / len(ids)
            start = 0.0 if obj.start is None else obj.start
            stop = np.inf if obj.stop is None else obj.stop
            if not np.isfinite(start) or start < 0 or not stop > start:
                raise ValueError("Require nonnegative line-source start and a later stop")
            self.loads.append(
                (
                    ids,
                    op.components.index(name),
                    weight,
                    waveforms[obj.waveform_id],
                    start,
                    stop,
                    point,
                    name,
                )
            )

    def add(self, rhs, time):
        for ids, component, weight, wave, start, stop, _, _ in self.loads:
            if start <= time <= stop:
                rhs[ids, :, component] -= weight * wave.calculate_value(time - start, self.dt)

    def bind(self, backend, op, rhs, *, ids=None, active=None):
        """Bind loads to a compact standalone tier or an interleaved Verlet shear."""
        from .native_ports import _lift, _row

        loads = []
        for cells, component, weight, wave, start, stop, _, _ in self.loads:
            nodes = cells[:, None] * op.n + np.arange(op.n)
            values = -weight * op.inverse_mass[cells, component, None]
            dofs = 3 * nodes + component
            if active is not None:
                values *= active[dofs]
            row = _row(dofs, values, op.size)
            if ids is not None:
                # Sorted field rows precede all auxiliary rows in each tier.
                row = row[:, ids[ids < op.size]]
            if row.nnz:
                loads.append((_lift(backend, rhs, row), wave, start, stop))

        def inject(time):
            for add, wave, start, stop in loads:
                if start <= time <= stop:
                    add(wave.calculate_value(time - start, self.dt))

        return inject if loads else None

    def write(self, group):
        for i, (_, _, _, wave, start, stop, point, name) in enumerate(self.loads, 1):
            src = group.create_group(f"line_sources/src{i}")
            src.attrs.update(
                Position=point,
                component=name,
                waveform=wave.ID,
                start=start,
                stop=stop,
                normalization="integrated transverse delta",
            )


class FieldMonitors2D:
    """Project active fields to probes and snapshots, expanding inactive channels only at output."""

    def __init__(self, op, objects, dt, steps, directory):
        self.op, self.dt = op, dt
        self.receivers, self.snapshots = [], {}
        self.snapshot_state = None
        paths = set()
        for obj in objects:
            if isinstance(obj, Snapshot):
                snap = self._snapshot(obj, steps, directory)
                if snap.path in paths:
                    raise ValueError(f"Duplicate DG snapshot filename {snap.path}")
                paths.add(snap.path)
                self.snapshots.setdefault(snap.index, []).append(snap)
                continue
            if isinstance(obj, multi.RxArray):
                arr = copy(obj)
                arr.lower_point, arr.upper_point = (
                    _point(op, p) for p in (obj.lower_point, obj.upper_point)
                )
                if arr.dl[op.axes[2]] != 0:
                    raise ValueError("RxArray step on the invariant axis must be zero")
                points = array_points(arr)
            elif isinstance(obj, multi.Rx):
                points = [_point(op, obj.point)]
            else:
                continue
            fields = components(getattr(obj, "outputs", None))
            self.receivers.extend((point, getattr(obj, "id", None), fields) for point in points)
        self.data = np.zeros((steps, len(self.receivers), 3))
        self.projection = None
        if self.receivers:
            self.cells, self.weights = self.locate(np.array([r[0] for r in self.receivers]))
            if np.any(self.cells < 0):
                raise ValueError("A receiver is outside the meshed DGTD plane")

    @property
    def device_snapshots(self):
        return self.snapshot_state is not None

    def bind_device(self, backend, state):
        """Record resident field projections, transferring only completed traces."""
        from .native_ports import _Projection, _row

        if self.snapshots and hasattr(state, "interpolate_snapshot"):
            self.snapshot_state = state
        if self.receivers:
            rows = []
            for cell, weight in zip(self.cells, self.weights):
                nodes = 3 * (cell * self.op.n + np.arange(self.op.n))
                rows.extend(_row(nodes + c, weight, state.size) for c in range(3))
            self.projection = _Projection(backend, state, rows, len(self.data))

    def read(self, start, stop):
        if self.projection is not None:
            block = self.projection.read(start, stop).T
            self.data[start:stop] = block.reshape(stop - start, len(self.receivers), 3)
        return self.data[start:stop]

    def locate(self, points):
        cells, bary = self.op.locate(points[:, self.op.axes[:2]])
        return cells, self.op.ref.basis(bary)

    def _snapshot(self, obj, steps, directory):
        # Keep the existing 3D file schema with one cell centered on the live plane.
        obj = copy(obj)
        lo, hi = (_point(self.op, p) for p in (obj.lower_bound, obj.upper_bound))
        w = self.op.axes[2]
        dl = np.array(obj.dl, dtype=float)
        if dl[w] == 0:
            dl[w] = min(dl[list(self.op.axes[:2])])
        lo[w] = self.op.spec.bounds[0][w] - dl[w] / 2
        hi[w] = lo[w] + dl[w]
        obj.lower_bound, obj.upper_bound, obj.dl = lo, hi, dl
        return FieldSnapshot(obj, self, self.dt, steps, directory)

    def sample(self, state, iteration):
        if self.projection is not None:
            self.projection.sample(iteration)
        elif self.receivers:
            self.data[iteration] = np.einsum("ki,kij->kj", self.weights, state[self.cells])
        if iteration in self.snapshots:
            fields = self.snapshot_state if self.device_snapshots else state
            for snap in self.snapshots[iteration]:
                snap.write(fields, active=self.op.components)

    def write(self, root, count):
        self.read(0, count)
        root.attrs.update(nrx=len(self.receivers), ReceiverOrder="construction")
        for i, (point, name, fields) in enumerate(self.receivers, 1):
            group = root.create_group(f"rxs/rx{i}")
            group.attrs.update(Position=point, Name=name or f"Rx{i}", BuildIndex=i - 1)
            for f in fields:
                data = (
                    self.data[:count, i - 1, self.op.components.index(f)]
                    if f in self.op.components
                    else np.zeros(count)
                )
                ds = group.create_dataset(f, data=data)
                ds.attrs.update(SampleInterval=self.dt, TimeSampleOffset=0.0, Quantity=f)
