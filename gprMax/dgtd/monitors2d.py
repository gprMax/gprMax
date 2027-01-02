"""Line-current loads and physical-coordinate sampling on triangular DG meshes."""

from copy import copy

import numpy as np

from gprMax.user_objects import cmds_multiuse as multi
from gprMax.user_objects.cmds_output import Snapshot

from .current_loop import CURRENTS, current_row, loop_center, loop_size
from .drive_sampling import gated_value, stage_value
from .field_monitors import (
    FieldSnapshot,
    array_points,
    components,
    ordered_monitors,
    receiver_group,
    warn_pml,
    write_receiver_header,
)
from .point_sources import stepped_objects as stepped_objects
from .study import scaled_waveform


def planar_point(xyz, axis, plane):
    """Resolve a point against the actual plane, including translated origins."""
    point = np.array(xyz, dtype=float, copy=True)
    if point.shape != (3,):
        raise ValueError("DGTD requires an xyz point")
    if not np.isinf(point[axis]) and not np.isclose(point[axis], plane, rtol=1e-7, atol=1e-12):
        raise ValueError(
            f"2D DGTD point must lie on the invariant {'xyz'[axis]}={plane:g} m plane. "
            "Use inf for the invariant coordinate."
        )
    point[axis] = plane
    if not np.isfinite(point).all():
        raise ValueError("Only the invariant coordinate can be inf")
    return point


def _point(op, xyz):
    axis = op.axes[2]
    return planar_point(xyz, axis, op.spec.bounds[0][axis])


def _source_cells(op, uv):
    """Distribute one integrated load over all traces sharing this physical point."""
    cells, bary = op.locate(uv[None])
    cell = cells[0]
    if cell < 0:
        raise ValueError("DGTD line source is outside the meshed plane")
    return _shared_cells(op, cell, bary[0], "line source")


def _shared_cells(op, cell, bary, description):
    """Use reciprocal basis weights for loads and probes at edges and vertices."""
    active = bary > 1e-9
    if active.all():
        return np.array([cell]), bary[None]
    corners = op.mesh.tri[cell, active]
    ids = np.flatnonzero(np.isin(op.mesh.tri[: op.physical_count], corners).sum(axis=1) == len(corners))
    local = np.zeros((len(ids), 3))
    for vertex, value in zip(corners, bary[active]):
        local[op.mesh.tri[ids] == vertex] = value
    if len(np.unique(op.bulk.law_ids[ids])) != 1:
        raise ValueError(
            f"A DGTD {description} cannot lie on a material interface. Place it strictly inside one material."
        )
    if np.any((op.plus[ids] < 0) & (local == 0)):
        raise ValueError(f"A DGTD {description} cannot lie on a wall")
    return ids, local


def receiver_weights(op, points):
    """Return point indices, owning triangles and nodal weights for the selected trace."""
    cells, bary = op.locate(points[:, op.axes[:2]])
    if np.any(cells < 0):
        raise ValueError("A receiver is outside the meshed DGTD plane")
    rows = np.arange(len(cells))
    if op.spec.receiver_trace == "average":
        shared = np.flatnonzero(bary.min(axis=1) <= 1e-9)
        if len(shared):
            extra_rows, extra_cells, extra_coords = [], [], []
            for i in shared:
                owners, local = _shared_cells(op, cells[i], bary[i], "receiver")
                if len(owners) > 1 and op.pml_nodes[owners].any():
                    raise ValueError("Averaged DGTD receiver overlaps a PML element")
                cells[i], bary[i] = owners[0], local[0]
                extra_rows.extend([i] * (len(owners) - 1))
                extra_cells.extend(owners[1:])
                extra_coords.extend(local[1:])
            if extra_rows:
                rows = np.r_[rows, extra_rows]
                cells = np.r_[cells, extra_cells]
                bary = np.vstack((bary, extra_coords))
    weights = op.ref.basis(bary) / np.bincount(rows)[rows, None]
    return rows, cells, weights


class LineSources:
    """Weak unit-area delta loads before multiplication by inverse epsilon or mu."""

    def __init__(self, op, objects, waveforms, dt):
        self.dt = dt
        self.loads = []
        self.input_scales = []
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
            if any(np.isin(ids, slab.cells).any() for slab in getattr(op, "pml_slabs", ())):
                raise ValueError("A DGTD line source enters a PML slab")
            if op.pml_interior is not None:
                lower, upper = op.pml_interior
                if np.any(uv < lower) or np.any(uv > upper):
                    raise ValueError("A DGTD line source enters the PML")
            weight = np.einsum("kij,kj->ki", op.mass_inverse[ids], op.ref.basis(bary)) / len(ids)
            start = 0.0 if obj.start is None else obj.start
            stop = np.inf if obj.stop is None else obj.stop
            if not np.isfinite(start) or start < 0 or not stop > start:
                raise ValueError("Require nonnegative line-source start and a later stop")
            self.input_scales.append(getattr(obj, "_dgtd_scale", 1.0))
            self.loads.append(
                (
                    ids,
                    op.components.index(name),
                    weight,
                    scaled_waveform(obj, waveforms[obj.waveform_id]),
                    start,
                    stop,
                    point,
                    name,
                )
            )

    def assign_fast_elements(self, strides):
        """Refresh every part of a shared line load on the integration clock."""
        if strides is not None:
            for cells, *_ in self.loads:
                strides[cells] = 1

    def add(self, rhs, time):
        for ids, component, weight, wave, start, stop, _, _ in self.loads:
            if start <= time <= stop:
                rhs[ids, :, component] -= weight * wave.calculate_value(time - start, self.dt)

    def bind(self, backend, op, rhs, *, ids=None, active=None, restriction=None, step=0.0):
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
            if restriction is not None:
                row = (row @ restriction.T).tocsr()
            if ids is not None:
                # Sorted field rows precede all auxiliary rows in each tier.
                row = row[:, ids[ids < row.shape[1]]]
            if row.nnz:
                loads.append((_lift(backend, rhs, row), wave, start, stop))

        history = [(0.0, 0.0)] * len(loads)

        def inject(time, interval=None, *, ab=False):
            for i, (add, wave, start, stop) in enumerate(loads):
                if step:
                    # Verlet passes a shear midpoint. Magnetic kicks last
                    # half a fine step but use the same waveform clock as E.
                    value = gated_value(wave, start, stop, self.dt, time - step / 2, step)
                elif ab:
                    # The fine tier applies (23 f_n - 16 f_{n-1} + 5 f_{n-2}) / 12
                    # to the entire RHS. Solve for the scalar rate that gives
                    # exactly this interval's current, including at RK handoff.
                    previous, older = history[i]
                    mean = gated_value(wave, start, stop, self.dt, time, self.dt)
                    value = (12 * mean + 16 * previous - 5 * older) / 23
                else:
                    value = stage_value(wave, start, stop, self.dt, time, interval)
                if ids is not None and time == interval:
                    # Metal saves the first RK stage directly into the AB tier.
                    history[i] = value, history[i][0]
                if value:
                    add(value)

        return inject if loads else None

    def write(self, group):
        for i, (_, _, _, wave, start, stop, point, name) in enumerate(self.loads, 1):
            src = group.create_group(f"line_sources/src{i}")
            src.attrs.update(
                Position=point,
                component=name,
                units="A" if name.startswith("E") else "V",
                input_scale=self.input_scales[i - 1],
                waveform=wave.ID,
                start=start,
                stop=stop,
                normalization="integrated transverse delta",
            )


class FieldMonitors2D:
    """Project active fields to probes and snapshots, expanding inactive channels only at output."""

    def __init__(self, op, objects, dt, steps, directory):
        self.op, self.dt = op, dt
        self.receiver_trace = op.spec.receiver_trace
        self.pml_receivers = set()
        self.receivers, self.snapshots = [], {}
        self.study_receivers = {}
        self.current_loops = {}
        self.current_centers = {}
        self.current_rows = {}
        self.current_projection = None
        self.snapshot_state = None
        paths = set()
        for obj in ordered_monitors(objects):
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
            fields = components(getattr(obj, "outputs", None), receiver=True)
            lengths = loop_size(obj, fields)
            if lengths is not None:
                i = len(self.receivers)
                self.current_loops[i] = lengths
                for field in fields:
                    if field in CURRENTS:
                        center = loop_center(obj, points[0], field)
                        self.current_centers[i, field] = center
                        self.current_rows[i, field] = current_row(op, center, field, lengths)
            if hasattr(obj, "_dgtd_record"):
                self.study_receivers[len(self.receivers)] = (obj._study_id, obj._dgtd_record)
            self.receivers.extend((point, getattr(obj, "id", None), fields) for point in points)
        self.data = np.zeros((steps, len(self.receivers), 3))
        self.projection = None
        if self.current_rows:
            from scipy.sparse import vstack

            self.current_matrix = vstack(list(self.current_rows.values()), format="csr")
            self.current_data = np.zeros((steps, len(self.current_rows)))
        if self.receivers:
            self.receiver_matrix = self._receiver_matrix()
            warn_pml(len(self.pml_receivers))

    def _receiver_matrix(self):
        """Compile one interpolation row per point, shared by all active fields."""
        from scipy.sparse import csr_matrix

        op = self.op
        points = np.array([r[0] for r in self.receivers])
        rows, cells, weights = receiver_weights(op, points)
        self.pml_receivers.update(rows[op.pml_nodes[cells].any(axis=1)] + 1)
        nodes = cells[:, None] * op.n + np.arange(op.n)
        return csr_matrix(
            (weights.ravel(), (rows.repeat(op.n), nodes.ravel())),
            shape=(len(points), op.k * op.n),
        )

    @property
    def device_snapshots(self):
        return self.snapshot_state is not None

    def bind_device(self, backend, state, *, prolong=None):
        """Record resident field projections, transferring only completed traces."""
        from scipy import sparse

        from .native_ports import _Projection, _row

        def project(source, rows):
            if prolong is not None:
                rows = list(sparse.vstack(rows, format="csr") @ prolong)
            return _Projection(backend, source, rows, len(self.data))

        if self.snapshots and hasattr(state, "interpolate_snapshot"):
            self.snapshot_state = state
        elif self.snapshots and hasattr(state, "gpudata"):
            from .cuda2d import FieldView

            self.snapshot_state = FieldView(backend, state, prolong)
        if self.receivers:
            rows = []
            size = state.size if prolong is None else self.op.size
            for row in self.receiver_matrix:
                rows.extend(_row(3 * row.indices + c, row.data, size) for c in range(3))
            self.projection = project(state, rows)
        if self.current_rows:
            self.current_projection = project(
                state[: self.op.size], list(self.current_rows.values())
            )

    def read(self, start, stop):
        if self.projection is not None:
            block = self.projection.read(start, stop).T
            self.data[start:stop] = block.reshape(stop - start, len(self.receivers), 3)
        if self.current_rows:
            if self.current_projection is not None:
                self.current_data[start:stop] = self.current_projection.read(start, stop).T
            return np.column_stack((
                self.data[start:stop].reshape(stop - start, -1), self.current_data[start:stop]
            ))
        return self.data[start:stop]

    def locate(self, points):
        cells, bary = self.op.locate(points[:, self.op.axes[:2]])
        return cells, self.op.ref.basis(bary)

    def _snapshot(self, obj, steps, directory):
        # Keep the existing 3D file schema with one cell centered on the live plane.
        obj = copy(obj)
        w = self.op.axes[2]
        plane = self.op.spec.bounds[0][w]
        lo, hi = np.array((obj.lower_bound, obj.upper_bound), dtype=float, copy=True)
        if (not np.isinf(lo[w]) and not lo[w] <= plane) or (
            not np.isinf(hi[w]) and not hi[w] >= plane
        ):
            raise ValueError("A 2D DGTD snapshot must include the active plane")
        dl = np.array(obj.dl, dtype=float)
        if dl[w] == 0:
            dl[w] = min(dl[list(self.op.axes[:2])])
        lo[w] = plane - dl[w] / 2
        hi[w] = lo[w] + dl[w]
        obj.lower_bound, obj.upper_bound, obj.dl = lo, hi, dl
        return FieldSnapshot(obj, self, self.dt, steps, directory)

    def sample(self, state, iteration):
        if self.projection is not None:
            self.projection.sample(iteration)
        elif self.receivers:
            self.data[iteration] = self.receiver_matrix @ state.reshape(-1, 3)
        if self.current_projection is not None:
            self.current_projection.sample(iteration)
        elif self.current_rows:
            self.current_data[iteration] = self.current_matrix @ state.ravel()
        if iteration in self.snapshots:
            fields = self.snapshot_state if self.device_snapshots else state
            for snap in self.snapshots[iteration]:
                snap.write(fields, active=self.op.components)

    def write(self, root, count):
        from gprMax.fields_outputs import write_receiver_quantity

        self.read(0, count)
        write_receiver_header(root, self.receivers, self.study_receivers)
        currents = {key: i for i, key in enumerate(self.current_rows)}
        for i, (point, name, fields) in enumerate(self.receivers, 1):
            group = receiver_group(root, i, point, name, self.receiver_trace, i in self.pml_receivers)
            if i - 1 in self.current_loops:
                group.attrs["CurrentLoopWidths_m"] = self.current_loops[i - 1]
            if i - 1 in self.study_receivers:
                key, record = self.study_receivers[i - 1]
                group.attrs.update(StudyID=key, Recorded=record)
                if not record:
                    continue
            for f in fields:
                if f in CURRENTS:
                    data = self.current_data[:count, currents[i - 1, f]]
                elif f in self.op.components:
                    data = self.data[:count, i - 1, self.op.components.index(f)]
                else:
                    data = np.zeros(count)
                ds = group.create_dataset(f, data=data)
                write_receiver_quantity(ds, f, self.dt, 0.0)
                if f in CURRENTS:
                    ds.attrs["CurrentLoopCenter_m"] = self.current_centers[i - 1, f]
