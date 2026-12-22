"""Physical-coordinate field probes and cell-centred snapshots on tetrahedra."""

from numbers import Integral
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from gprMax._version import __version__
from gprMax.user_objects.cmds_multiuse import Rx, RxArray
from gprMax.user_objects.cmds_output import Snapshot
from gprMax.vtkhdf_filehandlers.vtk_image_data import VtkImageData

from .geometry import control_points, reference_points
from .native_ports import _Projection, _row

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


class FieldLocator:
    """Choose the lowest-index containing tetrahedron at a shared trace."""

    def __init__(self, op):
        self.op = op
        # A curved edge can leave both the corner hull and the hull of its
        # interpolation nodes. The Bernstein hull bounds the map.
        xyz = control_points(op, slice(op.physical_count))
        centres = xyz.mean(axis=1)
        self.tree = cKDTree(centres)
        self.radius = np.linalg.norm(xyz - centres[:, None], axis=2).max() * (1 + 1e-10)
        self.lower, self.upper = xyz.min(axis=1), xyz.max(axis=1)

    def locate(self, points):
        cells, bary = self.coordinates(points)
        return cells, self.op.ref.basis(bary)

    def coordinates(self, points):
        """Find containing cells and reference coordinates in bounded batches."""
        op = self.op
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Field sampling requires finite three-dimensional coordinates in metres")
        cells = np.full(len(points), -1)
        bary = np.zeros((len(points), 4))
        for first in range(0, len(points), 512):
            block = points[first : first + 512]
            near = self.tree.query_ball_point(block, self.radius, return_sorted=True)
            idx = np.repeat(np.arange(len(block)), [len(row) for row in near])
            if not idx.size:
                continue
            candidates = np.concatenate(near).astype(np.intp, copy=False)
            keep = np.all(
                (block[idx] >= self.lower[candidates] - 1e-10 * self.radius)
                & (block[idx] <= self.upper[candidates] + 1e-10 * self.radius),
                axis=1,
            )
            idx, candidates = idx[keep], candidates[keep]
            if not idx.size:
                continue
            coords = reference_points(op, candidates, block[idx])
            valid = np.flatnonzero((coords >= -1e-10).all(axis=1))
            # KD-tree candidates are sorted, so shared traces have a consistent owner.
            rows, hits = np.unique(idx[valid], return_index=True)
            cells[first + rows] = candidates[valid[hits]]
            bary[first + rows] = coords[valid[hits]]
        return cells, bary


def components(outputs):
    selected = COMPONENTS if outputs is None else tuple(outputs)
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
        raise ValueError("DG field outputs must select distinct Ex, Ey, Ez, Hx, Hy or Hz components")
    return selected


def array_points(obj):
    lo, hi, step = np.asarray((obj.lower_point, obj.upper_point, obj.dl), dtype=float)
    if not np.isfinite([lo, hi, step]).all() or np.any(hi < lo) or np.any(step < 0) or np.any((hi > lo) & (step == 0)):
        raise ValueError("DG RxArray requires ordered bounds and positive spacing on each sampled axis")
    axes = [
        np.array([a]) if a == b else a + d * np.arange(int(np.floor((b - a) / d + 1e-10)) + 1)
        for a, b, d in zip(lo, hi, step)
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


class FieldMonitors:
    def __init__(self, op, backend, state, objects, dt, steps, directory):
        self.backend = backend
        self.dt = dt
        self.receivers = []
        self.snapshots = {}
        self.projection = None
        requested = [obj for obj in objects if isinstance(obj, (Rx, RxArray, Snapshot))]
        if not requested:
            return
        locator = FieldLocator(op)
        rows = []
        paths = set()
        for obj in requested:
            if isinstance(obj, Snapshot):
                snap = FieldSnapshot(obj, locator, dt, steps, directory)
                if snap.path in paths:
                    raise ValueError(f"Duplicate DG snapshot filename {snap.path}")
                paths.add(snap.path)
                self.snapshots.setdefault(snap.index, []).append(snap)
                continue
            points = array_points(obj) if isinstance(obj, RxArray) else np.asarray([obj.point], dtype=float)
            fields = components(getattr(obj, "outputs", None))
            cells, weights = locator.locate(points)
            for point, cell, w in zip(points, cells, weights):
                if cell < 0:
                    raise ValueError(f"DG receiver {point} is outside the meshed field volume")
                offsets = 6 * (cell * op.n + np.arange(op.n))
                self.receivers.append((point, getattr(obj, "id", None), fields, len(rows)))
                rows.extend(_row(offsets + COMPONENTS.index(f), w, op.size) for f in fields)
        if rows:
            self.projection = _Projection(backend, state, rows, steps)

    def sample(self, fields, index):
        if self.projection:
            self.projection.sample(index)
        if index in self.snapshots:
            for snap in self.snapshots[index]:
                snap.write(fields, self.backend)

    def write(self, root, count=None):
        root.attrs["nrx"] = len(self.receivers)
        root.attrs["ReceiverOrder"] = "construction"
        if self.projection:
            data = self.projection.read(stop=count)
            for i, (point, name, fields, start) in enumerate(self.receivers, 1):
                group = root.create_group(f"rxs/rx{i}")
                group.attrs.update(Position=point, Name=name or f"Rx{i}", BuildIndex=i - 1)
                for j, field in enumerate(fields):
                    ds = group.create_dataset(field, data=data[start + j])
                    ds.attrs.update(SampleInterval=self.dt, TimeSampleOffset=0.0, Quantity=field)


class FieldSnapshot:
    def __init__(self, obj, locator, dt, steps, directory):
        self.index = obj.requested_iterations
        if self.index is None and obj.time is not None and np.isfinite(obj.time) and obj.time >= 0:
            from gprMax.utilities.utilities import round_int

            self.index = round_int(obj.time / dt)
        if isinstance(self.index, bool) or not isinstance(self.index, Integral) or not 0 <= self.index < steps:
            raise ValueError("Snapshot requires a valid time or zero-based iteration")
        self.time = self.index * dt
        self.fields = components(obj.outputs)
        lo, hi, dl = np.asarray((obj.lower_bound, obj.upper_bound, obj.dl), dtype=float)
        if not np.isfinite([lo, hi, dl]).all() or np.any(hi <= lo) or np.any(dl <= 0):
            raise ValueError("DG snapshot requires finite ordered bounds and positive spacing")
        self.shape = tuple(np.floor((hi - lo) / dl + 1e-10).astype(int))
        if min(self.shape) < 1:
            raise ValueError("DG snapshot spacing must fit at least one output cell along each axis")
        self.origin, self.spacing = lo, dl
        axes = [a + (np.arange(n) + 0.5) * d for a, n, d in zip(lo, self.shape, dl)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        self.cells, self.weights = locator.locate(points)
        ext = obj.file_extension or ".vtkhdf"
        if ext not in (".h5", ".vtkhdf"):
            raise ValueError("DG snapshot fileext must be .h5 or .vtkhdf")
        path = Path(directory) / obj.filename
        self.path = path.with_suffix(ext) if path.suffix in (".h5", ".vtkhdf") else path.with_name(path.name + ext)

    def write(self, data, backend=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)

        sampled = None
        components = [COMPONENTS.index(field) for field in self.fields]
        if hasattr(data, "gpudata"):
            from .cuda_observations import snapshot

            sampled = snapshot(backend, data, self.cells, self.weights, components)
        elif hasattr(data, "interpolate_snapshot"):
            sampled = data.interpolate_snapshot(self.cells, self.weights, components)

        def interpolate(field):
            if sampled is not None:
                return sampled[self.fields.index(field)].reshape(self.shape)
            values = np.einsum("ij,ij->i", data[self.cells, :, COMPONENTS.index(field)], self.weights)
            values[self.cells < 0] = np.nan
            return values.reshape(self.shape)

        if self.path.suffix == ".vtkhdf":
            with VtkImageData(self.path, np.array(self.shape), self.origin, self.spacing) as vtk:
                for field in self.fields:
                    vtk.add_cell_data(field, interpolate(field))
        else:
            with h5py.File(self.path, "w") as h:
                h.attrs.update(
                    gprMax=__version__,
                    nx_ny_nz=self.shape,
                    dx_dy_dz=self.spacing,
                    origin=self.origin,
                    iteration=self.index,
                    time=self.time,
                    magnetic_time=self.time,
                )
                for field in self.fields:
                    h[field] = interpolate(field)
