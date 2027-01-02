"""Physical-coordinate field probes and cell-centred snapshots on tetrahedra."""

import logging
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from gprMax._version import __version__
from gprMax.receiver_preview import dg_axis, dg_intervals
from gprMax.user_objects.cmds_multiuse import Rx, RxArray
from gprMax.user_objects.cmds_output import DGTDVolumeDFT, Snapshot
from gprMax.vtkhdf_filehandlers.vtk_image_data import VtkImageData

from .current_loop import CURRENTS, current_row, loop_center, loop_size
from .geometry import control_points, reference_points
from .native_ports import _Projection, _row
from .volume_dft import VolumeDFT

logger = logging.getLogger(__name__)

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


class FieldLocator:
    """Find one or all containing tetrahedra at a shared trace."""

    def __init__(self, op, elements=None):
        self.op = op
        self.elements = elements
        # A curved edge can leave both the corner hull and the hull of its
        # interpolation nodes. The Bernstein hull bounds the map.
        xyz = control_points(op, slice(op.physical_count))
        self.lower, self.upper = xyz.min(axis=1), xyz.max(axis=1)
        if elements is not None:
            xyz = xyz[elements]
        centres = xyz.mean(axis=1)
        self.tree = cKDTree(centres)
        self.radius = np.linalg.norm(xyz - centres[:, None], axis=2).max() * (1 + 1e-10)

    def locate(self, points):
        cells, bary = self.coordinates(points)
        return cells, self.op.ref.basis(bary)

    def containing(self, block):
        """Return all containing elements and reference coordinates for a block of points."""
        near = self.tree.query_ball_point(block, self.radius, return_sorted=True)
        idx = np.repeat(np.arange(len(block)), [len(row) for row in near])
        if not idx.size:
            return idx, idx, np.empty((0, 4))
        candidates = np.concatenate(near).astype(np.intp, copy=False)
        if self.elements is not None:
            candidates = self.elements[candidates]
        keep = np.all(
            (block[idx] >= self.lower[candidates] - 1e-10 * self.radius)
            & (block[idx] <= self.upper[candidates] + 1e-10 * self.radius),
            axis=1,
        )
        idx, candidates = idx[keep], candidates[keep]
        coords = reference_points(self.op, candidates, block[idx])
        valid = (coords >= -1e-10).all(axis=1)
        return idx[valid], candidates[valid], coords[valid]

    def check_interior(self, cells, bary, description):
        """Use identical wall and constitutive-law checks for loads and averages."""
        op = self.op
        neighbor = op.plus[cells, :, 0] // op.n
        boundary = (neighbor < 0) | (neighbor >= op.physical_count)
        if np.any((bary <= 1e-10) & boundary):
            raise ValueError(f"{description} lies on a wall or domain boundary")
        if np.unique(op.bulk.law_ids[cells]).size != 1:
            raise ValueError(
                f"{description} lies on a material interface. Move it strictly inside one material "
                "so the DGTD load has a unique constitutive law."
            )

    @staticmethod
    def _validate(points):
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Field sampling requires finite three-dimensional coordinates in metres")

    def coordinates(self, points):
        """Find containing cells and reference coordinates in bounded batches."""
        self._validate(points)
        cells = np.full(len(points), -1)
        bary = np.zeros((len(points), 4))
        first = 0
        while first < len(points):
            block = points[first:first + 512]
            if self.tree.n > 128:
                # One large simplex may give a search radius containing a
                # dense patch. Bound candidate storage before making lists.
                counts = self.tree.query_ball_point(block, self.radius, return_length=True)
                limit = np.searchsorted(np.cumsum(counts), 65536, side="right")
                block = block[:max(1, limit)]
            idx, candidates, coords = self.containing(block)
            # KD-tree candidates are sorted, so shared traces have a consistent owner.
            rows, hits = np.unique(idx, return_index=True)
            cells[first + rows] = candidates[hits]
            bary[first + rows] = coords[hits]
            first += len(block)
        return cells, bary

    def receiver_weights(self, points, pml_cells):
        """Compile probe rows once, with the same trace weights as the weak load if requested."""
        if self.op.receiver_trace == "lowest":
            cells, weights = self.locate(points)
            if np.any(cells < 0):
                point = points[cells.argmin()]
                raise ValueError(f"DG receiver {point} is outside the meshed field volume")
            yield from zip(points, cells, weights)
            return

        self._validate(points)
        for first in range(0, len(points), 512):
            block = points[first : first + 512]
            idx, cells, bary = self.containing(block)
            counts = np.bincount(idx, minlength=len(block))
            if np.any(counts == 0):
                point = block[counts.argmin()]
                raise ValueError(f"DG receiver {point} is outside the meshed field volume")
            weights = self.op.ref.basis(bary)
            # containing() returns each point's owners consecutively.
            start = 0
            for point, count in zip(block, counts):
                part = slice(start, start + count)
                owners = cells[part]
                if count > 1:
                    self.check_interior(owners, bary[part], f"DGTD receiver {point}")
                    if pml_cells is not None and pml_cells[owners].any():
                        raise ValueError(f"DGTD receiver {point} overlaps a PML element")
                yield point, owners[:, None], weights[part] / count
                start += count


def components(outputs, *, receiver=False):
    selected = COMPONENTS if outputs is None else tuple(outputs)
    allowed = COMPONENTS + CURRENTS if receiver else COMPONENTS
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(allowed):
        raise ValueError(f"DG field outputs must select distinct components from {allowed}")
    return selected


def array_points(obj):
    lo, hi, step = np.asarray((obj.lower_point, obj.upper_point, obj.dl), dtype=float)
    if not np.isfinite([lo, hi, step]).all() or np.any(hi < lo) or np.any(step < 0):
        raise ValueError("DG RxArray requires ordered bounds and positive spacing on each sampled axis")
    axes = []
    spacing = getattr(obj, "_dgtd_reference_spacing", None)
    for i, (a, b, d) in enumerate(zip(lo, hi, step)):
        axis = dg_axis(a, b, d, i, "RxArray", spacing)
        if axis is None:
            raise ValueError("DG RxArray spacing requires a finite number of intervals")
        count, _, _, pitch, _ = axis
        axes.append(a + pitch * np.arange(count))
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def ordered_monitors(objects):
    """Keep the Yee construction order (single probes before arrays) on DG meshes."""
    monitors = (obj for obj in objects if isinstance(obj, (Rx, RxArray, Snapshot, DGTDVolumeDFT)))
    return sorted(monitors, key=lambda obj: obj.order)


def write_receiver_header(root, receivers, study):
    from gprMax.fields_outputs import write_receiver_layout

    root.attrs["nrx"] = len(receivers)
    definitions = [
        (row[1], sorted(row[2]), study[i][0] if i in study else None)
        for i, row in enumerate(receivers)
    ]
    write_receiver_layout(root, definitions)


def receiver_group(root, number, point, name, policy, in_pml):
    group = root.create_group(f"rxs/rx{number}")
    group.attrs.update(
        Position=point, Name=f"Rx{number}" if name is None else name, BuildIndex=number - 1,
        NameKind="generated" if name is None else "user", ReceiverTrace=policy, InPML=in_pml,
    )
    return group


def warn_pml(count):
    if count:
        logger.warning(
            "%d DGTD receivers sample PML elements. Check InPML before interpreting field values.",
            count,
        )


class FieldMonitors:

    def __init__(
        self, op, backend, state, objects, dt, steps, directory, *, pml_nodes=(), layout=None
    ):
        self.backend = backend
        self.dt = dt
        self.receivers = []
        self.study_receivers = {}
        self.pml_receivers = set()
        self.current_loops = {}
        self.current_centers = {}
        self.snapshots = {}
        self.volumes = []
        self.projection = None
        requested = ordered_monitors(objects)
        if not requested:
            return
        self.receiver_trace = op.receiver_trace
        pml_cells = None
        if len(pml_nodes):
            pml_cells = np.zeros(op.k, dtype=bool)
            pml_cells[np.asarray(pml_nodes) // op.n] = True
        locator = FieldLocator(op)
        rows = []
        paths = set()
        for obj in requested:
            if isinstance(obj, DGTDVolumeDFT):
                self.volumes.append(VolumeDFT(obj, locator, dt, pml_cells))
                continue
            if isinstance(obj, Snapshot):
                snap = FieldSnapshot(obj, locator, dt, steps, directory)
                if snap.path in paths:
                    raise ValueError(f"Duplicate DG snapshot filename {snap.path}")
                paths.add(snap.path)
                self.snapshots.setdefault(snap.index, []).append(snap)
                continue
            points = array_points(obj) if isinstance(obj, RxArray) else np.asarray([obj.point], dtype=float)
            fields = components(getattr(obj, "outputs", None), receiver=True)
            lengths = loop_size(obj, fields)
            if hasattr(obj, "_dgtd_record"):
                self.study_receivers[len(self.receivers)] = (obj._study_id, obj._dgtd_record)
            for point, cell, w in locator.receiver_weights(points, pml_cells):
                offsets = 6 * (cell * op.n + np.arange(op.n))
                self.receivers.append((point, getattr(obj, "id", None), fields, len(rows)))
                if pml_cells is not None and pml_cells[cell].any():
                    self.pml_receivers.add(len(self.receivers))
                for f in fields:
                    if f in CURRENTS:
                        self.current_loops[len(self.receivers)] = lengths
                        center = loop_center(obj, point, f)
                        self.current_centers[len(self.receivers), f] = center
                        rows.append(current_row(op, center, f, lengths, locator=locator, pml=pml_cells))
                    else:
                        rows.append(_row(offsets + COMPONENTS.index(f), w, op.size))
        warn_pml(len(self.pml_receivers))
        if rows:
            if layout is not None:
                rows = [layout.row(row) for row in rows]
            self.projection = _Projection(backend, state, rows, steps)

    def sample(self, fields, index):
        if self.projection:
            self.projection.sample(index)
        for volume in self.volumes:
            volume.sample(fields, index)
        if index in self.snapshots:
            for snap in self.snapshots[index]:
                snap.write(fields, self.backend)

    def write(self, root, count=None):
        for i, volume in enumerate(self.volumes, 1):
            volume.write(root.create_group(f"volume_dft/volume{i}"), COMPONENTS)
        from gprMax.fields_outputs import write_receiver_quantity

        write_receiver_header(root, self.receivers, self.study_receivers)
        if self.projection:
            data = self.projection.read(stop=count)
            for i, (point, name, fields, start) in enumerate(self.receivers, 1):
                group = receiver_group(root, i, point, name, self.receiver_trace, i in self.pml_receivers)
                if i in self.current_loops:
                    group.attrs["CurrentLoopWidths_m"] = self.current_loops[i]
                if i - 1 in self.study_receivers:
                    key, record = self.study_receivers[i - 1]
                    group.attrs.update(StudyID=key, Recorded=record)
                    if not record:
                        continue
                for j, field in enumerate(fields):
                    ds = group.create_dataset(field, data=data[start + j])
                    write_receiver_quantity(ds, field, self.dt, 0.0)
                    if field in CURRENTS:
                        ds.attrs["CurrentLoopCenter_m"] = self.current_centers[i, field]


class FieldSnapshot:
    def __init__(self, obj, locator, dt, steps, directory):
        self.index = obj.resolve_iteration(dt, steps)
        self.time = self.index * dt
        self.fields = components(obj.outputs)
        ext = ".vtkhdf" if obj.file_extension is None else obj.file_extension
        if ext not in (".h5", ".vtkhdf"):
            raise ValueError("DG snapshot fileext must be .h5 or .vtkhdf")
        lo, hi, dl = np.asarray((obj.lower_bound, obj.upper_bound, obj.dl), dtype=float)
        if not np.isfinite([lo, hi, dl]).all() or np.any(hi <= lo) or np.any(dl <= 0):
            raise ValueError("DG snapshot requires finite ordered bounds and positive spacing")
        self.shape, pitch = zip(*(dg_intervals(a, b, d) for a, b, d in zip(lo, hi, dl)))
        dl = np.asarray(pitch)
        if min(self.shape) < 1:
            raise ValueError("DG snapshot spacing must fit at least one output cell along each axis")
        self.origin, self.spacing = lo, dl
        axes = [a + (np.arange(n) + 0.5) * d for a, n, d in zip(lo, self.shape, dl)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        self.cells, self.weights = locator.locate(points)
        # The run selects the output directory, including any DGTD subgrid ID.
        path = Path(directory) / Path(obj.filename).name
        self.path = path.with_suffix(ext) if path.suffix in (".h5", ".vtkhdf") else path.with_name(path.name + ext)

    def write(self, data, backend=None, *, active=COMPONENTS):
        self.path.parent.mkdir(parents=True, exist_ok=True)

        sampled = None
        components = [active.index(field) if field in active else -1 for field in self.fields]
        if hasattr(data, "gpudata"):
            from .cuda_observations import snapshot

            sampled = snapshot(backend, data, self.cells, self.weights, components)
        elif hasattr(data, "interpolate_snapshot"):
            sampled = data.interpolate_snapshot(
                self.cells, self.weights, components, stride=len(active)
            )

        def interpolate(field):
            index = self.fields.index(field)
            if sampled is not None:
                return sampled[index].reshape(self.shape)
            component = components[index]
            if component < 0:
                values = np.zeros(len(self.cells))
            else:
                values = np.einsum("ij,ij->i", data[self.cells, :, component], self.weights)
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
                    h[field].attrs["Units"] = "V/m" if field.startswith("E") else "A/m"
