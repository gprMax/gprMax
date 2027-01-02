"""Sample split Yee fields at receivers and collocate the correct side in snapshots.

The first trace remains in the ordinary field arrays. Electric masks use
bits for the cyclic quadrants (--,+-,++,-+) along (axis+1,axis+2) modulo 3.
Magnetic masks use bits 0 and 1 for the lower and upper normal half cells.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np

from gprMax.grid.coordinates import grid_origin

from . import config
from .snapshots import YEE_OFFSETS, _snapshot_axis_strides


class FieldBatch:
    """Requested samples from Ex, Ey, Ez, Hx, Hy, Hz, extra E and extra H.

    A single index in the concatenated address space works on CPU and GPU.
    No combined field array is allocated. The first axis of values is time.
    """

    def __init__(self, sources, samples, grid, split):
        self.sources = np.asarray(sources, dtype=np.int64)
        self.values = np.zeros((samples, len(sources)), dtype=grid.Ex.dtype)
        self._parts = []
        # Device gathers consume the encoded addresses directly. Only the
        # CPU needs per-field index and destination arrays for these samples.
        if config.sim_config.general["solver"] in ("cuda", "metal"):
            return
        start = 0
        for field in (*[getattr(grid, name) for name in YEE_OFFSETS], split.extra_e, split.extra_h):
            cols = np.flatnonzero((self.sources >= start) & (self.sources < start + field.size))
            if cols.size:
                self._parts.append((field, cols, self.sources[cols] - start))
            start += field.size

    def store(self, step):
        for field, cols, indices in self._parts:
            self.values[step, cols] = field.ravel()[indices]


@dataclass
class SplitOutputs:
    receivers: FieldBatch | None
    snapshots: dict[int, FieldBatch]


def _locations(grid, system):
    """Group the native samples by component and coordinate, primary first."""
    split = system.split
    locations = defaultdict(dict)
    stride = grid.Ex.size
    names = tuple(YEE_OFFSETS)
    # A point probe should not require a Python record for every edge of a
    # large screen. Snapshots, in contrast, can span the entire surface.
    wanted = None
    if not grid.snapshots:
        wanted = {
            (name, tuple(rx.coord))
            for rx in grid.rxs if getattr(rx, "study_record", None) is not False
            for name in rx.outputs if name in YEE_OFFSETS
        }
        if not wanted:
            return locations

    def add(component, point, primary, mask, address):
        if wanted is not None and (names[component], point) not in wanted:
            return
        samples = locations[names[component]].get(point)
        if samples is None:
            dense = component * stride + np.ravel_multi_index(point, grid.Ex.shape)
            samples = locations[names[component]][point] = [(primary, dense)]
        samples.append((mask, address))

    for row in np.flatnonzero(split.edge_trace >= 0):
        slot = int(split.edge_trace[row])
        edge = system.edge_info[row]
        add(int(edge[0]), tuple(edge[1:4]), *split.masks[slot], 6 * stride + slot)
    for slot, face in enumerate(split.upper_faces):
        add(int(face[0]) + 3, tuple(face[1:]), 1, 2, 6 * stride + len(split.extra_e) + slot)
    return locations


def _window_samples(name, points, first, last):
    """Include native samples on both faces of the output window."""
    offset = np.asarray(YEE_OFFSETS[name])
    lower, upper = 2 * first, 2 * last
    rows, indices = [], []
    for point, samples in points.items():
        position = 2 * np.asarray(point) + offset
        if np.any(position < lower) or np.any(position > upper):
            continue
        for side, (mask, index) in enumerate(samples):
            rows.append((*point, side, mask))
            indices.append(index)
    return np.asarray(rows, dtype=np.int32), indices


def prepare_split_outputs(grid):
    """Bind the current receiver positions and snapshot windows once per run."""
    system = getattr(grid, "impedance_surfaces", None)
    split = getattr(system, "split", None)
    if split is None or not (grid.rxs or grid.snapshots):
        return None
    locations = _locations(grid, system)
    sources = []
    for rx in grid.rxs:
        rx.impedance_fields = {}
        if getattr(rx, "study_record", None) is False:
            continue
        for name in rx.outputs:
            samples = locations.get(name, {}).get(tuple(rx.coord))
            if samples:
                start = len(sources)
                sources.extend(index for _, index in samples[1:])
                masks = np.array([mask for mask, _ in samples], dtype=np.uint8)
                rx.impedance_fields[name] = (masks, slice(start, len(sources)))
    receivers = FieldBatch(sources, grid.iterations, grid, split) if sources else None
    if receivers is not None:
        for rx in grid.rxs:
            for name, (masks, cols) in rx.impedance_fields.items():
                rx.impedance_fields[name] = (masks, receivers.values[:, cols])

    by_time = defaultdict(list)
    for snap in grid.snapshots:
        by_time[snap.iteration].append(snap)
    snapshots = {}
    windows = {}
    for iteration, requests in by_time.items():
        sources = []
        for snap in requests:
            snap.impedance_fields = {}
            view = snap.grid_view
            # Coarse sampling rounds the cell count up. A final cell can
            # extend beyond the requested upper bound and use its next face.
            last = view.start + view.size * view.step
            for name, points in locations.items():
                if not snap.outputs[name]:
                    continue
                # Movie frames can share the geometry, but each frame needs
                # its own values on the snapshot clock.
                key = name, tuple(view.start), tuple(last)
                if key not in windows:
                    windows[key] = _window_samples(name, points, view.start, last)
                rows, indices = windows[key]
                if indices:
                    start = len(sources)
                    sources.extend(indices)
                    snap.impedance_fields[name] = (rows, slice(start, len(sources)))
        if sources:
            batch = snapshots[iteration] = FieldBatch(sources, 1, grid, split)
            for snap in requests:
                for name, (rows, cols) in snap.impedance_fields.items():
                    snap.impedance_fields[name] = (rows, batch.values[0, cols])
    return SplitOutputs(receivers, snapshots) if receivers or snapshots else None


def _region(name, direction):
    """Incident sectors seen from a cell centre. Zero means exactly on a cut."""
    axis = "xyz".index(name[1])
    if name[0] == "H":
        return 1 if direction[axis] < 0 else 2 if direction[axis] > 0 else 3
    b, c = direction[(axis + 1) % 3], direction[(axis + 2) % 3]
    signs = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    return sum(1 << q for q, (x, y) in enumerate(signs) if x * b >= 0 and y * c >= 0)


def resolve_absorption_edges(system, name, offsets, addresses, shape):
    """Give a tagged cell's secondary E traces addresses after the Yee array.

    Each column of the stencil is sorted in cell order before substitution.
    Look up only split edges incident on that quadrant, including both
    copies of a collapsed TE offset. A crossing may have four traces.
    """
    split = system.split
    rows = np.flatnonzero(
        (split.edge_trace >= 0) & (system.edge_info[:, 0] == "xyz".index(name[1]))
    )
    if not rows.size or not addresses.size:
        return
    slots = split.edge_trace[rows]
    masks = split.masks[slots, 1]
    locations = np.ravel_multi_index(system.edge_info[rows, 1:4].T, shape)
    stride = np.prod(shape)
    for column, offset in enumerate(offsets):
        selected = np.flatnonzero(masks & _region(name, 1 - 2 * offset))
        edges = addresses[:, column]
        cells = np.searchsorted(edges, locations[selected])
        inside = cells < edges.size
        cells, selected = cells[inside], selected[inside]
        match = edges[cells] == locations[selected]
        edges[cells[match]] = stride + slots[selected[match]]


def collocate_split_fields(snap):
    """Replace primary contributions by the incident side of each output cell.

    Invert the native snapshot interpolation stencil only at shared locations.
    A coarse centre exactly on a discontinuity takes the first incident side.
    """
    view = snap.grid_view
    for name, (rows, values) in snap.impedance_fields.items():
        primary = np.arange(len(rows)) - rows[:, 3]
        q = (view.step - YEE_OFFSETS[name]) * _snapshot_axis_strides()
        weight = 1 / np.prod(1 + q % 2)
        for offset in product(*(range(1 + int(x % 2)) for x in q)):
            mask = _region(name, q % 2 - 2 * np.asarray(offset))
            selected = np.flatnonzero(rows[:, 4] & mask)
            # Rows are grouped by position and numbered from the dense side.
            first = selected[np.unique(primary[selected], return_index=True)[1]]
            extra = first[first != primary[first]]
            relative = rows[extra, :3] - view.start - q // 2 - offset
            cell, remainder = np.divmod(relative, view.step)
            valid = np.all((remainder == 0) & (cell >= 0) & (cell < view.size), axis=1)
            chosen = extra[valid]
            delta = values[chosen] - values[primary[chosen]]
            snap.snapfields[name][tuple(cell[valid].T)] += weight * delta


def _output_group(file, grid):
    parent = file.require_group("impedance_fields")
    parent.attrs["SchemaVersion"] = 1
    parent.attrs["NativeSpacing"] = grid.dl
    parent.attrs["NativeOrigin"] = grid_origin(grid)
    parent.attrs["ElectricRegionBits"] = "--,+-,++,-+ along cyclic transverse axes"
    parent.attrs["MagneticRegionBits"] = "lower,upper along component axis"
    return parent


def write_snapshot_fields(file, snap):
    """Include both native traces because a collocated value cannot recover either."""
    parent = _output_group(file, snap.grid)
    parent.attrs["iteration"] = snap.iteration
    for name, (rows, values) in snap.impedance_fields.items():
        group = parent.create_group(name)
        group["GridPosition"] = rows[:, :3]
        group["Side"] = rows[:, 3].astype(np.uint8)
        group["RegionMask"] = rows[:, 4].astype(np.uint8)
        group["Values"] = values
        group.attrs["Time"] = snap.electric_time if name[0] == "E" else snap.magnetic_time


def write_receiver_fields(file, grid, rx, dataset, count):
    """Link additional traces to the unchanged public receiver channel."""
    name = dataset.attrs["Quantity"]
    masks, values = rx.impedance_fields[name]
    group = _output_group(file, grid)
    path = dataset.name.removeprefix(file.name).lstrip("/")
    extra = group.create_dataset(path, data=values[:count])
    extra.attrs["PrimaryDataset"] = dataset.name
    extra.attrs["RegionMasks"] = masks[1:]
    extra.attrs["SampleInterval"] = dataset.attrs["SampleInterval"]
    extra.attrs["TimeSampleOffset"] = dataset.attrs["TimeSampleOffset"]
    dataset.attrs["RegionMask"] = masks[0]
    dataset.attrs["ExtraTraces"] = extra.name
