"""Frequency-domain volume observations on three-dimensional DG meshes."""

from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix

from gprMax.ntff.conventions import FORWARD_TRANSFORM_KERNEL, PHASOR_TIME_DEPENDENCE
from gprMax.ntff.frequency_domain import validate_nyquist_frequencies

from .geometry import control_points, geometry_basis, map_points
from .selected_dft import SelectedDFT


def _traces(locator, points, pml_cells):
    """Resolve the same DG traces as receivers, marking invalid samples as holes."""
    average = locator.op.receiver_trace == "average"
    for start in range(0, len(points), 512):
        block = points[start : start + 512]
        rows, cells, bary = locator.containing(block)
        hits, first, counts = np.unique(rows, return_index=True, return_counts=True)
        valid = np.ones(len(hits), dtype=bool)
        if pml_cells is not None:
            valid &= ~np.logical_or.reduceat(pml_cells[cells], first)
        if average:
            for j in np.flatnonzero(valid & (counts > 1)):
                part = slice(first[j], first[j] + counts[j])
                try:
                    locator.check_interior(cells[part], bary[part], "DGTDVolumeDFT point")
                except ValueError:
                    # Averages on walls and material jumps have no unique trace.
                    valid[j] = False
            take = np.repeat(valid, counts)
            weights = np.repeat(1.0 / counts[valid], counts[valid])
        else:
            take = first[valid]  # containing() sorts by element index.
            weights = np.ones(valid.sum())
        yield start + rows[take], cells[take], bary[take], weights


def _intersecting_elements(locator, obj, pml_cells):
    """Separate a box from affine tetrahedra or conservatively bound curved cells."""
    lo, hi = np.asarray(obj.p1), np.asarray(obj.p2)
    centre, half_width = (lo + hi) * 0.5, (hi - lo) * 0.5
    tol = 1e-10 * locator.radius
    keep = np.all((locator.upper >= lo - tol) & (locator.lower <= hi + tol), axis=1)
    if pml_cells is not None:
        keep &= ~pml_cells[: len(keep)]
    inside = np.all((locator.lower >= lo) & (locator.upper <= hi), axis=1)
    boundary = np.flatnonzero(keep & ~inside)
    for start in range(0, len(boundary), 512):
        ids = boundary[start : start + 512]
        xyz = locator.op.xyz[ids]
        # The box normals were tested above. Also test tetrahedron face
        # normals and all cross products of tetrahedron edges with box edges.
        axes = [
            np.cross(xyz[:, b] - xyz[:, a], xyz[:, c] - xyz[:, a])
            for a, b, c in combinations(range(4), 3)
        ]
        for a, b in combinations(range(4), 2):
            axes.extend(np.cross(xyz[:, b] - xyz[:, a], edge) for edge in np.eye(3))
        normals = np.stack(axes, axis=2)
        # Project the Bernstein hull to avoid losing a bowed edge or face.
        extent = np.einsum("i,kij->kj", half_width + tol, abs(normals))
        projection = (control_points(locator.op, ids) - centre) @ normals
        keep[ids] = ((projection.min(axis=1) <= extent) & (projection.max(axis=1) >= -extent)).all(axis=1)
    return np.flatnonzero(keep)


class VolumeDFT:
    """Cartesian spectra interpolated from selected element-local spectra."""

    def __init__(self, obj, locator, dt, pml_cells):
        validate_nyquist_frequencies(obj.frequencies, dt)
        self.op, self.request = locator.op, obj
        op = self.op
        self.axes = [np.linspace(a, b, n) for a, b, n in zip(obj.p1, obj.p2, obj.shape)]
        points = np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1).reshape(-1, 3)
        traces = _traces(locator, points, pml_cells)
        rows, owners, bary, weights = (np.concatenate(parts) for parts in zip(*traces))
        self.element_id = np.full(len(points), -1)
        self.element_id[rows] = owners
        self.traces = None
        if op.receiver_trace == "average":
            self.traces = rows, owners, weights
            # Mark multi-owner samples separately from invalid points (-1).
            self.element_id[np.bincount(rows, minlength=len(points)) > 1] = -2

        self.elements = np.unique(owners)
        if obj.save_tetrahedra:
            # Include whole elements between Cartesian samples.
            self.elements = np.union1d(self.elements, _intersecting_elements(locator, obj, pml_cells))

        nodes = op.n * np.searchsorted(self.elements, owners)[:, None] + np.arange(op.n)
        shape = (len(points), op.n * len(self.elements))
        values = np.empty(nodes.shape)
        for first in range(0, len(rows), 4096):
            block = slice(first, first + 4096)
            values[block] = op.ref.basis(bary[block]) * weights[block, None]
        # The locator already returns hits grouped by point in ascending order.
        offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=len(points))) * op.n]
        self.projection = csr_matrix((values.ravel(), nodes.ravel(), offsets), shape)
        if self.elements.size and (int(self.elements[-1]) + 1) * op.n * 6 - 1 > np.iinfo(np.int32).max:
            raise ValueError("DGTDVolumeDFT exceeds the device index range")
        indices = self.elements[:, None] * (op.n * 6) + np.arange(op.n * 6)
        self.indices = indices.ravel().astype(np.int32)
        self.dft = SelectedDFT(self.indices, obj.frequencies, dt)
        self.samples = 0

    def sample(self, state, index):
        self.dft.sample(state, index)
        self.samples += 1

    def write(self, group, components):
        obj, op = self.request, self.op
        group.attrs.update(
            SampleInterval=self.dft.dt,
            TimeOrigin=0.0,
            SampleCount=self.samples,
            LastSampleTime=(self.samples - 1) * self.dft.dt,
            ForwardTransformKernel=FORWARD_TRANSFORM_KERNEL,
            PhasorTimeDependence=PHASOR_TIME_DEPENDENCE,
            ReceiverTrace=op.receiver_trace,
            CollectionBackend=self.dft.backend,
            ComponentOrder=components,
            AxisOrder="frequency,x,y,z",
        )
        for name, axis in zip("xyz", self.axes):
            group.create_dataset(name, data=axis).attrs["Units"] = "m"
        group.create_dataset("frequency", data=obj.frequencies).attrs["Units"] = "Hz"
        valid = self.element_id != -1
        group["valid"] = valid.reshape(obj.shape)
        group["element_id"] = self.element_id.reshape(obj.shape)
        if self.traces is not None:
            traces = group.create_group("traces")
            traces["point_index"], traces["element_id"], traces["weight"] = self.traces

        bins = len(obj.frequencies)
        spectra = self.dft.read().reshape(bins, len(self.elements), op.n, 6)
        if not np.isfinite(spectra).all():
            raise FloatingPointError("Nonfinite DGTD volume spectrum")
        if obj.save_tetrahedra:
            local = group.create_group("tetrahedra")
            local.attrs.update(AxisOrder="frequency,element,node", GeometryOrder=op.geometry_order)
            local["element_id"] = self.elements
            local["barycentric"] = op.ref.nodes
            hp = getattr(op, "hp", None)
            local["field_order"] = (
                hp.orders[self.elements] if hp is not None else np.full(len(self.elements), op.ref.order)
            )
            coords = map_points(op, self.elements, op.ref.nodes)
            local.create_dataset("coordinates", data=coords).attrs["Units"] = "m"
            if op.geometry_nodes is None:
                local["geometry_barycentric"] = np.eye(4)
                geometry = op.xyz[self.elements]
            else:
                local["geometry_barycentric"] = geometry_basis(op.geometry_order).nodes
                geometry = op.geometry_nodes[self.elements]
            local.create_dataset("geometry_nodes", data=geometry).attrs["Units"] = "m"
        for i, name in enumerate(components):
            units = "V s/m" if name.startswith("E") else "A s/m"
            ds = group.create_dataset(name, shape=(bins, *obj.shape), dtype=spectra.dtype)
            ds.attrs["Units"] = units
            if obj.save_tetrahedra:
                local.create_dataset(name, data=spectra[..., i]).attrs["Units"] = units
        # Project one bin at a time so no additional frequency cube is needed.
        for f, values in enumerate(spectra):
            cartesian = self.projection @ values.reshape(-1, 6)
            cartesian[~valid] = np.nan
            for i, name in enumerate(components):
                group[name][f] = cartesian[:, i].reshape(obj.shape)
