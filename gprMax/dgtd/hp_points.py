"""Protect the mesh supporting point loads and measurements during joint refinement."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .hp_goal import _receivers
from .hp_selection import _materials
from .point_sources import point_elements


def _nodes(op):
    nodes = getattr(op, "geometry_nodes", None)
    return op.xyz if nodes is None else nodes


def _site_cells(op, objects):
    """Keep each probe's trace separate even when nearby probes share cells."""
    from gprMax.user_objects.cmds_multiuse import HertzianDipole, MagneticDipole

    groups = [cells for cells, _ in _receivers(op, objects)]
    points = [o.point for o in objects if isinstance(o, (HertzianDipole, MagneticDipole))]
    if points:
        groups.append(point_elements(op, points))
    return tuple(
        np.unique(cells[(cells >= 0) & (cells < op.physical_count)])
        for cells in groups
    )


@dataclass
class PointPatch:
    """CAD interior vertices to embed and physical cells to verify after remeshing."""

    vertices: np.ndarray
    entities: np.ndarray
    centers: np.ndarray
    nodes: np.ndarray
    materials: np.ndarray
    sites: int
    connectivity: np.ndarray | None = None
    support: tuple = ()
    objects: tuple = ()

    @classmethod
    def collect(cls, op, objects, neighbors):
        """Collect dipole and receiver cells and their surrounding flux stencils."""
        planar = hasattr(op, "perimeter")
        mesh = getattr(op, "mesh", None)
        if mesh is None:
            return None
        owners = (
            getattr(mesh, "vertex_entities", None)
            if planar
            else mesh.get("vertex_entities")
        )
        if owners is None:
            return None
        groups = _site_cells(op, objects)
        if not groups:
            return None
        sites = np.unique(np.concatenate(groups))
        if not len(sites):
            return None
        indices = mesh.tri if planar else op.tets
        # Cover the full star of each site, including cells across a vertex,
        # then its face flux stencil. A face count alone depends on valence.
        cells = np.flatnonzero(
            np.isin(indices[: op.physical_count], indices[sites]).any(axis=1)
        )
        near = neighbors[cells]
        cells = np.union1d(cells, near[(near >= 0) & (near < op.physical_count)])
        cells = np.r_[sites, np.setdiff1d(cells, sites)]
        ids = np.unique(indices[cells])
        # CAD boundaries, interfaces and embedded features own their nodes.
        # Adding coincident geometric points there can split or fold a face.
        ids = ids[owners[ids] > 0]
        vertices = mesh.points if planar else op.vertices
        ids = ids[np.lexsort(vertices[ids].T[::-1])]
        # Include every reference cell enclosed by these interior points.
        # The worker can then undo local edge or face flips with a common hull.
        local = np.full(len(vertices), -1, dtype=np.intp)
        local[ids] = np.arange(len(ids))
        links = local[indices[: op.physical_count]]
        links = links[(links >= 0).all(axis=1)]
        return cls(
            vertices[ids],
            owners[ids],
            op.xyz[cells].mean(axis=1),
            _nodes(op)[cells],
            _materials(op)[cells],
            len(sites),
            links,
            tuple(np.searchsorted(sites, group) for group in groups),
            tuple(objects),
        )

    def match(self, op):
        """Return retained cells, requiring the original support at every site."""
        # Gmsh may reorder elements and local vertices. Compare physical
        # geometry nodes including those of curved edges and faces.
        new = cKDTree(op.xyz[: op.physical_count].mean(axis=1)).query(self.centers)[1]
        nodes = _nodes(op)
        matched = self.materials == _materials(op)[new]
        for start in range(0, len(new), 1024):
            block = slice(start, start + 1024)
            a, b = self.nodes[block], nodes[new[block]]
            span = np.ptp(a, axis=1).max(axis=1)
            tol = span * 1e-10 + np.abs(a).max(axis=(1, 2)) * (32 * np.finfo(float).eps)
            delta = np.abs(a[:, :, None] - b[:, None, :]).max(axis=-1)
            matched[block] &= delta.min(axis=2).max(axis=1) <= tol
        if not matched[: self.sites].all():
            raise ValueError("hp remesh changed a source or receiver cell")
        # Renumbering alone can switch the lowest-index trace across a face.
        groups = _site_cells(op, self.objects)
        if len(groups) != len(self.support) or any(
            not np.array_equal(np.sort(new[ids]), owners)
            for ids, owners in zip(self.support, groups)
        ):
            raise ValueError("hp remesh changed a source or receiver trace")
        return new[matched]
