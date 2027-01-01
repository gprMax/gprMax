# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

"""Main grid to subgrid transfer on the Inner Surface that preserves static fields.

A static E or H field has no circulation around any Yee face. The tangential
field handed to the subgrid must keep that property on the whole closed
surface. Any circulation left over acts as a constant charge current, and the
other field then grows linearly for as long as the static field lasts.

Three rules keep it. Below, a *node* carries the scalar potential of a static
field, and an *edge* joins two nodes and carries one field component. Nodes are
cell corners for E and cell centres for H.

* **Interpolation.** Nodes are interpolated with a spline. The edge weights are
  derived from the node weights, so the interpolated edges are differences of
  the interpolated nodes. For linear interpolation a component is therefore
  constant along its own axis and linear across it.
* **Extent.** H nodes sit half a cell off the surface, so the H samples extend
  one main grid cell past each end of a face.
* **Filter.** A three-point filter acts along all three axes on every component.
  Each face then samples one common filtered field, so two faces that share a box
  edge agree there. A filter along the face normal alone does not have this
  property. No cell size enters, so the rule holds for any dx, dy and dz.

The filter is also needed for late-time stability. Without it, a wave that
alternates in sign from cell to cell along a face is passed on and can grow.

Filtering along a face also mixes the fields on both sides of an object that
crosses it. Inside a perfect conductor that gives a field to edges where it must
be zero, and close to a rod it loses accuracy. ``InnerSurfaceTransfer.suits``
finds these models. They keep the earlier transfer, as does ``filter=False``.
"""

import logging

import numpy as np
from scipy.interpolate import InterpolatedUnivariateSpline

logger = logging.getLogger(__name__)

AXES = "xyz"
# Names of the lower and upper face normal to each axis
FACES = (("left", "right"), ("front", "back"), ("bottom", "top"))


def node_weights(source, target, order):
    """Matrix taking samples at ``source`` to spline values at ``target``."""

    if order == 1:
        first = np.clip(np.searchsorted(source, target, side="right") - 1, 0, len(source) - 2)
        fraction = (target - source[first]) / (source[first + 1] - source[first])
        weights = np.zeros((len(target), len(source)))
        rows = np.arange(len(target))
        weights[rows, first] = 1 - fraction
        weights[rows, first + 1] = fraction
        return weights
    basis = np.eye(len(source))
    return np.array([InterpolatedUnivariateSpline(source, row, k=order)(target) for row in basis]).T


def edge_weights(nodes, ratio):
    """Edge matrix E with ``diff(nodes @ p) * ratio == E @ diff(p)`` for every p.

    ``ratio`` converts differences to field values, as fine edges are shorter.
    Node weights sum to one, so the last column of the telescoped sum vanishes.
    """

    return -np.cumsum(np.diff(nodes, axis=0), axis=1)[:, :-1] * ratio


def smooth(before, centre, after):
    """Three-point filter that removes a field alternating in sign."""

    return 0.25 * before + 0.5 * centre + 0.25 * after


def allows_curl_free_transfer(main_grid, subgrid):
    """True if this filtered subgrid can use the transfer of this module. Logs if not."""

    if InnerSurfaceTransfer(subgrid, main_grid.Ex.dtype).suits(main_grid):
        return True
    logger.info(
        f"[{subgrid.name}] A perfect conductor or an object crosses the Inner Surface, so this "
        "subgrid uses the earlier field transfer. Fields can grow slowly in long runs."
    )
    return False


class InnerSurfaceTransfer:
    """Filter and interpolate the tangential main grid field onto the six Inner Surface faces.

    Args:
        subgrid: SubGridBaseGrid giving the Inner Surface position in main grid
            cells, the refinement ratio and the spline order.
        dtype: precision of the fields.
    """

    def __init__(self, subgrid, dtype):
        self.lower = (subgrid.i0, subgrid.j0, subgrid.k0)
        self.upper = (subgrid.i1, subgrid.j1, subgrid.k1)
        self.ratio = subgrid.ratio
        self.electric_weights, self.magnetic_weights = [], []
        for cells in np.subtract(self.upper, self.lower):
            nodes, edges = self._electric_axis(int(cells), subgrid.interpolation)
            self.electric_weights.append((nodes.astype(dtype), edges.astype(dtype)))
            nodes, edges = self._magnetic_axis(int(cells), subgrid.interpolation)
            self.magnetic_weights.append((nodes.astype(dtype), edges.astype(dtype)))

    def _electric_axis(self, cells, order):
        target = np.arange(cells * self.ratio + 1) / self.ratio
        nodes = node_weights(np.arange(cells + 1.0), target, order)
        return nodes, edge_weights(nodes, self.ratio)

    def _magnetic_axis(self, cells, order):
        # One extra fine node at each end closes the edges on the face border.
        source = np.arange(cells + 2) - 0.5
        target = (np.arange(cells * self.ratio + 2) - 0.5) / self.ratio
        nodes = node_weights(source, target, order)
        # The adjoining face interpolates linearly to these two nodes.
        nodes[[0, -1]] = node_weights(source, target[[0, -1]], 1)
        return nodes[1:-1], edge_weights(nodes, self.ratio)

    def electric(self, fields):
        """Yield (name, values) for tangential E, from main grid (Ex, Ey, Ez)."""

        for normal, face, position in self._faces():
            coarse = self._plane(fields, normal, position, magnetic=False)
            yield from self._refine("e", normal, face, coarse, self.electric_weights)

    def magnetic(self, fields):
        """Yield (name, values) for tangential H, from main grid (Hx, Hy, Hz).

        H is needed half a subgrid cell outside the Inner Surface, which lies
        between two main grid planes of H nodes.
        """

        offset = self.ratio // 2 / self.ratio
        for normal, face, position in self._faces():
            outer = offset if position == self.lower[normal] else 1 - offset
            below = self._plane(fields, normal, position - 1, magnetic=True)
            above = self._plane(fields, normal, position, magnetic=True)
            coarse = [(1 - outer) * a + outer * b for a, b in zip(below, above)]
            yield from self._refine("h", normal, face, coarse, self.magnetic_weights)

    def _faces(self):
        for normal, (low, high) in enumerate(FACES):
            yield normal, low, self.lower[normal]
            yield normal, high, self.upper[normal]

    def _refine(self, field, normal, face, coarse, weights):
        first, second = (axis for axis in range(3) if axis != normal)
        (nodes_1, edges_1), (nodes_2, edges_2) = weights[first], weights[second]
        yield f"{field}{AXES[first]}_{face}", edges_1 @ coarse[0] @ nodes_2.T
        yield f"{field}{AXES[second]}_{face}", nodes_1 @ coarse[1] @ edges_2.T

    def _layers(self, normal, position, component, magnetic):
        """Index the edges of one component on the three planes the filter reads.

        Edge q joins nodes q and q + 1 for E, but q - 1 and q for H, whose nodes
        are the centres of cells q. One extra node on every side feeds the filter.
        """

        shift = int(magnetic)
        index = [slice(self.lower[a] - shift - 1, self.upper[a] + 2) for a in range(3)]
        nodes = index[component]
        index[component] = slice(nodes.start + shift, nodes.stop - 1 + shift)
        for layer in (position - 1, position, position + 1):
            index[normal] = slice(layer, layer + 1)
            yield tuple(index)

    def _plane(self, fields, normal, position, magnetic):
        """Return both filtered tangential components on one plane of nodes."""

        plane = []
        for component in (axis for axis in range(3) if axis != normal):
            layers = self._layers(normal, position, component, magnetic)
            values = smooth(*(fields[component][index].squeeze(normal) for index in layers))
            values = smooth(values[:-2], values[1:-1], values[2:])
            plane.append(smooth(values[:, :-2], values[:, 1:-1], values[:, 2:]))
        return plane

    def samples(self, magnetic):
        """Yield (name, component, planes, weights) for each tangential component, for device kernels.

        ``planes`` index the main grid edges on each plane the normal filter
        reads, without the extra edges that the filter along the face reads.
        ``weights`` are the matrices for the two axes of the face.
        """

        field, axis_weights = (
            "eh"[magnetic],
            (self.electric_weights, self.magnetic_weights)[magnetic],
        )
        for normal, face, position in self._faces():
            first, second = (axis for axis in range(3) if axis != normal)
            for component in (first, second):
                index = [
                    slice(s.start + 1, s.stop - 1)
                    for s in next(self._layers(normal, position, component, magnetic))
                ]
                planes = []
                for layer in range(position - 1 - magnetic, position + 2):
                    index[normal] = layer
                    planes.append(tuple(index))
                # Edge weights along the component, node weights across it
                weights = tuple(
                    axis_weights[axis][int(axis == component)] for axis in (first, second)
                )
                yield f"{field}{AXES[component]}_{face}", component, planes, weights

    def suits(self, main_grid):
        """True if the main grid medium allows this transfer.

        Of the edges that the filter reads, none may be a perfect conductor, and
        the material may change along one axis at most.
        """

        conductors = [m.numID for m in main_grid.materials if m.is_pec or m.is_pmc]
        layered = {0, 1, 2}
        for component in range(3):
            for family, magnetic in (("E", False), ("H", True)):
                ids = main_grid.ID[main_grid.IDlookup[family + AXES[component]]]
                # Lowest and highest material on each plane normal to each axis
                lowest = [np.full(n, np.iinfo(ids.dtype).max, ids.dtype) for n in ids.shape]
                highest = [np.zeros(n, ids.dtype) for n in ids.shape]
                for index in self._sampled(component, magnetic):
                    block = ids[index]
                    if np.isin(block, conductors).any():
                        return False
                    for axis in range(3):
                        others = tuple(a for a in range(3) if a != axis)
                        part = index[axis]
                        lowest[axis][part] = np.minimum(lowest[axis][part], block.min(axis=others))
                        highest[axis][part] = np.maximum(
                            highest[axis][part], block.max(axis=others)
                        )
                layered = {a for a in layered if (highest[a] <= lowest[a]).all()}
        return bool(layered)

    def _sampled(self, component, magnetic):
        for normal, _, position in self._faces():
            if normal != component:
                for plane in (position - 1, position) if magnetic else (position,):
                    yield from self._layers(normal, plane, component, magnetic)
