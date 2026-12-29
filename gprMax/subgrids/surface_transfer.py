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
* **Filter.** The three-point filter acts along the normal of each face. Two
  faces that share a box edge would then give it different potentials. The
  filter is therefore faded out, as the gradient of a potential, on the nodes
  next to the box edges.

The filter is needed for late-time stability. Without it, this transfer together
with the edge averages on the Outer Surface lets a high-frequency oscillation
grow slowly.
"""

import numpy as np
from scipy.interpolate import InterpolatedUnivariateSpline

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


class InnerSurfaceTransfer:
    """Interpolate the tangential main grid field onto the six Inner Surface faces.

    Args:
        subgrid: SubGridBaseGrid giving the Inner Surface position in main grid
            cells, the refinement ratio, spline order and filter setting.
        spacing: main grid cell sizes (dx, dy, dz) in metres.
        dtype: precision of the fields.
    """

    def __init__(self, subgrid, spacing, dtype):
        self.lower = (subgrid.i0, subgrid.j0, subgrid.k0)
        self.upper = (subgrid.i1, subgrid.j1, subgrid.k1)
        self.ratio = subgrid.ratio
        self.filter = subgrid.filter
        self.spacing = tuple(float(d) for d in spacing)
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

    def _plane(self, fields, normal, position, magnetic):
        """Return both tangential components on one plane of main grid nodes.

        Edge q joins nodes q and q + 1 for E, but q - 1 and q for H, whose nodes
        are the centres of cells q.
        """

        shift = int(magnetic)
        first, second = (axis for axis in range(3) if axis != normal)
        nodes = [slice(self.lower[a] - shift, self.upper[a] + 1) for a in range(3)]
        edges = [slice(s.start + shift, s.stop - 1 + shift) for s in nodes]

        def sample(component, along_normal):
            index = [edges[a] if a == component else nodes[a] for a in range(3)]
            index[normal] = along_normal
            return fields[component][tuple(index)]

        if not self.filter:
            return [sample(first, position), sample(second, position)]

        plane = [
            0.25 * sample(c, position - 1) + 0.5 * sample(c, position) + 0.25 * sample(c, position + 1)
            for c in (first, second)
        ]
        # The filter adds a quarter of the second difference of the potential.
        # Remove that on the border nodes: one row for E, and for H the two rows
        # that straddle the surface of the adjoining face.
        added = 0.25 * (sample(normal, position + shift) - sample(normal, position - 1 + shift))
        border = 1 + shift
        added[border:-border, border:-border] = 0
        plane[0] -= np.diff(added, axis=0) * (self.spacing[normal] / self.spacing[first])
        plane[1] -= np.diff(added, axis=1) * (self.spacing[normal] / self.spacing[second])
        return plane
