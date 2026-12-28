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

"""Independent electric and magnetic samples at opaque sheets and voxel contacts."""

from functools import lru_cache

import numpy as np


def register_sheet_faces(grid, model, faces):
    """Store normal-H face coordinates without changing either bulk cell."""
    sheets = vars(grid).setdefault("impedance_sheets", {})
    count = 0
    for face in faces:
        sheets[face] = model
        count += 1
    return count


def component_material(grid, material_id, axis):
    """Use a tensor's physical component, never its scalar display average."""
    material = grid.materials[int(material_id)]
    directions = getattr(material, "directional_materials", None)
    return material if directions is None else directions[axis]


def sheet_edge_cuts(grid, owner, model_index, reduced):
    """Map each tangential E edge to the cell adjacencies blocked by sheets."""
    sheets = getattr(grid, "impedance_sheets", {})
    cuts = {}
    upper_faces = {}
    for face, model in sheets.items():
        normal, *coord = face
        if not 0 < coord[normal] < owner.shape[normal]:
            raise ValueError("An impedance sheet needs a cell on both sides of its normal")
        if reduced:
            axis = reduced.invariant_axis
            other = coord.copy()
            other[axis] = 1 - coord[axis] if owner.shape[axis] == 2 else 0
            if normal == axis or sheets.get((normal, *other)) != model:
                raise ValueError("Extrude impedance sheets through the full 2-D invariant dimension")
        low = coord.copy()
        low[normal] -= 1
        neighbours = owner[tuple(low)], owner[tuple(coord)]
        if max(neighbours) >= 0:
            # The volume already owns this wall, or buries it entirely.
            if min(neighbours) < 0 and max(neighbours) != model_index[model]:
                raise ValueError("An impedance sheet and volume specify different models on one face")
            continue
        if not reduced or f"H{'xyz'[normal]}" in reduced.active_magnetic:
            # Keep the low-side H in the Yee lattice. A distinct high-side
            # H evolves with the material of its own half cell.
            below = component_material(grid, grid.solid[tuple(low)], normal)
            above = component_material(grid, grid.solid[tuple(coord)], normal)
            old = grid.materials[int(grid.ID[(3 + normal, *coord)])]
            if old.is_pmc and not (below.is_pmc or above.is_pmc):
                raise ValueError("A PMC MagneticEdge overlaps the normal H sample of an impedance sheet")
            grid.ID[(3 + normal, *coord)] = below.numID
            # Include constrained zero samples for side-aware field output.
            upper_faces[face] = above.numID
        for axis in range(3):
            if axis == normal:
                continue
            transverse = 3 - axis - normal
            for offset in (0, 1):
                edge = coord.copy()
                edge[transverse] += offset
                cuts.setdefault((axis, *edge), {})[normal, 1 - 2 * offset] = model_index[model]
    return cuts, upper_faces


@lru_cache(maxsize=256)
def sectors(retained, blocked):
    """Connected parts of a cyclic dual face. Bit q blocks q to (q+1)%4."""
    groups = []
    remaining = set(retained)
    for first in retained:
        if first not in remaining:
            continue
        group = {first}
        remaining.remove(first)
        todo = [first]
        while todo:
            q = todo.pop()
            prev = (q - 1) % 4
            for neighbour, cut in ((prev, prev), ((q + 1) % 4, q)):
                if neighbour in remaining and not blocked & (1 << cut):
                    remaining.remove(neighbour)
                    group.add(neighbour)
                    todo.append(neighbour)
        groups.append(tuple(sorted(group)))
    return tuple(groups)


class SplitTraces:
    """Sparse side fields and their transpose-curl stencil for Faraday's law.

    -1 in a trace array refers to the usual Yee sample. All other indices
    refer to a separate field on the same geometric edge or face.
    """

    def __init__(self, system, edge_trace, h_trace, upper_faces, masks):
        dtype = system.edge_runtime.dtype
        self.edge_trace = np.asarray(edge_trace, dtype=np.int32)
        self.h_trace = np.asarray(h_trace, dtype=np.int32)
        self.extra_e = np.zeros(np.count_nonzero(self.edge_trace >= 0), dtype=dtype)
        self.extra_h = np.zeros(len(upper_faces), dtype=dtype)
        self.upper_faces = np.asarray(list(upper_faces), dtype=np.int32).reshape(-1, 4)
        self.upper_materials = np.asarray(list(upper_faces.values()), dtype=np.intp)
        # Each secondary E slot records (primary mask, own mask).
        self.masks = np.asarray(masks, dtype=np.uint8).reshape(-1, 2)
        # Only incidences involving at least one secondary field need work.
        rows = np.repeat(np.arange(system.edge_count), system.edge_info[:, 5])
        keep = (self.edge_trace[rows] >= 0) | (self.h_trace >= 0)
        self._incidences = (
            system.edge_info[rows[keep], :4], self.edge_trace[rows[keep]],
            system.h_info[keep], self.h_trace[keep], np.sign(system.h_weight[:len(keep)][keep]),
        )
        self._plan = None

    def magnetic_plan(self, grid):
        """Compile one gather per affected H after the coefficient tables exist."""
        if self._plan is not None:
            return self._plan
        n = grid.Ex.size

        def dense(key):
            return int(key[0]) * n + np.ravel_multi_index(tuple(key[1:]), grid.Ex.shape)

        rows = {}
        for e, ei, h, hi, sign in zip(*self._incidences):
            # H uses the negative transpose of the E circulation. A sheet
            # halves both the dual path and magnetic mass, leaving the full
            # curl coefficient. Ordinary H has already used the dense E.
            dst = 3 * n + int(hi) if hi >= 0 else dense(h)
            src = 3 * n + int(ei) if ei >= 0 else dense(e)
            cell = tuple(h[1:])
            mid = self.upper_materials[hi] if hi >= 0 else grid.ID[3 + h[0]][cell]
            coeff = grid.updatecoeffsH[mid]
            weight = -sign * coeff[1 + 3 - e[0] - h[0]]
            factor = coeff[0] if hi >= 0 else 1.0
            _, terms = rows.setdefault(dst, (factor, []))
            terms.append((src, weight))
            if hi < 0:
                terms.append((dense(e), -weight))

        # Four incident edges per H, at most two terms per correction.
        targets = np.asarray(list(rows), dtype=np.int64)
        factors = np.empty(len(rows), dtype=self.extra_e.dtype)
        sources = np.zeros((len(rows), 8), dtype=np.int64)
        weights = np.zeros_like(sources, dtype=factors.dtype)
        for row, (factor, terms) in enumerate(rows.values()):
            factors[row] = factor
            for col, (src, weight) in enumerate(terms):
                sources[row, col] = src
                weights[row, col] = weight
        self._plan = targets, factors, sources, weights
        self._incidences = None
        return self._plan

    def update_magnetic(self, grid, threads):
        from gprMax.cython.impedance_surface import update_split_magnetic

        update_split_magnetic(
            threads, *self.magnetic_plan(grid),
            grid.Ex.ravel(), grid.Ey.ravel(), grid.Ez.ravel(), self.extra_e,
            grid.Hx.ravel(), grid.Hy.ravel(), grid.Hz.ravel(), self.extra_h,
        )
