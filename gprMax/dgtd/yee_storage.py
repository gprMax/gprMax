"""Assemble the selected profile once per staggered Yee degree of freedom."""

from types import SimpleNamespace

import numpy as np
from scipy.sparse import bsr_matrix, coo_matrix

from .matching import (
    APERTURE, APERTURE_PHASE, APERTURE_SLOPES, EDGE, EDGE_TRANSVERSE, PERIMETER,
    PHASE, SPATIAL, aperture, aperture_modes, phase_blocks,
)


def _ratios(rows):
    """Normalize clipped half cells and convert normal stiffnesses to masses."""
    factors = rows.copy()
    factors[0, ::2] *= 2
    factors[:, 2:] = 1 / factors[:, 2:]
    return factors


def _curl_samples(ids, shape, offset):
    """Return the four opposite-field samples read by each whole Yee curl."""
    component, *xyz = np.unravel_index(ids, (3, *shape))
    cell = np.stack(xyz)
    unit = np.eye(3, dtype=int)
    for step in (1, 2):
        axis = (component + step) % 3
        other = (component - step) % 3
        yield np.ravel_multi_index((other, *cell), (3, *shape))
        neighbor = cell + offset * unit[axis].T
        yield np.ravel_multi_index((other, *neighbor), (3, *shape))


class Storage:
    """Dimensionless exterior masses, relative to an uncut voxel.

    E edges have four incident cells and H faces have two. An exterior
    cell in a face prism contributes its fraction of the directional mass
    change. Cells outside two or more box intervals remain ordinary Yee
    cells. At a box edge, two prisms contribute to the same unknown.
    """

    def __init__(
        self, lo, hi, shape, magnetic, rows=SPATIAL, perimeter=None, edge=None,
        phase=False, coherent=False,
    ):
        ids, fractions, changes = [], [], []
        self.lines = self.groups = None
        if phase or coherent:
            blocks = phase_blocks(APERTURE_PHASE if coherent else PHASE)
            lines, additions = [], []
        if coherent:
            groups, projections, offset = [], [], 0
        factors = _ratios(rows)
        if perimeter is not None:
            rim = _ratios(perimeter)
            windows = [aperture(n) for n in np.subtract(hi, lo)]
            if edge is not None:
                edge_delta = _ratios(edge) - rim
        for axis in range(3):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            for component in range(3):
                # Integer locations along a direction are incident to two
                # cells there. Half-integer locations belong to just one.
                integer = (np.arange(3) == component) == magnetic
                x, y = np.meshgrid(
                    np.arange(lo[a], hi[a] + int(integer[a])),
                    np.arange(lo[b], hi[b] + int(integer[b])),
                    indexing="ij",
                )
                x, y = x.ravel(), y.ravel()
                share = np.ones(len(x))
                blend = 1.0
                corner = 1.0
                for d, coord in ((a, x), (b, y)):
                    if integer[d]:
                        share[(coord == lo[d]) | (coord == hi[d])] *= 0.5
                    if perimeter is not None:
                        # At integer locations average the two incident tile
                        # weights. At either rim the sole tile has weight 0.
                        w = windows[d]
                        if integer[d]:
                            w = np.convolve(w, [0.5, 0.5])
                        weight = w[coord - lo[d]]
                        blend *= weight
                        if edge is not None:
                            corner *= 1 - weight
                normal = component == axis
                column = (2 if normal else 0) + int(magnetic != normal)
                for sign, boundary in ((-1, lo[axis]), (1, hi[axis])):
                    for j in range(len(rows)):
                        xyz = np.empty((3, len(x)), int)
                        xyz[a], xyz[b] = x, y
                        xyz[axis] = boundary + sign * j - int(sign < 0 and not integer[axis])
                        ids.append(np.ravel_multi_index((component, *xyz), (3, *shape)))
                        # At the interface half the axial dual interval is
                        # inside the box. Along a shared edge only a quarter
                        # of the whole dual volume is inside.
                        half = bool(j == 0 and integer[axis])
                        fractions.append(1 - 0.5 * share if half else np.ones_like(share))
                        local = factors[j, column]
                        if perimeter is not None:
                            local = (1 - blend) * rim[j, column] + blend * local
                            if edge is not None:
                                # Exactly one coordinate is near a crease.
                                local += (1 - blend - corner) * edge_delta[j, column]
                        changes.append((0.5 if half else 1.0) * share * (local - 1))
                    if phase:
                        # At j=1..3 each line belongs to just one face. The
                        # area factor is the tile average of (1+u)(1+v)/4.
                        weight = share * (blend + 0.5 * (1 - blend - corner) + 0.25 * corner)
                        lines.append(np.column_stack(ids[-3:]))
                        additions.append(weight[:, None, None] * blocks[column])
                    elif coherent and not normal:
                        # Each component has its own staggered patches. The
                        # incident-cell taper includes boundary half shares.
                        weight = share * (blend + 0.5 * (1 - blend - corner) + 0.25 * corner)
                        group, modes = aperture_modes(
                            x - lo[a], y - lo[b], (len(windows[a]), len(windows[b])),
                            weight, component == a, magnetic,
                        )
                        count = group.max() + 1
                        lines.append(np.column_stack(ids[-3:]))
                        groups.append(group + offset)
                        projections.append(modes)
                        offset += count
                        # Short propagation paths need less delay.
                        scale = np.clip((hi[axis] - lo[axis] - 2) / 6, 0, 1)
                        additions.append(np.repeat([scale * blocks[column]], count, axis=0))
        self.ids, index = np.unique(np.concatenate(ids), return_inverse=True)
        self.fraction = np.ones(len(self.ids))
        np.minimum.at(self.fraction, index, np.concatenate(fractions))

        self.mass = self.fraction + np.bincount(index, weights=np.concatenate(changes))
        if not np.isfinite(self.mass).all() or self.mass.min() <= 0:
            raise ValueError("Nonpositive or nonfinite Yee exterior mass")
        if phase or coherent:
            self.lines = np.concatenate(lines)
            self.additions = np.concatenate(additions)
        if coherent:
            self.groups = np.concatenate(groups)
            self.projection = np.concatenate(projections)

    def indices(self, ids):
        index = np.searchsorted(self.ids, ids)
        if np.any(index >= len(self.ids)) or not np.array_equal(self.ids[index], ids):
            raise ValueError("A shared Yee degree of freedom has no exterior storage")
        return index

    def rate_scale(self, ids):
        i = self.indices(ids)
        return self.fraction[i] / self.mass[i]

    def bind_lines(self, grid, link, backend, magnetic):
        """Complete the bulk update with line or transverse patch mass inverses."""
        if self.lines is None or not np.any(self.additions):
            return ()
        ids = self.lines.ravel()
        fast = link.h_ids if magnetic else link.edge_ids
        if len(np.unique(ids)) != len(ids) or np.intersect1d(ids, fast).size:
            raise ValueError("Phase matching requires disjoint slow Yee lines")
        diagonal = self.mass[self.indices(ids)].reshape(-1, 3, 1)
        index = np.arange(len(ids))

        # Both -forward Faraday and +backward Ampere start at the centre
        # with positive sign. Use the same vacuum coefficients as the bulk.
        reads = _curl_samples(ids, grid.Ex.shape, 1 if magnetic else -1)
        src, col = np.unique(np.column_stack(list(reads)).ravel(), return_inverse=True)
        coeff = grid.updatecoeffsH if magnetic else grid.updatecoeffsE
        scale = float(coeff[link.background_id, 1])
        data = np.tile([scale, -scale, -scale, scale], len(ids))
        curl = coo_matrix((data, (np.repeat(index, 4), col))).tocsr()
        source, target = ("E", "H") if magnetic else ("H", "E")
        x, y = backend.zeros(len(src)), backend.zeros(len(ids))
        if self.groups is None:
            mass = self.additions + diagonal * np.eye(3)
            delta = np.linalg.inv(mass) - np.eye(3) / diagonal
            rows = np.repeat(index, 3)
            cols = np.tile(index.reshape(-1, 3), 3).ravel()
            correction = coo_matrix((delta.ravel(), (rows, cols))).tocsr()
            actions = (backend.matrix((correction @ curl).tocsr(), x, y, bias=y),)
        else:
            gather, scatter = self._aperture_inverse(diagonal)
            reduced = backend.zeros(gather.shape[0])
            actions = (
                backend.matrix((gather @ curl).tocsr(), x, reduced),
                backend.matrix(scatter, reduced, y, bias=y),
            )
        return (
            backend.fields(grid, source, src, x, store=False),
            backend.fields(grid, target, ids, y, store=False),
            *actions,
            backend.fields(grid, target, ids, y, store=True),
        )

    def _aperture_inverse(self, diagonal):
        """Factor the Woodbury correction for D + U B U^T, patch by patch."""
        # Nine columns per patch (three modes by three normal samples).
        # Retain the full Gram block, including unequal masses near creases.
        rows = 9 * self.groups[:, None] + np.arange(9)
        cols = np.tile(np.arange(diagonal.size).reshape(-1, 3), 3)
        values = np.repeat(self.projection, 3, axis=1)
        scaled = values / diagonal.ravel()[cols]
        gather = coo_matrix((scaled.ravel(), (rows.ravel(), cols.ravel()))).tocsr()
        gather.eliminate_zeros()
        count = len(self.additions)
        gram = np.zeros((count, 3, 3, 3))
        for i in range(3):
            for j in range(i + 1):
                product = self.projection[:, i] * self.projection[:, j]
                for k in range(3):
                    gram[:, i, j, k] = gram[:, j, i, k] = np.bincount(
                        self.groups, weights=product / diagonal[:, k, 0]
                    )
        gram = (gram[:, :, None, :, :] * np.eye(3)[:, None, :]).reshape(count, 9, 9)
        b = np.kron(np.eye(3), self.additions)
        # B annihilates constants, so use a form that never inverts B.
        inverse = np.linalg.solve(np.eye(9) + b @ gram, b)
        blocks = bsr_matrix(
            (inverse, np.arange(count), np.arange(count + 1)), shape=(9 * count, 9 * count)
        )
        scatter = (-gather.T @ blocks.tocsr()).tocsr()
        scatter.eliminate_zeros()
        return gather, scatter

    def host_table(self, ids, coeff, background, fast, inside):
        """Return private curl coefficients for the ordinary bulk update.

        The existing CPU and CUDA kernels both look up a single row for each
        sample. Only the curl multipliers change. An identity row leaves the
        fine-clock and interpolated slots to the DGTD runtime.
        """
        slow = np.ones(len(self.ids), bool)
        slow[self.indices(fast)] = False
        if np.any(self.fraction[slow] != 1):
            raise ValueError("A clipped Yee sample was left on the host clock")
        scale, index = np.unique(1 / self.mass[slow], return_inverse=True)
        extra = np.repeat(coeff[background : background + 1], len(scale) + 1, axis=0)
        extra[1:, 1:4] *= scale[:, None]
        extra[0] = 0
        extra[0, 0] = 1
        ids.ravel()[self.ids[slow]] = len(coeff) + 1 + index
        ids.ravel()[fast] = len(coeff)
        ids.ravel()[inside] = len(coeff)
        return np.concatenate((coeff, extra))


class YeeStorage:
    """Resolve shared and host samples from the same six-face assembly."""

    def __init__(self, link, grid):
        args = (link.lo, link.hi, grid.Ex.shape)
        self.matching = link.matching
        self.rows = self.matching.rows
        perimeter = PERIMETER if self.matching.edge_matching else None
        edge = EDGE if self.matching.edge_matching else None
        coherent = self.matching.phase_correction == "aperture"
        self.e = Storage(*args, False, self.rows, perimeter, edge, coherent=coherent)
        self.h = Storage(*args, True, self.rows, perimeter, edge, coherent=coherent)
        # Check both the modified sites and all fields read there. The last
        # forward curl, for example, reads unmodified E on the outer plane.
        # Clipped E edges already use the truncated exterior H contour. A full
        # backward curl on those edges would incorrectly reach into the DG box.
        whole_e = self.e.ids[self.e.fraction == 1]
        self.required_e = np.unique(
            np.concatenate([self.e.ids, *_curl_samples(self.h.ids, grid.Ex.shape, 1)])
        )
        self.required_h = np.unique(
            np.concatenate([self.h.ids, *_curl_samples(whole_e, grid.Hx.shape, -1)])
        )

    def bulk(self, grid, link):
        if grid.maxpoles:
            raise ValueError("Interface matching requires a nondispersive Yee host")
        ids = grid.ID.copy()
        e = self.e.host_table(
            ids[:3], grid.updatecoeffsE, link.background_id, link.edge_ids, link.sample_e[0]
        )
        h = self.h.host_table(
            ids[3:], grid.updatecoeffsH, link.background_id, link.h_ids, link.sample_h[0]
        )
        return SimpleNamespace(ID=ids, updatecoeffsE=e, updatecoeffsH=h)

    def write(self, group):
        data = group.create_group("yee_storage")
        data.attrs["columns"] = "C M R B"
        data.attrs["indexing"] = "component-major C order (3, nx+1, ny+1, nz+1)"
        data.create_dataset("rows", data=self.rows)
        if self.matching.transverse is not None:
            data.create_dataset("aperture", data=APERTURE)
            weights = data.create_dataset("transverse", data=self.matching.transverse)
            weights.attrs["columns"] = "TM TE anisotropy"
            if self.matching.edge_matching:
                data.create_dataset("perimeter_rows", data=PERIMETER)
                data.create_dataset("edge_rows", data=EDGE)
                edge = data.create_dataset("edge_transverse", data=EDGE_TRANSVERSE)
                edge.attrs["columns"] = "collinear opposite circulation"
            if self.matching.phase_correction == "aperture":
                phase = data.create_dataset("phase_weights", data=APERTURE_PHASE)
                phase.attrs["rows"] = "E_t H_t"
                phase.attrs["columns"] = "1:2 2:3 (1:3)/2"
                data.create_dataset("aperture_slopes", data=APERTURE_SLOPES)
        for name, storage in (("E", self.e), ("H", self.h)):
            if storage.lines is not None:
                data.create_dataset(name + "_lines", data=storage.lines, compression="gzip")
                data.create_dataset(name + "_additions", data=storage.additions, compression="gzip")
                if storage.groups is not None:
                    data.create_dataset(name + "_groups", data=storage.groups, compression="gzip")
                    data.create_dataset(name + "_projection", data=storage.projection, compression="gzip")
            for label, values in (
                ("ids", storage.ids),
                ("mass", storage.mass),
                ("fraction", storage.fraction),
            ):
                data.create_dataset(name + "_" + label, data=values, compression="gzip")
