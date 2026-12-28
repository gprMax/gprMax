"""Planar matched Yee storage and reciprocal tangential trace smoothing."""

import numpy as np
from scipy.sparse import coo_matrix, eye

from .yee_storage import Storage, YeeStorage, _ratios


def _curl_samples(ids, shape, axes, offset):
    """Only the active in-plane derivatives enter the reduced Yee curl."""
    component, *xyz = np.unravel_index(ids, (3, *shape))
    xyz = np.stack(xyz)
    for axis in axes:
        used = component != axis
        other = 3 - component[used] - axis
        cell = xyz[:, used]
        yield np.ravel_multi_index((other, *cell), (3, *shape))
        cell[axis] += offset
        yield np.ravel_multi_index((other, *cell), (3, *shape))


class _Storage2D(Storage):
    """Sum contributions of incident exterior cells at one staggered field.

    A normal integral coordinate on the interface clips the dual interval
    to half its size. At a tangential endpoint only one of two neighboring
    cells belongs to this side. Thus a TM corner vertex has three quarters
    of its original area and receives corrections from both sides.
    """

    def __init__(self, link, grid, magnetic, rows):
        self.lines = self.groups = None
        mode = grid.dgtd.mode
        axes = link.active_axes
        shape = (3, *grid.Ex.shape)
        factors = _ratios(rows)
        # TM: Ew, Hu, Hv. TE: Eu, Ev, Hw. Integer coordinates have
        # two incident cells along that axis, half-integer ones only one.
        components = axes if magnetic == link.tm else (mode.invariant_axis,)
        ids, fractions, changes = [], [], []
        for axis, tangent in (axes, axes[::-1]):
            for component in components:
                normal = component == axis
                integer = normal == magnetic
                endpoint = (component == tangent) == magnetic
                column = 2 * int(normal) + int(not integer)
                start, stop = link.lo[tangent], link.hi[tangent]
                along = np.arange(start, stop + int(endpoint))
                share = np.ones((len(rows), len(along)))
                if endpoint:
                    share[:, [0, -1]] *= 0.5
                fraction = np.ones_like(share)
                if integer:
                    share[0] *= 0.5
                    fraction[0] -= share[0]
                delta = share * (factors[:, column, None] - 1)
                for sign, side in ((-1, link.lo[axis]), (1, link.hi[axis])):
                    coords = np.full((3, *share.shape), mode.live_index, dtype=int)
                    coords[tangent] = along
                    coords[axis] = side + sign * np.arange(len(rows))[:, None]
                    if sign < 0 and not integer:
                        coords[axis] -= 1
                    ids.append(np.ravel_multi_index((component, *coords), shape).ravel())
                    fractions.append(fraction.ravel())
                    changes.append(delta.ravel())

        self.ids, index = np.unique(np.concatenate(ids), return_inverse=True)
        self.fraction = np.ones(len(self.ids))
        np.minimum.at(self.fraction, index, np.concatenate(fractions))
        self.mass = self.fraction + np.bincount(index, weights=np.concatenate(changes))
        if not np.isfinite(self.mass).all() or self.mass.min() <= 0:
            raise ValueError("Nonpositive or nonfinite 2D Yee exterior mass")


class YeeStorage2D(YeeStorage):
    """Assemble one pair of storage tables for the fine and host clocks."""

    def __init__(self, link, grid):
        self.matching = link.matching
        self.rows = np.asarray(self.matching.rows, dtype=float)
        if (
            self.rows.shape not in ((3, 4), (4, 4))
            or not np.isfinite(self.rows).all()
            or self.rows.min() <= 0
        ):
            raise ValueError("2D matching needs three or four positive finite C M R B rows")
        self.e = _Storage2D(link, grid, False, self.rows)
        self.h = _Storage2D(link, grid, True, self.rows)
        # A clipped electric row uses the exterior contour assembled by
        # YeeCoupling2D, so its full backward curl is never taken on the host.
        whole_e = self.e.ids[self.e.fraction == 1]
        axes = link.active_axes
        self.required_e = np.unique(
            np.concatenate([self.e.ids, *_curl_samples(self.h.ids, grid.Ex.shape, axes, 1)])
        )
        self.required_h = np.unique(
            np.concatenate([self.h.ids, *_curl_samples(whole_e, grid.Hx.shape, axes, -1)])
        )


def trace_transform(link, edges, weight):
    """Return I + weight D.T D for first differences along each side.

    TM shares corner vertices between perpendicular sides. Leave these
    vertices untouched. TE has a distinct tangential field on each side.
    The symmetric map preserves constant traces. Its transpose must act
    on the reverse current before applying the inverse electric mass.
    """
    identity = eye(len(edges), format="csr")
    if weight is None or weight == 0:
        return identity
    if not np.isfinite(weight):
        raise ValueError("2D matching needs a finite trace weight")
    component, *xyz = np.asarray(edges, dtype=int).T
    pairs = []
    axes = link.active_axes
    for axis, tangent in (axes, axes[::-1]):
        if link.tm:
            eligible = (xyz[tangent] > link.lo[tangent]) & (xyz[tangent] < link.hi[tangent])
        else:
            eligible = component == tangent
        for side in (link.lo[axis], link.hi[axis]):
            ids = np.flatnonzero(eligible & (xyz[axis] == side))
            ordered = ids[np.argsort(xyz[tangent][ids])]
            pairs.append(np.column_stack((ordered[:-1], ordered[1:])))

    columns = np.concatenate(pairs)
    rows = np.repeat(np.arange(len(columns)), 2)
    values = np.tile([-1.0, 1.0], len(columns))
    difference = coo_matrix(
        (values, (rows, columns.ravel())), shape=(len(columns), len(edges))
    ).tocsr()
    return (identity + weight * (difference.T @ difference)).tocsr()
