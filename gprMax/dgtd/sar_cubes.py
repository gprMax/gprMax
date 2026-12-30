"""Search axis-aligned, fixed-mass cubes on the physical DG tetrahedral mesh."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from gprMax.sar import SARSpatialAverageResult
from gprMax.sar_averaging import (
    FACE_VOLUME_TOLERANCE,
    MAXIMUM_BACKGROUND_FRACTION,
    UNUSED,
    USED,
    VALID,
)

from .geometry import control_points, geometry_basis, map_points
from .sar_integrals import CubeIntegrals

# How far the cube extends below its anchor, in units of its side.
# Rows 0..5 start on the -x,+x,-y,+y,-z,+z faces. Row 6 is centred.
_BELOW = np.full((7, 3), 0.5)
_BELOW[np.arange(6), np.arange(6) // 2] = np.arange(6) % 2
_MASS_RTOL = 1e-10


@dataclass(frozen=True)
class CubicalSAR(SARSpatialAverageResult):
    """The second axis of sar indexes physical search positions in metres."""

    position: np.ndarray
    peak_position: np.ndarray


def _bounds(point, side, orientation):
    lower = point - _BELOW[orientation] * side[:, None]
    return lower, lower + side[:, None]


class _Tissue:
    """Use a spatial index to visit only tetrahedra near each candidate cube."""

    def __init__(self, monitor, electric, scale, valid, power):
        self.integrals = CubeIntegrals(monitor, electric, scale, valid)
        self.power = power.T  # W per complete element and frequency
        self.density = monitor.density
        self.volume = monitor.measure
        self.mass = self.volume @ self.density
        op = monitor.op
        self.domain = getattr(monitor, "cube_domain", None)
        if self.domain is None:
            # Use the same domain extent as the DG boundary operator, without
            # constructing Bernstein coefficients for every untagged cell.
            physical = (
                op.xyz
                if getattr(op, "geometry_nodes", None) is None
                else op.geometry_nodes
            )
            physical = physical[: op.physical_count]
            self.domain = (physical.min(axis=(0, 1)), physical.max(axis=(0, 1)))
        tissue = control_points(op, monitor.elements)
        self.lo = tissue.min(axis=1)
        self.hi = tissue.max(axis=1)
        self.lower, self.upper = self.lo.min(axis=0), self.hi.max(axis=0)
        self.tree = cKDTree(0.5 * (self.lo + self.hi))
        self.radius = 0.5 * (self.hi - self.lo).max()

        # A homogeneous solid block has a closed-form mass intersection.
        # Use it only when selected elements fill its entire bounding box.
        fills_box = np.isclose(
            self.volume.sum(), np.prod(self.upper - self.lower), rtol=1e-12, atol=0
        )
        self.block = fills_box and np.all(self.density == self.density[0])
        # Evaluate no fields at these anchors. They only place the cubes.
        # Shared vertices and edge midpoints need a single search each.
        bary = np.vstack((geometry_basis(2).nodes, np.full((1, 4), 0.25)))
        points = map_points(op, monitor.elements, bary).reshape(-1, 3)
        if fills_box:
            mid = 0.5 * (self.lower + self.upper)
            half = np.diag(0.5 * (self.upper - self.lower))
            points = np.vstack((points, mid, mid - half, mid + half))
        self.points = np.unique(points, axis=0)

    def _pairs(self, lower, upper):
        """Yield bounded batches of overlapping box and element indices."""
        # The infinity-norm radius covers the largest element and box.
        # Test the actual element hull bounds before doing any clipping.
        batch = max(1, min(512, 262144 // len(self.lo)))
        for start in range(0, len(lower), batch):
            a, b = lower[start : start + batch], upper[start : start + batch]
            radius = self.radius + 0.5 * (b - a).max(axis=1)
            near = self.tree.query_ball_point(0.5 * (a + b), radius, p=np.inf)
            ids = np.concatenate(near).astype(np.intp, copy=False)
            boxes = np.repeat(
                np.arange(start, start + len(near)), [len(row) for row in near]
            )
            for i in range(0, len(ids), 16384):
                row = ids[i : i + 16384]
                box = boxes[i : i + 16384]
                lo, hi = self.lo[row], self.hi[row]
                left, right = lower[box], upper[box]
                hit = ((right > lo) & (left < hi)).all(axis=1)
                if hit.any():
                    inside = ((left <= lo) & (hi <= right)).all(axis=1)
                    yield box[hit], row[hit], ~inside[hit]

    def mass_volume(self, lower, upper):
        """Return kilograms and occupied cubic metres for each box."""
        if self.block:
            extent = np.minimum(upper, self.upper) - np.maximum(lower, self.lower)
            volume = np.prod(np.maximum(extent, 0), axis=1)
            return volume * self.density[0], volume
        mass = np.zeros(len(lower))
        volume = np.zeros_like(mass)
        for box, row, cut in self._pairs(lower, upper):
            part = self.volume[row]
            if cut.any():
                which = box[cut]
                part[cut] = self.integrals.measure(row[cut], lower[which], upper[which])
            np.add.at(volume, box, part)
            np.add.at(mass, box, part * self.density[row])
        return mass, volume

    def absorbed_power(self, lower, upper):
        """Integrate the electric loss only after selecting target-mass cubes."""
        total = np.zeros((len(lower), self.power.shape[1]))
        for box, row, cut in self._pairs(lower, upper):
            part = self.power[row]
            if cut.any():
                which = box[cut]
                part[cut] = self.integrals.power(row[cut], lower[which], upper[which])
            np.add.at(total, box, part)
        return total

    def _touches_faces(self, lower, upper):
        # A centred cube must meet tissue on all six faces. Test thin
        # inner strips by intersection volume, including oblique cuts.
        touch = np.ones(len(lower), dtype=bool)
        depth = (upper - lower) * 1e-7
        for axis in range(3):
            a, b = lower.copy(), upper.copy()
            b[:, axis] = lower[:, axis] + depth[:, axis]
            a[:, axis] = upper[:, axis] - depth[:, axis]
            touch &= self.mass_volume(lower, b)[1] > 0
            touch &= self.mass_volume(a, upper)[1] > 0
        return touch

    def find(self, points, orientation, target):
        """Grow cubes monotonically to the requested mass, bounded by the domain."""
        centred = orientation == 6
        # Centred candidates must touch tissue at both ends of each axis.
        lo, hi = (self.lower, self.upper) if centred else self.domain
        below = _BELOW[orientation]
        with np.errstate(divide="ignore", invalid="ignore"):
            limit = np.minimum(
                np.where(below > 0, (points - lo) / below, np.inf),
                np.where(below < 1, (hi - points) / (1 - below), np.inf),
            ).min(axis=1)
        if centred:
            # No acceptable cube can contain more than 10% background.
            limit = np.minimum(
                limit,
                np.cbrt(
                    target / (self.density.min() * (1 - MAXIMUM_BACKGROUND_FRACTION))
                ),
            )
        smallest = np.cbrt(target / self.density.max())
        active = np.flatnonzero(limit >= smallest * (1 - _MASS_RTOL))
        side = np.full(len(points), np.nan)
        mass = np.full_like(side, np.nan)
        occupied = np.full_like(side, np.nan)
        low = np.zeros(len(points))
        high = np.full(len(points), np.inf)
        low_mass = np.zeros(len(points))
        high_mass = np.full(len(points), np.inf)
        trial = np.minimum(smallest, limit)
        for step in range(80):
            if not active.size:
                break
            left, right = _bounds(points[active], trial[active], orientation)
            m, v = self.mass_volume(left, right)
            done = abs(m - target) <= _MASS_RTOL * target
            found = active[done]
            side[found], mass[found], occupied[found] = trial[found], m[done], v[done]
            small = m < target
            below_target, above_target = active[small], active[~small]
            low[below_target], low_mass[below_target] = trial[below_target], m[small]
            high[above_target], high_mass[above_target] = trial[above_target], m[~small]
            active = active[~done & (~small | (trial[active] < limit[active]))]
            # Double up to the domain limit until the mass is bracketed.
            # For expensive cuts, interpolate in cube-root mass (linear
            # with side in uniform tissue). Finish by bisection if a void
            # or density jump slows interpolation.
            trial[active] = np.minimum(2 * trial[active], limit[active])
            ids = active[np.isfinite(high[active])]
            if not self.block and step < 16:
                a, b = np.cbrt(low_mass[ids]), np.cbrt(high_mass[ids])
                fraction = (np.cbrt(target) - a) / (b - a)
                trial[ids] = low[ids] + fraction * (high[ids] - low[ids])
            else:
                trial[ids] = 0.5 * (low[ids] + high[ids])
        if centred:
            # Accept the inclusive background limit within the same
            # tolerance used to locate the target-mass surface.
            side[
                occupied < (1 - MAXIMUM_BACKGROUND_FRACTION - _MASS_RTOL) * side**3
            ] = np.nan
            partial = np.flatnonzero(occupied < (1 - _MASS_RTOL) * side**3)
            if partial.size:
                left, right = _bounds(points[partial], side[partial], orientation)
                side[partial[~self._touches_faces(left, right)]] = np.nan
        return side, mass


def _average(tissue, target, valid):
    points = tissue.points
    shape = len(valid), len(points)
    sar = np.full(shape, np.nan)
    mass = np.full(shape, np.nan)
    volume = np.full(shape, np.nan)
    status = np.zeros(shape, np.uint8)
    status[valid] = UNUSED
    orientation = np.zeros(shape, np.int8)
    peaks = np.full(len(valid), np.nan)
    rows = np.full(len(valid), -1, np.intp)
    positions = np.full((len(valid), 3), np.nan)

    def assign(ids, direction, sides, masses):
        if not len(ids):
            return
        lower, upper = _bounds(points[ids], sides, direction)
        values = tissue.absorbed_power(lower, upper).T / masses
        for f in np.flatnonzero(valid):
            improvement = ~np.isfinite(sar[f, ids]) | (values[f] > sar[f, ids])
            selected = ids[improvement]
            sar[f, selected] = values[f, improvement]
            mass[f, selected] = masses[improvement]
            volume[f, selected] = sides[improvement] ** 3
            orientation[f, selected] = direction + 1

    if tissue.mass >= target * (1 - _MASS_RTOL) and valid.any():
        state = np.full(len(points), UNUSED, np.uint8)
        side, enclosed = tissue.find(points, 6, target)
        centres = np.flatnonzero(np.isfinite(side))
        state[centres] = VALID
        assign(centres, 6, side[centres], enclosed[centres])
        # Propagate the largest covering value to mesh positions inside
        # any centred cube. Each position has zero spatial extent.
        tree = cKDTree(points)
        for index in centres:
            ids = np.asarray(
                tree.query_ball_point(points[index], side[index] / 2, p=np.inf)
            )
            covered = ids[state[ids] != VALID]
            state[covered] = USED
            sar[:, covered] = np.fmax(sar[:, covered], sar[:, index, None])
        boundary = np.flatnonzero(state == UNUSED)
        status[valid] = state
        if boundary.size:
            candidates = [
                tissue.find(points[boundary], direction, target)
                for direction in range(6)
            ]
            smallest = np.fmin.reduce([s for s, _ in candidates])
            for direction, (s, m) in enumerate(candidates):
                take = s**3 <= (1 + FACE_VOLUME_TOLERANCE + _MASS_RTOL) * smallest**3
                assign(boundary[take], direction, s[take], m[take])
        for f in np.flatnonzero(valid):
            # Covered points only repeat values. Report the generating cube.
            available = np.flatnonzero(orientation[f] > 0)
            if available.size:
                peak = available[sar[f, available].argmax()]
                rows[f], peaks[f], positions[f] = peak, sar[f, peak], points[peak]

    return CubicalSAR(
        target,
        sar,
        status,
        mass,
        volume,
        orientation,
        peaks,
        rows,
        points,
        positions,
    )


def cubical_averages(monitor, electric, scale, valid, power):
    """Return one direct cubical average per requested mass for either DGTD solver."""
    tissue = _Tissue(monitor, electric, scale, valid, power)
    return tuple(_average(tissue, target, valid) for target in monitor.averaging_masses)
