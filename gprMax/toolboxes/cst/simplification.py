"""Fit circular arcs to the 2D point lists of CST Extrude and Rotate."""

import math

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir

from gprMax.cad import occ


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _circle(xy):
    """Fit in sketch coordinates, translating before squaring for stability."""
    mean = xy.mean(axis=0)
    q = xy - mean
    centre, _, rank, _ = np.linalg.lstsq(2 * q, np.sum(q * q, axis=1), rcond=None)
    if rank < 2:
        return None
    centre += mean
    dist = np.linalg.norm(xy - centre, axis=1)
    radius = dist.mean()
    return centre, radius, np.max(abs(dist - radius))


def _arc_centre(points, previous, following, tangent, deviation):
    """Constrain both ends to meet their neighbours exactly."""
    half = (points[-1] - points[0]) / 2
    mid = points[0] + half
    perpendicular = np.array([-half[1], half[0]])
    local = points - mid
    projection = 2 * (local @ perpendicular)
    if projection @ projection == 0:
        return None
    offset = projection @ (np.sum(local * local, axis=1) - half @ half) / (projection @ projection)
    centre = mid + offset * perpendicular
    radius = np.linalg.norm(points[0] - centre)
    if np.max(abs(np.linalg.norm(points - centre, axis=1) - radius)) > max(occ.TOL, radius * deviation):
        return None
    for endpoint, side in ((points[0], previous), (points[-1], following)):
        # A neighbouring line can pin the tangent when this still fits the
        # sampled arc within the requested radius tolerance.
        denominator = perpendicular @ side
        if not denominator or abs((endpoint - centre) @ side) > math.sin(tangent) * radius * np.linalg.norm(side):
            continue
        candidate = mid + perpendicular * ((endpoint - mid) @ side / denominator)
        r = np.linalg.norm(endpoint - candidate)
        if np.max(abs(np.linalg.norm(points - candidate, axis=1) - r)) <= max(occ.TOL, r * deviation):
            return candidate, r
    return centre, radius


def _arc_starts(xy, turns, maximum, adjacent, deviation):
    """Find circular runs and a starting index clear of the sketch seam."""
    n = len(xy)
    # A seed needs at least three consecutive segments turning the
    # same way. A sharp vertex or an isolated outlier breaks the arc.
    valid = (abs(turns) > 1e-10) & (abs(turns) <= maximum + 1e-8)
    starts = valid & np.roll(valid, -1) & (turns * np.roll(turns, -1) > 0)
    starts &= abs(turns - np.roll(turns, -1)) <= adjacent + 1e-8
    starts = np.roll(starts, -1)
    seeds = {}
    for i in np.flatnonzero(starts):
        subset = xy[(i + np.arange(4)) % n]
        fit = _circle(subset)
        if fit and fit[2] <= max(occ.TOL, fit[1] * deviation):
            # Two short tangents and a long straight side can happen
            # to be co-circular. Check the angle spanned by each chord.
            chord = np.linalg.norm(np.diff(subset, axis=0), axis=1).max()
            if chord > 2 * fit[1] * math.sin(min(maximum, math.pi) / 2) + occ.TOL:
                continue
            seeds[i] = fit[:2]
    if not seeds:
        return None, {}, valid
    # Start at a break so a run spanning the input seam stays together.
    boundaries = [i for i in seeds if (i - 1) % n not in seeds]

    def run_length(i):
        count = 1
        while count < n and (i + count) % n in seeds:
            count += 1
        return count

    start = max(boundaries, key=run_length) if boundaries else 0
    return start, seeds, valid


def simplify(points, origin, basis, p):
    """Return a closed wire and retain vertex order for unfitted polygons."""
    minimum = p.integer("setsimplifyminpointsarc", 3)
    circle_min = p.integer("setsimplifyminpointscircle", 5)
    maximum = math.radians(p.scalar("setsimplifyangle"))
    deviation = 0.01 * p.scalar("setsimplifyradiustol")
    adjacent = math.radians(p.scalar("setsimplifyadjacenttol", 1))
    tangent = p.scalar("setsimplifyangletang", 1)
    length = p.length("setsimplifyedgelength")
    if minimum < 3 or circle_min < 5 or circle_min <= minimum or min(maximum, deviation, adjacent, tangent, length) < 0:
        raise ValueError("Invalid CST polygon simplification settings")
    # CST removes the start vertex of a short segment, including the
    # closing edge. Do this before looking for circular sequences.
    sizes = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    xy = points[(sizes > occ.TOL) & (sizes >= length)]
    n = len(xy)
    if n < 3:
        raise ValueError("Polygon simplification leaves fewer than three points")
    directions = np.roll(xy, -1, axis=0) - xy
    previous = np.roll(directions, 1, axis=0)
    turns = np.arctan2(_cross(previous, directions), np.sum(previous * directions, axis=1))
    vertices = origin + xy @ basis

    def edge(centre, radius, start, end, sign):
        u = (start - centre) @ basis
        w = np.cross(*basis) * sign
        axes = gp_Ax2(occ.point(origin + centre @ basis), gp_Dir(*w), gp_Dir(*u))
        circle = gp_Circ(axes, radius)
        if end is None:
            return BRepBuilderAPI_MakeEdge(circle).Edge()
        v = (end - centre) @ basis
        angle = math.atan2(w @ np.cross(u, v), u @ v) % (2 * math.pi)
        return BRepBuilderAPI_MakeEdge(circle, 0.0, angle).Edge()

    # A dense circle can be recognised even when the turn of an
    # individual edge exceeds the arc angle limit.
    if abs(abs(turns.sum()) - 2 * math.pi) < 1e-8 and (np.all(turns > 0) or np.all(turns < 0)):
        result = _circle(xy)
        if result is not None:
            centre, radius, error = result
            limit = max(occ.TOL, deviation * radius)
            mids = np.linalg.norm(xy + 0.5 * directions - centre, axis=1)
            dense = n >= circle_min and np.max(abs(mids - radius)) <= limit
            if error <= limit and (dense or np.max(abs(turns)) <= maximum + 1e-8):
                return occ.wire([edge(centre, radius, xy[0], None, np.sign(turns[0]))]), None

    start, seeds, valid = _arc_starts(xy, turns, maximum, adjacent, deviation)
    if not seeds:
        return occ.polygon(vertices), vertices
    i = start
    stop = start + n
    edges = []
    curved = False
    while i < stop:
        idx = i % n
        if idx in seeds and i + minimum <= stop:
            centre, radius = seeds[idx]
            j = i + 3
            while j < stop and valid[j % n] and turns[j % n] * turns[(i + 1) % n] > 0:
                if abs(np.linalg.norm(xy[(j + 1) % n] - centre) - radius) > max(occ.TOL, radius * deviation):
                    break
                j += 1
            if j - i >= minimum and j - i < n:
                section = xy[np.arange(i, j + 1) % n]
                fit = _arc_centre(section, directions[idx - 1], directions[j % n], tangent, deviation)
                if fit:
                    edges.append(edge(*fit, section[0], section[-1], np.sign(turns[(i + 1) % n])))
                    i = j
                    curved = True
                    continue
        edges.append(occ.line(vertices[idx], vertices[(i + 1) % n]))
        i += 1
    return occ.wire(edges), None if curved else vertices
