"""Immutable local paths shared by profile and sweep construction."""

from dataclasses import dataclass, field, replace

import numpy as np

from .wcs import coordinates


def _point(value):
    point = coordinates(value, planar=True)
    if point.ndim != 1:
        raise ValueError("Expected one uv or xyz point")
    return tuple(point)


@dataclass(frozen=True)
class Sketch:
    """A directed chain of line, circular arc and spline segments in metres.

    Keep coordinates local until closing a profile or sweeping along the
    path. Each editing operation returns an independent sketch.
    """

    start: tuple
    _segments: tuple = field(default=(), repr=False)

    def __post_init__(self):
        object.__setattr__(self, "start", _point(self.start))

    def _append(self, kind, points):
        return replace(self, _segments=(*self._segments, (kind, tuple(map(_point, points)))))

    def line_to(self, point):
        """Continue with a straight segment to the given endpoint."""
        return self._append("line", (point,))

    def arc_to(self, via, point):
        """Continue along the circle through the current point, via and endpoint."""
        return self._append("arc", (via, point))

    def spline_to(self, points, *, interpolate=False):
        """Continue through control points and an endpoint, or interpolate all points."""
        points = tuple(points)
        if len(points) < 2:
            raise ValueError("Supply at least one interior point and the spline endpoint")
        return self._append("interpolate" if interpolate else "spline", points)

    def _wire(self, wcs, *, close):
        from . import occ
        from .profiles import arc, control_spline, spline

        if not self._segments:
            raise ValueError("An empty sketch has no segments")

        def position(point):
            return (wcs.point(point) if wcs is not None else np.asarray(point)) * 1000

        start = current = position(self.start)
        edges = []
        for kind, controls in self._segments:
            points = [current, *map(position, controls)]
            current = points[-1]
            if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= occ.TOL):
                raise ValueError("Successive sketch points must be distinct")
            if kind == "line":
                edges.append(occ.line(*points))
            elif kind == "arc":
                edges.append(arc(*points))
            elif kind == "interpolate":
                edges.append(spline(points, periodic=np.linalg.norm(points[0] - current) <= occ.TOL))
            elif kind == "spline":
                edges.extend(control_spline(points))
            else:
                raise ValueError(f"Unknown CAD sketch segment {kind!r}")
        if close and np.linalg.norm(start - current) > occ.TOL:
            edges.append(occ.line(current, start))
        return occ.wire(edges)

    def close(self, *, holes=(), wcs=None, material_id=None, material_ids=None):
        """Return a planar CAD sheet, adding a final straight segment if needed."""
        from . import CADGeometry

        return CADGeometry.polygon(self, holes=holes, wcs=wcs, material_id=material_id, material_ids=material_ids)
