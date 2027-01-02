"""Build CST curve items in their original WCS and assemble connected profiles."""

import math
from dataclasses import dataclass, replace

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from gprMax.cad.topology import wire_edges as _edges
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Elips
from scipy.spatial import cKDTree

from gprMax.cad import occ
from gprMax.cad.profiles import control_spline, spline

from .archive import evaluate
from .topology import endpoints


def point_list(options, size=2):
    """Collect absolute and relative vertices without discarding repeated methods."""
    points = []
    for method, args in options.calls:
        if method not in ("point", "lineto", "rline"):
            continue
        if len(args) != size:
            raise ValueError(f"Expected {size} coordinates in CST {method}")
        point = np.array([options.number(x) for x in args]) * options.scale
        if method == "rline":
            if not points:
                raise ValueError("CST RLine needs a preceding point")
            point += points[-1]
        points.append(point)
    if len(points) < 2:
        raise ValueError("CST profile needs at least two points")
    return np.array(points)


def _reverse(edges):
    return [occ.cast(edge.Reversed(), "Edge") for edge in reversed(edges)]


def _xy(p, suffix):
    return np.array([p.length(c + suffix) for c in "xy"])


def _arc(name, p, frame):
    centre = _xy(p, "center")
    offset, angle = 0.0, 2 * math.pi
    if name == "arc":
        a, b = _xy(p, "1") - centre, _xy(p, "2") - centre
        rx = ry = np.linalg.norm(a)
        offset = math.atan2(a[1], a[0])
        orientation = p.text("orientation", "Clockwise").lower()
        if orientation not in ("clockwise", "counterclockwise"):
            raise ValueError(f"Unknown CST arc orientation {orientation}")
        sign = -1 if orientation == "clockwise" else 1
        if p.flag("useangle"):
            degrees = p.scalar("angle", 90)
            # Orientation fixes the traversal direction. -90 specifies
            # the long (270 degree) arc in that direction.
            angle = sign * math.radians(degrees + 360 if degrees < 0 else degrees)
        else:
            delta = sign * (math.atan2(b[1], b[0]) - offset)
            angle = sign * ((delta % (2 * math.pi)) or 2 * math.pi)
    elif name == "circle":
        rx = ry = p.length("radius")
    else:
        rx, ry = p.length("xradius"), p.length("yradius")
    if min(rx, ry) <= occ.TOL or not 0 < abs(angle) <= 2 * math.pi:
        raise ValueError("Expected a positive radius and a nonzero arc up to 360 degrees")
    origin = frame.point([*centre, 0])
    u, v, w = frame.axes.T
    count = p.integer("segments")
    if count:
        if not 1 <= count <= 100000 or (name != "arc" and count < 3):
            raise ValueError("Invalid CST curve segment count")
        angles = np.linspace(offset, offset + angle, count + 1)
        points = [origin + u * rx * math.cos(t) + v * ry * math.sin(t) for t in angles]
        return list(_edges(occ.polygon(points, close=False)))
    if ry > rx:
        rx, ry, u, v = ry, rx, v, -u
    x = u * math.cos(offset) + v * math.sin(offset)
    axes = gp_Ax2(occ.point(origin), gp_Dir(*w * np.sign(angle)), gp_Dir(*x))
    conic = gp_Circ(axes, rx) if rx == ry else gp_Elips(axes, rx, ry)
    return [BRepBuilderAPI_MakeEdge(conic, 0.0, abs(angle)).Edge()]


def _analytical(p, frame, parameters):
    """Interpolate a parametric curve, doubling samples until midpoints converge."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    lo, hi = p.vector("parameterrange", (0, 1), size=2)
    expressions = [p.text("law" + axis, "0") for axis in "xyz"]

    def point(t):
        values = dict(parameters, t=t)
        return frame.point(np.array([evaluate(expr, values) for expr in expressions]) * p.scale)

    count = 16
    while count <= 4096:
        ts = np.linspace(lo, hi, count + 1)
        samples = np.array([point(t) for t in ts])
        curve = spline(samples, np.linalg.norm(samples[0] - samples[-1]) <= occ.TOL)
        tolerance = max(10 * occ.TOL, 1e-6 * np.linalg.norm(np.ptp(samples, axis=0)))
        for t in ts[:-1] + np.diff(ts) * 0.37:
            distance = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(occ.point(point(t))).Vertex(), curve)
            if not distance.IsDone() or distance.Value() > tolerance:
                break
        else:
            return [curve]
        count *= 2
    raise ValueError("AnalyticalCurve interpolation did not converge")


def analytical_face(p, frame, parameters):
    """Interpolate a surface law and check the result between its grid samples."""
    from OCP.Approx import Approx_IsoParametric
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface

    try:
        from OCP.TColgp import TColgp_Array2OfPnt
    except ImportError:  # OCCT 8
        from OCP.collections import Array2_gp_Pnt as TColgp_Array2OfPnt

    u0, u1 = p.vector("parameterrangeu", (0, 1), size=2)
    v0, v1 = p.vector("parameterrangev", (0, 1), size=2)
    if u0 == u1 or v0 == v1:
        raise ValueError("AnalyticalFace needs two nonzero parameter ranges")
    laws = [p.text("law" + axis, "0") for axis in "xyz"]

    def point(s, t):
        values = dict(parameters, u=u0 + (u1 - u0) * s, v=v0 + (v1 - v0) * t)
        return frame.point(np.array([evaluate(law, values) for law in laws]) * p.scale)

    for n in (8, 16, 32, 64, 128):
        grid = np.array([[point(i / n, j / n) for j in range(n + 1)] for i in range(n + 1)])
        origin, u, v = grid[0, 0], grid[-1, 0] - grid[0, 0], grid[0, -1] - grid[0, 0]
        values = np.linspace(0, 1, n + 1)
        affine = origin + values[:, None, None] * u + values[None, :, None] * v
        if (
            np.max(np.abs(grid - affine)) <= occ.TOL
            and np.linalg.norm(point(0.37, 0.61) - origin - 0.37 * u - 0.61 * v) <= occ.TOL
        ):
            return occ.face(occ.polygon([grid[0, 0], grid[-1, 0], grid[-1, -1], grid[0, -1]]))
        samples = TColgp_Array2OfPnt(1, n + 1, 1, n + 1)
        for i, j in np.ndindex(n + 1, n + 1):
            samples.SetValue(i + 1, j + 1, occ.point(grid[i, j]))
        builder = GeomAPI_PointsToBSplineSurface()
        builder.Interpolate(samples, Approx_IsoParametric, False)
        if not builder.IsDone():
            raise ValueError("Cannot interpolate CST AnalyticalFace")
        surface = builder.Surface()
        tolerance = max(10 * occ.TOL, 1e-6 * np.linalg.norm(np.ptp(grid, axis=(0, 1))))
        for i, j in np.ndindex(n, n):
            s, t = (i + 0.37) / n, (j + 0.61) / n
            if surface.Value(s, t).Distance(occ.point(point(s, t))) > tolerance:
                break
        else:
            return occ.built(occ.BRepBuilderAPI_MakeFace(surface, occ.TOL), "analytical face")
    raise ValueError("AnalyticalFace interpolation did not converge")


def _build(name, p, frame, parameters):
    if name in ("arc", "circle", "ellipse"):
        return _arc(name, p, frame)
    if name == "analyticalcurve":
        return _analytical(p, frame, parameters)
    if name == "line":
        return [occ.line(*(frame.point([*_xy(p, suffix), 0]) for suffix in ("1", "2")))]
    if name == "rectangle":
        a, b = p.limits("x")
        c, d = p.limits("y")
        points = [(a, c, 0), (b, c, 0), (b, d, 0), (a, d, 0)]
    elif name.endswith("3d"):
        points = point_list(p, 3)
    else:
        points = [(*xy, 0) for xy in point_list(p)]
    coords = np.array([frame.point(v) for v in points])
    if name in ("spline", "spline3d"):
        return control_spline(coords)
    return list(_edges(occ.polygon(coords, close=name == "rectangle")))


@dataclass
class Curve:
    edges: list
    edited: bool = False
    source: str = ""
    start_reversed: bool = False
    edge_ids: dict | None = None
    vertex_ids: dict | None = None
    # Projected curve picks retain the source midpoint parameter.
    mid_parameters: dict | None = None

    def wire(self):
        return occ.wire(self.edges)

    def polygon_points(self):
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GeomAbs import GeomAbs_Line

        if all(BRepAdaptor_Curve(e).GetType() == GeomAbs_Line for e in self.edges):
            return np.array([endpoints(e)[0] for e in self.edges])
        return None

    def ends(self):
        return endpoints(self.edges[0])[0], endpoints(self.edges[-1])[1]

    def transformed(self, matrix, offset):
        return replace(self, edges=[occ.cast(occ.transform(edge, matrix, offset), "Edge") for edge in self.edges])

    def edge_index(self, number):
        if self.edge_ids is not None:
            if number in self.edge_ids:
                return self.edge_ids[number]
        elif 1 <= number <= len(self.edges):
            return number - 1
        raise ValueError(f"Unknown CST curve edge {number}")

    def vertex(self, number):
        if self.vertex_ids is not None:
            if number in self.vertex_ids:
                index, side = self.vertex_ids[number]
                return endpoints(self.edges[index])[side]
        elif 1 <= number <= len(self.edges):
            return endpoints(self.edges[number - 1])[0]
        elif number == len(self.edges) + 1:
            start, end = self.ends()
            if np.linalg.norm(start - end) > occ.TOL:
                return end
        raise ValueError(f"Unknown CST curve vertex {number}")

    def sections(self):
        """Trimmed items retain their edge IDs. A new item can fill each gap."""
        if not self.edited:
            yield self
            return
        start = 0
        for i in range(1, len(self.edges)):
            if np.linalg.norm(endpoints(self.edges[i - 1])[1] - endpoints(self.edges[i])[0]) > occ.TOL:
                yield Curve(self.edges[start:i])
                start = i
        yield Curve(self.edges[start:])

    def remove_segment(self, number):
        """Keep surviving IDs, including a shared vertex of the removed edge."""
        if self.source in ("spline", "spline3d", "analyticalcurve") or self.edited and self.edge_ids is None:
            raise ValueError("Cannot resolve CST segment IDs on this curve item")
        removed = self.edge_index(number)
        if self.edge_ids is None:
            n = len(self.edges)
            self.edge_ids = {i + 1: i for i in range(n)}
            self.vertex_ids = {i + 1: (i, 0) for i in range(n)}
            if np.linalg.norm(np.subtract(*self.ends())) > occ.TOL:
                self.vertex_ids[n + 1] = (n - 1, 1)
        missing = {num: self.vertex(num) for num, (i, _) in self.vertex_ids.items() if i == removed}
        self.edges.pop(removed)
        if self.mid_parameters:
            self.mid_parameters = {i - int(i > removed): t for i, t in self.mid_parameters.items() if i != removed}
        self.edited = True
        self.edge_ids = {num: i - int(i > removed) for num, i in self.edge_ids.items() if i != removed}
        self.vertex_ids = {
            num: (i - int(i > removed), side) for num, (i, side) in self.vertex_ids.items() if i != removed
        }
        if missing and self.edges:
            positions = np.array([endpoints(e) for e in self.edges]).reshape(-1, 3)
            for num, point in missing.items():
                hits = np.flatnonzero(np.linalg.norm(positions - point, axis=1) < occ.TOL)
                if len(hits):
                    self.vertex_ids[num] = divmod(int(hits[0]), 2)


def _join(key, sections):
    """Follow the unique, unbranched contour through either end of a selection."""
    from collections import deque

    names, curves = zip(*sections)
    points = np.array([item.ends() for item in curves])
    active = set(range(1, len(curves)))
    used = {key}
    tree = cKDTree(points.reshape(-1, 3))
    a, b = points[0]
    start_reversed = False
    edges = deque(curves[0].edges)
    while np.linalg.norm(a - b) > occ.TOL:
        for append, end in ((True, b), (False, a)):
            matches = [i for i in tree.query_ball_point(end, 10 * occ.TOL) if i // 2 in active]
            # A closed item sharing one vertex is a separate contour.
            matches = [i for i in matches if np.linalg.norm(points[i // 2, 0] - points[i // 2, 1]) > occ.TOL]
            if not matches:
                continue
            if len(matches) > 1:
                raise ValueError(f"Ambiguous branch in CST curve {key}")
            index, side = divmod(matches[0], 2)
            active.remove(index)
            used.add(names[index])
            part = curves[index].edges
            if append == bool(side):
                part = _reverse(part)
            if append:
                edges.extend(part)
                b = points[index, 1 - side]
            else:
                edges.extendleft(reversed(part))
                a = points[index, 1 - side]
                start_reversed = side == 0
            break
        else:
            break
    if any(names[i] in used for i in active):
        raise ValueError(f"Disconnected segments of CST curve {key}")
    return Curve(list(edges), source=curves[0].source, start_reversed=start_reversed), used


class Curves:
    """Named curve folders and their items. A construction consumes its selection."""

    def __init__(self, parameters):
        self.items = {}
        self.parameters = parameters

    def create(self, name, p, model):
        key = p.text("curve") + ":" + p.text("name")
        if key in self.items or "create" not in p.fields:
            raise ValueError(f"Expected new CST curve item {key}")
        if name in ("chamfercurve", "blendcurve"):
            from .curve_edits import corner

            self.items[key] = Curve([corner(self.items, name, p)])
        elif name == "edgecurve":
            from .curve_edits import from_edges

            self.items[key] = from_edges(model, p, key)
        else:
            self.items[key] = Curve(_build(name, p, model.frame, self.parameters), source=name)

    def command(self, method, args):
        if method == "newcurve":
            return
        if method in ("deletecurve", "renamecurve"):
            for key in list(self.items):
                if key.startswith(args[0] + ":"):
                    curve = self.items.pop(key)
                    if method == "renamecurve":
                        self.items[args[1] + key[len(args[0]) :]] = curve
        elif method == "deletecurveitem":
            del self.items[":".join(args)]
        elif method == "deletecurveitemsegment":
            folder, name, number = args
            key = folder + ":" + name
            self.items[key].remove_segment(int(number))
            if not self.items[key].edges:
                del self.items[key]
        elif method == "renamecurveitem":
            self.items[args[0] + ":" + args[2]] = self.items.pop(":".join(args[:2]))
        elif method == "movecurveitem":
            self.items[args[2] + ":" + args[0]] = self.items.pop(args[1] + ":" + args[0])
        else:
            raise ValueError(f"Unsupported CST curve operation {method}")

    def take(self, key, *, exclude=()):
        """Join matching endpoints in either direction, confined to the same folder."""
        if key not in self.items:
            # Older histories select a complete curve folder by name.
            folder = key + ":"
            members = [name for name in self.items if name.startswith(folder)]
            if not members:
                raise ValueError(f"Missing CST curve {key!r}")
            result = self.take(members[0], exclude=exclude)
            if any(name in self.items for name in members):
                raise ValueError(f"CST curve folder {key!r} has disconnected profiles")
            return result
        chain = self.items[key]
        if not chain.edited and np.linalg.norm(np.subtract(*chain.ends())) <= occ.TOL:
            return self.items.pop(key)
        folder = key.rsplit(":", 1)[0] + ":"
        parts = [(key, section) for section in chain.sections()]
        for name, item in self.items.items():
            if name != key and name not in exclude and name.startswith(folder):
                parts.extend((name, section) for section in item.sections())
        result, used = _join(key, parts)
        for name in used:
            del self.items[name]
        return result
