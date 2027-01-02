"""CST wire paths, conductor end treatments and conversion to named solids."""

import math
from dataclasses import dataclass, replace

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.GeomConvert import GeomConvert_CompCurveToBSplineCurve
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir
from OCP.TopAbs import TopAbs_REVERSED

from gprMax.cad import occ, query
from gprMax.cad.profiles import control_spline

from .geometry import Options
from .profiles import Curve
from .sweeps import _corner_sweep, _merge_straight
from .topology import Body


def _bond(model, p, up):
    """Construct the centreline in the working plane used when the wire was added."""
    picks = iter(model.history.points)
    ends = []
    picked = False
    for key in ("point1", "point2"):
        values = p.fields.get(key, ())
        if len(values) not in (3, 4):
            raise ValueError(f"CST bond wire requires three coordinates and an optional pick flag for {key}")
        if len(values) == 4 and Options([("pick", values[3:])], p.number, p.scale).flag("pick"):
            value = next(picks, None)
            if value is None:
                raise ValueError("Missing picked point for CST bond wire")
            ends.append(value)
            picked = True
        else:
            ends.append(model.history.point(values[:3]))
    if picked:
        model.history.clear()
    start, end = ends
    span = end - start
    horizontal = span - (span @ up) * up
    width = np.linalg.norm(horizontal)
    if width <= occ.TOL:
        raise ValueError("A bond wire requires distinct endpoints in the working plane")
    height = p.length("height")
    kind = p.text("bondwiretype", "Spline").lower()
    if kind == "spline":
        fraction = p.scalar("relativecenterposition", 0.5)
        if not 0 < fraction < 1:
            raise ValueError("RelativeCenterPosition must be between 0 and 1")
        # CST adds Height to the interpolated endpoint elevation. Two
        # parabolic arcs meet at the peak with a common horizontal tangent.
        peak = start + fraction * span + height * up
        before = peak - fraction * horizontal / 2
        after = peak + (1 - fraction) * horizontal / 2
        # A single edge avoids introducing a spurious seam at the peak.
        left = BRepAdaptor_Curve(control_spline([start, before, peak])[0]).Bezier()
        right = BRepAdaptor_Curve(control_spline([peak, after, end])[0]).Bezier()
        path = GeomConvert_CompCurveToBSplineCurve(left)
        if not path.Add(right, occ.TOL, True):
            raise ValueError("Could not join the two CST bond arcs")
        return Curve([occ.BRepBuilderAPI_MakeEdge(path.BSplineCurve()).Edge()])
    if kind not in ("jedec4", "jedec5"):
        raise ValueError(f"Unsupported CST bond wire type {kind!r}")

    # Both JEDEC paths have a flat run of one eighth of the horizontal span.
    knee = start + height * up
    if kind == "jedec5":
        alpha, beta = (math.radians(p.scalar(key)) for key in ("alpha", "beta"))
        if not 0 < alpha <= math.pi / 2 or not 0 <= beta < math.pi / 2:
            raise ValueError("Invalid CST JEDEC5 wire angles")
        knee = knee + horizontal * (height / (width * math.tan(alpha)))
    points = [start, knee, knee + horizontal / 8]
    if kind == "jedec5":
        points.append(end - horizontal / 2 + up * (width / 2 * math.tan(beta)))
    points.append(end)
    return Curve([occ.line(a, b) for a, b in zip(points, points[1:]) if np.linalg.norm(a - b) > occ.TOL])


def _terminal_cut(start, end, up, reach):
    """Clip only the near end at the contact plane, preserving a lower far end."""
    span = end - start
    side = occ.unit(np.cross(up, span))
    midpoint = start + (span - up * (up @ span)) / 2
    along = occ.unit(midpoint - start)
    points = [midpoint + reach * (v * side - u * along) for u, v in ((0, 1), (0, -1), (1, -1), (1, 1))]
    return occ.extrude(occ.face(occ.polygon(points)), -reach * up)


def _tangent(edge, last):
    curve = BRepAdaptor_Curve(edge)
    reverse = edge.Orientation() == TopAbs_REVERSED
    parameter = curve.LastParameter() if last != reverse else curve.FirstParameter()
    vector = occ.unit(curve.DN(parameter, 1).Coord())
    return -vector if reverse else vector


def _cap(point, direction, radius):
    axes = gp_Ax2(occ.point(point), gp_Dir(*direction))
    return BRepPrimAPI_MakeSphere(axes, radius, 0, math.pi / 2).Shape()


def _clip_curve(shape, start, end, up, radius, last):
    """Retain the piece above the last contact in the active working plane.

    The end-plane cut in CST is local. On a shallow slope the plane
    runs into the rest of the conductor and the cap stays round.
    """
    span = end - start
    width = np.linalg.norm(span - up * (span @ up))
    if width <= occ.TOL:
        # Endpoints can coincide in projection on a looping path.
        # Without a vertical terminal segment the cap stays round.
        if np.linalg.norm(np.cross(last, up)) > 1e-9:
            return shape
        # For a vertical line CST keeps the top hemisphere at the end
        # and, on a descending line, also the one at the start.
        cap = _cap(end, up, radius)
        return cap if span @ up > 0 else occ.compound([cap, _cap(start, up, radius)])
    side = occ.unit(np.cross(up, span)) * (width / 2)
    along = np.cross(side, up)
    corners = [end + u * along + v * side for u, v in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    rim = occ.polygon(corners)
    if occ.dimension(occ.boolean("intersect", rim, [shape]).Shape()) >= 1:
        return shape
    result = occ.boolean("split", shape, [occ.face(rim)]).Shape()
    parts = list(occ.parts(result, "Solid"))
    if len(parts) <= 1:
        return shape
    probe = (end + up * (radius / 2)) / 1000
    keep = [part for part in parts if query.contains(part, [probe])[0]]
    if len(keep) != 1:
        raise ValueError("Ambiguous CST wire end after clipping")
    return keep[0]


@dataclass
class _Wire:
    curve: Curve | None
    material: str
    radius: float
    termination: str
    solid: bool
    up: np.ndarray | None
    bond: bool
    active: bool = True

    def transformed(self, matrix, offset):
        if self.curve is None:
            return replace(self)
        factor = np.linalg.norm(matrix[:, 0])
        if not np.allclose(matrix.T @ matrix, np.eye(3) * factor**2, atol=1e-12, rtol=1e-12):
            raise ValueError("A CST wire needs a rigid transform or uniform scale")
        return replace(
            self,
            curve=self.curve.transformed(matrix, offset),
            up=occ.unit(matrix @ self.up),
            radius=self.radius * factor,
        )

    def body(self):
        if not self.solid or self.radius <= 0:
            raise ValueError("CST conversion requires a positive-radius solid wire model")
        origin, end = self.curve.ends()
        first = _tangent(self.curve.edges[0], False)
        axes = gp_Ax2(occ.point(origin), gp_Dir(*first))
        ring = occ.BRepBuilderAPI_MakeEdge(gp_Circ(axes, self.radius)).Edge()
        # Adjacent straight pieces meet in the bisector plane at a sharp bend.
        shape = _corner_sweep(occ.face(occ.wire([ring])), occ.wire(_merge_straight(self.curve.edges)))
        if self.termination != "natural" and np.linalg.norm(origin - end) > occ.TOL:
            last = _tangent(self.curve.edges[-1], True)
            caps = [_cap(origin, -first, self.radius), _cap(end, last, self.radius)]
            shape = occ.boolean("add", shape, caps).Shape()
            if self.termination == "extended" and self.bond:
                reach = 2 * np.linalg.norm(np.diff(occ.bounds(shape), axis=0))
                tools = [_terminal_cut(a, b, self.up, reach) for a, b in ((origin, end), (end, origin))]
                shape = occ.boolean("subtract", shape, tools).Shape()
            elif self.termination == "extended":
                shape = _clip_curve(shape, origin, end, self.up, self.radius, last)
        return Body(occ.check(shape, "CST solid wire", (3,)))

    def describe(self):
        record = dict(
            material=self.material,
            radius=self.radius / 1000,
            solid=self.solid,
            active=self.active,
            termination=self.termination,
            type="Bondwire" if self.bond else "Curvewire",
        )
        if self.curve is not None:
            length = sum(GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(e), occ.TOL) for e in self.curve.edges)
            record.update(length=length / 1000, ends=tuple(map(tuple, np.asarray(self.curve.ends()) / 1000)))
        return record


class Wires:
    """Wires form a separate namespace until explicitly converted to solids."""

    def __init__(self, model):
        self.model = model
        self.items = {}

    def apply(self, p):
        name, folder = p.text("name"), p.text("folder")
        key = name if not folder or ":" in name else folder + ":" + name
        if not name:
            raise ValueError("Missing CST wire name")
        action = p.calls[-1][0]
        if action == "converttosolidshape":
            item = self.items[key]
            target = p.text("solidname")
            if item.curve is not None:
                if not target or target in self.model.history.solids:
                    raise ValueError(f"Expected a new solid name for wire {key}")
                self.model.put(target, p.text("material") or item.material, item.body())
            if not p.flag("keepwire"):
                del self.items[key]
            return
        if action not in ("add", "create", "createnew") or key in self.items:
            raise ValueError(f"Expected new CST wire {key}")
        radius = p.length("radius")
        solid = p.flag("solidwiremodel")
        termination = p.text("termination", "natural").lower()
        if radius < 0 or (solid and not radius) or termination not in ("natural", "rounded", "extended"):
            raise ValueError("Invalid CST wire radius or termination")
        kind = p.text("type", "Bondwire").lower()
        up = self.model.frame.axes[:, 2].copy()
        if self.model.history.project.geometry_source == "step":
            # Track the inventory without requiring the original paths
            # and picks when the completed solid was supplied via STEP.
            curve = up = None
        elif kind == "curvewire":
            curve = self.model.curves.take(p.text("curve"))
        elif kind == "bondwire":
            curve = _bond(self.model, p, up)
        else:
            raise ValueError(f"Unsupported CST wire type {kind!r}")
        self.items[key] = _Wire(curve, p.text("material") or "PEC", radius, termination, solid, up, kind == "bondwire")

    def command(self, method, args):
        key = args[0]
        if method == "changematerial":
            self.items[key].material = args[1]
        elif method == "setuseforsimulation":
            from .geometry import Options

            history = self.model.history
            settings = Options([("active", args[1:])], history.number, history.scale)
            self.items[key].active = settings.flag("active")
        elif method == "delete":
            del self.items[key]
        elif method == "rename":
            folder, separator, _ = key.rpartition(":")
            target = args[1] if ":" in args[1] else folder + separator + args[1]
            if target in self.items:
                raise ValueError(f"Duplicate CST wire {target}")
            self.items[target] = self.items.pop(key)
        elif method in ("deletefolder", "renamefolder"):
            for name in list(self.items):
                if name.startswith(key + ":") or name.startswith(key + "/"):
                    if method == "renamefolder":
                        self.items[args[1] + name[len(key) :]] = self.items[name]
                    del self.items[name]
        # Empty folders and individual mesh settings do not change geometry.

    def finish(self):
        for name, item in self.items.items():
            record = item.describe()
            self.model.history.project.wires[name] = record
            if item.solid:
                folder, _, local = name.rpartition(":")
                key = "/".join(filter(None, ("Wires", folder))) + ":" + local
                record["solid_name"] = key
                if item.curve is None:
                    continue
                if key in self.model.history.solids:
                    raise ValueError(f"Duplicate CST solid {key}")
                self.model.put(key, item.material, item.body())
                if not item.active:
                    solids = self.model.history.solids
                    solids[key] = replace(solids[key], active=False)
