"""Ordered CST modelling operations and SI solid records shared by the readers."""

from dataclasses import dataclass, replace
from math import pi

import numpy as np

from gprMax.cad import CADGeometry

from .archive import evaluate
from .coordinates import BRICK_FACES, EdgePick, SolidFrame, brick_pick
from .methods import BLOCKS, BOOLEANS, CURVES, PRIMITIVES, SHAPES, validate

AXES = "xyz"


@dataclass(frozen=True)
class Solid:
    """One surviving CST object. Bounds are in metres in the global frame."""

    name: str
    material: str
    lo: tuple
    hi: tuple
    kind: str = "brick"
    axis: int | None = None
    radius: float = 0
    inner_radius: float = 0
    geometry: CADGeometry | None = None
    extrusion_face: int = 0
    active: bool = True
    frame: SolidFrame | None = None
    use_for_bounds: bool = True

    @property
    def centre(self):
        return tuple((a + b) / 2 for a, b in zip(self.lo, self.hi))

    @property
    def dimension(self):
        return self.geometry.dimension if self.geometry else 3

    @property
    def hybrid(self):
        return self.geometry is not None and self.geometry.hybrid

    def parts(self):
        """A single CST name may own both a volume and a sheet."""
        if not self.hybrid:
            yield self
            return
        for geom in self.geometry.parts():
            yield replace(self, lo=geom.bounds[0], hi=geom.bounds[1], geometry=geom)

    @property
    def volume(self):
        if self.geometry:
            return self.geometry.volume
        if self.kind == "sphere":
            return 4 * pi * self.radius**3 / 3
        if self.kind == "cylinder":
            return pi * (self.radius**2 - self.inner_radius**2) * (self.hi[self.axis] - self.lo[self.axis])
        return float(np.prod(np.subtract(self.hi, self.lo)))

    def cad(self):
        """Materialise an analytic primitive only when a CAD operation needs it."""
        if self.geometry:
            return self.geometry
        from .topology import primitive

        return CADGeometry.from_shape(primitive(self).shape)


class Options:
    """Keep repeated CST method calls in order, including every profile point."""

    def __init__(self, calls, number, scale):
        self.calls = calls
        self.fields = dict(calls)
        self.number = number
        self.scale = scale  # project length units to millimetres

    def text(self, name, default=""):
        args = self.fields.get(name, (default,))
        if len(args) != 1:
            raise ValueError(f"Expected one value for CST {name}")
        return args[0]

    def flag(self, name, default=False):
        value = self.text(name, str(default)).casefold()
        if value not in ("true", "false", "0", "1"):
            raise ValueError(f"Expected a boolean for CST {name}")
        return value in ("true", "1")

    def scalar(self, name, default=0):
        return self.number(self.text(name, str(default)))

    def integer(self, name, default=0):
        value = self.scalar(name, default)
        if not float(value).is_integer():
            raise ValueError(f"Expected an integer for CST {name}")
        return int(value)

    def vector(self, name, default=None, size=3):
        args = self.fields.get(name)
        if args is None and default is not None:
            return np.asarray(default, dtype=float)
        if not args or len(args) != size:
            raise ValueError(f"Expected {size} values for CST {name}")
        return np.array([self.number(x) for x in args])

    def length(self, name, default=0):
        return self.scalar(name, default) * self.scale

    def position(self, name, default=None):
        return self.vector(name, default) * self.scale

    def limits(self, name):
        return np.sort(self.vector(name + "range", size=2)) * self.scale

    def reject(self, *options):
        for key in options:
            if self.flag(key):
                raise ValueError(f"Unsupported CST option {key}")


def _primitive(name, key, props):
    """Preserve the lightweight native DGTD path for global primitives."""
    material = props.text("material", props.text("layer", "Vacuum"))
    if name == "brick":
        lo, hi = np.array([props.limits(a) for a in AXES]).T / 1000
        if np.any(lo == hi):
            return None
        return Solid(key, material, tuple(lo), tuple(hi))
    if name not in ("cylinder", "sphere") or any(props.scalar(k) for k in ("segments", "topradius", "bottomradius")):
        return None
    radius = props.length("centerradius" if name == "sphere" else "outerradius") / 1000
    if radius <= 0:
        raise ValueError("CST radius must be positive")
    inner = props.length("innerradius") / 1000
    if inner and (name != "cylinder" or not 0 < inner < radius):
        raise ValueError("A CST bore requires a cylinder with a smaller positive inner radius")
    if name == "sphere":
        centre = props.position("center", (0, 0, 0)) / 1000
        return Solid(key, material, tuple(centre - radius), tuple(centre + radius), name, None, radius)
    direction = props.text("axis", "z").lower()
    axis = AXES.index(direction)
    centre = np.array([props.length(a + "center") for a in AXES]) / 1000
    lo, hi = centre - radius, centre + radius
    lo[axis], hi[axis] = props.limits(direction) / 1000
    if lo[axis] == hi[axis]:
        return None
    return Solid(key, material, tuple(lo), tuple(hi), name, axis, radius, inner)


class GeometryHistory:
    """Model state for one project. The OCP modeller is constructed on demand."""

    def __init__(self, project, saved_bodies=None, step_files=None):
        self.project = project
        self.solids = project.solids
        self.scale = project.length_scale * 1000
        self.faces = []
        self.edges = []
        self.port_edges = []
        self.points = []
        self.pending_slot = None
        self._cad = None
        self.references = {}
        self.saved_bodies = saved_bodies or {}
        self.step_files = step_files or {}
        self._lofts = {}
        self.unapplied = []

    @property
    def cad(self):
        if self._cad is None:
            from .modeller import Modeller

            self._cad = Modeller(self)
        return self._cad

    def number(self, text):
        return evaluate(text, self.project.parameters)

    def key(self, name):
        if name in self.solids:
            return name
        matches = [k for k in self.solids if k.casefold() == name.casefold()]
        if len(matches) != 1:
            raise ValueError(f"Unknown CST solid {name!r}")
        return matches[0]

    def rename(self, old, new):
        old = self.key(old)
        if new in self.solids and old != new:
            raise ValueError(f"Cannot rename solid {old} to {new}")
        updated = {new if k == old else k: replace(v, name=new) if k == old else v for k, v in self.solids.items()}
        self.solids.clear()
        self.solids.update(updated)
        if self._cad and old in self._cad.bodies:
            self._cad.bodies[new] = self._cad.bodies.pop(old)
        for edge in self.edges:
            if edge.solid == old:
                edge.solid = new
        self.faces = [(new if k == old else k, i) for k, i in self.faces]

    def delete(self, name):
        key = self.key(name)
        del self.solids[key]
        if self._cad:
            self._cad.bodies.pop(key, None)
        self.edges = [edge for edge in self.edges if edge.solid != key]
        self.faces = [(k, i) for k, i in self.faces if k != key]

    def clear(self):
        self.faces.clear()
        self.edges.clear()
        self.port_edges.clear()
        self.points.clear()
        self.pending_slot = None

    def use_explicit_edges(self):
        """Pick.AddEdge also records the two SI edges of a discrete face port."""
        self.edges.extend(EdgePick(np.asarray(pair) * 1000) for pair in self.port_edges)
        self.port_edges.clear()

    def _extrusion(self, key, p):
        if (
            not self.faces
            or p.text("mode").lower() != "picks"
            or p.scalar("twist")
            or p.scalar("taper")
            or p.flag("usepicksforheight")
            or p.flag("deletebasefacesolid")
        ):
            return None
        name, face = self.faces[-1]
        box = self.solids[name]
        height = p.length("height") / 1000
        if box.kind != "brick" or box.extrusion_face or not 1 <= face <= 6 or height <= 0:
            return None
        axis, side = BRICK_FACES[face - 1]
        lo, hi = list(box.lo), list(box.hi)
        position = (lo, hi)[side][axis]
        lo[axis] = position if side else position - height
        hi[axis] = position + height if side else position
        if p.flag("clearpickedface"):
            self.faces.clear()
        # The result remains a box, but picks use extrusion topology.
        return Solid(key, p.text("material", p.text("layer", "Vacuum")), tuple(lo), tuple(hi), extrusion_face=face)

    def _create(self, name, p):
        key = (p.text("component", p.text("layer")) or "default") + ":" + p.text("name")
        if key in self.solids or not p.text("name") or not ({"create", "createnew", "add"} & p.fields.keys()):
            raise ValueError(f"Expected new solid {key}")
        primitive = None
        if name in PRIMITIVES:
            primitive = _primitive(name, key, p)
            if primitive and not (self._cad and self._cad.local):
                self.solids[key] = primitive
                return
        if name == "extrude":
            box = self._extrusion(key, p)
            if box:
                self.solids[key] = box
                return
        if name == "loft" and self.saved_bodies and key not in self.saved_bodies and "createnew" in p.fields:
            from gprMax.cad import occ

            # CST can record Loft.CreateNew even when it failed to build
            # a body from a face with holes. Never fill those holes.
            if any(len(list(occ.parts(f, "Wire"))) > 1 for f in self.cad.selected_faces()):
                self.unapplied.append(key)
                self.clear()
                return
        self.cad.create(name, key, p, primitive)
        # Restrict the saved-list exception to the high-tangency range
        # where CST can discard a self-intersecting bridge. A discrepancy
        # on an ordinary loft should still be visible to the caller.
        if name == "loft" and "createnew" in p.fields and p.scalar("tangency") > 0.5:
            self._lofts[key] = self.solids[key]

    def point(self, values, *, local=True):
        p = np.asarray([self.number(x) for x in values]) * self.scale
        if p.shape != (3,):
            raise ValueError("Expected three CST coordinates")
        return self._cad.frame.point(p) if local and self._cad else p

    def _new_point(self, point):
        self.points.append(point)
        if self.pending_slot is not None:
            for axis, value in zip(AXES, point):
                self.project.parameters[f"{axis}p({self.pending_slot})"] = value / self.scale
            self.pending_slot = None

    def _pick(self, method, args):
        if method.endswith(("fromidon", "frompointon")):
            method = method[:-2]
            prefix, sep, name = args[0].partition("$")
            if sep and prefix.casefold() not in ("solid", "curve"):
                raise ValueError(f"Unsupported CST pick target {prefix!r}")
            args = (name if sep else args[0], *args[1:])
            if method.startswith("pickpoint") and args[1].lower() in ("endpoint", "anyvertex"):
                method = method.replace("pointfrom", "endpointfrom")
                if sep and prefix.casefold() == "curve":
                    method = method.replace("pickendpoint", "pickcurveendpoint")
                args = (args[0], *args[2:])
        if method == "clearallpicks":
            self.clear()
        elif method == "pickfacefromid":
            key = self.key(args[0])
            if self._cad and self.references:
                self.cad.recover(key, "Face", int(args[1]))
            if self.solids[key].dimension == 2 and int(args[1]) == 2 and self._cad:
                # A collapsed rectangular brick may still refer to its bottom.
                body = self.cad.body(key)
                if 1 in body.faces and 2 not in body.faces:
                    body.faces[2] = body.faces[1].Reversed()
            if self.solids[key].dimension == 2 and int(args[1]) == 1 and self._cad:
                body = self.cad.body(key)
                if 3 in body.faces and 1 not in body.faces and len(body.faces) == 1:
                    body.faces[1] = body.faces[3].Reversed()
            self.faces.append((key, int(args[1])))
        elif method == "addedge":
            if len(args) != 6 or self.points:
                raise ValueError("Expected Pick.AddEdge selections of six coordinates each")
            pair = np.array([self.point(args[:3]), self.point(args[3:])])
            if self.faces or self.edges:
                self.edges.append(EdgePick(pair))
            else:
                self.port_edges.append(tuple(map(tuple, pair / 1000)))
        elif method in ("nextpick", "nextpicktodatabase"):
            self.pending_slot = int(args[0])
        elif method == "pickpointfromcoordinates":
            self._new_point(self.point(args))
        elif method in ("pickendpointfromid", "pickendpoint", "pickmidpointfromid", "pickcenterpointfromid"):
            # A brick's vertex numbers are part of CST's primitive definition.
            solid = self.solids[self.key(args[0])]
            if solid.kind == "brick" and not solid.extrusion_face:
                self._new_point(brick_pick(solid, method, int(args[1])))
            else:
                self.cad.pick(method, args)
        else:
            self.cad.pick(method, args)

    def finish(self):
        if self.saved_bodies:
            missing = self.saved_bodies.keys() - self.solids.keys()
            extra = self.solids.keys() - self.saved_bodies.keys()
            # Some high tangencies leave a self-intersection. CST records
            # the command but no solid. Only discard untouched CreateNew
            # results when they account for the entire discrepancy.
            if not missing and all(self._lofts.get(k) is self.solids[k] for k in extra):
                for name in sorted(extra):
                    self.delete(name)
                    self.unapplied.append(name)
                extra.clear()
            self.project.saved_body_check = dict(
                count=len(self.saved_bodies),
                missing=sorted(missing),
                extra=sorted(extra),
                unapplied_lofts=self.unapplied,
            )
        if self._cad:
            self._cad.wires.finish()
            self.project.construction_faces = {
                name: CADGeometry.from_shape(body.shape) for name, body in self._cad.faces.items()
            }
            self.project.anchor_points = {name: frame.attached() for name, frame in self._cad.anchors.items()}

    def apply(self, name, args):
        """Consume a modelling command, returning False for other project settings."""
        namespace, _, method = name.partition(".")
        if name in BLOCKS:
            p = Options(args, self.number, self.scale)
            validate(name, p)
            if name == "step":
                from .step import import_embedded

                import_embedded(self, p)
            elif name == "wire":
                self.cad.wires.apply(p)
            elif name == "face":
                self.cad.create_face(p)
            elif name in SHAPES:
                self._create(name, p)
            elif name in CURVES:
                self.cad.curves.create(name, p, self.cad)
            elif name == "projection" or (name == "bending" and "name" in p.fields):
                from .projection import project_curves

                project_curves(self.cad, p)
            elif name == "bending":
                from .bending import bend

                bend(self.cad, p)
            elif name == "trimcurves":
                from .curve_trim import trim

                trim(self.cad.curves.items, p)
            elif name == "transform":
                self.cad.transform(p)
            elif name == "align":
                self.cad.align(p)
            else:
                self.cad.modify(p)
        elif namespace == "wire":
            self.cad.wires.command(method, args)
        elif name in ("face.delete", "face.rename"):
            faces = self.cad.faces
            if name == "face.rename":
                if not args[1] or args[1] in faces:
                    raise ValueError(f"Expected new CST face name {args[1]!r}")
                faces[args[1]] = faces[args[0]]
            del faces[args[0]]
        elif name == "solid.changematerial":
            key = self.key(args[0])
            self.solids[key] = replace(self.solids[key], material=args[1])
        elif name == "solid.attachactivewcs":
            key = self.key(args[0])
            self.solids[key] = replace(self.solids[key], frame=self.cad.frame.attached())
        elif name in ("solid.setuseforsimulation", "solid.setuseforboundingbox", "solid.setsolidlocalmeshproperties"):
            key = self.key(args[0])
            if method == "setsolidlocalmeshproperties":
                # CST combines the mesh controls and the simulation switch.
                # The preceding flags include thin-sheet and refinement options.
                if len(args) != 20:
                    raise ValueError("Expected 20 arguments for CST SetSolidLocalMeshProperties")
                flags = {"active": args[17:18], "use_for_bounds": args[18:19]}
            else:
                flags = {"active" if method == "setuseforsimulation" else "use_for_bounds": args[1:]}
            options = Options(list(flags.items()), self.number, self.scale)
            self.solids[key] = replace(self.solids[key], **{name: options.flag(name) for name in flags})
        elif name == "solid.rename":
            old = self.key(args[0])
            new = args[1] if ":" in args[1] else old.rsplit(":", 1)[0] + ":" + args[1]
            self.rename(old, new)
        elif name == "solid.changecomponent":
            self.rename(args[0], args[1] + ":" + args[0].rsplit(":", 1)[-1])
        elif name == "solid.delete":
            for arg in args:
                self.delete(arg)
        elif name in ("component.rename", "component.delete"):
            for key in list(self.solids):
                if key.startswith(args[0] + ":") or key.startswith(args[0] + "/"):
                    if method == "delete":
                        self.delete(key)
                    else:
                        self.rename(key, args[1] + key[len(args[0]) :])
        elif name in (
            "component.new",
            "solid.version",
            "solid.setpriority",
            "solid.adjustsolidmeshpropertiesstart",
            "solid.adjustsolidmeshpropertiesend",
            "solid.setusethinsheetmeshforshape",
        ) or name.startswith("wcs.setworkplane"):
            # Individual automesh priorities did not change HF tetrahedral
            # ownership in the CST 2024.5 crossing-volume experiments.
            return True
        elif namespace == "pick":
            self._pick(method, args)
        elif namespace == "wcs":
            self.cad.wcs(method, args)
        elif namespace == "anchorpoint":
            self.cad.anchor(method, args)
        elif namespace == "solid":
            if method in BOOLEANS:
                if len(args) != 2:
                    raise ValueError(f"CST {name} requires two solid names")
                args = tuple(self.key(k) for k in args)
            self.cad.solid(method, args)
        elif namespace == "curve":
            self.cad.curves.command(method, args)
        else:
            return False
        counts = self.project.operations
        counts[name] = counts.get(name, 0) + 1
        return True
