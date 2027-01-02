"""Ordered CAD replay of a CST model. All construction coordinates are in mm."""

from gprMax.cad import CADGeometry, occ

from . import construction, face_edits, modifications, picks, transforms
from .coordinates import Frame
from .geometry import Solid
from .methods import BOOLEANS, PRIMITIVES
from .profiles import Curves
from .topology import Body, primitive
from .wires import Wires


class Modeller:
    """Topological identities and coordinate frames live only during replay."""

    def __init__(self, history):
        self.history = history
        self.bodies = {}
        self.faces = {}
        self.curves = Curves(history.project.parameters)
        self.wires = Wires(self)
        self.local = False
        self.working = Frame()
        self.frames = {}
        self.anchors = {}

    @property
    def frame(self):
        return self.working if self.local else Frame()

    def length(self, value):
        return self.history.number(value) * self.history.scale

    def body(self, key):
        key = self.history.key(key)
        if key not in self.bodies:
            self.bodies[key] = primitive(self.history.solids[key])
        return self.bodies[key]

    def recover(self, key, kind, index):
        """Bind missing reference numbers at selection time, before any further edits."""
        choices = self.history.references.get((key, kind, index))
        if choices:
            from .saved_picks import recover

            recover(self.body(key), kind, index, choices)

    def put(self, key, material, body, *, source=None):
        geometry = CADGeometry.from_shape(body.shape)
        self.bodies[key] = body
        if source is None:
            source = self.history.solids.get(key)
        self.history.solids[key] = Solid(
            key,
            material,
            *geometry.bounds,
            kind="cad",
            geometry=geometry,
            active=source is None or source.active,
            frame=source.frame if source else None,
            use_for_bounds=source is None or source.use_for_bounds,
        )

    def update(self, key, body):
        self.put(key, self.history.solids[key].material, body)

    def create(self, name, key, p, simple):
        if name == "extrude" and p.text("mode").lower() == "multiplepicks":
            construction.multiple_extrusions(self, key, p)
            return
        if name in PRIMITIVES:
            body = primitive(simple) if simple else construction.primitive_body(name, p)
            if self.local:
                body = body.transformed(self.frame.axes, self.frame.origin)
        else:
            body = construction.construct(self, name, p)
        self.put(key, p.text("material", p.text("layer", "Vacuum")), body)

    def selected_faces(self, name=None):
        return [self.body(key).find("Face", index) for key, index in self.history.faces if name is None or key == name]

    def create_face(self, p):
        """CST Face objects are separate auxiliary surfaces with no medium."""
        key = p.text("name")
        if not key or key in self.faces or "create" not in p.fields:
            raise ValueError(f"Expected a new CST face {key!r}")
        mode = p.text("type").lower()
        if mode == "pickface":
            faces = self.selected_faces()
            if not faces:
                raise ValueError("CST PickFace needs at least one selected face")
            offset = p.length("offset")
            if offset:
                from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape

                moved = []
                for face in faces:
                    builder = BRepOffsetAPI_MakeOffsetShape()
                    builder.PerformBySimple(face, offset)
                    moved.append(occ.built(builder, "CST face offset"))
                faces = moved
            shape = occ.compound(faces)
            self.history.clear()
        elif mode in ("covercurve", "extrudecurve"):
            shape = construction.construct(self, mode, p).shape
            # ExtrudeCurve includes both caps. The boundary is a surface
            # even for a completely enclosed volume.
            if occ.dimension(shape) == 3:
                shape = occ.compound(occ.parts(shape, "Shell"))
        else:
            raise ValueError(f"Unsupported CST auxiliary face type {mode!r}")
        self.faces[key] = Body(occ.check(shape, "CST auxiliary face", (2,)))

    def pick(self, method, args):
        picks.pick(self, method, args)

    def wcs(self, method, args):
        transforms.set_wcs(self, method, args)

    def anchor(self, method, args):
        transforms.anchor_point(self, method, args)

    def transform(self, p):
        transforms.transform(self, p)

    def align(self, p):
        transforms.align(self, p)

    def cut_sheet(self, target, tools):
        """Cut a perforated sheet once without serializing each intermediate BRep."""
        cutters = [self.body(key).shape for key in tools]
        shape = occ.boolean("subtract", self.body(target).shape, cutters).Shape()
        if occ.dimension(shape) < 2:
            self.history.delete(target)
        else:
            self.update(target, Body(shape))
        for key in tools:
            self.history.delete(key)

    def _boolean(self, method, args):
        target, tool = map(self.history.key, args)
        if target == tool:
            raise ValueError("A CST Boolean needs two distinct objects")
        a, b = self.body(target), self.body(tool)
        if method == "imprint":
            builder, shape = occ.imprint(a.shape, b.shape)
            self.update(target, a.modified(builder, b, method, shape=shape))
            return
        operation = "subtract" if method == "insert" else method
        first, second = (self.history.solids[key] for key in (target, tool))
        if first.dimension != second.dimension or first.hybrid or second.hybrid:
            result = Body(occ.mixed_boolean(operation, a.shape, b.shape))
        else:
            builder = occ.boolean(operation, a.shape, [b.shape])
            result = a.modified(builder, b, operation)
        if occ.dimension(result.shape) < 2:
            self.history.delete(target)
        else:
            self.update(target, result)
        if method != "insert":
            self.history.delete(tool)

    def _merge(self, name):
        solids = self.history.solids
        component, separator, _ = name.rpartition(":")
        if not separator:
            component = name
        groups = {}
        for key, solid in solids.items():
            if key.rsplit(":", 1)[0] == component:
                groups.setdefault(solid.material, []).append(key)
        if not groups:
            raise ValueError(f"Empty CST component {component!r}")
        if separator:
            names = groups[solids[self.history.key(name)].material]
            names.insert(0, names.pop(names.index(name)))
            groups = {name: names}
        for first, *others in groups.values():
            for key in others:
                self._boolean("add", (first, key))

    def solid(self, method, args, *, options=None):
        if method in BOOLEANS:
            self._boolean(method, args)
        elif method == "mergematerialsofcomponent":
            self._merge(args[0])
        elif method == "fillupspaceadvanced":
            modifications.fill_space(self, *args)
        elif method == "createshapefromfaces":
            from .repair import copy_faces

            name, component, material = args
            key = component + ":" + name
            if key in self.history.solids or not self.history.faces:
                raise ValueError(f"Expected selected faces and an unused solid name {key}")
            self.put(key, material, copy_faces(self))
            self.history.clear()
        elif method == "reverseshape":
            key = self.history.key(args[0])
            body = self.body(key)
            if occ.dimension(body.shape) != 2:
                raise ValueError("CST ReverseShape requires a sheet")
            self.update(
                key,
                Body(
                    body.shape.Reversed(),
                    {i: occ.cast(face.Reversed(), "Face") for i, face in body.faces.items()},
                    body.edges,
                    body.vertices,
                    body.loops,
                    body.align_u,
                    sheet=body.sheet,
                    blended_sheet=body.blended_sheet.reverse() if body.blended_sheet else None,
                ),
            )
        elif method in ("sliceshape", "splitshape"):
            modifications.separate(self, method, args)
        elif method in ("blendedge", "chamferedge"):
            modifications.edge_operation(self, method, args)
        elif method in ("shell", "shelladvanced", "thickensheet", "thickensheetadvanced"):
            modifications.thicken(self, method, args)
        elif method == "removeselectedfaces":
            if args:
                raise ValueError("RemoveSelectedFaces operates on the current picks")
            modifications.remove_faces(self)
        elif method in ("unhookselectedfaces", "reverseselectedfaces", "deletefacesforselectededge"):
            from .repair import open_faces

            open_faces(self, method, args)
        elif method in ("coverselectededges", "skinselectededges", "loftselectededges", "sweepselectedconnectededges"):
            from .repair import close_edges

            close_edges(self, method, args)
        elif method == "splitselectededgeatpickedpoint":
            from .repair import split_edge

            split_edge(self, args)
        elif method in (
            "moveselectedface",
            "moveselectedfaces",
            "moveselectedplanarface",
            "offsetselectedfaces",
            "selectedfaceradius",
            "defineconstraintselectedfaceradius",
        ):
            face_edits.move_faces(self, method, args, options)
        elif method in (
            "setuseindividualcolor",
            "changeindividualcolor",
            "setwireframe",
            "settransparency",
            "fastmodelupdate",
            "shapevisualizationoffset",
            "setmeshstepwidth",
            "setmeshstepwidthsrf",
            "setmeshextendwidth",
            "setmeshstepwidthtet",
            "setmaterialbasedrefinement",
            "setmeshrefinement",
            "setautomeshfixpoints",
            "setmeshproperties",
        ):
            return
        else:
            raise ValueError(f"Unsupported CST command solid.{method}")

    def modify(self, p):
        selected = {self.history.key(args[0]) for key, args in p.calls if key in ("name", "addname")}
        # Removing a constraint only detaches the sensitivity attribute.
        # It does not restore the previous shape.
        if "setfaceid" in p.fields and len(selected) == 1:
            removals = {
                "deleteface" + kind + suffix + "constraint"
                for kind in ("planedistance", "pointdistance", "radius")
                for suffix in ("", "blend")
            }
            actions = p.fields.keys() - {"name", "version", "reset", "setfaceid"}
            if actions and actions <= removals:
                self.body(next(iter(selected))).find("Face", p.integer("setfaceid"))
                return
        if selected and selected != {name for name, _ in self.history.faces}:
            raise ValueError("CST local modification does not match the picked bodies")
        for key, args in p.calls:
            if key in ("defineconstraintselectedfaceplanedistance", "defineconstraintselectedfacepointdistance"):
                face_edits.move_faces(self, key, args, p)
            elif key not in (
                "reset",
                "version",
                "create",
                "name",
                "addname",
                "setrepalceattribute",
                "setreplaceattribute",
                "setbasepoint",
                "setreferencepoint",
                "setplanedirection",
                "enableinvertedfaceremoval",
                "setconsiderblends",
            ):
                self.solid(key, args, options=p)
