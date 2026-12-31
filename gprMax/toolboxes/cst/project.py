"""Interpret the supported declarative subset of CST Microwave Studio history."""

import csv
import math
import re
from dataclasses import dataclass, field, replace

from . import materials
from .archive import evaluate, read_history
from .terminals import Terminal

AXES = "xyz"
FACES = tuple(axis + side for side in ("min", "max") for axis in AXES)
_LENGTH = {"m": 1, "cm": 1e-2, "mm": 1e-3, "um": 1e-6}
_FREQUENCY = {"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "thz": 1e12, "phz": 1e15}
_SETTINGS = {"units", "background", "boundary", "solver"}
_OBJECTS = {
    "brick",
    "sphere",
    "cylinder",
    "extrude",
    "material",
    "port",
    "monitor",
    "planewave",
    "fdsolver",
    "combineresults",
    "farfieldarray",
    "discreteport",
    "discretefaceport",
    "lumpedelement",
}
_IGNORE = {
    "mesh",
    "meshsettings",
    "meshadaption3d",
    "discretizer",
    "iesolver",
    "farfieldplot",
}
_FACE_PORT_OPTIONS = {
    "reset",
    "create",
    "portnumber",
    "label",
    "type",
    "impedance",
    "setp1",
    "setp2",
    "invertdirection",
    "localcoordinates",
    "centeredge",
    "monitor",
    "allowfullsize",
    "facetype",
    "useprojection",
    "reverseprojection",
    "lumpedelementname",
    "deletelumpedelement",
    "voltageamplitude",
    "voltagephase",
    "currentamplitude",
    "voltageportimpedance",
    "currentportadmittance",
}


@dataclass(frozen=True)
class Solid:
    name: str
    material: str
    lo: tuple
    hi: tuple
    kind: str = "brick"
    axis: int | None = None
    radius: float = 0

    @property
    def centre(self):
        return tuple((a + b) / 2 for a, b in zip(self.lo, self.hi))


@dataclass(frozen=True)
class Port:
    number: int
    modes: int
    orientation: str
    lo: tuple
    hi: tuple


@dataclass
class Project:
    """Evaluated geometry in metres, monitor and band frequencies in Hz."""

    parameters: dict
    band: tuple
    length_scale: float = 1e-3
    frequency_scale: float = 1e9
    solids: dict = field(default_factory=dict)
    materials: dict = field(default_factory=dict)
    ports: dict = field(default_factory=dict)
    discrete: dict = field(default_factory=dict)
    loads: list = field(default_factory=list)
    boundaries: dict = field(default_factory=dict)
    symmetry: dict = field(default_factory=dict)
    monitors: dict = field(default_factory=dict)
    mode_frequency: float = 0
    sample_intervals: list = field(default_factory=list)
    excitations: list = field(default_factory=list)
    plane_wave: tuple | None = None
    combinations: list = field(default_factory=list)
    array: dict = field(default_factory=dict)
    version: str = ""
    solver: str = ""
    settings: dict = field(default_factory=dict)

    @property
    def voltage_port(self):
        return next((n for n, feed in self.discrete.items() if feed.voltage is not None), None)

    @property
    def sweep_points(self):
        """Use a saved uniform sweep if it covers the measurement band."""
        if len(self.sample_intervals) == 1:
            low, high, count, kind = self.sample_intervals[0]
            if kind == "equidistant" and (low, high) == self.band and count >= 2:
                return count
        return 51

    def frequencies(self, *kinds):
        return sorted({hz for kind, hz in self.monitors.values() if kind in kinds})


def _arguments(text):
    return tuple(next(csv.reader([text.strip()], skipinitialspace=True, strict=True)))


def source_channels(project):
    """Expand CST frequency-domain port selections, preserving their order."""
    channels = []
    for port, modes in project.excitations or [("all", "all")]:
        if port.lower() in ("plane wave", "planewave"):
            if project.plane_wave is None:
                raise ValueError("CST plane-wave excitation has no PlaneWave definition")
            continue
        available = project.ports or project.discrete
        ports = sorted(available) if port.lower() == "all" else [int(port)]
        for number in ports:
            if number not in available:
                raise ValueError(f"Unknown CST source port {number}")
            count = 1 if project.discrete else project.ports[number].modes
            selected = range(1, count + 1) if modes.lower() == "all" else map(int, modes.split(";"))
            for mode in selected:
                if not 1 <= mode <= count:
                    raise ValueError(f"Unknown CST source mode {mode} on port {number}")
                if (number, mode) not in channels:
                    channels.append((number, mode))
    return channels


def _args(text):
    text = text.strip()
    return _arguments(text[1:-1] if text.startswith("(") and text.endswith(")") else text)


def _commands(lines):
    """Group With blocks and direct commands. Never interpret procedural VBA."""
    stack = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("'"):
            continue
        lower = line.lower()
        if lower.startswith("with "):
            name = lower.split()[1]
            if stack and (name == "discretefaceport" or stack[0][0] == "discretefaceport"):
                raise ValueError("Nested CST face port blocks are unsupported")
            if not stack and name not in _SETTINGS | _OBJECTS | _IGNORE | {"wcs"}:
                raise ValueError(f"Unsupported CST block {name}")
            stack.append((name, {}))
        elif lower == "end with":
            if not stack:
                raise ValueError("Unmatched CST End With")
            name, properties = stack.pop()
            if not stack and name not in _IGNORE:
                yield name, properties
        elif stack:
            name, properties = stack[-1]
            if stack[0][0] in _IGNORE:
                continue
            match = re.fullmatch(r"(\.\w+)\s*(.*)", line)
            if not match:
                raise ValueError(f"Unsupported CST statement {line}")
            key, args = match.groups()
            key = key[1:].lower()
            if name == "material":
                # Material tables can have tab-separated quoted fields and
                # spaces before commas. Keep quoted decimal commas intact.
                args = re.sub(r'"\s+,', '",', args.replace("\t", " "))
                materials.record(properties, key, _args(args))
                continue
            if name == "background" and key in ("reset", "resetbackground"):
                # Drop earlier assignments in this block as well as saved
                # settings from preceding history entries.
                properties.clear()
                key = "reset"
            if name == "discretefaceport":
                if key not in _FACE_PORT_OPTIONS:
                    raise ValueError(f"Unsupported CST face port option {key}")
                if key in properties or "create" in properties or (key == "reset" and properties):
                    raise ValueError("Expected one unambiguous CST face port definition")
            if name == "combineresults" and key == "setexcitationvalues":
                properties.setdefault("channels", []).append(_args(args))
                continue
            if name == "farfieldarray" and key == "antenna":
                properties.setdefault("elements", []).append(_args(args))
                continue
            if name == "fdsolver":
                if key in (
                    "reset",
                    "resetexcitationlist",
                    "addtoexcitationlist",
                    "stimulation",
                    "setmethod",
                    "resetsampleintervals",
                    "addsampleinterval",
                ):
                    yield f"fdsolver.{key}", _args(args)
                continue
            if name == "wcs" and not key.startswith("setworkplane"):
                raise ValueError("Local working coordinates are unsupported")
            properties[key] = (
                args[1:-1] if args.startswith("(") and args.endswith(")") else args.strip()
            )
        else:
            command = re.match(r"([\w.]+)\s*(.*)", line)
            if not command:
                raise ValueError(f"Unsupported CST statement {line}")
            key, args = command.groups()
            key = key.lower()
            if key == "solid.setmeshstepwidthtet" or key.startswith(
                (
                    "mesh.",
                    "meshadaption3d.",
                    "plot.",
                    "group.",
                    "solid.setsolid",
                    "postprocess1d.",
                    "material.setunitinmaterial",
                    "component.new",
                )
            ):
                continue
            yield key, _args(args)
    if stack:
        raise ValueError("Unclosed CST history block")


def _scalar(block, key, default=""):
    return block.get(key, default).strip('"')


def _disabled(block, *keys):
    for key in keys:
        if _scalar(block, key, "false").lower() not in ("false", "0"):
            raise ValueError(f"Unsupported CST option {key}")


def _segment_axis(start, end):
    axes = [i for i, (a, b) in enumerate(zip(start, end)) if a != b]
    if len(axes) != 1:
        raise ValueError("CST terminals and edges must be nonzero axis-aligned segments")
    return axes[0]


def _face_dimensions(props, edges, ends, axis):
    """Validate the picked rectangle against the ordered reference points."""
    if len(edges) != 2:
        raise ValueError("A CST face port requires two Pick.AddEdge selections")
    _disabled(props, "useprojection", "reverseprojection")
    if (
        _scalar(props, "facetype", "Linear").lower() != "linear"
        or _scalar(props, "allowfullsize", "true").lower() not in ("true", "1")
        or _scalar(props, "lumpedelementname")
    ):
        raise ValueError("Expected a full-size linear CST face port from explicit edges")
    # CST uses picked edges to construct the sheet. SetP1 and SetP2 are
    # references, so they cannot substitute for missing or inconsistent picks.
    start, end = edges[0]
    width_axis = _segment_axis(start, end)
    width = abs(start[width_axis] - end[width_axis])
    if width_axis == axis or not math.isfinite(width):
        raise ValueError("CST face port requires finite edges transverse to the port axis")
    for (a, b), centre in zip(edges, ends):
        if (
            _segment_axis(a, b) != width_axis
            or not math.isclose(abs(a[width_axis] - b[width_axis]), width, rel_tol=1e-12)
            or any(
                not math.isclose((u + v) / 2, c, rel_tol=1e-12, abs_tol=1e-15)
                for u, v, c in zip(a, b, centre)
            )
        ):
            raise ValueError(
                "CST face port requires equal transverse edges centred on SetP1 and SetP2"
            )
    return width_axis, width


def _extrusion(picked, solids, props, number, length):
    """Extrude a planar end face of a CST brick along its outward normal."""
    if not picked or _scalar(props, "mode").lower() != "picks":
        raise ValueError("Extrude needs a single picked face")
    name, face = picked
    if face not in ("1", "2"):
        raise ValueError("Only top and bottom brick picks are supported")
    _disabled(props, "usepicksforheight", "deletebasefacesolid")
    if any(number(_scalar(props, k, "0")) for k in ("twist", "taper")):
        raise ValueError("Twisted or tapered extrusions are unsupported")
    height = length * number(_scalar(props, "height"))
    if height <= 0:
        raise ValueError("Expected a positive extrusion height")
    box = solids[name]
    if box.kind != "brick":
        raise ValueError("Only brick faces support extrusion")
    z = box.hi[2] if face == "1" else box.lo[2] - height
    return (*box.lo[:2], z), (*box.hi[:2], z + height)


def _apply(project, history, length, frequency):
    def number(expression):
        return evaluate(expression, project.parameters)

    def ranges(props):
        values = [_arguments(props[axis + "range"]) for axis in AXES]
        if any(len(pair) != 2 for pair in values):
            raise ValueError("Expected two coordinates per range")
        return tuple(zip(*(sorted(length * number(x) for x in pair) for pair in values)))

    picked = None
    point_picked = False
    edges = []
    material_blocks = {}
    for entry in history:
        if entry["type"] != "vba":
            raise ValueError("Unsupported history entry type")
        lines = entry.get("code", [])
        # Antenna Magus temporarily changes the boundaries to place reference
        # points. It restores them at the end and adds no model objects.
        if any("execute macro: CreateMagusBoundaryAnchorPoints" in line for line in lines):
            if any(
                re.match(r"\s*(With |Solid\.|Material\.|Solver\.)", line, re.I) for line in lines
            ):
                raise ValueError("Unexpected model operation in anchor macro")
            continue
        for name, props in _commands(lines):
            if edges and name not in ("pick.addedge", "pick.clearallpicks", "discretefaceport"):
                raise ValueError("Expected a CST face port after Pick.AddEdge")
            if name in _SETTINGS:
                settings = project.settings.setdefault(name, {})
                if "reset" in props:
                    settings.clear()
                settings.update(props)
            elif name == "combineresults":
                if (
                    _scalar(props, "setmonitortype", "frequency").lower() != "frequency"
                    or "run" not in props
                ):
                    raise ValueError("Expected a frequency-domain CombineResults run")
                channels = []
                for kind, port, mode, amp, phase in props.get("channels", []):
                    if kind.lower() != "port":
                        raise ValueError("Only CST port combinations are supported")
                    amplitude = number(amp)
                    if amplitude < 0:
                        raise ValueError(
                            "Use nonnegative array amplitudes and specify phase separately"
                        )
                    if amplitude:
                        channels.append((int(port), int(mode or 1), amplitude, number(phase)))
                if not channels or len({c[:2] for c in channels}) != len(channels):
                    raise ValueError("Expected distinct nonzero CST array drives")
                project.combinations.append(
                    (
                        _scalar(props, "setlabel", f"Array{len(project.combinations) + 1}"),
                        channels,
                    )
                )
            elif name == "farfieldarray":
                if "reset" in props:
                    project.array.clear()
                if "deletelist" in props:
                    project.array.pop("elements", None)
                if "elements" in props:
                    project.array.setdefault("elements", []).extend(props.pop("elements"))
                project.array.update(props)
            elif name == "fdsolver.setmethod":
                if props[0].lower() != "tetrahedral":
                    raise ValueError("Only tetrahedral CST frequency-domain projects are supported")
            elif name == "fdsolver.resetsampleintervals":
                project.sample_intervals.clear()
            elif name == "fdsolver.addsampleinterval":
                if len(props) >= 4 and props[3].lower() == "equidistant":
                    lo, hi, n, kind = props[:4]
                    project.sample_intervals.append(
                        (
                            frequency * number(lo),
                            frequency * number(hi),
                            int(number(n)),
                            kind.lower(),
                        )
                    )
            elif name == "fdsolver.stimulation":
                if props[0].lower() != "list":
                    project.excitations.clear()
                    if props[0].lower() != "all":
                        project.excitations.append(
                            (props[0], props[1] if len(props) > 1 else "all")
                        )
            elif name == "fdsolver.addtoexcitationlist":
                if len(props) != 2:
                    raise ValueError("CST excitation requires a port and mode list")
                project.excitations.append(props)
            elif name in ("fdsolver.reset", "fdsolver.resetexcitationlist"):
                project.excitations.clear()
                if name == "fdsolver.reset":
                    project.sample_intervals.clear()
            elif name == "fdsolver" or name.startswith("fdsolver."):
                continue
            elif name == "planewave":
                if "delete" in props:
                    project.plane_wave = None
                    continue
                if (
                    "store" not in props
                    or _scalar(props, "polarization", "Linear").lower() != "linear"
                ):
                    raise ValueError("CST requires a stored linearly polarized plane wave")
                _disabled(props, "setusermirrorplane")
                project.plane_wave = tuple(
                    tuple(number(v) for v in _args(props.get(key, default)))
                    for key, default in (("normal", "0,0,1"), ("evector", "1,0,0"))
                )
            elif name in ("changesolvertype", "changesolverandmeshtype"):
                project.solver = props[0]
            elif name == "solver.frequencyrange":
                project.band = tuple(frequency * number(x) for x in props)
            elif name in (
                "solver.removeallstopcriteria",
                "solver.addstopcriterion",
                "solver.addstopcriterionwithtargetfrequency",
                "solver.steadystatelimit",
                "solver.numberofpulsewidths",
                "solver.steadystatedurationtype",
            ):
                continue
            elif name == "material":
                if "changecolour" not in props:
                    label = props.get("name")
                    if not label:
                        raise ValueError("Expected a named CST material")
                    folder = props.get("folder")
                    material_blocks[f"{folder}/{label}" if folder else label] = props
            elif name in ("pick.nextpick", "pick.pickendpoint"):
                point_picked = True
            elif name == "pick.addedge":
                if picked or point_picked or len(edges) >= 2 or len(props) != 6:
                    raise ValueError("Expected two Pick.AddEdge selections of six coordinates each")
                xyz = tuple(length * number(value) for value in props)
                edges.append((xyz[:3], xyz[3:]))
            elif name == "pick.pickfacefromid":
                if picked:
                    raise ValueError("Multiple picked faces are unsupported")
                picked = props
            elif name == "pick.clearallpicks":
                picked = None
                point_picked = False
                edges.clear()
            elif name in ("cylinder", "sphere"):
                key = _scalar(props, "component") + ":" + _scalar(props, "name")
                if key in project.solids or "create" not in props:
                    raise ValueError(f"Expected new solid {key}")
                if any(
                    number(_scalar(props, k, "0"))
                    for k in ("segments", "topradius", "bottomradius", "innerradius")
                ):
                    raise ValueError(
                        "Expected a solid, smooth sphere or cylinder without truncation"
                    )
                radius = length * number(
                    _scalar(props, "centerradius" if name == "sphere" else "outerradius")
                )
                if radius <= 0:
                    raise ValueError("CST radius must be positive")
                axis = None
                if name == "sphere":
                    values = _arguments(props.get("center", "0,0,0"))
                    if len(values) != 3:
                        raise ValueError("Expected three sphere centre coordinates")
                    center = [length * number(v) for v in values]
                else:
                    direction = _scalar(props, "axis", "z").lower()
                    axis = AXES.index(direction)
                    center = [length * number(_scalar(props, a + "center", "0")) for a in AXES]
                lower = [v - radius for v in center]
                upper = [v + radius for v in center]
                if axis is not None:
                    lower[axis], upper[axis] = sorted(
                        length * number(x) for x in _arguments(props[direction + "range"])
                    )
                    if lower[axis] == upper[axis]:
                        raise ValueError("Cylinder length must be positive")
                project.solids[key] = Solid(
                    key,
                    _scalar(props, "material", "Vacuum"),
                    tuple(lower),
                    tuple(upper),
                    name,
                    axis,
                    radius,
                )
            elif name in ("brick", "extrude"):
                key = _scalar(props, "component") + ":" + _scalar(props, "name")
                if key in project.solids or "create" not in props:
                    raise ValueError(f"Expected new solid {key}")
                if name == "brick":
                    lo, hi = ranges(props)
                    if any(a == b for a, b in zip(lo, hi)):
                        raise ValueError(f"Zero-thickness CST brick {key} needs a sheet model")
                else:
                    lo, hi = _extrusion(picked, project.solids, props, number, length)
                    picked = None
                project.solids[key] = Solid(key, _scalar(props, "material"), lo, hi)
            elif name == "solid.changematerial":
                key, material = props
                project.solids[key] = replace(project.solids[key], material=material)
            elif name == "solid.rename":
                old, new = props
                key = old.split(":")[0] + ":" + new
                if old not in project.solids or key in project.solids:
                    raise ValueError(f"Cannot rename solid {old} to {key}")
                project.solids = {
                    key if k == old else k: replace(v, name=key) if k == old else v
                    for k, v in project.solids.items()
                }
            elif name in ("discreteport", "discretefaceport", "lumpedelement"):
                _disabled(props, "localcoordinates")
                is_face = name == "discretefaceport"
                if (
                    "create" not in props
                    or number(_scalar(props, "radius", "0"))
                    or number(_scalar(props, "setradius", "0"))
                ):
                    raise ValueError("Expected a new zero-radius CST terminal")
                ends = []
                for key in ("setp1", "setp2"):
                    values = _args(props.get(key, ""))
                    if is_face:
                        if len(values) != 4 or values[0].lower() not in ("true", "1"):
                            raise ValueError("Expected picked SetP1 and SetP2 for a CST face port")
                    elif len(values) != 4 or values[0].lower() not in ("false", "0"):
                        raise ValueError("Use explicit coordinates for CST terminals")
                    ends.append(tuple(length * number(v) for v in values[1:]))
                axis = _segment_axis(*ends)
                if is_face:
                    width_axis, width = _face_dimensions(props, edges, ends, axis)
                    edges.clear()
                invert = _scalar(props, "invertdirection", "false").lower()
                if invert in ("true", "1"):
                    ends.reverse()
                elif invert not in ("false", "0"):
                    raise ValueError("Invalid CST InvertDirection flag")
                if name != "lumpedelement":
                    kind = _scalar(props, "type", "SParameter").lower()
                    if is_face and kind != "sparameter":
                        raise ValueError("Expected an S-parameter CST face port")
                    if kind not in ("sparameter", "voltage"):
                        raise ValueError("Expected a discrete S-parameter or voltage port")
                    voltage = number(_scalar(props, "voltage", "1")) if kind == "voltage" else None
                    if voltage == 0:
                        raise ValueError("An ideal voltage drive requires a nonzero amplitude")
                    index = int(_scalar(props, "portnumber"))
                    resistance = number(_scalar(props, "impedance", "50"))
                    if index < 1 or index in project.discrete or resistance <= 0:
                        raise ValueError("Invalid discrete port number or impedance")
                    if is_face:
                        project.discrete[index] = Terminal(
                            *ends, resistance, face_axis=width_axis, face_width=width
                        )
                    else:
                        project.discrete[index] = Terminal(*ends, resistance, voltage=voltage)
                else:
                    kind = _scalar(props, "settype", "rlcparallel").lower()
                    if kind not in ("rlcparallel", "rlcserial"):
                        raise ValueError(f"Unsupported lumped element {kind}")
                    values = [number(_scalar(props, "set" + a, "0")) for a in "rlc"]
                    project.loads.append(Terminal(*ends, *values, series=kind == "rlcserial"))
            elif name == "port":
                _disabled(
                    props,
                    "adjustpolarization",
                    "portonbound",
                    "clippickedporttobound",
                    "singleended",
                )
                if (
                    _scalar(props, "coordinates").lower() != "free"
                    or number(_scalar(props, "referenceplanedistance", "0"))
                    or any(
                        number(x) for a in AXES for x in _arguments(props.get(a + "rangeadd", "0"))
                    )
                ):
                    raise ValueError("Expected a free-coordinate port without offsets")
                face = _scalar(props, "orientation").lower()
                lo, hi = ranges(props)
                if face not in FACES or [a for a, b, c in zip(AXES, lo, hi) if b == c] != [face[0]]:
                    raise ValueError("Port orientation must match the planar aperture")
                index = int(_scalar(props, "portnumber"))
                modes = int(_scalar(props, "numberofmodes"))
                if index < 1 or modes < 1:
                    raise ValueError("Expected positive port number and mode count")
                project.ports[index] = Port(index, modes, face, lo, hi)
            elif name == "monitor":
                _disabled(props, "usesubvolume")
                kind = _scalar(props, "fieldtype").lower()
                if _scalar(props, "domain").lower() != "frequency" or kind not in (
                    "farfield",
                    "efield",
                    "hfield",
                ):
                    raise ValueError(f"Unsupported CST monitor {kind}")
                hz = number(_scalar(props, "frequency")) * frequency
                project.monitors[_scalar(props, "name")] = kind, hz
            elif name in ("solid.add", "solid.subtract", "solid.intersect", "solid.insert"):
                raise ValueError(
                    f"Unsupported CST command {name}. Export the finished solids as a STEP "
                    "assembly and map the parts with gprMax STEPGeometry in Python."
                )
            elif name != "wcs":
                raise ValueError(f"Unsupported CST command {name}")
    if edges:
        raise ValueError("Unused Pick.AddEdge selections at end of CST history")
    return material_blocks


def parse_project(parameters, history):
    """Resolve final project state, preserving ordering and late overrides."""
    general = history["general"]
    length = _LENGTH[general["length"].lower()]
    band = general["frequency"]
    unit = _FREQUENCY[band["unit"].lower()]
    project = Project(
        parameters,
        (float(band["minimum"]) * unit, float(band["maximum"]) * unit),
        version=str(general.get("version", "")),
        length_scale=length,
        frequency_scale=unit,
    )
    material_blocks = _apply(project, history["history"], length, unit)
    if project.solver != "HF Frequency Domain":
        raise ValueError(f"Expected a CST HF Frequency Domain project, found {project.solver!r}")
    if project.plane_wave and (project.ports or project.discrete):
        raise ValueError("Use separate plane-wave and port projects")
    if project.voltage_port and len(project.discrete) != 1:
        raise ValueError("Use one ideal voltage port per project")
    if project.ports and project.discrete:
        raise ValueError("Mixed discrete and modal port S-matrices require a shared power basis")
    boundary = project.settings["boundary"]
    project.boundaries = {face: _scalar(boundary, face).lower() for face in FACES}
    project.symmetry = {a: _scalar(boundary, a + "symmetry", "none").lower() for a in AXES}
    low, high = project.band
    if not 0 < low < high:
        raise ValueError("DGTD modal bands need 0 < fmin < fmax")
    for name, block in material_blocks.items():
        try:
            project.materials[name] = materials.resolve(block, project, _FREQUENCY)
        except (KeyError, ValueError, ArithmeticError) as exc:
            raise ValueError(f"CST material {name!r}: {exc}") from exc
    # Contact placement also needs to recognise named PEC materials.
    for key, solid in project.solids.items():
        if project.materials.get(solid.material, {}).get("boundary") == "pec":
            project.solids[key] = replace(solid, material="PEC")
    solver = project.settings.get("solver", {})
    factor = evaluate(_scalar(solver, "setmodefreqfactor", "0.5"), parameters)
    if not 0 <= factor <= 1:
        raise ValueError("CST mode frequency factor must be between zero and one")
    project.mode_frequency = low + factor * (high - low)
    return project


def read_project(path):
    """Read a saved CST HF Frequency Domain project into SI model data."""
    return parse_project(*read_history(path))
