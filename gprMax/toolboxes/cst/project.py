"""Interpret the supported declarative subset of CST Microwave Studio history."""

import csv
import math
import re
from dataclasses import dataclass, field, replace

from . import materials
from .archive import LENGTH_UNITS, evaluate, read_history
from .geometry import GeometryHistory, Solid as Solid
from .history import statements
from .history_values import arguments, split_fields
from .methods import BLOCKS, NAMESPACES, TRANSFORM_ACTIONS, WIRE_COMMANDS
from .terminals import Terminal

AXES = "xyz"
FACES = tuple(axis + side for side in ("min", "max") for axis in AXES)
_FREQUENCY = {"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "thz": 1e12, "phz": 1e15}
_SETTINGS = {"units", "background", "boundary", "solver"}
_OBJECTS = {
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
    "layer",
    "meshadaption3d",
    "discretizer",
    "iesolver",
    "farfieldplot",
}
# Other CST solvers often add their own With blocks to otherwise portable
# model histories. Keep the solver path strict and never skip unknown CAD.
_OTHER_SOLVERS = {
    "parametersweep",
    "solverparameter",
    "optimizer",
    "floquetport",
    "dimension",
    "tdsolver",
    "eigensolver",
    "eigenmodesolver",
    "asymptoticsolver",
    "mssolver",
    "essolver",
    "lftdsolver",
    "lffssolver",
    "lffsolver",
    "thermalsolver",
    "mechanicalsolver",
    "picsolver",
    "trackingsolver",
    "particlesolver",
    "multilayersolver",
}
# Operations which may be replaced by an explicitly supplied final STEP
# model. Unrecognised solver declarations still fail during simulation import.
_CAD_IMPORTS = {
    "step",
    "sat",
    "iges",
    "stl",
    "dxf",
    "dwg",
    "catia",
    "parasolid",
    "import",
    "bending",
    "bend",
    "align",
    "pull",
    "blend",
    "blendcurve",
    "chamfercurve",
    "trimcurve",
    "projectcurve",
    "analyticalface",
    "spiral",
    "helix",
    "localmodification",
}
_STEP_SETTINGS = {
    "pick.addedge",
    "pick.clearallpicks",
    "solid.setuseforsimulation",
    "solid.setsolidlocalmeshproperties",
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
    operations: dict = field(default_factory=dict)
    wires: dict = field(default_factory=dict)
    construction_faces: dict = field(default_factory=dict)
    anchor_points: dict = field(default_factory=dict)
    priority_scheme: str = "DefaultHF"
    overlaps: list = field(default_factory=list)
    material_order: list = field(default_factory=list)
    solid_order: list = field(default_factory=list)
    material_types: dict = field(default_factory=dict)
    material_issues: dict = field(default_factory=dict)
    geometry_source: str = "history"
    saved_body_check: dict = field(default_factory=dict)

    def ordered_solids(self):
        """Yield low priority first. A hybrid has one volume and one sheet entry."""
        if set(self.solid_order) != {s.name for s in self.solids.values() if s.active}:
            for solid in self.solids.values():
                if solid.active:
                    yield from solid.parts()
            return
        hybrids = {}
        for name in self.solid_order:
            solid = self.solids[name]
            if solid.hybrid:
                # Volume groups always precede sheet groups.
                if name not in hybrids:
                    hybrids[name] = solid.parts()
                solid = next(hybrids[name])
            yield solid

    def material_at(self, point):
        """Return the owning material at one global point in metres."""
        from .priority import material_at

        return material_at(self, point)

    def owners_at(self, points):
        """Return one qualified solid name per xyz point in metres, or None in the background."""
        from .priority import owners_at

        return owners_at(self, points)

    def materials_at(self, points):
        """Return material names for a batch of global xyz points in metres, including background."""
        from .priority import materials_for

        return materials_for(self, self.owners_at(points))

    def resolved_solids(self):
        """Produce disjoint CAD regions, retaining the raw post-history solids."""
        from .priority import regions

        return regions(self)

    def as_assembly(self):
        """Return active CAD bodies in metres, with CST overlaps resolved.

        The material IDs are CST names. Use Assembly.assigned to map them
        to the material definitions of a new simulation.
        """
        from gprMax.cad import Assembly

        assembly = Assembly()
        for name, solid in self.resolved_solids().items():
            assembly.add(solid.cad().assigned(material_id=solid.material), name=name)
        return assembly

    def voxelize(self, resolution, **kwargs):
        """Sample the resolved CAD assembly without starting a simulation."""
        return self.as_assembly().voxelize(resolution, **kwargs)

    def write_step(self, path, *, resolved=False):
        """Write a named STEP model and its material map to two unused paths."""
        from .step import write_step

        return write_step(self, path, resolved=resolved)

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


def source_channels(project, selections=None):
    """Expand CST frequency-domain port selections, preserving their order."""
    channels = []
    if selections is None:
        selections = project.excitations or [("all", "all")]
    for port, modes in selections:
        if port.lower() in ("plane wave", "planewave"):
            if project.plane_wave is None:
                raise ValueError("CST plane-wave excitation has no PlaneWave definition")
            continue
        available = project.ports or project.discrete
        if port.lower() == "all":
            ports = sorted(available)
        elif port.isdigit():
            ports = [int(port)]
        else:
            raise ValueError(f"Unknown CST excitation {port!r}")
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


def excitation_plan(project):
    """Return one sweep or individually labelled coherent drive cases."""
    if project.plane_wave is not None:
        return [dict(kind="plane_wave")]
    # CombineResults also stores *available* excitations. Only the selected
    # labels should take part in the current frequency-domain experiment.
    definitions = {label.casefold(): (label, rows) for label, rows in project.combinations}
    selected = []
    isolated = []
    for port, mode in project.excitations or [("all", "all")]:
        label = mode if port.lower() == "simultaneous" else port
        if port.lower() != "all" and not port.isdigit() and label.casefold() in definitions:
            if label.casefold() not in selected:
                selected.append(label.casefold())
        elif port.lower() == "simultaneous":
            raise ValueError(f"Unknown CST simultaneous excitation {label!r}")
        else:
            isolated.append((port, mode))
    cases = []
    if isolated:
        channels = source_channels(project, isolated)
        if not channels:
            raise ValueError("No CST source channels selected")
        cases.append(dict(kind="independent", channels=channels))
    for key in selected:
        label, rows = definitions[key]
        for port, mode, _, _ in rows:
            source_channels(project, [(str(port), str(mode))])
        cases.append(dict(kind="combination", label=label, drives=rows))
    if not cases:
        raise ValueError("No CST source channels selected")
    return cases


def _args(text):
    text = re.sub(r'"\s+,', '",', arguments(text))
    if "(" not in text:
        return _arguments(text)
    return tuple(_arguments(arg)[0] if arg.startswith('"') else arg for arg in split_fields(text))


def _action(name, method):
    if name == "step":
        return method == "read"
    if name == "projection":
        return method == "project"
    if name == "bending":
        return method in ("flexbend", "bend", "wrap")
    if name == "trimcurves":
        return method == "trim"
    if name == "transform":
        return method in TRANSFORM_ACTIONS
    if name == "align":
        return method == "align"
    return method in ("create", "createnew") or (name == "wire" and method in ("add", "converttosolidshape"))


def _geometry_call(name, properties, method, args):
    if name == "wire" and method in WIRE_COMMANDS or name == "face" and method in ("delete", "rename"):
        if properties == [("reset", ())]:
            properties.clear()
        yield f"{name}.{method}", _args(args)
        return
    if method == "reset":
        properties.clear()
    properties.append((method, _args(args)))
    if _action(name, method):
        yield name, properties.copy()


def _finish(name, properties):
    # LocalModification methods act directly on the selection. Most other
    # objects require a final action, even in the direct Brick.Create syntax.
    if properties and not _action(name, properties[-1][0]):
        yield name, properties


def _commands(lines, *, final_step=False, geometry_only=False):
    """Group With blocks and direct commands. Never interpret procedural VBA."""
    stack = []
    direct = {}
    material = {}
    ignored = _IGNORE | _OTHER_SOLVERS if geometry_only else _IGNORE
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("'"):
            continue
        lower = line.lower()
        if lower.startswith("with "):
            name = lower.split()[1]
            if final_step and (
                name in (BLOCKS | NAMESPACES | _CAD_IMPORTS) - {"pick", "solid", "wire", "transform"}
                or stack
                and stack[-1][0] == "cadimport"
            ):
                stack.append(("cadimport", {}))
                continue
            if stack and (name == "discretefaceport" or stack[0][0] == "discretefaceport"):
                raise ValueError("Nested CST face port blocks are unsupported")
            if not stack and name not in _SETTINGS | _OBJECTS | ignored | BLOCKS | NAMESPACES | {"meshsettings"}:
                raise ValueError(f"Unsupported CST block {name}")
            if stack and stack[0][0] in BLOCKS | NAMESPACES:
                raise ValueError(f"Nested CST geometry block {name}")
            stack.append((name, [] if name in BLOCKS else {}))
        elif lower == "end with":
            if not stack:
                raise ValueError("Unmatched CST End With")
            name, properties = stack.pop()
            if name == "material" and not properties:
                continue
            if not stack and name not in ignored | NAMESPACES | {"meshsettings", "cadimport"}:
                if name in BLOCKS:
                    yield from _finish(name, properties)
                else:
                    yield name, properties
        elif stack:
            name, properties = stack[-1]
            if stack[0][0] in ignored or name == "cadimport":
                continue
            match = re.fullmatch(r"(\.\w+)\s*(.*)", line)
            if not match:
                raise ValueError(f"Unsupported CST statement {line}")
            key, args = match.groups()
            key = key[1:].lower()
            if len(stack) == 1 and name in NAMESPACES:
                if not final_step or f"{name}.{key}" in _STEP_SETTINGS:
                    yield f"{name}.{key}", _args(args)
                continue
            if name == "meshsettings":
                if key == "set" and args.lower().startswith('"prioritizationscheme"'):
                    yield "meshsettings.set", _args(args)
                continue
            if name in BLOCKS:
                yield from _geometry_call(name, properties, key, args)
                continue
            if name == "material":
                # Material tables can have tab-separated quoted fields and
                # spaces before commas. Keep quoted decimal commas intact.
                args = re.sub(r'"\s+,', '",', args.replace("\t", " "))
                materials.record(properties, key, _args(args))
                if key == "create":
                    yield name, properties
                    stack[-1] = (name, {})
                continue
            if name == "background" and key in ("reset", "resetbackground"):
                # Drop earlier assignments in this block as well as saved
                # settings from preceding history entries.
                properties.clear()
                key = "reset"
            if name == "discretefaceport" and not geometry_only:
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
            if name == "solver" and key in (
                "resetexcitationmodes",
                "activateexcitation",
                "addtoexcitationlist",
            ):
                yield f"solver.{key}", _args(args)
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
            properties[key] = arguments(args)
        else:
            command = re.match(r"([\w.]+)\s*(.*)", line)
            if not command:
                raise ValueError(f"Unsupported CST statement {line}")
            key, args = command.groups()
            key = key.lower()
            namespace, _, method = key.partition(".")
            if geometry_only and key in (
                "monitor.delete", "usedistributedcomputingforparameters", "setparameterdescription",
                "solid.setsolidmeshproperties", "port.delete", "discreteport.delete",
                "maxnumberofdistributedcomputingparameters", "usedistributedcomputingmemorysetting",
                "mindistributedcomputingmemorylimit", "usedistributedcomputingshareddirectory",
                "onlyconsider0d1dresultsfordc", "port.rename", "lumpedelement.rename",
            ):
                continue
            if namespace in ignored and method:
                continue
            if (
                final_step
                and namespace not in ("wire", "transform")
                and namespace in BLOCKS | NAMESPACES | _CAD_IMPORTS
            ):
                if key not in _STEP_SETTINGS:
                    continue
            if namespace in BLOCKS and method:
                yield from _geometry_call(namespace, direct.setdefault(namespace, []), method, args)
                continue
            if namespace in ("background", "boundary", "units") and method:
                if namespace == "background" and method == "resetbackground":
                    method = "reset"
                yield namespace, {method: arguments(args)}
                continue
            if key in ("material.rename", "material.delete", "material.deletefolder"):
                yield key, _args(args)
                continue
            if namespace == "material" and method and method != "setunitinmaterial":
                materials.record(material, method, _args(args))
                if method in ("create", "changebackgroundmaterial"):
                    yield namespace, material
                    material = {}
                continue
            if key in ("solid.setmeshstepwidthtet", "resulttree.enabletreeupdate") or key.startswith(
                (
                    "mesh.",
                    "meshadaption3d.",
                    "plot.",
                    "group.",
                    "postprocess1d.",
                    "material.setunitinmaterial",
                    "component.new",
                    "solid.setmeshproperties",
                    "solid.setautomesh",
                    "discretizer.",
                    "meshsettings.setmeshtype",
                    "thermalsolver.ambienttemperature",
                )
            ):
                continue
            yield key, _args(args)
    if stack:
        raise ValueError("Unclosed CST history block")
    for name, properties in direct.items():
        yield from _finish(name, properties)
    if material:
        yield "material", material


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
            or any(not math.isclose((u + v) / 2, c, rel_tol=1e-12, abs_tol=1e-15) for u, v, c in zip(a, b, centre))
        ):
            raise ValueError("CST face port requires equal transverse edges centred on SetP1 and SetP2")
    return width_axis, width


def _terminal_picks(history):
    """Skip standalone selections discarded by geometry-only replay."""
    pending = []
    for index, entry in enumerate(history, 1):
        lines = [s.strip().lower() for s in entry.get("code", []) if s.strip() and not s.lstrip().startswith("'")]
        if not lines:
            continue
        if lines == ["pick.meanlasttwopoints"] or all(re.fullmatch(r'pick\.(?:pick\w+|addedge)\s+(?:"[^"]*"|[^":])+', s) for s in lines):
            pending.append(index)
            continue
        if lines[0].startswith("port.delete ") or lines[0] in (
            "with port", "with discreteport", "with discretefaceport", "with lumpedelement",
            "pick.clearallpicks",
        ):
            yield from pending
        elif all(s.startswith("boundary.") for s in lines) or (
            lines[0] == "with boundary" and lines[-1] == "end with"
            and all(s.startswith(".") for s in lines[1:-1])
        ):
            continue
        pending.clear()
    # Unconsumed selections at the end do not create or modify any bodies.
    yield from pending


def _sheet_cuts(history):
    """Group consecutive literal cuts after the last topology selection."""
    cuts = {}
    pattern = re.compile(r'\s*Solid\.Subtract\s+"([^"]+)"\s*,\s*"([^"]+)"\s*', re.I)
    target = None
    tools = []
    for index in range(len(history), 0, -1):
        entry = history[index - 1]
        lines = entry.get("code", [])
        match = pattern.fullmatch(lines[0]) if entry["type"] == "vba" and len(lines) == 1 else None
        if not match or match[1] != target:
            if len(tools) >= 32:
                cuts[index + 1] = target, tools[::-1]
            target, tools = None, []
        if match:
            target = match[1]
            tools.append(match[2])
        elif any("pick." in line.lower() for line in lines):
            break
    return cuts


def _replay(model, history, geometry_only, *, final_activity=False, saved_picks=None):
    """Replay all shape edits before consuming the next solver declaration."""
    project = model.project
    terminal_picks = set(_terminal_picks(history)) if geometry_only else set()
    cuts = _sheet_cuts(history) if project.geometry_source != "step" else {}
    consumed = 0
    disabled = 0
    for index, entry in enumerate(history, 1):
        # Old Model.mod histories fold disabled blocks into the preceding
        # entry as double-commented captions. Model.bwc counts those blocks.
        model.references = saved_picks.get(index + disabled, {}) if saved_picks else {}
        if saved_picks:
            disabled += sum(line.startswith("''@ ") for line in entry.get("code", []))
        name = "statement"
        if entry["type"] != "vba":
            raise ValueError(f"Unsupported CST history entry type at step {index}")
        if index <= consumed or index in terminal_picks:
            continue
        lines = entry.get("code", [])
        if any("execute macro: CreateMagusBoundaryAnchorPoints" in line for line in lines):
            if any(re.match(r"\s*(With |Solid\.|Material\.|Solver\.)", line, re.I) for line in lines):
                raise ValueError("Unexpected model operation in anchor macro")
            continue
        try:
            if index in cuts and not model.port_edges:
                target, tools = cuts[index]
                keys = {target, *tools}
                if len(keys) == len(tools) + 1 and all(
                    k in project.solids and project.solids[k].dimension == 2 for k in keys
                ):
                    name = "solid.subtract"
                    model.cad.cut_sheet(target, tools)
                    project.operations[name] = project.operations.get(name, 0) + len(tools)
                    consumed = index + len(tools) - 1
                    continue
            commands = statements(lines, project.parameters, project.length_scale, project.frequency_scale)
            for name, props in _commands(
                commands, final_step=project.geometry_source == "step", geometry_only=geometry_only
            ):
                if final_activity and name in ("solid.setuseforsimulation", "solid.setsolidlocalmeshproperties"):
                    continue
                if project.geometry_source == "step" and geometry_only and name.startswith("pick."):
                    continue
                if geometry_only and name == "transform":
                    target = next((args[0].lower() for method, args in props if method == "transform" and args), "")
                    if target == "lumpedelement":
                        model.clear()
                        continue
                    if target == "mixed":
                        props = [
                            (method, args) for method, args in props
                            if not (method in ("name", "addname") and args and args[0].lower().startswith("lumpeditem$"))
                        ]
                        if not any(method in ("name", "addname") for method, _ in props):
                            continue
                if project.geometry_source == "step" and name == "transform":
                    # STEP.WriteAll omits separate wires. Follow their names
                    # through copies and conversions, ignoring completed CAD.
                    if not any(
                        method in ("translatewire", "rotatewire", "mirrorwire", "scalewire")
                        or method == "transform"
                        and args
                        and args[0].lower() == "wire"
                        or method in ("name", "addname")
                        and args
                        and args[0].lower().startswith(("wire$", "wireitem$"))
                        for method, args in props
                    ):
                        continue
                if model.port_edges and name not in ("discretefaceport", "pick.addedge", "pick.clearallpicks"):
                    # A recorded AddEdge may also define an explicit axis for
                    # modelling. Keep ordinary topology picks out of face ports.
                    if name.startswith("wcs.alignwcswithselected") or name in (
                        "rotate",
                        "transform",
                        "align",
                        "pick.moveedge",
                        "pick.deleteedge",
                        "pick.meanedge",
                        "pick.pickfacefromid",
                        "pick.pickfacefrompoint",
                        "pick.moveedgeinplane",
                    ):
                        model.use_explicit_edges()
                    else:
                        raise ValueError("Expected a CST face port or edge operation after Pick.AddEdge")
                if name == "meshsettings.set":
                    if props[0].lower() == "prioritizationscheme":
                        project.priority_scheme = props[1]
                    continue
                if model.apply(name, props):
                    continue
                if geometry_only:
                    if name in ("port", "discreteport", "discretefaceport", "lumpedelement"):
                        model.clear()
                        continue
                    if name in ("monitor", "planewave", "combineresults", "farfieldarray", "fdsolver") or (
                        name.startswith(("fdsolver.", "solver.")) and name != "solver.frequencyrange"
                    ):
                        continue
                yield name, props
        except (ArithmeticError, KeyError, IndexError, ValueError, RuntimeError, csv.Error) as exc:
            caption = entry.get("caption", "")
            raise ValueError(f"CST history step {index} {caption!r}, {name}: {exc}") from exc


def _apply(
    project,
    history,
    length,
    frequency,
    *,
    geometry_only=False,
    final_activity=False,
    saved_picks=None,
    saved_bodies=None,
    step_files=None,
):
    def number(expression):
        return evaluate(expression, project.parameters)

    def ranges(props):
        values = [_arguments(props[axis + "range"]) for axis in AXES]
        if any(len(pair) != 2 for pair in values):
            raise ValueError("Expected two coordinates per range")
        return tuple(zip(*(sorted(length * number(x) for x in pair) for pair in values)))

    model = GeometryHistory(project, saved_bodies, step_files)
    edges = model.port_edges
    stimulation = None
    active = {}
    material_blocks = {}
    for name, props in _replay(model, history, geometry_only, final_activity=final_activity, saved_picks=saved_picks):
        if name in _SETTINGS:
            settings = project.settings.setdefault(name, {})
            if "reset" in props:
                settings.clear()
            settings.update(props)
        elif name == "combineresults":
            if (
                _scalar(props, "setmonitortype", "frequency").lower() != "frequency"
                or not ("run" in props or "addtoexcitationlist" in props)
                or _scalar(props, "setoffsettype", "phase").lower() != "phase"
            ):
                raise ValueError("Expected a frequency-domain CombineResults definition with phase offsets")
            channels = []
            for kind, port, mode, amp, phase in props.get("channels", []):
                if kind.lower() != "port":
                    raise ValueError("Only CST port combinations are supported")
                amplitude = number(amp)
                if amplitude < 0:
                    raise ValueError("Use nonnegative array amplitudes and specify phase separately")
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
        elif name == "solver.resetexcitationmodes":
            active.clear()
        elif name in ("solver.activateexcitation", "solver.addtoexcitationlist"):
            if len(props) != (4 if name == "solver.activateexcitation" else 3):
                raise ValueError("Expected CST excitation type, label and mode")
            kind, label, mode = props[:3]
            key = (kind.lower(), label, mode)
            if len(props) == 4 and props[3].lower() in ("false", "0"):
                active.pop(key, None)
            else:
                if kind.lower() == "simultaneous":
                    active[key] = (kind, label)
                elif kind.lower() == "portmode":
                    active[key] = (label, mode)
                else:
                    active[key] = (kind, mode)
        elif name == "fdsolver.stimulation":
            if not 1 <= len(props) <= 2 or not props[0]:
                raise ValueError("Expected a CST stimulation port and mode")
            stimulation = (props[0], props[1] if len(props) == 2 and props[1] else "all")
        elif name == "fdsolver.addtoexcitationlist":
            if len(props) != 2:
                raise ValueError("CST excitation requires a port and mode list")
            project.excitations.append(props)
        elif name in ("fdsolver.reset", "fdsolver.resetexcitationlist"):
            project.excitations.clear()
            if name == "fdsolver.reset":
                stimulation = None
                project.sample_intervals.clear()
        elif name == "fdsolver" or name.startswith("fdsolver."):
            continue
        elif name == "planewave":
            if "delete" in props:
                project.plane_wave = None
                continue
            if "store" not in props or _scalar(props, "polarization", "Linear").lower() != "linear":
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
        elif name == "material.deletefolder":
            (folder,) = props
            prefix = folder + "/"
            if any(s.material.startswith(prefix) for s in project.solids.values()):
                raise ValueError(f"Cannot delete CST material folder {folder!r} while in use")
            for label in list(material_blocks):
                if label.startswith(prefix):
                    del material_blocks[label]
        elif name == "material.delete":
            (label,) = props
            if any(s.material == label for s in project.solids.values()):
                raise ValueError(f"Cannot delete CST material {label!r} while in use")
            material_blocks.pop(label, None)
        elif name == "material.rename":
            old, new = props
            if old not in material_blocks or new in material_blocks:
                raise ValueError(f"Cannot rename CST material {old!r} to {new!r}")
            folder, _, label = new.rpartition("/")
            material_blocks[new] = dict(material_blocks.pop(old), name=label, folder=folder)
            for key, solid in project.solids.items():
                if solid.material == old:
                    project.solids[key] = replace(solid, material=new)
        elif name == "material":
            hf = {**props.get("all", {}), **props.get("hf", {})}
            if "changebackgroundmaterial" in hf:
                background = project.settings.setdefault("background", {})
                background.update(
                    {k: v for k, v in hf.items() if k in ("type", "epsilon", "mu", "mue", "sigma", "kappa")}
                )
            elif "changecolour" not in props:
                label = props.get("name")
                if not label:
                    raise ValueError("Expected a named CST material")
                folder = props.get("folder")
                material_blocks[f"{folder}/{label}" if folder else label] = props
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
                    project.discrete[index] = Terminal(*ends, resistance, face_axis=width_axis, face_width=width)
                else:
                    project.discrete[index] = Terminal(*ends, resistance, voltage=voltage)
            else:
                kind = _scalar(props, "settype", "rlcparallel").lower()
                if kind not in ("rlcparallel", "rlcserial"):
                    raise ValueError(f"Unsupported lumped element {kind}")
                values = [number(_scalar(props, "set" + a, "0")) for a in "rlc"]
                project.loads.append(Terminal(*ends, *values, series=kind == "rlcserial"))
        elif name == "port":
            model.clear()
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
                or any(number(x) for a in AXES for x in _arguments(props.get(a + "rangeadd", "0")))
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
        else:
            raise ValueError(f"Unsupported CST command {name}")
    if edges:
        raise ValueError("Unused Pick.AddEdge selections at end of CST history")
    model.finish()
    if geometry_only:
        return material_blocks
    # Stimulation and the editable list are separate CST settings. A reset of
    # the list often follows an explicit single-channel stimulation.
    if stimulation is not None:
        if stimulation[0].lower() != "list":
            project.excitations = [stimulation]
        elif not project.excitations:
            raise ValueError("CST selected an empty excitation list")
    elif not project.excitations:
        solver = project.settings.get("solver", {})
        if _scalar(solver, "stimulationport").lower() == "selected":
            project.excitations = list(active.values())
            if not project.excitations:
                raise ValueError("CST selected an empty excitation list")
    return material_blocks


def parse_project(
    parameters, history, *, geometry_only=False, step=None, step_materials=None, saved_picks=None, saved_bodies=None, step_files=None
):
    """Resolve final project state, preserving ordering and late overrides."""
    general = history["general"]
    try:
        length = LENGTH_UNITS[general["length"].lower()]
        band = general.get("frequency", {}) if geometry_only else general["frequency"]
        unit = _FREQUENCY[band.get("unit", "Hz").lower() if geometry_only else band["unit"].lower()]
        frequencies = tuple(
            float(band.get(key, 0) if geometry_only else band[key]) * unit for key in ("minimum", "maximum")
        )
    except KeyError as exc:
        raise ValueError(f"Missing or unsupported CST unit or frequency field {exc}") from exc
    project = Project(
        dict(parameters),
        frequencies,
        version=str(general.get("version", "")),
        length_scale=length,
        frequency_scale=unit,
    )
    final_activity = False
    if step is not None or step_materials is not None:
        if step is None or step_materials is None:
            raise ValueError("A final STEP export needs both step and step_materials")
        from .step import read_step_selection

        project.solids, final_activity = read_step_selection(step, step_materials)
        project.geometry_source = "step"
    material_blocks = _apply(
        project,
        history["history"],
        length,
        unit,
        geometry_only=geometry_only,
        final_activity=final_activity,
        saved_picks=saved_picks,
        saved_bodies=saved_bodies if step is None else None,
        step_files=step_files,
    )
    if step is not None and project.wires:
        # CST's STEP.WriteAll omits separate wires, including solid wire
        # models. Rebuild only surviving wires absent from the supplied
        # bodies. Explicitly converted wires are ordinary STEP solids.
        missing = [name for name, wire in project.wires.items() if wire.get("solid_name") not in project.solids]
        if missing:
            try:
                source = parse_project(
                    parameters, history, geometry_only=True, saved_picks=saved_picks, saved_bodies=saved_bodies, step_files=step_files
                )
            except ValueError as exc:
                raise ValueError(
                    f"CST STEP excludes wires {missing}. Could not rebuild them from history. "
                    "Convert the solid wires to named shapes in CST before exporting."
                ) from exc
            for name in missing:
                wire = source.wires[name]
                project.wires[name] = wire
                if wire["solid"]:
                    key = wire["solid_name"]
                    project.solids[key] = source.solids[key]
    if step_files:
        from .step import check_embedded_materials

        check_embedded_materials(project, geometry_only)
    if geometry_only:
        from .priority import resolve

        for name, block in material_blocks.items():
            try:
                project.materials[name] = materials.resolve(block, project, _FREQUENCY)
            except (KeyError, ValueError, ArithmeticError) as exc:
                project.material_issues[name] = str(exc)
        resolve(project, material_blocks)
        return project
    check = project.saved_body_check
    if check.get("extra") or check.get("missing"):
        raise ValueError(
            f"CST saved body list differs from history replay. Missing {check['missing']}, extra {check['extra']}. "
            "Check the geometry or supply the final STEP export."
        )
    if any(not wire["solid"] and wire.get("active", True) for wire in project.wires.values()):
        raise ValueError("CST thin-wire models need a solid wire for DGTD. Use read_geometry to inspect the wires.")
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
    from .priority import resolve

    resolve(project, material_blocks, for_solver=True)
    solver = project.settings.get("solver", {})
    factor = evaluate(_scalar(solver, "setmodefreqfactor", "0.5"), parameters)
    if not 0 <= factor <= 1:
        raise ValueError("CST mode frequency factor must be between zero and one")
    project.mode_frequency = low + factor * (high - low)
    return project


def _read(path, step, step_materials, geometry_only):
    picks, boxes, step_files = {}, {}, {}
    return parse_project(
        *read_history(path, picks=picks, saved_bodies=boxes, step_files=step_files),
        step_files=step_files,
        geometry_only=geometry_only,
        step=step,
        step_materials=step_materials,
        saved_picks=picks,
        saved_bodies=boxes,
    )


def read_project(path, *, step=None, step_materials=None):
    """Read a saved CST HF project in SI, optionally using a final STEP and material map."""
    return _read(path, step, step_materials, False)


def read_geometry(path, *, step=None, step_materials=None):
    """Read geometry without requiring supported solver, material laws, boundaries or ports."""
    return _read(path, step, step_materials, True)
