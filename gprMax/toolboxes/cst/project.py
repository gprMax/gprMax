"""Interpret the supported declarative subset of CST Microwave Studio history."""

import csv
import re
from dataclasses import dataclass, field, replace

from .archive import evaluate, read_history

AXES = "xyz"
FACES = tuple(axis + side for side in ("min", "max") for axis in AXES)
_LENGTH = {"m": 1, "cm": 1e-2, "mm": 1e-3, "um": 1e-6}
_FREQUENCY = {"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}
_SETTINGS = {"units", "background", "boundary", "solver"}
_OBJECTS = {"brick", "extrude", "material", "port", "monitor"}
_IGNORE = {
    "mesh",
    "meshsettings",
    "meshadaption3d",
    "discretizer",
    "fdsolver",
    "iesolver",
    "farfieldplot",
}


@dataclass(frozen=True)
class Box:
    name: str
    material: str
    lo: tuple
    hi: tuple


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
    boundaries: dict = field(default_factory=dict)
    symmetry: dict = field(default_factory=dict)
    monitors: dict = field(default_factory=dict)
    mode_frequency: float = 0
    steady_state_db: float | None = -40.0
    pulse_widths: int = 20
    solver: str = ""
    settings: dict = field(default_factory=dict)

    def frequencies(self, *kinds):
        return sorted({hz for kind, hz in self.monitors.values() if kind in kinds})


def _arguments(text):
    return tuple(next(csv.reader([text.strip()], skipinitialspace=True, strict=True)))


def _stop_rule(settings, key, args):
    """Keep each TD criterion until replaced or cleared later in the history."""
    if key == "removeallstopcriteria":
        for name in list(settings):
            if name.startswith("criterion:"):
                del settings[name]
        settings[key] = ""
    else:
        fields = _arguments(args)
        if len(fields) < 4:
            raise ValueError("Incomplete CST transient stop criterion")
        settings["criterion:" + fields[0].lower()] = fields[3]


_STOP_RULES = {"removeallstopcriteria", "addstopcriterion", "addstopcriterionwithtargetfrequency"}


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
            key, _, args = line.partition(" ")
            if not key.startswith("."):
                raise ValueError(f"Unsupported CST statement {line}")
            key = key[1:].lower()
            if name == "solver" and key in _STOP_RULES:
                _stop_rule(properties, key, args)
                continue
            if name == "wcs" and not key.startswith("setworkplane"):
                raise ValueError("Local working coordinates are unsupported")
            properties[key] = args.strip()
        else:
            command = re.match(r"([\w.]+)\s*(.*)", line)
            if not command:
                raise ValueError(f"Unsupported CST statement {line}")
            key, args = command.groups()
            key = key.lower()
            if key.startswith(
                (
                    "mesh.",
                    "meshadaption3d.",
                    "plot.",
                    "group.",
                    "solid.setsolid",
                    "postprocess1d.",
                    "fdsolver.",
                    "material.setunitinmaterial",
                    "pick.nextpick",
                    "pick.pickendpoint",
                    "component.new",
                )
            ):
                continue
            args = args.strip().removeprefix("(").removesuffix(")")
            if key.startswith("solver.") and key[7:] in _STOP_RULES:
                properties = {}
                _stop_rule(properties, key[7:], args)
                yield "solver", properties
            else:
                yield key, _arguments(args)
    if stack:
        raise ValueError("Unclosed CST history block")


def _scalar(block, key, default=""):
    return block.get(key, default).strip('"')


def _disabled(block, *keys):
    for key in keys:
        if _scalar(block, key, "false").lower() not in ("false", "0"):
            raise ValueError(f"Unsupported CST option {key}")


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
    z = box.hi[2] if face == "1" else box.lo[2] - height
    return (*box.lo[:2], z), (*box.hi[:2], z + height)


def _material(props, number):
    kind = _scalar(props, "type").lower()
    if kind not in ("normal", "lossy metal"):
        raise ValueError("Expected an isotropic normal material or a lossy metal")
    _disabled(props, "usegeneraldispersioneps", "usegeneraldispersionmue")
    if any(
        _scalar(props, k, "none").lower() != "none" for k in ("dispmodelmue", "dispmodeleps")
    ) or any(number(_scalar(props, k, "0")) for k in ("tand", "tandm")):
        raise ValueError("CST dispersion and loss tangent require an explicit material fit")
    if kind == "lossy metal":
        sigma = number(_scalar(props, "kappa", "0"))
        if sigma <= 0 or number(_scalar(props, "mue", "1")) != 1:
            raise ValueError("Expected positive conductivity and nonmagnetic lossy metal")
        _disabled(props, "useroughness", "usecoating")
        return dict(conductivity=sigma)
    return dict(
        er=number(_scalar(props, "epsilon", "1")),
        mr=number(_scalar(props, "mue", "1")),
        se=number(_scalar(props, "kappa", "0")),
        sm=number(_scalar(props, "kappam", "0")),
    )


def _apply(project, history, length, frequency):
    def number(expression):
        return evaluate(expression, project.parameters)

    def ranges(props):
        values = [_arguments(props[axis + "range"]) for axis in AXES]
        if any(len(pair) != 2 for pair in values):
            raise ValueError("Expected two coordinates per range")
        return tuple(zip(*(sorted(length * number(x) for x in pair) for pair in values)))

    picked = None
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
            if name in _SETTINGS:
                settings = project.settings.setdefault(name, {})
                if "reset" in props:
                    settings.clear()
                if name == "solver" and "removeallstopcriteria" in props:
                    _stop_rule(settings, "removeallstopcriteria", "")
                settings.update(props)
            elif name in ("changesolvertype", "changesolverandmeshtype"):
                project.solver = props[0]
            elif name == "solver.frequencyrange":
                project.band = tuple(frequency * number(x) for x in props)
            elif name in (
                "solver.steadystatelimit",
                "solver.numberofpulsewidths",
                "solver.steadystatedurationtype",
            ):
                project.settings.setdefault("solver", {})[name.split(".")[1]] = props[0]
            elif name == "material":
                if "changecolour" not in props:
                    project.materials[_scalar(props, "name")] = _material(props, number)
            elif name == "pick.pickfacefromid":
                if picked:
                    raise ValueError("Multiple picked faces are unsupported")
                picked = props
            elif name == "pick.clearallpicks":
                picked = None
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
                project.solids[key] = Box(key, _scalar(props, "material"), lo, hi)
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
            elif name != "wcs":
                raise ValueError(f"Unsupported CST command {name}")


def parse_project(parameters, history):
    """Resolve final project state, preserving ordering and late overrides."""
    general = history["general"]
    length = _LENGTH[general["length"].lower()]
    band = general["frequency"]
    unit = _FREQUENCY[band["unit"].lower()]
    project = Project(
        parameters,
        (float(band["minimum"]) * unit, float(band["maximum"]) * unit),
        length_scale=length,
        frequency_scale=unit,
    )
    _apply(project, history["history"], length, unit)
    if project.solver not in ("HF Time Domain", "HF Frequency Domain"):
        raise ValueError(
            f"Expected an HF time or frequency domain project, found {project.solver!r}"
        )
    boundary = project.settings["boundary"]
    project.boundaries = {face: _scalar(boundary, face).lower() for face in FACES}
    project.symmetry = {a: _scalar(boundary, a + "symmetry", "none").lower() for a in AXES}
    low, high = project.band
    if not 0 < low < high:
        raise ValueError("DGTD modal bands need 0 < fmin < fmax")
    solver = project.settings.get("solver", {})
    if (
        _scalar(solver, "steadystatedurationtype", "Number of pulses").casefold()
        != "number of pulses"
    ):
        raise ValueError("Only the CST Number of pulses duration type is supported")
    limit = _scalar(solver, "steadystatelimit", "-40")
    if limit.strip().casefold() == "no check":
        project.steady_state_db = None
    else:
        project.steady_state_db = evaluate(limit, parameters)
        if not -80 <= project.steady_state_db <= 0:
            raise ValueError("CST SteadyStateLimit must be between -80 and 0 dB or No Check")
    widths = evaluate(_scalar(solver, "numberofpulsewidths", "20"), parameters)
    if widths <= 0 or widths != int(widths):
        raise ValueError("CST NumberOfPulseWidths must be a positive integer")
    project.pulse_widths = int(widths)
    for key, active in solver.items():
        if key.startswith("criterion:") and active.casefold() not in ("false", "0"):
            raise ValueError(f"Active custom CST stop criterion is unsupported: {key[10:]}")
    factor = evaluate(_scalar(solver, "setmodefreqfactor", "0.5"), parameters)
    if not 0 <= factor <= 1:
        raise ValueError("CST mode frequency factor must be between zero and one")
    project.mode_frequency = low + factor * (high - low)
    return project


def read_project(path):
    """Read a saved CST HF time or frequency domain project into SI model data."""
    return parse_project(*read_history(path))
