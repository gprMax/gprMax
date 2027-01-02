"""CST history builder methods consumed by the geometric modeller."""

TRANSFORM_ACTIONS = {
    "transform",
    *(op + suffix for op in ("translate", "mirror", "rotate", "scale") for suffix in ("", "advanced", "curve", "wire")),
}

WIRE_COMMANDS = frozenset(
    "delete rename changematerial newfolder deletefolder renamefolder setautomeshfixpoints setpriority "
    "setmaterialbasedrefinement setmeshstepwidth setmeshstepwidthtet setmeshstepwidthsrf setmeshextendwidth "
    "setmeshrefinement setmeshvolumerefinement setuseforsimulation".split()
)

_COMMON = set("reset version name create createnew".split())
_OBJECT = set("component material layer".split())
_RANGES = set("xrange yrange zrange".split())
_CENTRE = set("xcenter ycenter zcenter".split())
_RADII = set("xradius yradius zradius".split())
_ROUND = {"axis", "segments"}
_POINTS = set("point lineto rline".split())
_PICKS = set("mode origin deletebasefacesolid clearpickedface".split())
_PROFILE = (
    _POINTS
    | _PICKS
    | set(
        "setsimplifyactive setsimplifyminpointsarc setsimplifyminpointscircle setsimplifyangle setsimplifyadjacenttol "
        "setsimplifyradiustol setsimplifyangletang setsimplifyedgelength".split()
    )
)
_ROTATE = set(
    "startangle angle height radiusratio nsteps useadvancedsegmentedrotation "
    "splitclosededges segmentedprofile simplifysolid zvector rvector".split()
)
_SWEEP = set("path curve taperangle twistangle projectprofiletopathadvanced".split())
_PRIMITIVES = {
    "brick": _RANGES,
    "sphere": _ROUND | set("center centerradius bottomradius topradius".split()),
    "cone": _ROUND | _RANGES | _CENTRE | {"bottomradius", "topradius"},
    "torus": _ROUND | _CENTRE | {"innerradius", "outerradius"},
    "cylinder": _ROUND | _RANGES | _CENTRE | {"innerradius", "outerradius"},
    "ecylinder": _ROUND | _RANGES | _CENTRE | _RADII,
    "ellipsoid": _CENTRE | _RADII | {"axis", "center"},
}
_SHAPES = {
    **_PRIMITIVES,
    "extrude": _PROFILE
    | set(
        "height taper twist uvector vvector usepicksforheight numberofpickedfaces "
        "pickheightdeterminedbyfirstface".split()
    ),
    "rotate": _PROFILE | _ROTATE,
    "rotatecurve": _ROTATE | {"curve", "origin"},
    "extrudecurve": set("curve thickness taperangle twistangle".split()),
    "tracefromcurve": set("curve thickness width roundstart roundend gaptype".split()),
    "analyticalface": set("lawx lawy lawz parameterrangeu parameterrangev".split()),
    "covercurve": {"curve"},
    "planar": {"curve"},
    "loftcurves": set("addcurve path solid minimizetwist".split()),
    "loft": {"tangency"},
    "sweepcurve": _SWEEP,
    "sweep": _SWEEP,
    "wire": set(
        "curve add type folder radius termination solidwiremodel advancedchainselection "
        "bondwiretype height relativecenterposition point1 point2 alpha beta "
        "solidname keepwire converttosolidshape".split()
    ),
}
_CORNER = set("curveitem1 curveitem2 edgeid1 edgeid2 vertexid1 vertexid2".split())
_CURVES = {
    "polygon": _POINTS,
    "polygon3d": _POINTS,
    "spline": _POINTS,
    "spline3d": _POINTS,
    "rectangle": {"xrange", "yrange"},
    "line": {"x1", "y1", "x2", "y2"},
    "arc": set("xcenter ycenter x1 y1 x2 y2 useangle angle orientation segments".split()),
    "ellipse": set("xcenter ycenter xradius yradius segments".split()),
    "circle": set("xcenter ycenter radius segments".split()),
    "analyticalcurve": set("parameterrange lawx lawy lawz".split()),
    "edgecurve": {"addedge"},
    "blendcurve": _CORNER | {"radius"},
    "chamfercurve": _CORNER | {"width"},
}
_TRANSFORM = TRANSFORM_ACTIONS | set(
    "addname origin center vector scalefactor angle planenormal matrix destination usepickedpoints "
    "invertpickedpoints multipleobjects groupobjects multipleselection repetitions touch touchtolerance "
    "touchmaxiterations touchheuristic touchoffset addnametoactivetouchset addnametopassivetouchset".split()
)

PRIMITIVES = frozenset(_PRIMITIVES)
CURVES = frozenset(_CURVES)
SHAPES = frozenset(_SHAPES)
BLOCKS = (
    CURVES
    | SHAPES
    | {"step", "transform", "align", "localmodification", "localmodifications", "trimcurves", "bending", "projection", "face"}
)
NAMESPACES = {"solid", "component", "curve", "wcs", "pick", "anchorpoint"}
BOOLEANS = {"subtract", "add", "insert", "imprint", "intersect"}


def validate(name, options):
    """Report unimplemented geometry-changing settings at the originating history step."""
    if name in _SHAPES:
        allowed = _OBJECT | _SHAPES[name]
        if name == "loft" and options.flag("minimizetwist", True):
            allowed = allowed | {"minimizetwist"}
        if name == "extrudecurve" and options.flag("deleteprofile", True):
            allowed = allowed | {"deleteprofile"}
        if name == "extrude" and not options.flag("keepmaterials"):
            allowed = allowed | {"keepmaterials"}
    elif name in _CURVES:
        allowed = {"curve"} | _CURVES[name]
    elif name == "transform":
        allowed = _OBJECT | _TRANSFORM
        if not options.flag("autodestination") or not options.text("destination"):
            allowed = allowed | {"autodestination"}
    elif name == "face":
        allowed = {"type", "curve", "offset", "thickness", "twistangle", "taperangle"}
    elif name == "step":
        allowed = set(
            "scaletounit filename id importtoactivecoordinatesystem curves importattributes "
            "importcurveattributes updatematerialpropertiesfrommateriallibrary rundiagnostic healing read".split()
        )
    elif name == "trimcurves":
        allowed = {"curve", "curveitem1", "curveitem2", "deleteedges1", "deleteedges2", "trim"}
    elif name == "projection":
        allowed = {"name", "addname", "targetsolid", "embedintarget", "deletecurve", "project"}
    elif name == "bending":
        if "flexbend" in options.fields:
            allowed = {"shape", "centralized", "angle", "radius", "ulength", "vlength", "flexbend"}
        elif "bend" in options.fields:
            allowed = {"sheet", "shape", "solid", "faces", "flexbending", "bend"}
        elif "wrap" in options.fields and "name" in options.fields:
            allowed = {"name", "addname", "solid", "faces", "wrapdirection", "embedintarget", "deletecurve", "wrap"}
        elif "wrap" in options.fields:
            allowed = {"sheet", "solid", "faces", "wrapdirection", "wrap"}
        else:
            raise ValueError("Unsupported CST block bending. Export the final STEP assembly for this operation.")
    elif name == "align":
        allowed = {
            "align",
            "addname",
            "setkindofpickfor",
            "setnumericalvalue",
            "setoppositefaceorientation",
            "clearsubprojectimportinfo",
        }
    else:
        # Local modifications are commands, checked individually during replay.
        return
    unknown = options.fields.keys() - allowed - _COMMON
    if unknown:
        raise ValueError(f"Unsupported CST {name} methods {sorted(unknown)}")
