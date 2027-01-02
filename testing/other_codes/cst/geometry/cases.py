"""Original, reproducible CST geometry fixtures. No CST installation needed to read these."""

import math

HEADER = """ChangeSolverType "HF Frequency Domain"
With Units
 .Geometry "mm"
 .Frequency "GHz"
 .Time "ns"
End With
Solver.FrequencyRange "2", "3"
With Background
 .ResetBackground
 .Type "Normal"
 .Epsilon "1"
 .Mue "1"
End With
With Boundary
 .Xmin "expanded open"
 .Xmax "expanded open"
 .Ymin "expanded open"
 .Ymax "expanded open"
 .Zmin "expanded open"
 .Zmax "expanded open"
End With
"""

PLANE_WAVE = """With PlaneWave
 .Reset
 .Normal "0", "0", "1"
 .EVector "1", "0", "0"
 .Polarization "Linear"
 .Store
End With
With Monitor
 .Reset
 .Name "farfield (f=2.5)"
 .Domain "Frequency"
 .FieldType "Farfield"
 .Frequency "2.5"
 .Create
End With
With FDSolver
 .Reset
 .SetMethod "Tetrahedral", "Discrete samples only"
 .OrderTet "Second"
 .AutoNormImpedance "False"
 .ResetExcitationList
 .Stimulation "Plane Wave", "1"
 .MeshAdaptionTet "False"
 .ResetSampleIntervals "all"
 .AddSampleInterval "2.5","2.5","1","Single","False"
 .UseParallelization "True"
 .MaxCPUs "2"
End With
"""

MATERIALS = {
    "A": '.Type "Normal"\n.Epsilon "2"',
    "B": '.Type "Normal"\n.Epsilon "4"',
    "Cu": '.Type "Lossy metal"\n.Kappa "5.8e7"',
    "Zs": """.Type "Lossy Metal"
.SetTabulatedSurfaceImpedanceModel "Opaque"
.AddTabulatedSurfaceImpedanceFittingValue "2","45","0","1"
.AddTabulatedSurfaceImpedanceFittingValue "3","45","0","1" """,
}


def material(name):
    if name == "PEC":
        return ""
    return f"""With Material
.Reset
.Name "{name}"
.FrqType "all"
.SetMaterialUnit "GHz", "mm"
{MATERIALS[name]}
.Create
End With
"""


def brick(name, medium, lo, hi):
    return f"""With Brick
.Reset
.Name "{name}"
.Component "part"
.Material "{medium}"
.Xrange "{lo[0]}","{hi[0]}"
.Yrange "{lo[1]}","{hi[1]}"
.Zrange "{lo[2]}","{hi[2]}"
.Create
End With
"""


def slotted_block():
    """A through hole along the propagation direction. The cutting tool is dielectric."""
    return (
        material("A")
        + brick("body", "PEC", (-10, -10, -10), (10, 10, 10))
        + brick("tool", "A", (-5, -5, -11), (5, 5, 11))
        + 'Solid.Subtract "part:body", "part:tool"\n'
    )


def slotted_board():
    """Combine picks, WCS, a polygon, mirrored cutters, and three overlapping materials."""
    return (
        material("B")
        + material("Cu")
        + brick("core", "B", (-12, -9, -1.6), (12, 9, 0))
        + """Pick.PickFaceFromId "part:core", "2"
With Extrude
 .Reset
 .Name "ground"
 .Component "part"
 .Material "PEC"
 .Mode "Picks"
 .Height "0.4"
 .ClearPickedFace "True"
 .Create
End With
WCS.ActivateWCS "local"
WCS.MoveWCS "global", "0", "0", "-0.15"
WCS.RotateWCS "w", "12"
Curve.NewCurve "outline"
With Polygon
 .Reset
 .Name "edge"
 .Curve "outline"
 .Point "-9", "-5"
 .LineTo "8", "-5"
 .LineTo "9", "0"
 .LineTo "8", "5"
 .LineTo "-9", "5"
 .LineTo "-9", "-5"
 .Create
End With
With ExtrudeCurve
 .Reset
 .Name "patch"
 .Component "part"
 .Material "Cu"
 .Curve "outline:edge"
 .Thickness "0.6"
 .Create
End With
"""
        + brick("slot", "B", (-6, -1, -0.5), (-2, 1, 1.1))
        + """With Transform
 .Reset
 .Name "part:slot"
 .Origin "Free"
 .Center "0","0","0"
 .PlaneNormal "1","0","0"
 .MultipleObjects "True"
 .Transform "Shape", "Mirror"
End With
Solid.Subtract "part:patch", "part:slot"
Solid.Subtract "part:patch", "part:slot_1"
WCS.ActivateWCS "global"
With Cylinder
 .Reset
 .Name "via"
 .Component "part"
 .Material "PEC"
 .Axis "z"
 .OuterRadius "1"
 .InnerRadius "0"
 .Xcenter "0"
 .Ycenter "0"
 .Zrange "-1.8","0.95"
 .Segments "0"
 .Create
End With
Solid.Insert "part:core", "part:via"
Solid.Add "part:ground", "part:via"
Solid.Rename "part:ground", "shield"
"""
    )


def bent_traces():
    """Two different surface impedances on a board with a copied ground outline."""
    board = brick("board", "A", (-12, -10, -1.6), (12, 10, 0))
    return (
        material("A")
        + material("Zs")
        + material("Cu")
        + board
        + """
Curve.NewCurve "ground"
Pick.PickEdgeFromId "part:board", "5", "5"
Pick.PickEdgeFromId "part:board", "6", "6"
Pick.PickEdgeFromId "part:board", "7", "7"
Pick.PickEdgeFromId "part:board", "8", "8"
With EdgeCurve
 .Reset
 .Name "outline"
 .Curve "ground"
 .Create
End With
With ExtrudeCurve
 .Reset
 .Name "backing"
 .Component "part"
 .Material "PEC"
 .Curve "ground:outline"
 .Thickness "0.3"
 .Create
End With
Pick.ClearAllPicks
Curve.NewCurve "layout"
With Polygon
 .Reset
 .Name "path"
 .Curve "layout"
 .Point "-9","-7"
 .LineTo "-4","-7"
 .LineTo "-4","6"
 .Create
End With
With BlendCurve
 .Reset
 .Name "bend"
 .Curve "layout"
 .Radius "2"
 .CurveItem1 "path"
 .CurveItem2 "path"
 .EdgeId1 "1"
 .EdgeId2 "2"
 .VertexId1 "2"
 .VertexId2 "2"
 .Create
End With
With TraceFromCurve
 .Reset
 .Name "trace"
 .Component "part"
 .Material "Zs"
 .Curve "layout:path"
 .Width "1"
 .Thickness "0"
 .RoundStart "True"
 .RoundEnd "True"
 .GapType "0"
 .Create
End With
With Transform
 .Reset
 .Name "part:trace"
 .Origin "Free"
 .Center "0","0","0"
 .PlaneNormal "1","0","0"
 .MultipleObjects "True"
 .GroupObjects "False"
 .Material "Cu"
 .Repetitions "1"
 .Transform "Shape","Mirror"
End With
"""
    )


def overlap(first, second, reverse=False):
    """Overlapping 48 and 24 cubic mm volumes with an eight cubic mm common region."""
    left = brick("left", first, (0, 0, 0), (2, 4, 6))
    right = brick("right", second, (1, 1, 1), (4, 3, 5))
    return material(first) + material(second) + (right + left if reverse else left + right)


def stepped_pad():
    """Place a metal pad on the second notch, using saved vertex, edge and face references."""
    return (
        material("A")
        + material("Cu")
        + brick("core", "A", (0, 0, 0), (12, 16, 20))
        + brick("cut", "Vacuum", (-1, -1, 8), (3, 5, 21))
        + 'Solid.Subtract "part:core","part:cut"\n'
        + brick("cut", "Vacuum", (6, 6, 10), (14, 18, 22))
        + """Solid.Subtract "part:core","part:cut"
Pick.NextPickToDatabase "1"
Pick.PickEndpointFromId "part:core","7"
Pick.NextPickToDatabase "2"
Pick.PickMidpointFromId "part:core","51"
Pick.PickFaceFromId "part:core","22"
With Extrude
 .Reset
 .Name "pad"
 .Component "part"
 .Material "Cu"
 .Mode "Picks"
 .Height "Zp(2)-Zp(1)"
 .Create
End With
"""
    )


def split_stock():
    """Split two disconnected solids, then assign materials by the resulting names."""
    code = material("A") + material("Cu") + brick("blocks", "A", (5, 0, 0), (7, 2, 2))
    for x in (0, 9):
        code += brick("piece", "A", (x, 0, 0), (x + 2, 2, 2)) + 'Solid.Add "part:blocks","part:piece"\n'
    code += 'Solid.SplitShape "blocks","part"\nSolid.ChangeMaterial "part:blocks_1","PEC"\n'
    code += brick("rail", "A", (0, 5, 0), (20, 8, 2))
    for x in (14, 6):
        code += brick("tool", "Vacuum", (x, 4, -1), (x + 2, 9, 3)) + 'Solid.Subtract "part:rail","part:tool"\n'
    return code + 'Solid.SplitShape "rail","part"\nSolid.ChangeMaterial "part:rail","Cu"\n'


def four_way(reverse=False):
    """Seven exposed strips include one shared by two dielectrics, SIBC and PEC."""
    items = [("base", "A"), ("rib", "B"), ("loss", "Zs"), ("wall", "PEC")]
    blocks = [brick(name, medium, (i, 0, 0), (i + 4, 5, 3)) for i, (name, medium) in enumerate(items)]
    return "".join(material(m) for _, m in items) + "".join(blocks[::-1] if reverse else blocks)


def twisted_plate():
    """Twist and taper two unlike holes about the centroid of a picked face."""
    return (
        material("A")
        + brick("plate", "A", (-7, -5, 0), (7, 5, 3))
        + """With Cylinder
 .Reset
 .Name "drill"
 .Component "part"
 .Material "PEC"
 .Axis "z"
 .OuterRadius "1.5"
 .Xcenter "-3"
 .Ycenter "-1"
 .Zrange "-2","3"
 .Create
End With
Solid.Subtract "part:plate","part:drill"
"""
        + brick("slot", "Vacuum", (1, -2, -1), (4, 2, 4))
        + """Solid.Subtract "part:plate","part:slot"
Pick.ClearAllPicks
Pick.PickFaceFromId "part:plate","10"
With Extrude
 .Reset
 .Name "cap"
 .Component "part"
 .Material "PEC"
 .Mode "Picks"
 .Height "3"
 .Taper "10"
 .Twist "35"
 .ClearPickedFace "True"
 .Create
End With
"""
    )


def tangent_loft():
    """Join an offset pair of faces with a smooth metal transition."""
    return (
        material("A")
        + brick("bottom", "A", (-4, -2, -1), (4, 2, 0))
        + brick("upper", "PEC", (0, -1, 6), (4, 1, 8))
        + """Pick.ClearAllPicks
Pick.PickFaceFromId "part:bottom","1"
Pick.PickFaceFromId "part:upper","2"
With Loft
 .Reset
 .Name "bridge"
 .Component "part"
 .Material "PEC"
 .Tangency "0.25"
 .CreateNew
End With
"""
    )


def _wire_pads(ymax):
    return (
        material("B")
        + brick("board", "B", (-3, -3, -2), (13, ymax, -0.5))
        + brick("left", "PEC", (-1, -1, -0.5), (1, 1, 0))
        + brick("right", "PEC", (9, -1, -0.5), (11, 1, 2))
        + """With Wire
 .Reset
 .Name "link"
 .Type "Bondwire"
 .BondWireType "JEDEC5"
 .Point1 "0","0","0","False"
 .Point2 "10","0","2","False"
 .Height "3"
 .Alpha "60"
 .Beta "30"
 .Radius "0.2"
 .SolidWireModel "True"
 .Material "PEC"
 .Termination "extended"
 .Add
End With
"""
    )


def _convert_wire(name):
    return f"""With Wire
 .Reset
 .Name "{name}"
 .SolidName "part:{name}"
 .KeepWire "False"
 .ConvertToSolidShape
End With
"""


def wire_link():
    """Bond two pads of different heights. Keep the converted conductor."""
    return _wire_pads(3) + _convert_wire("link")


def wire_array():
    """Copy the wire and both pads in a tilted frame, changing the metal of the copies."""
    return (
        _wire_pads(11)
        + material("Cu")
        + """WCS.ActivateWCS "local"
WCS.RotateWCS "w","90"
With Transform
 .Reset
 .Name "wire$link"
 .AddName "solid$part:left"
 .AddName "solid$part:right"
 .MultipleObjects "True"
 .Vector "4","0","0"
 .Repetitions "2"
 .Material "Cu"
 .Transform "Mixed","Translate"
End With
WCS.ActivateWCS "global"
"""
        + "".join(_convert_wire(name) for name in ("link", "link_1", "link_2"))
    )


def rounded_carrier():
    """Refit a fillet, store the face frame, insert a pin and cap it with a polygon."""
    return (
        material("A")
        + brick("carrier", "A", (-2, -4, -1), (3, 4, 6))
        + """Pick.PickEdgeFromId "part:carrier","1","1"
Solid.BlendEdge "0.8"
Pick.PickFaceFromId "part:carrier","9"
With LocalModification
 .Reset
 .Name "part:carrier"
 .SetConsiderBlends "True"
 .SetReferencePoint "0","0","6"
 .SetPlaneDirection "Z"
 .DefineConstraintSelectedFacePlaneDistance "6.25"
End With
Pick.PickFaceFromPoint "part:carrier","0","0","6.25"
WCS.AlignWCSWithSelected "Face"
Anchorpoint.Store "seat"
WCS.ActivateWCS "global"
With Cylinder
 .Reset
 .Name "pin"
 .Component "part"
 .Material "PEC"
 .Axis "z"
 .Xcenter "0"
 .Ycenter "0"
 .OuterRadius "0.5"
 .Zrange "-1","6.25"
 .Create
End With
Solid.Insert "part:carrier","part:pin"
Anchorpoint.Restore "seat"
Curve.NewCurve "footprint"
With Polygon
 .Reset
 .Name "outline"
 .Curve "footprint"
 .Point "-1","-1.5"
 .LineTo "1","-1.5"
 .LineTo "1.5","0"
 .LineTo "1","1.5"
 .LineTo "-1","1.5"
 .LineTo "-1","-1.5"
 .Create
End With
With ExtrudeCurve
 .Reset
 .Name "pad"
 .Component "part"
 .Material "PEC"
 .Curve "footprint:outline"
 .Thickness "0.5"
 .Create
End With
WCS.ActivateWCS "global"
Solid.Add "part:pin","part:pad"
"""
    )


def mirrored_housing():
    """Reflect a stretched block and tool, shear the cut, then pick the recessed floor."""
    code = material("A") + material("Cu")
    for name, medium, lo, hi in (
        ("housing", "A", (-2, -4, -1), (3, 4, 6)),
        ("cutter", "PEC", (0.5, 0, 2.5), (4, 5, 7)),
    ):
        code += brick(name, medium, lo, hi)
        code += f"""With Transform
 .Reset
 .Name "part:{name}"
 .Origin "Free"
 .Center "0","0","0"
 .ScaleFactor "1.2","1.8","2.5"
 .Transform "Shape","Scale"
End With
With Transform
 .Reset
 .Name "part:{name}"
 .Origin "Free"
 .Center "0","0","0"
 .PlaneNormal "1","0","0"
 .Transform "Shape","Mirror"
End With
"""
    return (
        code
        + """Solid.Subtract "part:housing","part:cutter"
With Transform
 .Reset
 .Name "part:housing"
 .Matrix "1","0","0","0.25","1","0","0","0","1"
 .Vector "0","0","0"
 .Transform "Shape","Matrix"
End With
Pick.PickFaceFromId "part:housing","2"
With Extrude
 .Reset
 .Name "contact"
 .Component "part"
 .Material "Cu"
 .Mode "Picks"
 .Height "0.5"
 .Create
End With
"""
    )


def indexed_trace():
    """Read a copper outline from indexed coordinates and put a PEC pin through it."""
    return (
        material("A")
        + material("Cu")
        + brick("base", "A", (-6, -6, -1), (6, 6, 0))
        + """Dim xs As Variant, ys As Variant
Dim coords(0 To 8, 1 To 2) As Double
Dim idx As Integer
xs = Array(-5,5,5,2,2,-2,-2,-5)
ys = Array(-3,-3,1,1,4,4,1,1)
For idx=LBound(xs) To UBound(xs)
 coords(idx,1)=xs(idx)
 coords(idx,2)=ys(idx)
Next idx
coords(8,1)=coords(0,1)
coords(8,2)=coords(0,2)
WCS.ActivateWCS "local"
WCS.RotateWCS "w","23"
Curve.NewCurve "drawing"
With Polygon
 .Reset
 .Name "trace"
 .Curve "drawing"
 .Point CStr(coords(0,1)), CStr(coords(0,2))
 For idx=1 To UBound(coords,1)
  .LineTo CStr(coords(idx,1)), CStr(coords(idx,2))
 Next idx
 .Create
End With
With ExtrudeCurve
 .Reset
 .Name "trace"
 .Component "part"
 .Material "Cu"
 .Curve "drawing:trace"
 .Thickness "0.5"
 .Create
End With
WCS.ActivateWCS "global"
With Cylinder
 .Reset
 .Name "via"
 .Component "part"
 .Material "PEC"
 .Axis "z"
 .Xcenter "0"
 .Ycenter "0"
 .Zrange "-1","0.5"
 .OuterRadius "0.8"
 .Create
End With
"""
    )


def spiral_coil():
    """Fit a dielectric core to a circular sketch and wind a two-turn PEC ribbon."""
    ring = []
    for index in range(25):
        angle = math.pi * index / 12
        method = "Point" if not index else "LineTo"
        ring.append(f' .{method} "{3 * math.cos(angle):.12f}","{3 * math.sin(angle):.12f}"')
    points = "\n".join(ring)
    return (
        material("B")
        + f"""With Extrude
 .Reset
 .Name "core"
 .Component "part"
 .Material "B"
 .Mode "Pointlist"
 .Origin "0","0","-1"
 .Uvector "1","0","0"
 .Vvector "0","1","0"
 .Height "8"
 .SetSimplifyActive "True"
 .SetSimplifyAngle "20"
 .SetSimplifyMinPointsArc "3"
 .SetSimplifyMinPointsCircle "5"
 .SetSimplifyRadiusTol ".5"
 .SetSimplifyAdjacentTol "1"
 .SetSimplifyAngleTang ".01"
{points}
 .Create
End With
With Rotate
 .Reset
 .Name "coil"
 .Component "part"
 .Material "PEC"
 .Mode "Pointlist"
 .Origin "0","0","0"
 .Rvector "1","0","0"
 .Zvector "0","0","1"
 .StartAngle "15"
 .Angle "720"
 .Height "6"
 .RadiusRatio "1.5"
 .NSteps "0"
 .UseAdvancedSegmentedRotation "True"
 .Point "4.5","-0.5"
 .LineTo "5.5","-0.5"
 .LineTo "5.5","0.5"
 .LineTo "4.5","0.5"
 .LineTo "4.5","-0.5"
 .Create
End With
"""
    )


def crystal(variant):
    """Identical devices with a rotated solid frame or exchanged permittivities."""
    if variant not in ("global", "attached", "swapped"):
        raise ValueError(variant)
    ref = "Solid" if variant == "attached" else "Global"
    x, y = (5, 2) if variant == "swapped" else (2, 5)
    code = f"""With Material
 .Reset
 .Name "crystal"
 .FrqType "all"
 .SetMaterialUnit "GHz","mm"
 .Type "Anisotropic"
 .ReferenceCoordSystem "{ref}"
 .CoordSystemType "Cartesian"
 .EpsilonX "{x}"
 .MuX "1"
 .EpsilonY "{y}"
 .MuY "1"
 .EpsilonZ "3"
 .MuZ "1"
 .Create
End With
"""
    code += brick("body", "crystal", (-10, -8, -5), (10, 8, 5))
    if variant == "attached":
        code += """
WCS.ActivateWCS "local"
WCS.RotateWCS "w","90"
Solid.AttachActiveWCS "part:body"
WCS.ActivateWCS "global"
"""
    return code


def trimmed_pad():
    """Join a trimmed arc and chord, extrude them, then insert a solid pin."""
    return (
        material("A")
        + """WCS.ActivateWCS "local"
WCS.MoveWCS "global","2","-3","0"
WCS.RotateWCS "w","30"
Curve.NewCurve "outline"
With Circle
 .Reset
 .Curve "outline"
 .Name "rim"
 .Xcenter "0"
 .Ycenter "0"
 .Radius "5"
 .Create
End With
With Line
 .Reset
 .Curve "outline"
 .Name "chord"
 .X1 "1"
 .Y1 "-9"
 .X2 "1"
 .Y2 "12"
 .Create
End With
With TrimCurves
 .Reset
 .Curve "outline"
 .CurveItem1 "rim"
 .CurveItem2 "chord"
 .DeleteEdges1 "2"
 .DeleteEdges2 "1, 2"
 .Trim
End With
With ExtrudeCurve
 .Reset
 .Component "part"
 .Name "pad"
 .Material "A"
 .Curve "outline:rim"
 .Thickness "1.2"
 .Create
End With
With Cylinder
 .Reset
 .Component "part"
 .Name "pin"
 .Material "PEC"
 .Axis "z"
 .OuterRadius "1"
 .Xcenter "-2"
 .Ycenter "0"
 .Zrange "-1","2"
 .Create
End With
Solid.Insert "part:pad","part:pin"
WCS.ActivateWCS "global"
"""
    )


def flexible_board():
    """Bend a slotted metal trace and its dielectric together in a tilted WCS."""
    return (
        material("B")
        + """WCS.ActivateWCS "local"
WCS.MoveWCS "global","3","-4","2"
WCS.RotateWCS "u","20"
WCS.RotateWCS "w","-12"
"""
        + brick("base", "B", (-8, -3, -1), (12, 3, 0))
        + brick("foil", "PEC", (-7, -2, 0), (10, 2, 0.25))
        + brick("slot", "Vacuum", (3, -0.75, -1), (5, 0.75, 1))
        + """Solid.Subtract "part:foil","part:slot"
With Bending
 .Reset
 .Shape "part:base"
 .Shape "part:foil"
 .Centralized "False"
 .Angle "0"
 .Radius "12"
 .ULength "8"
 .FlexBend
End With
WCS.ActivateWCS "global"
"""
    )


def cylindrical_patch():
    """Bond two layers to a dielectric rod, stretching the slotted outer conductor."""
    return (
        material("A")
        + material("B")
        + material("Cu")
        + """With Cylinder
 .Reset
 .Name "rod"
 .Component "part"
 .Material "A"
 .Axis "z"
 .OuterRadius "5"
 .Xcenter "0"
 .Ycenter "0"
 .Zrange "-7","9"
 .Create
End With
"""
        + brick("film", "B", (5, -4, -2), (5.5, 5, 3))
        + brick("trace", "Cu", (5.5, -3, -1), (5.75, 4, 2))
        + brick("cut", "Vacuum", (5, 1, 0), (6, 2, 1))
        + """Solid.Subtract "part:trace","part:cut"
With Bending
 .Reset
 .Shape "part:film"
 .Shape "part:trace"
 .Solid "part:rod"
 .Faces "2"
 .FlexBending "True"
 .Bend
End With
"""
    )


def imprinted_pad():
    """Project a five-sided outline onto a dielectric and raise a metal pad from the new face."""
    return (
        material("B")
        + material("Cu")
        + brick("base", "B", (-6, -5, 0), (6, 5, 3))
        + """WCS.ActivateWCS "local"
WCS.MoveWCS "global","0","0","7"
WCS.RotateWCS "w","15"
Curve.NewCurve "sketch"
With Polygon
 .Reset
 .Name "pad"
 .Curve "sketch"
 .Point "-3","-2"
 .LineTo "2","-2"
 .LineTo "3","1"
 .LineTo "0","3"
 .LineTo "-3","1"
 .LineTo "-3","-2"
 .Create
End With
With Projection
 .Reset
 .Name "sketch:pad"
 .TargetSolid "part:base"
 .EmbedInTarget "True"
 .DeleteCurve "True"
 .Project
End With
WCS.ActivateWCS "global"
Pick.PickFaceFromId "part:base","7"
With Extrude
 .Reset
 .Name "pad"
 .Component "part"
 .Material "Cu"
 .Mode "Picks"
 .Height "0.5"
 .ClearPickedFace "True"
 .Create
End With
"""
    )


def stamped_board():
    """Select the split face of a tilted substrate, raise a pad and insert a via."""
    return (
        material("B")
        + material("Cu")
        + """WCS.ActivateWCS "local"
WCS.MoveWCS "global","1","-2","3"
WCS.RotateWCS "v","18"
WCS.RotateWCS "w","-24"
"""
        + brick("substrate", "B", (-10, -7, -1.6), (10, 7, 0))
        + brick("stamp", "PEC", (-5, -3, 0), (3, 2, 1))
        + """Solid.Imprint "part:substrate","part:stamp"
Solid.Delete "part:stamp"
Pick.PickFaceFromId "part:substrate","13"
With Extrude
 .Reset
 .Name "pad"
 .Component "part"
 .Material "Cu"
 .Mode "Picks"
 .Height "0.4"
 .ClearPickedFace "True"
 .Create
End With
With Cylinder
 .Reset
 .Name "via"
 .Component "part"
 .Material "PEC"
 .Axis "z"
 .OuterRadius "0.8"
 .InnerRadius "0"
 .Xcenter "-1"
 .Ycenter "-0.5"
 .Zrange "-1.6","0.4"
 .Segments "0"
 .Create
End With
Solid.Insert "part:substrate","part:via"
Solid.Insert "part:pad","part:via"
WCS.ActivateWCS "global"
"""
    )


def cases():
    yield "slotted_block", HEADER + slotted_block() + PLANE_WAVE
    yield "slotted_board", HEADER + slotted_board() + PLANE_WAVE
    yield "bent_traces", HEADER + bent_traces() + PLANE_WAVE
    yield "stepped_pad", HEADER + stepped_pad() + PLANE_WAVE
    yield "split_stock", HEADER + split_stock() + PLANE_WAVE
    yield "twisted_plate", HEADER + twisted_plate() + PLANE_WAVE
    yield "tangent_loft", HEADER + tangent_loft() + PLANE_WAVE
    yield "wire_link", HEADER + wire_link() + PLANE_WAVE
    yield "wire_array", HEADER + wire_array() + PLANE_WAVE
    yield "rounded_carrier", HEADER + rounded_carrier() + PLANE_WAVE
    yield "mirrored_housing", HEADER + mirrored_housing() + PLANE_WAVE
    yield "indexed_trace", HEADER + indexed_trace() + PLANE_WAVE
    yield "spiral_coil", HEADER + spiral_coil() + PLANE_WAVE
    yield "trimmed_pad", HEADER + trimmed_pad() + PLANE_WAVE
    yield "flexible_board", HEADER + flexible_board() + PLANE_WAVE
    yield "cylindrical_patch", HEADER + cylindrical_patch() + PLANE_WAVE
    yield "imprinted_pad", HEADER + imprinted_pad() + PLANE_WAVE
    yield "stamped_board", HEADER + stamped_board() + PLANE_WAVE
    yield "four_way", HEADER + four_way() + PLANE_WAVE
    yield "four_way_reversed", HEADER + four_way(True) + PLANE_WAVE
    for variant in ("global", "attached", "swapped"):
        yield "crystal_" + variant, HEADER + crystal(variant) + PLANE_WAVE
    for a, b in (("A", "B"), ("A", "PEC"), ("B", "Cu"), ("B", "Zs"), ("PEC", "Zs")):
        for reverse in (False, True):
            name = f"{a}_{b}" + ("_reversed" if reverse else "")
            yield name, HEADER + overlap(a, b, reverse) + PLANE_WAVE
