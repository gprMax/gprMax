"""CST history is data. Interpret a bounded subset and never execute macros."""

import math

import pytest

from gprMax.toolboxes.cst.archive import evaluate
from gprMax.toolboxes.cst.history import statements
from gprMax.toolboxes.cst.project import parse_project


def geometry(code, params=None):
    history = dict(
        general=dict(length="mm", frequency=dict(unit="GHz", minimum=1, maximum=2)),
        history=[dict(type="vba", code=code.splitlines(), caption="Generated geometry")],
    )
    return parse_project(params or {}, history, geometry_only=True)


def test_direct_calls_compact_statements_and_repeated_create():
    project = geometry("""
Material.Reset
Material.Name "Core"
Material.Type "Normal"
Material.Epsilon "3.25"
Material.Create
Brick.Reset
Brick.Name "item"
Brick.Component "layer"
Brick.Material "Core"
Brick.Xrange "0", "1"
Brick.Yrange "0", "3"
Brick.Zrange "0", "4"
Brick.Create
Call Solid.Rename("layer:item", "renamed")
With Brick: .Reset: .Name "a": .Component "layer": .Material "PEC"
 .Xrange "1", "2"
 .Yrange "0", "3"
 .Zrange "0", "4"
 .Create
 .Name "b"
 .Xrange "2", "3"
 .Create
End With
""")
    assert list(project.solids) == ["layer:renamed", "layer:a", "layer:b"]
    assert project.materials["Core"]["er"] == pytest.approx(3.25)
    assert project.material_at((0.0025, 0.002, 0.003)) == "PEC"


def test_bounded_loops_numbers_names_conditions_and_continuations():
    project = geometry("""
Dim idx As Integer, dx As Double, label As String
StoreParameter "n", "3"
MakeSureParameterExists "n", "999"
dx = 2 * Units.GetGeometrySIToUnit() * 0.001
For idx = 1 To RestoreDoubleParameter("n")
 If idx = 17 Then
  Shell "no"
 ElseIf idx > 0 Then
  label = "rib-" & Trim$(Str$(idx))
  With Brick
   .Reset
   .Name label
   .Component "Bob's parts" ' comment
   .Material "PEC"
   .Xrange CStr((idx - 1)*dx), _
           CStr(idx * dx)
   .Yrange 0, Max(1, idx)
   .Zrange "0","3"
   .Create
  End With
 End If
Next idx
""")
    assert list(project.solids) == [f"Bob's parts:rib-{i}" for i in (1, 2, 3)]
    assert project.solids["Bob's parts:rib-3"].hi == pytest.approx((0.006, 0.003, 0.003))


def test_generated_polygon_and_formula_points():
    pytest.importorskip("OCP")
    project = geometry(
        """
With Polygon
 .Reset
 .Curve "sketch"
 .Name "hexagon"
 .Point "r","0"
 For i = 1 To 6
  .LineTo r*Cos(i*pi/3), r*Sin(i*pi/3)
 Next i
 .Create
End With
With ExtrudeCurve
 .Reset
 .Name "nut"
 .Curve "sketch:hexagon"
 .Component "parts"
 .Thickness "5"
 .Material "PEC"
 .Create
End With
""",
        {"r": 2.0},
    )
    assert project.solids["parts:nut"].volume * 1e9 == pytest.approx(30 * math.sqrt(3))


def test_generated_curve_from_coordinate_arrays_and_indirect_indices():
    pytest.importorskip("OCP")
    project = geometry(
        """
Dim points(0 To 4,1 To 2) As Double, order() As Integer
Dim xs As Variant, ys As Variant, labels(0) As String
xs = Array(-3, 3, 3, -3)
ys = Array(-2, -2, 2, 2)
labels(0) = "outline"
ReDim order(0 To 3)
For i=LBound(xs) To UBound(xs)
 points(i,1)=xs(i)*pitch
 points(i,2)=ys(i)
 order(i)=i
Next i
ReDim Preserve order(0 To 4)
order(4)=0
Curve.NewCurve "border"
With Polygon
 .Reset
 .Name labels(0)
 .Curve "border"
 .Point points(order(0),1),points(order(0),2)
 For i=1 To UBound(points,1)
   .LineTo CStr(points(order(i),1)),points(order(i),UBound(points,2))
 Next i
 .Create
End With
With ExtrudeCurve
 .Reset
 .Name "pad"
 .Component "part"
 .Curve "border:" & labels(0)
 .Thickness "0.5"
 .Material "PEC"
 .Create
End With
""",
        {"pitch": 2},
    )
    assert project.solids["part:pad"].volume * 1e9 == pytest.approx(24)
    assert project.solids["part:pad"].material == "PEC"


def test_local_array_literals_bounds_and_redimensioning():
    lines = """
Option Base 1
Dim x(3) As Double, ids() As String
ids=Array("a","b")
x(1)=-3
x(2)=x(1)^2
ReDim Preserve x(5)
If ids(LBound(ids))="a" Then
 .Name ids(2) & "-" & CStr(UBound(x))
 .Xrange x(1),x(2)
 .Yrange x(4),x(5)
 .Curve "x(1)"
End If
ReDim x(-1 To 3)
x(-1)=4
.Zrange x(-1),x(1)
""".splitlines()
    assert list(statements(lines, {}, 1, 1)) == [
        '.Name "b-5"',
        ".Xrange -3, 9",
        ".Yrange 0, 0",
        '.Curve "x(1)"',
        ".Zrange 4, 0",
    ]


def test_array_reads_skip_inactive_branches_and_quoted_identifiers():
    lines = [
        "Dim a(1) As Double",
        "If False Then",
        "a(27)=a(200)",
        "End If",
        "a(1)=4",
        "x=a(1)+1",
        '.Name "a(1)"',
        ".Point x,a(1)",
    ]
    assert list(statements(lines, {}, 1, 1)) == ['.Name "a(1)"', ".Point 5, 4"]


def test_single_line_branches_and_generated_ranges():
    project = geometry(
        """
Const pitch As Double = 4
Dim label As String
For i=0 To 1
 If i=0 Then label="If:Then Else": width=1 Else label="cap": width=2
 With Brick
  .Reset
  .Name label
  .Component "part"
  If label <> "cap" Then .Material "PEC" Else .Material "Vacuum"
  .Xrange (i*pitch), (i*pitch+width)
  .Yrange 0, RestoreDoubleParameter("height")
  .Zrange 0,1
  .Create
 End With
Next
If 0 Then Call Solid.Delete("part:cap"): Solid.Delete "part:If:Then Else"
If 1 Then Call Solid.Rename("part:cap", "plate") Else Shell "unused"
""",
        {"height": 3},
    )
    first, second = project.solids.values()
    assert first.name == "part:If:Then Else" and first.material == "PEC"
    assert first.hi == pytest.approx((0.001, 0.003, 0.001))
    assert second.name == "part:plate" and second.material == "Vacuum"
    assert second.lo == pytest.approx((0.004, 0, 0))
    assert second.hi == pytest.approx((0.006, 0.003, 0.001))


def test_grouped_arguments_survive_without_local_variables():
    from tests.toolboxes._cst_models import box

    project = geometry(box().replace('"0", "2"', "(1+2), (3*2)"))
    assert project.solids["part:body"].lo == pytest.approx((0.003, 0, 0))
    assert project.solids["part:body"].hi == pytest.approx((0.006, 0.004, 0.006))


@pytest.mark.parametrize(
    "unit,metres",
    [
        ("nm", 1e-9),
        ("um", 1e-6),
        ("mm", 1e-3),
        ("cm", 0.01),
        ("m", 1.0),
        ("mil", 0.0000254),
        ("in", 0.0254),
        ("ft", 0.3048),
    ],
)
def test_geometry_length_units_without_frequency_band(unit, metres):
    from tests.toolboxes._cst_models import box

    history = dict(general={"length": unit}, history=[dict(type="vba", code=box().splitlines())])
    project = parse_project({}, history, geometry_only=True)
    assert project.length_scale == metres
    assert project.solids["part:body"].hi == pytest.approx((2 * metres, 4 * metres, 6 * metres), rel=1e-14, abs=0)


@pytest.mark.parametrize(
    "source,match",
    [
        ("For i=1 To 3 Step 0\nNext i", "integer"),
        ("Next i", "Unmatched"),
        ("If 1 Then", "Unclosed"),
        ("For i=1 To 3\nNext j", "Mismatched"),
        ("Dim obj As Object", "Unsupported"),
        ("Dim arr(2) As Integer\narr(3)=1", "out of bounds"),
        ("Dim arr(2)\nx=arr(-1)", "out of bounds"),
        ("Dim arr(3)\nx=arr(1.5)", "integer"),
        ("Dim arr(3)\nx=arr(1,2)", "rank"),
        ("Dim arr(3)\nx=UBound(arr,2)", "dimension"),
        ("Dim arr(5,2)\nReDim Preserve arr(6,2)", "last upper"),
        ("Dim arr(500,500)", "array expansion limit"),
        ("Dim arr(3 To 2)", "bounds"),
        ('Dim arr(3)\narr(0)=CreateObject("x")', "expression"),
        ('x=CreateObject("a")', "expression"),
        ("x=1/0", "expression"),
        ('With Brick\n .Xrange "1", "0\nEnd With', "Unclosed"),
        ('Shell "not a command"', "Unsupported"),
    ],
)
def test_invalid_vba_is_never_executed(source, match):
    with pytest.raises(ValueError, match=match):
        geometry(source)


def test_nested_work_limit(monkeypatch):
    from gprMax.toolboxes.cst import history

    monkeypatch.setattr(history, "_LIMIT", 20)
    with pytest.raises(ValueError, match="expansion limit"):
        list(statements(["For i=1 To 10", "For j=3 To 0 Step -1", "Next", "Next"], {}, 1, 1))


def test_for_each_array_drives_shapes_and_reassignment():
    project = geometry(
        """
Dim names As Variant, key As Variant
names=Array("pad","rib")
For Each key In names
 With Brick
  .Reset
  .Name key
  .Component "part"
  .Material "Vacuum"
  .Xrange ioff,ioff+1
  .Yrange "1","3"
  .Zrange "0","2"
  .Create
 End With
 ioff=ioff+2
Next key
For Each key In Array("part:pad","part:rib")
 Solid.ChangeMaterial key,"PEC"
Next
""",
        {"ioff": 0},
    )
    assert set(project.solids) == {"part:pad", "part:rib"}
    assert project.solids["part:rib"].lo[0] == pytest.approx(0.002)
    assert {s.material for s in project.solids.values()} == {"PEC"}


def test_nested_for_each_is_bounded_and_ignores_inactive_branches():
    code = """
If False Then
 For Each x In Unresolved()
  Shell "unreachable"
 Next
End If
For Each x In Array(-1,2)
 For y=2 To 0 Step -2
  .Point x,y
 Next
Next
"""
    assert list(statements(code.splitlines(), {}, 1, 1)) == [
        ".Point -1, 2",
        ".Point -1, 0",
        ".Point 2, 2",
        ".Point 2, 0",
    ]
    with pytest.raises(ValueError, match="local array"):
        list(statements(["For Each x In Unknown()", "Next"], {}, 1, 1))


@pytest.mark.parametrize("expr", ["(1).__class__", "eval('3')", "[x for x in []]", "lambda: 3", "1e999"])
def test_expression_safety(expr):
    with pytest.raises(ValueError):
        evaluate(expr, {})


def test_solver_specific_blocks_do_not_hide_unknown_modelling_operations():
    code = """
ChangeSolverType "HF Time Domain"
Solver.FrequencyRange "2","4"
With TDSolver
 .Reset
 .SteadyStateLimit "-40"
End With
TDSolver.AddStopCriterion "Energy", "-60"
With Solver
 .StimulationPort "Selected"
End With
With Brick
 .Reset
 .Name "side"
 .Component "part"
 .Material "PEC"
 .Xrange "0","2"
 .Yrange "0","1"
 .Zrange "0","1"
 .Create
End With
"""
    project = geometry(code)
    assert project.solver == "HF Time Domain" and project.band == (2e9, 4e9)
    assert project.solids["part:side"].volume == pytest.approx(2e-9)
    with pytest.raises(ValueError, match="Unsupported CST brick methods.*unknownfeature"):
        geometry(code.replace(".Create", '.UnknownFeature "1"\n.Create'))


def test_missing_solid_in_boolean_reports_history_step_even_without_cad():
    with pytest.raises(ValueError, match="history step 1.*Unknown CST solid 'part:missing'"):
        geometry('Solid.Add "part:missing","part:other"')


def test_split_monitor_arrays_and_wavelength_parameter():
    lines = [
        "Option Base 1",
        "Dim freqs() As String",
        'Dim values As String',
        'values = "2;3;5"',
        'freqs = Split(values, ";")',
        'For n = LBound(freqs) To UBound(freqs)',
        'Monitor.MonitorValue freqs (n)',
        'Next',
    ]
    assert list(statements(lines, {}, 0.001, 1e9)) == [f'Monitor.MonitorValue "{v}"' for v in (2, 3, 5)]
    assert evaluate("Lambda / 4 + _lambda", {"lambda": 4, "_lambda": 2}) == 3


def test_geometry_only_drops_port_picks_but_keeps_modelling_picks():
    pick = 'Pick.PickEndpointFromId "missing:body", "3"'

    def replay(consumer):
        return parse_project(
            {}, dict(general=dict(length="mm"), history=[
                dict(type="vba", code=[pick]), dict(type="vba", code=consumer.splitlines())
            ]), geometry_only=True,
        )

    assert not replay("With Port\n.Reset\nEnd With").solids
    with pytest.raises(ValueError, match="Unknown CST solid"):
        replay('WCS.AlignWCSWithSelected "Point"')
