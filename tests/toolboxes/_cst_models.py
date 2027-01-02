"""Builders for small, self-contained CST model history tests."""

from gprMax.toolboxes.cst.project import parse_project


def model(code, *, unit="mm", geometry_only=True, params=None):
    return parse_project(
        params or {},
        dict(
            general=dict(length=unit, frequency=dict(unit="GHz", minimum=2, maximum=3)),
            history=[dict(type="vba", caption="Test construction", code=code.splitlines())],
        ),
        geometry_only=geometry_only,
    )


def body(kind, fields, name="body", material="PEC", component="part"):
    return f'''
With {kind}
 .Reset
 .Name "{name}"
 .Component "{component}"
 .Material "{material}"
 {fields}
 .Create
End With
'''


def curve(kind, fields, name="profile"):
    return f"""
With {kind}
 .Reset
 .Name "{name}"
 .Curve "sketch"
 {fields}
 .Create
End With
"""


def box(name="body", material="PEC", lo=(0, 0, 0), hi=(2, 4, 6)):
    fields = "\n".join(f'.{a}range "{x}", "{y}"' for a, x, y in zip("XYZ", lo, hi))
    return body("Brick", fields, name, material)


def transform(fields, op, name="part:body", target="Shape"):
    return f'''
With Transform
 .Reset
 .Name "{name}"
 {fields}
 .Transform "{target}", "{op}"
End With
'''


def dielectric(name, eps, sigma=0):
    return f'''
With Material
 .Name "{name}"
 .Type "Normal"
 .Epsilon "{eps}"
 .Sigma "{sigma}"
 .Create
End With
'''


BASE = box() + box("tool", "core", (1, 1, 1), (4, 3, 5))
HOLE = box() + box("tool", "Vacuum", (0.5, 1, -1), (1.5, 3, 7)) + 'Solid.Subtract "part:body", "part:tool"\n'
EXTRUDE = """
.Mode "Pointlist"
.Origin "0", "0", "0"
.Uvector "1", "0", "0"
.Vvector "0", "1", "0"
.Height "6"
.Point "0", "0"
.LineTo "2", "0"
.RLine "0", "4"
.LineTo "0", "4"
.LineTo "0", "0"
"""
CYLINDER = """
.Axis "z"
.OuterRadius "3"
.InnerRadius "1"
.Xcenter "0"
.Ycenter "0"
.Zrange "0", "6"
"""
SOLVER = """
ChangeSolverType "HF Frequency Domain"
With Background
 .Type "Normal"
End With
With Boundary
 .Xmin "expanded open"
 .Ymin "expanded open"
 .Zmin "expanded open"
 .Xmax "expanded open"
 .Ymax "expanded open"
 .Zmax "expanded open"
End With
With PlaneWave
 .Normal "0", "0", "1"
 .EVector "1", "0", "0"
 .Polarization "Linear"
 .Store
End With
"""


def bridge(tangency, *, offset=0, tilt=0, circular=False, bore=0):
    def section(name, x, z0, z1, radius, material):
        if circular:
            fields = f"""
            .Axis "z"
            .OuterRadius "{radius}"
            .InnerRadius "{bore}"
            .Xcenter "{x}"
            .Ycenter "0"
            .Zrange "{z0}","{z1}"
            """
            return body("Cylinder", fields, name, material)
        return box(name, material, (x - radius, -radius / 2, z0), (x + radius, radius / 2, z1))

    first, last = (3, 1) if circular else (1, 2)
    code = section("bottom", 0, -1, 0, 5 if circular else 4, "A") + section("upper", offset, 6, 8, 2, "PEC")
    if tilt:
        code += transform(f'.Origin "Free"\n.Center "0","0","6"\n.Angle "0","{tilt}","0"', "Rotate", "part:upper")
    return (
        code
        + f"""
Pick.PickFaceFromId "part:bottom","{first}"
Pick.PickFaceFromId "part:upper","{last}"
With Loft
 .Reset
 .Name "bridge"
 .Component "part"
 .Material "PEC"
 .Tangency "{tangency}"
 .CreateNew
End With
"""
    )
