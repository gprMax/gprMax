"""Read only STEP data recorded inside the CST archive and replay later edits."""

import numpy as np
import pytest

from gprMax import cad
from gprMax.toolboxes.cst import read_geometry, read_project
from tests.toolboxes.test_cst import _project, _record

pytest.importorskip("OCP")


STEP = """With STEP
 .Reset
 .ScaleToUnit "0"
 .FileName "*fixture.stp"
 .Id "2"
 .ImportToActiveCoordinateSystem "True"
 .ImportAttributes "True"
 .Curves "True"
 .Read
End With
"""


def archive(tmp_path, code, *, transform=lambda data: data, method=8):
    body = cad.Box((0, 0, 0), (0.002, 0.004, 0.006))
    step = body.write_step(tmp_path / "fixture.stp")
    data = step.read_bytes().replace(b"MANIFOLD_SOLID_BREP(''", b"MANIFOLD_SOLID_BREP('part|body'")
    source = _project(tmp_path, code)
    source.write_bytes(_record(b"Model/3D/fixture_2.stp", transform(data), method) + source.read_bytes())
    return source


@pytest.mark.parametrize("method", [0, 8])
def test_step_in_active_wcs_and_assembly_voxelization(tmp_path, method):
    wcs = """WCS.ActivateWCS "local"
WCS.MoveWCS "global","8","1","2"
WCS.RotateWCS "w","90"
"""
    source = archive(tmp_path, wcs + STEP + 'Solid.ChangeMaterial "part:body", "PEC"', method=method)
    project = read_geometry(source)
    assert list(project.solids) == ["part:body"]
    assert project.solids["part:body"].kind == "cad"
    assert not project.material_issues
    assembly = project.as_assembly()
    np.testing.assert_allclose(assembly.bounds, [[0.004, 0.001, 0.002], [0.008, 0.003, 0.008]], atol=1e-12)
    voxels = project.voxelize(0.001)
    assert voxels.data.shape == (4, 2, 6)
    assert voxels.materials == ("PEC",)
    assert (voxels.data == 0).all()
    np.testing.assert_allclose(voxels.origin, assembly.bounds[0], atol=1e-12)


def test_missing_material_fails_for_simulation(tmp_path):
    source = archive(tmp_path, STEP)
    inspected = read_geometry(source)
    assert "part:body" in next(iter(inspected.material_issues.values()))
    with pytest.raises(ValueError, match="Assign CST materials"):
        read_project(source)


@pytest.mark.parametrize(
    "value,error",
    [
        ("*folder/fixture.stp", "embedded CST STEP filename"),
        ("fixture.stp", "embedded CST STEP filename"),
        ("*unknown.stp", "Missing embedded STEP record"),
    ],
)
def test_never_load_history_paths(tmp_path, value, error):
    source = archive(tmp_path, STEP.replace("*fixture.stp", value))
    with pytest.raises(ValueError, match=error):
        read_geometry(source)


def test_external_reference_is_not_followed(tmp_path):
    source = archive(tmp_path, STEP, transform=lambda data: data + b"\n#999=DOCUMENT_FILE('other.step');")
    with pytest.raises(ValueError, match="self-contained"):
        read_geometry(source)


def test_archived_step_crc(tmp_path):
    source = archive(tmp_path, STEP, method=0)
    source.write_bytes(source.read_bytes().replace(b"part|body", b"part|text"))
    with pytest.raises(ValueError, match="integrity"):
        read_geometry(source)
