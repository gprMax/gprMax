"""Cross-check CST's final tetrahedra and visible wall groups in global coordinates."""

import json

import numpy as np
import pytest

from gprMax.toolboxes.cst import compare_mesh, read_geometry
from gprMax.toolboxes.cst.__main__ import main
from gprMax.toolboxes.cst.tetra import _slim
from tests.toolboxes._cst_models import body, box, dielectric
from tests.toolboxes.test_cst import _project


@pytest.fixture
def mesh(tmp_path):
    source = _project(
        tmp_path,
        dielectric("A", 2) + box("left", "A", (0, 0, 0), (4, 4, 4)) + box("right", "PEC", (2, 0, 0), (5, 4, 4)),
    )
    folder = tmp_path / "Result"
    folder.mkdir()
    (folder / "model.gex").write_text(r"""<MetaGeometryFile creator="TetMesher">
<Components>
  <Shape name="Components\part:left" material="A"><MeshGroup3D list="1"/></Shape>
  <Shape name="Components\part:right" material="PEC">
    <MeshGroup3D list="2 3"/>
    <MeshGroup2D><Pos list="81 82"/><Neg list="82"/><DS list=""/></MeshGroup2D>
  </Shape>
  <Shape name="Components\air_0:brick" material="air_0"><MeshGroup3D list="4"/></Shape>
</Components>
</MetaGeometryFile>""")
    pts = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [2, 0, 2], [2, 0, -2]], float)
    _slim(folder / "3d.slim", pts, [[1, 2, 3], [0, 1, 2]], [81, 82], [[0, 1, 2, 3], [0, 2, 1, 4]], [1, 4])
    return source, folder


def test_mesh_owner_and_wall_centres(mesh, capsys):
    path, folder = mesh
    main([str(path), "--geometry-only", "--compare-mesh", str(folder), "--probe", "0.003", "0.002", "0.002"])
    report = json.loads(capsys.readouterr().out)
    assert report["probes"][0]["solid"] == "part:right"
    assert report["mesh_comparison"] == {
        "tetrahedra": dict(samples=2, mismatches=0, examples=[]),
        "wall_triangles": dict(samples=1, mismatches=0, examples=[]),
    }


def test_mesh_mismatch_gives_positions_in_metres(mesh):
    path, folder = mesh
    labels = folder / "model.gex"
    labels.write_text(labels.read_text().replace('list="1"', 'list="5"').replace('list="4"', 'list="1 4"'))
    cells = compare_mesh(read_geometry(path), folder)["tetrahedra"]
    assert cells["mismatches"] == 1
    assert cells["examples"] == [dict(point_m=[0.0015, 0.0005, 0.0005], cst=None, importer="part:left")]


def test_check_handles_trailing_curvature_records_and_rejects_truncation(mesh):
    path, folder = mesh
    data = folder / "3d.slim"
    raw = data.read_bytes()
    data.write_bytes(raw.replace(b"\nend\n", b"\nEdgeCurvatureDataSets 0\nproperty uint64 dataSet_idx\nend\n"))
    assert compare_mesh(read_geometry(path), folder)["tetrahedra"]["samples"] == 2
    data.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="Truncated CST mesh"):
        compare_mesh(read_geometry(path), folder)


@pytest.mark.parametrize("inset,wrong_label", [(0, False), (0.05, False), (0, True)])
def test_inner_wall_chord_requires_three_matching_corners(tmp_path, inset, wrong_label):
    pytest.importorskip("OCP")
    tube = body("Cylinder", '.Axis "z"\n.OuterRadius "3"\n.InnerRadius "2"\n.Zrange "-1","3"')
    path = _project(tmp_path, tube + box("far", lo=(7, 7, 7), hi=(9, 9, 9)))
    label = "far" if wrong_label else "body"
    (tmp_path / "model.gex").write_text(f"""<MetaGeometryFile creator="TetMesher">
  <Shape name="part:{label}" material="PEC">
    <MeshGroup3D list="2"/>
    <MeshGroup2D><Pos list="81"/><Neg list=""/><DS list=""/></MeshGroup2D>
  </Shape>
  <Shape name="air" material="air_0"><MeshGroup3D list="4"/></Shape>
</MetaGeometryFile>""")
    # A triangle across the inside of a bore has a flat centre in air.
    vertices = [[2 - inset, 0, 0], [0, 2, 0], [0, 2, 2], [0, 0, 0]]
    _slim(tmp_path / "3d.slim", vertices, [[0, 1, 2]], [81], [[0, 1, 2, 3]], [4])
    stats = compare_mesh(read_geometry(path), tmp_path)["wall_triangles"]
    assert stats["samples"] == 1
    assert stats["mismatches"] == int(wrong_label or inset > 0)
    if inset:
        assert "projected" not in stats
        assert stats["examples"][0]["importer"] is None
    else:
        assert stats["projected"] == stats["linear_mismatches"] == 1
        assert stats["max_offset_m"] == pytest.approx((2 - np.hypot(2 / 3, 4 / 3)) * 1e-3)
        if wrong_label:
            assert stats["examples"][0]["importer"] == "part:body"
