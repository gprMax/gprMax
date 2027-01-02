"""Explicit global STEP hand-off. An electrical material is never inferred by colour."""

import json
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

import gprMax as g
from gprMax.toolboxes.cst import (
    build_scene,
    compare_step,
    read_geometry,
    read_project,
    read_step,
)
from gprMax.toolboxes.cst.__main__ import main
from testing.other_codes.cst.geometry import audit, generate
from testing.other_codes.cst.geometry.cases import (
    HEADER,
    PLANE_WAVE,
    crystal,
    slotted_board,
)
from tests.toolboxes._cst_models import box, model
from tests.toolboxes.test_cst import _project

pytest.importorskip("OCP")


@pytest.fixture
def assembly(tmp_path):
    # Emulate the flat, attributed STEP writer in CST. The STEP geometry is
    # produced by a different route from the replayed CST history below.
    shape = g.CADGeometry.box((0, 0, 0), (0.002, 0.004, 0.006))
    path = shape.write_step(tmp_path / "test.step")
    text = path.read_text()
    assert "MANIFOLD_SOLID_BREP(''" in text
    path.write_text(text.replace("MANIFOLD_SOLID_BREP(''", "MANIFOLD_SOLID_BREP('part|body'"))
    material = tmp_path / "test.materials.json"
    material.write_text(json.dumps({"part:body": {"material": "PEC", "volume_m3": 48e-9, "area_m2": 88e-6}}))
    return path, material


def test_final_step_uses_measured_material_and_preserves_solver(assembly, tmp_path):
    step, material = assembly
    source = _project(tmp_path, HEADER + "With Bending\n .Reset\n .Create\nEnd With\n" + PLANE_WAVE)
    with pytest.raises(ValueError, match="Unsupported CST block bending"):
        read_geometry(source)
    project = read_project(source, step=step, step_materials=material)
    assert project.geometry_source == "step"
    assert project.solids["part:body"].volume * 1e9 == pytest.approx(48)
    assert project.plane_wave is not None
    assert project.material_at((0.001, 0.002, 0.003)) == "PEC"
    spec = build_scene(project).dgtd_domain.make_spec()
    assert spec.solid_cad["solids"][-1][0] == "CADGeometry"
    assert read_project(source, step=step, step_materials=material) == project


def test_hf_uses_global_axes_and_step_round_trip_keeps_the_solid_frame(tmp_path):
    source = _project(tmp_path, HEADER + crystal("attached") + PLANE_WAVE)
    project = read_project(source)
    frame = project.solids["part:body"].frame
    assert frame.basis[0] == pytest.approx((0, -1, 0))
    assert frame.basis[1] == pytest.approx((1, 0, 0))
    step, mapping = project.write_step(tmp_path / "dielectric.step")
    replacement = read_project(source, step=step, step_materials=mapping)
    assert replacement.solids["part:body"].frame == frame
    for case in (project, replacement):
        material = case.materials["crystal"]
        assert [p["er"] for p in material["axes"]] == [2, 5, 3]
        assert material["coordinates"] == dict(
            reference="solid", representation="cartesian", applied="global Cartesian"
        )
        _, settings = build_scene(case).dgtd_domain.make_spec().solid_cad["solids"][-1]
        assert tuple(settings["material_ids"]) == ("crystal_x", "crystal_y", "crystal_z")


@pytest.mark.parametrize("frame", [{"origin": [1, 2, 3]}, {"origin": [0, 0, 0], "basis": [[1, 2, 3]] * 3}])
def test_reject_invalid_solid_frame_in_material_map(assembly, frame):
    step, _ = assembly
    with pytest.raises(ValueError, match="frame basis"):
        read_step(step, {"part:body": dict(material="PEC", frame=frame)})


def test_step_matches_metrics_position_and_intersection(assembly):
    step, _ = assembly
    report = compare_step(model(box()), step, intersection=True)["part:body"]
    assert report["dimension_match"] is True
    assert report["max_bound_error_m"] < 1e-12
    assert report["relative_symmetric_difference"] < 1e-12
    moved = model(box(lo=(1, 0, 0), hi=(3, 4, 6)))
    diff = compare_step(moved, step, intersection=True)["part:body"]
    assert diff["volume_error_m3"] < 1e-16
    assert diff["centroid_error_m"] == pytest.approx(0.001)
    assert diff["relative_symmetric_difference"] == pytest.approx(1)
    assert compare_step(model(box("other")), step) == {
        "part:body": {"missing": "history"},
        "part:other": {"missing": "step"},
    }


def test_nested_reference_export_and_audit_preserve_project_paths(assembly, tmp_path, capsys):
    step, material = assembly
    root = tmp_path / "projects"
    for folder, filename in (("first", "board.CST"), ("second", "board.cst")):
        directory = root / folder
        directory.mkdir(parents=True)
        path = _project(directory, HEADER + box()).rename(directory / filename)
        if folder == "second":
            path.with_suffix(".step").write_bytes(step.read_bytes())
            path.with_suffix(".materials.json").write_bytes(material.read_bytes())
    args = Namespace(trusted_directory=root, trusted_project=[], case=None, exclude_case=[], solve=False)
    inputs = generate._trusted_inputs(ArgumentParser(), args)
    assert [rel.as_posix() for _, rel in inputs] == ["first/board.CST", "second/board.cst"]
    with pytest.raises(SystemExit) as exc:
        audit.main([str(root)])
    assert exc.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["failures"] == 1
    assert report["projects"]["first/board.CST"]["failed"]
    assert not report["projects"]["second/board.cst"]["failed"]
    assert report["projects"]["second/board.cst"]["bodies"]["part:body"]["material_match"]


def test_reference_export_keeps_original_history_when_cst_resaves(tmp_path, monkeypatch):
    source = tmp_path / "board.CST"
    source.write_bytes(b"original")
    destination = tmp_path / "output" / source.name
    destination.parent.mkdir()
    closed = []

    def open_copy(name):
        work = Path(name)
        assert work.suffix == ".cst" and work.parent not in (source.parent, destination.parent)
        assert work.read_bytes() == b"original"
        work.write_bytes(b"upgraded")
        return SimpleNamespace(close=lambda: closed.append(work))

    def export(project, path):
        assert path == destination
        raise RuntimeError("Test STEP failure")

    monkeypatch.setattr(generate, "_export", export)
    with pytest.raises(RuntimeError, match="Test STEP failure"):
        generate.generate(SimpleNamespace(open_project=open_copy), destination, source=source)
    assert len(closed) == 1 and not closed[0].exists()
    assert source.read_bytes() == destination.read_bytes() == b"original"
    assert list(destination.parent.iterdir()) == [destination]


def test_step_detects_an_imprint_even_at_identical_volume_and_area(assembly):
    step, _ = assembly
    code = box() + box("tool", "PEC", (1, 1, 1), (4, 3, 5))
    project = model(code + 'Solid.Imprint "part:body","part:tool"\nSolid.Delete "part:tool"\n')
    diff = compare_step(project, step, intersection=True)["part:body"]
    assert diff["relative_symmetric_difference"] < 1e-12
    assert diff["area_error_m2"] < 1e-15
    assert not diff["entity_counts_match"]
    assert diff["history_entities"] == dict(faces=7, edges=16, vertices=12)
    assert diff["step_entities"] == dict(faces=6, edges=12, vertices=8)


def test_step_material_comparison_does_not_change_assignments(assembly):
    step, _ = assembly
    project = model(box())
    reference = {
        "part:body": dict(material="Cu", active=False, use_for_bounds=False, volume_m3=49e-9, cst_area_m2=90e-6)
    }
    diff = compare_step(project, step, materials=reference)["part:body"]
    assert diff["reference_material"] == "Cu"
    assert not diff["material_match"] and not diff["active_match"] and not diff["use_for_bounds_match"]
    assert diff["cst_area_m2_error"] == pytest.approx(2e-6)
    assert diff["cst_volume_m3_error"] == pytest.approx(1e-9)
    assert project.solids["part:body"].material == "PEC"
    assert project.solids["part:body"].active
    with pytest.raises(ValueError, match="material map mismatch"):
        compare_step(project, step, materials={"part:other": "PEC"})


def test_tolerant_intersection_still_reports_the_volume_difference(assembly):
    step, _ = assembly
    project = model(box(hi=(2.00005, 4, 6)))
    body = project.solids["part:body"]
    original = body.cad().bounds
    report = compare_step(project, step, intersection=True, intersection_tolerance=1e-7)["part:body"]
    assert report["intersection_tolerance_m"] == 1e-7
    assert report["relative_symmetric_difference"] == pytest.approx(0.00005 / 2.00005, rel=1e-5)
    assert body.cad().bounds == original
    with pytest.raises(ValueError, match="requires intersection"):
        compare_step(project, step, intersection_tolerance=1e-7)
    with pytest.raises(ValueError, match="non-negative"):
        compare_step(project, step, intersection=True, intersection_tolerance=-1)


def test_fallback_rejects_ambiguous_or_wrong_maps(assembly, tmp_path):
    step, _ = assembly
    with pytest.raises(ValueError, match="material map mismatch"):
        read_step(step, {"part:other": "PEC"})
    with pytest.raises(ValueError, match="volume_m3 mismatch"):
        read_step(step, {"part:body": dict(material="PEC", volume_m3=0)})
    with pytest.raises(ValueError, match="area_m2 mismatch"):
        read_step(step, {"part:body": dict(material="PEC", area_m2=45e-6)})
    with pytest.raises(ValueError, match="material name"):
        read_step(step, {"part:body": ""})
    with pytest.raises(ValueError, match="both step and step_materials"):
        read_geometry(_project(tmp_path, box()), step=step)
    assert read_step(step, {"part:body": "A"})["part:body"].material == "A"
    step.write_text(step.read_text().replace("part|body", ""))
    with pytest.raises(ValueError, match="Missing CST component"):
        read_step(step, {"part:body": "A"})


def test_cli_geometry_only_and_explicit_step(assembly, tmp_path, capsys):
    step, material = assembly
    path = _project(tmp_path, box())
    main([str(path), "--geometry-only", "--compare-step", str(step)])
    report = json.loads(capsys.readouterr().out)
    assert report["step_comparison"]["part:body"]["dimension_match"]
    assert "relative_symmetric_difference" not in report["step_comparison"]["part:body"]
    main([str(path), "--geometry-only", "--compare-step", str(step), "--compare-materials", str(material)])
    checked = json.loads(capsys.readouterr().out)["step_comparison"]["part:body"]
    assert checked["entity_counts_match"] and checked["material_match"]
    assert checked["cst_volume_m3_error"] < 1e-16
    with pytest.raises(SystemExit):
        main([str(path), "--geometry-only", "--compare-materials", str(material)])
    for tolerance in ("0", "2.5e-7"):
        main([str(path), "--geometry-only", "--compare-step", str(step), "--intersection-tolerance-m", tolerance])
        diff = json.loads(capsys.readouterr().out)["step_comparison"]["part:body"]
        assert diff["relative_symmetric_difference"] == pytest.approx(0, abs=1e-10)
        assert diff.get("intersection_tolerance_m", 0) == float(tolerance)
    with pytest.raises(SystemExit):
        main([str(path), "--geometry-only", "--intersection-tolerance-m", "0"])
    main(
        [
            str(path),
            "--geometry-only",
            "--step",
            str(step),
            "--step-materials",
            str(material),
            "--probe",
            "0.001",
            "0.001",
            "0.001",
        ]
    )
    output = capsys.readouterr().out
    assert "brep" not in output
    assert json.loads(output)["probes"][0]["material"] == "PEC"
    with pytest.raises(SystemExit):
        main([str(path), "--geometry-only", "--step", str(step)])


def test_step_writer_preserves_existing_files(tmp_path):
    path = tmp_path / "reference.step"
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        g.CADGeometry.box((0, 0, 0), (1, 1, 1)).write_step(path)
    assert path.read_bytes() == b"existing"


@pytest.mark.parametrize("mode,options", [("--inspect", []), ("--geometry-only", ["--resolved"])])
def test_cli_step_export_round_trip_and_clean_json(tmp_path, capfd, mode, options):
    from OCP.Message import Message

    source = _project(tmp_path, HEADER + slotted_board() + PLANE_WAVE)
    path = tmp_path / "assembly.step"
    material = tmp_path / "assembly.materials.json"
    levels = [p.GetTraceLevel() for p in Message.DefaultMessenger_s().Printers()]
    args = [str(source), mode, *options, "--export-step", str(path)]
    main(args)
    report = json.loads(capfd.readouterr().out)
    assert report["export"] == {"step": str(path), "materials": str(material)}
    solids = read_step(path, material)
    values = report["resolved" if options else "solids"]
    assert solids.keys() == values.keys()
    for key, s in solids.items():
        assert s.volume == pytest.approx(values[key]["volume_m3"], abs=1e-14)
        assert s.material == values[key]["material"]
    with pytest.raises(FileExistsError):
        main(args)
    assert levels == [p.GetTraceLevel() for p in Message.DefaultMessenger_s().Printers()]
    with pytest.raises(SystemExit):
        main([str(source), "--export-step", str(path)])


@pytest.mark.parametrize("resolved", [True, False])
def test_export_cst_assembly_matches_design_and_resolved_regions(tmp_path, resolved):
    source = _project(tmp_path, HEADER + slotted_board() + PLANE_WAVE)
    original = read_geometry(source)
    step, mapping = original.write_step(tmp_path / "board.step", resolved=resolved)
    expected = original.resolved_solids() if resolved else original.solids
    assert mapping == tmp_path / "board.materials.json"
    replay = read_project(source, step=step, step_materials=mapping)
    assert {k: s.material for k, s in replay.solids.items()} == {k: s.material for k, s in expected.items()}
    for name, solid in expected.items():
        assert replay.solids[name].volume == pytest.approx(solid.volume, abs=1e-15)
    assert bool(replay.overlaps) is not resolved
    if not resolved:
        reports = compare_step(original, step, intersection=True)
        assert max(d["relative_symmetric_difference"] for d in reports.values()) < 1e-8
    with pytest.raises(FileExistsError):
        original.write_step(step)
    with pytest.raises(FileExistsError):
        original.write_step(step.with_suffix(".stp"))
    assert not step.with_suffix(".stp").exists()


def test_export_inactive_transformed_copy_and_component_tree(tmp_path):
    code = (
        box()
        + """
Solid.SetUseForSimulation "part:body","False"
Solid.ChangeComponent "part:body","source/subassembly"
With Transform
 .Reset
 .Name "source/subassembly:body"
 .MultipleObjects "True"
 .Vector "4","0","0"
 .Transform "Shape","Translate"
End With
Solid.SetUseForSimulation "source/subassembly:body_1","True"
"""
    )
    source = _project(tmp_path, code)
    original = read_geometry(source)
    step, mapping = original.write_step(tmp_path / "enabled.step")
    replay = read_geometry(source, step=step, step_materials=mapping)
    assert replay.solid_order == original.solid_order == ["source/subassembly:body_1"]
    assert not replay.solids["source/subassembly:body"].active
    assert replay.material_at((0.001, 0.001, 0.001)) == "Vacuum"
    assert replay.material_at((0.005, 0.001, 0.001)) == "PEC"
    with pytest.raises(ValueError, match="boolean active"):
        read_step(step, {"part:body": {"material": "PEC", "active": "False"}})


def test_export_named_sheet_and_mixed_dimensions(tmp_path):
    code = box() + box("sheet", "PEC", (1, 1, 3), (4, 3, 3))
    code += 'Solid.Add "part:body","part:sheet"\n' + box("second", "Cu", (0, 0, 9), (1, 2, 9))
    original = model(code)
    step, mapping = original.write_step(tmp_path / "hybrid.stp")
    replay = read_step(step, mapping)
    assert replay["part:body"].hybrid
    assert replay["part:body"].cad().sheet_area == pytest.approx(4e-6)
    assert replay["part:second"].material == "Cu"
    assert replay["part:second"].cad().sheet_area == pytest.approx(2e-6)


def test_direct_cst_area_and_disabled_final_shape(assembly, tmp_path):
    step, _ = assembly
    measured = {"part:body": {"material": "PEC", "volume_m3": 48e-9, "cst_area_m2": 88e-6}}
    code = """
With Solid
 .Subtract "part:body","part:tool"
 .SetUseForSimulation "part:body","False"
End With
"""
    p = read_geometry(_project(tmp_path, code), step=step, step_materials=measured)
    assert not p.solids["part:body"].active
    assert p.material_at((0.001, 0.002, 0.003)) == "Vacuum"
    measured["part:body"]["cst_area_m2"] = 44e-6
    with pytest.raises(ValueError, match="cst_area_m2 mismatch"):
        read_step(step, measured)
