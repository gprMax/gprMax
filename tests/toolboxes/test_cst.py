"""Portable CST history, signal database, field-map and pattern checks."""

import json
import sqlite3
import struct
import zlib
from importlib.util import find_spec
from io import StringIO
from xml.etree import ElementTree as xml

import h5py
import numpy as np
import pytest
from scipy.constants import mu_0

from gprMax import DGTDMesh, DGTDVolumeDFT, EigenmodePort
from gprMax.toolboxes.cst import build_scene, publish, read_geometry, read_project
from gprMax.toolboxes.cst.archive import evaluate, read_history
from gprMax.toolboxes.cst.farfield import _deposit, display_mesh, farfield_entries

HISTORY = """
ChangeSolverType "HF Frequency Domain"
Solver.FrequencyRange "0.8*f", "1.2*f"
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
 .Xsymmetry "magnetic"
End With
With Solver
 .SetModeFreqFactor "0.5"
End With
With Material
 .Name "board"
 .Type "Normal"
 .Epsilon "4.4"
 .Kappa "0.001"
End With
With Brick
 .Name "block"
 .Component "patch"
 .Material "Vacuum"
 .Xrange "-width/2", "width/2"
 .Yrange "-4", "4"
 .Zrange "0", "1.6"
 .Create
End With
Solid.ChangeMaterial "patch:block", "board"
Solid.Rename "patch:block", "substrate"
Pick.PickFaceFromId "patch:substrate", "2"
With Extrude
 .Name "ground"
 .Component "patch"
 .Material "PEC"
 .Mode "Picks"
 .Height "0.1"
 .Create
End With
With Port
 .PortNumber "1"
 .Coordinates "Free"
 .Orientation "ymax"
 .NumberOfModes "1"
 .Xrange "-2", "2"
 .Yrange "4", "4"
 .Zrange "0", "2"
 .Create
End With
With Monitor
 .Name "pattern"
 .FieldType "Farfield"
 .Domain "Frequency"
 .Frequency "1.1*f"
 .Create
End With
"""


# A minimal pair of contacts with a rectangular port for the parser and mesher.
FACE_HISTORY = """
ChangeSolverType "HF Frequency Domain"
With Units
 .Geometry "mm"
 .Frequency "GHz"
End With
With Background
 .Type "Normal"
 .Mue "1"
End With
With Boundary
""" + "".join(f' .{a}{b} "expanded open"\n' for a in "XYZ" for b in ("min", "max")) + "End With\n"
for name, lo, hi in (("top", 2, 25), ("bottom", -25, -2)):
    FACE_HISTORY += f"""
With Brick
 .Name "{name}"
 .Component "contacts"
 .Material "PEC"
 .Xrange "-2","2"
 .Yrange "-2","2"
 .Zrange "{lo}","{hi}"
 .Create
End With
"""
FACE_HISTORY += """
Pick.AddEdge "-0.75","0","-2","0.75","0","-2"
Pick.AddEdge "-0.75","0","2","0.75","0","2"
With DiscreteFacePort
 .PortNumber "1"
 .Impedance "50"
 .SetP1 "True","0","0","-2"
 .SetP2 "True","0","0","2"
 .InvertDirection "False"
 .Create
End With
With FDSolver
 .AddSampleInterval "2","3","5","Equidistant","True"
End With
"""


def _record(name, payload, method):
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("ascii")
    data = zlib.compress(raw)[2:-4] if method == 8 else raw
    header = struct.pack(
        "<2xHH5IHH", 0, method, 0, 0, zlib.crc32(raw), len(data), len(raw), len(name), 0
    )
    return b"DE\x03\x04" + header + name + data


def _project(tmp_path, commands=HISTORY):
    parameters = {"parameters": [{"name": "F", "value": 2.5}, {"name": "width", "value": 8}]}
    history = {
        "general": {
            "length": "mm",
            "frequency": {"unit": "GHz", "minimum": 1, "maximum": 4},
        },
        "history": [{"type": "vba", "code": commands.splitlines()}],
    }
    path = tmp_path / "source.cst"
    path.write_bytes(
        _record(b"Model/Parameters.json", parameters, 0)
        + _record(b"Model/3D/ModelHistory.json", history, 8)
        + b"DE\x01\x02"
    )
    return path


def _text_history(commands, minimum="1"):
    return f"""'# MWS Version: Version 2015.3 - May 15 2015 -
'# length = mm
'# frequency = GHz
'# time = ns
'# frequency range: fmin = {minimum} fmax = 3.5

'@ construct café

'[VERSION]2015.3|24.0.2|20150515[/VERSION]
{commands}
""".replace("\n", "\r\n").encode("cp1252")


@pytest.mark.parametrize("parameters", [False, True])
def test_text_model_history_without_json(tmp_path, parameters):
    from tests.toolboxes._cst_models import box

    commands = box().strip() + '\nResulttree.EnableTreeUpdate(False)\nSolid.Rename "part:body","part:lid"'
    if parameters:
        params = _record(b"Model/Parameters.json", {"parameters": [{"name": "F", "value": 3}]}, 0)
    else:
        params = _record(b"Model/3D/Model.par", b"", 8)
    path = tmp_path / "source.cst"
    text = _text_history(commands, minimum="0.5 * f" if parameters else "1.5")
    path.write_bytes(params + _record(b"Model/3D/Model.mod", text, 8) + b"DE\x01\x02")
    _, history = read_history(path)
    (step,) = history["history"]
    assert step["version"] == "2015.3|24.0.2|20150515"
    assert step["caption"] == "construct café"
    assert step["code"] == commands.splitlines()
    project = read_geometry(path)
    assert project.band == (1.5e9, 3.5e9)
    assert list(project.solids) == ["part:lid"]
    assert project.solids["part:lid"].volume == pytest.approx(48e-9)


def test_text_model_history_validation_and_json_precedence(tmp_path):
    path = _project(tmp_path)
    modern = path.read_bytes()
    invalid = _record(b"Model/3D/Model.mod", b"\0", 0)
    path.write_bytes(invalid + modern)
    assert read_project(path).band == (2e9, 3e9)
    legacy = _record(b"Model/3D/Model.mod", _text_history(""), 0)
    for record, params, message in [
        (invalid, b"", "text CST Model.mod"),
        (legacy, b"unknown", "Model.par parameters"),
        (legacy[:-1] + b"!", b"", "integrity check"),
        (_record(b"Model/3D/Model.mod", b"Solid.DeleteAll\n", 8), b"", "outside a named history step"),
    ]:
        path.write_bytes(record + _record(b"Model/3D/Model.par", params, 0) + b"DE\x01\x02")
        with pytest.raises(ValueError, match=message):
            read_history(path)


def test_history_to_scene(tmp_path):
    from gprMax import NTFFAntennaPorts, NTFFFarField

    model = read_project(_project(tmp_path))
    assert model.band == (2e9, 3e9)
    assert model.mode_frequency == 2.5e9
    assert model.symmetry == dict(x="magnetic", y="none", z="none")
    assert model.materials["board"] == dict(er=4.4, mr=1, se=0.001, sm=0)
    assert model.solids["patch:substrate"].material == "board"
    np.testing.assert_allclose(model.solids["patch:ground"].lo, [-0.004, -0.004, -0.0001])
    assert model.ports[1].orientation == "ymax"
    np.testing.assert_allclose(model.ports[1].hi, [0.002, 0.004, 0.002])
    assert model.frequencies("farfield") == [2.75e9]
    assert not model.frequencies("efield", "hfield")
    from gprMax.dgtd.standalone import _objects

    def volumes():
        scene = build_scene(model, points=5)
        return [obj for obj in _objects(scene) if isinstance(obj, DGTDVolumeDFT)]

    assert volumes() == []
    objects = _objects(build_scene(model, points=5))
    ports = next(obj for obj in objects if isinstance(obj, NTFFAntennaPorts))
    pattern = next(obj for obj in objects if isinstance(obj, NTFFFarField))
    assert ports.port_ids == ("port1",) and ports.transform_id == pattern.transform_id
    assert {"directivity_dbi", "gain_dbi", "realized_gain_dbi"} <= set(pattern.outputs)
    model.monitors.update(e=("efield", 2.4e9), h=("hfield", 2.4e9), h2=("hfield", 2.5e9))
    (tetrahedral,) = volumes()
    assert tetrahedral.frequencies == (2.4e9, 2.5e9)
    assert tetrahedral.save_tetrahedra and tetrahedral.p1[0] == 0


@pytest.mark.parametrize("points", [4, 5])
def test_broadband_launch_uses_tracked_automatic_anchors(tmp_path, points):
    from gprMax.dgtd.modal_refinement import initial_frequencies
    from gprMax.dgtd.standalone import _objects
    from gprMax.eigenmode_config import EigenmodeBandSpec, EigenmodeTrackingConfig

    project = read_project(_project(tmp_path))
    scene = build_scene(project, points=points, duration=5e-9)
    port = next(obj for obj in _objects(scene) if isinstance(obj, EigenmodePort))
    anchors = port.kwargs["anchors"]
    assert anchors == "auto" and port.kwargs["tracking"] == "auto"
    assert port.kwargs["tracking_config"]["midpoint_refinement"]
    band = EigenmodeBandSpec("cst", *project.band, points, significant_range=(1.25e9, 3.75e9))
    frequencies = initial_frequencies(
        band, anchors, EigenmodeTrackingConfig(**port.kwargs["tracking_config"])
    )
    assert frequencies[0] <= 1.25e9 and frequencies[-1] >= 3.75e9
    assert set(band.dft_frequencies) <= set(frequencies)
    from gprMax import EigenmodeBand

    spec = next(obj.kwargs for obj in _objects(scene) if isinstance(obj, EigenmodeBand))
    assert spec["frequencies"] == (() if points == 5 else (2.75e9,))


def test_transient_limits_and_mesh_selection(tmp_path):
    from gprMax.toolboxes.cst import transient_settings
    from gprMax.toolboxes.cst.scene import _reference_pulse

    rules = """
With Solver
 .SteadyStateLimit "-50"
 .SteadyStateDurationType "Number of pulses"
 .NumberOfPulseWidths "12"
 .SteadyStateDurationTime "0.1"
 .RemoveAllStopCriteria
 .AddStopCriterion "All S-Parameters", "0.01", "2", "False"
End With
With FDSolver
 .AddStopCriterion "All S-Parameters", "0.01", "2", "Tet", "True"
End With
"""
    model = read_project(_project(tmp_path, HISTORY + rules))
    default = read_project(_project(tmp_path))
    assert transient_settings(model) == transient_settings(default)
    duration, automatic = transient_settings(model)
    pulse = _reference_pulse(*model.band)
    assert duration == 20 * (2 * pulse.chi + pulse.dt)
    assert round(duration * 1e9, 3) == 74.424  # Pulse limit for a compact 2 to 3 GHz model.
    assert automatic.interval == 0.5 / model.band[0]
    assert automatic.energy_tolerance == 1e-3
    assert automatic.dft_tolerance is None and automatic.consecutive == 3
    assert transient_settings(model, duration=20e-9, energy_db=None) == (20e-9, None)
    limit, policy = transient_settings(model, energy_db=-50, dft_tolerance=0.01, consecutive=4)
    assert limit > 8e-9
    assert policy.energy_tolerance == 1e-5 and policy.dft_tolerance == 0.01
    assert policy.interval == 0.5 / model.band[0] and policy.consecutive == 4
    assert transient_settings(model, energy_db=None) == (limit, None)
    for level in (0, 1, 2):
        solver = build_scene(
            model,
            duration=5e-9,
            energy_db=-50,
            dft_tolerance=0.01,
            consecutive=4,
            refinements=level,
        ).dgtd_domain.solver
        assert solver.convergence == policy
        assert (solver.mesh_refinement.max_passes if level else solver.mesh_refinement) == level
    for bad in (True, -1, 0.5, 3):
        with pytest.raises(ValueError, match="mesh refinements"):
            build_scene(model, refinements=bad)
    with pytest.raises(ValueError, match="time limit"):
        transient_settings(model, np.nan)
    with pytest.raises(ValueError, match="HF Frequency Domain"):
        read_project(_project(tmp_path, HISTORY.replace("HF Frequency Domain", "HF Time Domain")))


def test_round_trip_limit_matches_the_scene_and_inspection(tmp_path, capsys):
    from scipy.constants import c

    from gprMax import TimeWindow
    from gprMax.toolboxes.cst import __main__ as cli, transient_settings

    # Same band as the compact model, with a 1 m dielectric substrate.
    source = _project(tmp_path, HISTORY.replace('"-4", "4"', '"-500", "500"'))
    model = read_project(source)
    clearance = c / (4 * 2.5e9)
    # Include the port and ground, before the magnetic symmetry cut.
    diagonal = np.linalg.norm(np.array([0.008, 1, 0.0021]) + 2 * clearance)
    trip = 2 * diagonal * np.sqrt(4.4) / c
    limit, _ = transient_settings(model)
    assert limit == pytest.approx(10 * trip, abs=1e-18)
    for db in (-60, -120):
        scene = build_scene(model, pml_db=db)
        window = next(x for x in scene.single_use_objects if isinstance(x, TimeWindow))
        assert window.time == pytest.approx(10 * trip, abs=1e-18)

    cli.main([str(source), "--inspect"])
    info = json.loads(capsys.readouterr().out)
    limits = info["automatic_limits"]
    assert limits["round_trips"] == 10
    assert limits["diagonal_m"] == pytest.approx(diagonal)
    assert limits["domain_limit_s"] > limits["pulse_limit_s"]
    assert info["time_limit_s"] == limits["domain_limit_s"] == window.time
    assert transient_settings(model, duration=20e-9)[0] == 20e-9


def test_round_trip_speed_uses_only_assigned_bulk_media(tmp_path):
    from gprMax.toolboxes.cst.scene import _travel_index

    model = read_project(_project(tmp_path))
    model.materials["unused"] = dict(er=2500, mr=1)
    model.materials["board"] = dict(axes=[
        dict(er=2, mr=4),
        dict(er=2, mr=1, dispersion=dict(model="debye", er_delta=[2, 5])),
        dict(er=1, mr=1),
    ])
    assert _travel_index(model) == 6
    model.materials["board"] = dict(conductivity=5.8e7)
    assert _travel_index(model) == 1


def test_port_selection_and_array_drives(tmp_path):
    from gprMax import EigenmodeExcitation
    from gprMax.dgtd.standalone import _objects
    from gprMax.toolboxes.cst.project import source_channels

    second = "With Port" + HISTORY.split("With Port")[1].split("With Monitor")[0]
    second = (
        second.replace('PortNumber "1"', 'PortNumber "2"')
        .replace("ymax", "ymin")
        .replace('"4", "4"', '"-4", "-4"')
    )
    history = (HISTORY + second).replace('NumberOfModes "1"', 'NumberOfModes "2"')
    model = read_project(_project(tmp_path, history))
    assert source_channels(model) == [(1, 1), (1, 2), (2, 1), (2, 2)]
    model = read_project(
        _project(
            tmp_path,
            history
            + """
With FDSolver
 .ResetExcitationList
 .AddToExcitationList "1", "2"
 .AddToExcitationList "2", "1;2"
End With
""",
        )
    )
    assert source_channels(model) == [(1, 2), (2, 1), (2, 2)]
    scene = build_scene(model, drives={(1, 2): (1, 0, 0), (2, 1): (0.5, 90, 1e-10)})
    drives = [obj.kwargs for obj in _objects(scene) if isinstance(obj, EigenmodeExcitation)]
    assert len(drives) == 2
    assert drives[1]["phase_deg"] == 90 and drives[1]["delay_s"] == 1e-10
    with pytest.raises(ValueError, match="channel"):
        build_scene(model, source=(1, 3))


def test_plane_wave_direction_and_polarization(tmp_path):
    from gprMax import DiscretePlaneWaveAngles
    from gprMax.dgtd.plane_wave import wave_axes
    from gprMax.dgtd.standalone import _objects

    commands = (
        HISTORY.split("With Port")[0].replace('"magnetic"', '"none"')
        + """
With PlaneWave
 .Normal (1, 2, 3)
 .EVector "2", "-1", "0"
 .Store
End With
"""
        + "With Monitor"
        + HISTORY.split("With Monitor")[1]
    )
    model = read_project(_project(tmp_path, commands))
    scene = build_scene(model)
    wave = next(obj for obj in _objects(scene) if isinstance(obj, DiscretePlaneWaveAngles))
    k, e = wave_axes(wave)
    np.testing.assert_allclose(k, np.array([1, 2, 3]) / np.sqrt(14))
    np.testing.assert_allclose(e, np.array([2, -1, 0]) / np.sqrt(5), atol=1e-15)


def test_copper_and_conducting_dielectric(tmp_path):
    import gprMax as g
    from gprMax.dgtd.standalone import _objects

    commands = (
        HISTORY
        + """
With Material
 .Name "copper"
 .Type "Lossy metal"
 .Kappa "5.8e7"
 .Mue "1"
End With
Solid.ChangeMaterial "patch:ground", "copper"
"""
    )
    model = read_project(_project(tmp_path, commands))
    assert model.materials["board"]["se"] == 0.001
    assert model.solids["patch:ground"].material == "copper"
    (wall,) = (obj for obj in _objects(build_scene(model)) if isinstance(obj, g.SurfaceImpedance))
    assert wall.kwargs["conductivity"] == 58e6
    from gprMax.toolboxes.cst.scene import _reference_pulse

    low, high = wall.kwargs["fit_frequency_range"]
    pulse = _reference_pulse(*model.band)
    assert low < pulse.lower_stop and high > pulse.upper_stop
    with pytest.raises(ValueError, match="positive conductivity"):
        read_project(_project(tmp_path, commands.replace("5.8e7", "0")))
    with pytest.raises(ValueError, match="useroughness"):
        read_project(_project(tmp_path, commands.replace('.Mue "1"', '.UseRoughness "True"')))


@pytest.mark.parametrize(
    "option",
    [
        "--drive",
        "--source",
        "--round-trips",
        "--compare-refinements",
        "--anchors-ghz",
        "--face-thickness-mm",
        "--feed-radius-mm",
        "--load-radius-mm",
        "--feed-width-mm",
        "--feed-cylinder-radius-mm",
        "--load-cylinder-radius-mm",
        "--fixed-feed-mesh",
        "--pml-mm",
        "--max-size-mm",
        "--angular-step",
    ],
)
def test_cli_rejects_removed_options(option, capsys):
    from gprMax.toolboxes.cst.__main__ import main

    with pytest.raises(SystemExit) as error:
        main(["missing.cst", option])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("spectral", [False, True])
def test_refinement_report_and_time_limit(tmp_path, monkeypatch, capsys, spectral):
    from gprMax.toolboxes.cst import __main__ as cli
    from gprMax.toolboxes.cst import runner

    source = _project(tmp_path)
    target = tmp_path / "solved.cst"
    levels = []

    def solve(*, scenes, outputfile, **kwargs):
        refinement = scenes[0].dgtd_domain.solver.mesh_refinement
        level = refinement.max_passes if refinement else 0
        assert scenes[0].dgtd_domain.mesh.feed_refinement
        levels.append(level)
        with h5py.File(outputfile.with_suffix(".h5"), "w") as f:
            f.attrs.update(dt=1e-12, Iterations=101)
            mesh = f.create_group("dgtd")
            mesh.attrs.update(physical_tetrahedra=10 + level, mesh_sha256=f"m{level}")
            if level:
                info = mesh.create_group("mesh_refinement")
                info.attrs["base_mesh_sha256"] = "m0"
                for i in range(1, level + 1):
                    info.create_group(f"pass_{i}").attrs.update(
                        accepted=i == 1, reason="accepted" if i == 1 else "work budget exceeded",
                        candidate_mesh_sha256=f"m{i}", candidate_tetrahedra=100 * i,
                        candidate_dt=1e-12, work_ratio=1.5 * i, pilot_seconds=0.5,
                    )
            g = mesh.create_group("convergence")
            g.attrs.update(
                reason="converged" if level else "time_window",
                energy_db=-40,
                consecutive=3,
                eligible_after_s=1e-11,
                requested_samples=201 if level else 101,
            )
            g["time_s"] = [1e-10]
            g["relative_energy"] = [1e-6]
            if spectral:
                g.attrs["dft_tolerance"] = 1e-3
                g["relative_dft_change"] = [1e-4 if level else np.inf]
            g["consecutive_passes"] = [3 if level else 0]
        outputfile.with_name("simulation_sparameters.csv").write_text(
            "frequency_hz,source_port,source_mode,destination_port,destination_mode,"
            "S_real,S_imag,power_wave_valid,coefficient_valid\n"
            f"2e9,1,1,1,1,0.1,{level * 0.25},1,1\n"
            f"3e9,1,1,1,1,{level},0,1,{int(level > 0)}\n"
        )

    monkeypatch.setattr(runner.g, "run", solve)
    monkeypatch.setattr(runner, "_publish", lambda *args, **kwargs: target)
    cli.main(
        [
            str(source),
            "--output",
            str(target),
            "--refinements",
            "2",
        ]
    )
    assert levels == [2]
    directory = tmp_path / "solved" / "DGTD"
    assert json.loads((directory / "materials.json").read_text()) == read_project(source).materials
    report = json.loads((directory / "convergence.json").read_text())
    assert report["reason"] == "converged"
    assert report["dft_tolerance"] == (1e-3 if spectral else None)
    assert report["last_check"]["relative_dft_change"] == (1e-4 if spectral else None)
    assert not (directory / "mesh_comparison.json").exists()
    assert report["refinement"][0]["work_ratio"] == 1.5
    output = capsys.readouterr().out
    assert "Mesh refinement 1: accepted" in output and "100 candidate tetrahedra" in output
    assert "Mesh refinement 2: skipped (work budget exceeded)" in output
    assert "estimated work 3x" in output and "Final mesh: 12 physical tetrahedra" in output


def test_refuse_unknown_operations_and_corrupted_records(tmp_path):
    with pytest.raises(ValueError, match="Unsupported CST expression"):
        evaluate("__import__('os')", {})
    for operation in ("Add", "Subtract", "Intersect", "Insert"):
        with pytest.raises(ValueError, match="Unknown CST solid.*foo"):
            read_project(_project(tmp_path, HISTORY + f'Solid.{operation} "foo", "bar"'))
    error = (ValueError, "Zero-thickness") if find_spec("OCP") else (ImportError, "gprMax.*step")
    with pytest.raises(error[0], match=error[1]):
        read_project(_project(tmp_path, HISTORY.replace('"1.6"', '"0"')))
    with pytest.raises(ValueError, match="usesubvolume"):
        read_project(
            _project(
                tmp_path,
                HISTORY.replace("With Monitor", 'With Monitor\n .UseSubvolume "True"'),
            )
        )
    path = _project(tmp_path)
    path.write_bytes(path.read_bytes().replace(b'"value": 8', b'"value": 9'))
    with pytest.raises(ValueError, match="integrity"):
        read_project(path)


def _modes(path):
    with h5py.File(path, "w") as f:
        group = f.create_group("ports/1")
        group.attrs.update(normal_axis=1, plane_m=0.004, direction="+", CrossSectionFEMOrder=1)
        group["beta_rad_per_m"] = [[60.0], [70.0], [80.0]]
        group["vertices"] = np.array([[0, 4, 0], [2, 4, 0], [0, 4, 2]]) * 1e-3
        group["triangles"] = [[0, 1, 2]]
        group["barycentric"] = np.eye(3)
        group["mode_indices"] = [1]
        group["frequencies"] = [2e9, 2.5e9, 3e9]
        data = np.arange(1, 4)[:, None, None, None] * np.array([1, 3, 5])
        for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            group[f"fields/{component}/values"] = data * (1 + 2j)


@pytest.mark.parametrize("copy", [False, True])
def test_project_results_use_the_project_directory(tmp_path, monkeypatch, copy):
    from gprMax.toolboxes.cst import __main__ as cli, runner

    folder = tmp_path / "model files"
    folder.mkdir()
    source = _project(folder)
    original = source.read_bytes()
    output = folder / "new.version.cst" if copy else source
    root = output.with_suffix("")
    if not copy:
        root.mkdir()
        (root / "notes.txt").write_text("keep")

    def solve(*, outputfile, geometry_only, **kwargs):
        assert geometry_only
        assert outputfile.resolve() == root / "DGTD" / "simulation"
        _modes(outputfile.with_name("cst.modes.h5"))

    monkeypatch.setattr(runner.g, "run", solve)
    monkeypatch.chdir(tmp_path)
    if copy:
        assert runner.run_project(source, output, modes_only=True) == output
        assert not source.with_suffix("").exists()
    else:
        cli.main([str(source.relative_to(tmp_path)), "--modes-only"])
        assert (root / "notes.txt").read_text() == "keep"
    assert source.read_bytes() == output.read_bytes() == original
    assert (root / "DGTD" / "cst.modes.h5").is_file()
    assert (root / "Result" / "Model.res").is_file()
    assert not output.with_name(output.stem + "_dgtd").exists()


def test_output_options_in_help_and_command_line(tmp_path, capsys):
    from gprMax.toolboxes.cst import __main__ as cli

    with pytest.raises(SystemExit) as help_exit:
        cli.main(["--help"])
    assert help_exit.value.code == 0
    message = capsys.readouterr().out
    assert "--overwrite" in message and "antenna_1.cst" in message and "1%" in message
    source = _project(tmp_path)
    for args in (["--inspect"], ["--output", "other.cst"]):
        with pytest.raises(SystemExit) as conflict:
            cli.main([str(source), "--overwrite", *args])
        assert conflict.value.code == 2
    assert not source.with_suffix("").exists()


@pytest.mark.parametrize("existing", ["DGTD", "Result"])
def test_existing_results_get_numbered_project_pairs(tmp_path, monkeypatch, capsys, existing):
    from gprMax.toolboxes.cst import __main__ as cli, runner

    source = _project(tmp_path).rename(tmp_path / "test.model.cst")
    directory = source.with_suffix("") / existing
    directory.mkdir(parents=True)
    saved = directory / "saved"
    saved.write_bytes(b"keep")
    (tmp_path / "test.model_1.cst").write_bytes(b"other")
    (tmp_path / "test.model_2").mkdir()

    def solve(*, outputfile, **kwargs):
        _modes(outputfile.with_name("cst.modes.h5"))

    monkeypatch.setattr(runner.g, "run", solve)
    monkeypatch.setattr("sys.stdin", StringIO("\ninvalid\n2\n"))
    cli.main([str(source), "--modes-only"])
    message = capsys.readouterr().out
    assert f"1. Overwrite Result and DGTD in {source.with_suffix('')}" in message
    assert f"2. Save as {tmp_path / 'test.model_3.cst'}" in message
    assert "3. Exit" in message and message.count("Choose 1, 2 or 3") == 3
    assert f"Open {tmp_path / 'test.model_3.cst'} in CST." in message
    assert runner.run_project(source, modes_only=True, overwrite=False) == tmp_path / "test.model_4.cst"
    for suffix in (3, 4):
        copy = tmp_path / f"test.model_{suffix}.cst"
        assert copy.read_bytes() == source.read_bytes()
        assert (copy.with_suffix("") / "DGTD/cst.modes.h5").is_file()
        assert (copy.with_suffix("") / "Result/Model.res").is_file()
    assert (tmp_path / "test.model_1.cst").read_bytes() == b"other"
    assert not any((tmp_path / "test.model_2").iterdir())
    assert saved.read_bytes() == b"keep"
    assert list(source.with_suffix("").iterdir()) == [directory]


@pytest.mark.parametrize("reply", ["3\n", ""])
def test_exit_before_meshing_and_leave_results_alone(tmp_path, monkeypatch, capsys, reply):
    from gprMax.toolboxes.cst import __main__ as cli, runner

    source = _project(tmp_path)
    root = source.with_suffix("")
    (root / "Result").mkdir(parents=True)
    saved = root / "Result/old"
    saved.write_text("keep")
    monkeypatch.setattr(runner, "build_scene", lambda *a, **kw: pytest.fail("started meshing"))
    monkeypatch.setattr("sys.stdin", StringIO(reply))
    cli.main([str(source)])
    message = capsys.readouterr().out
    assert "Run cancelled" in message and "Open " not in message
    assert saved.read_text() == "keep"
    assert set(tmp_path.iterdir()) == {source, root}
    assert list(root.iterdir()) == [root / "Result"]


def test_inspect_skips_existing_results_prompt(tmp_path, monkeypatch, capsys):
    from gprMax.toolboxes.cst import __main__ as cli

    source = _project(tmp_path)
    (source.with_suffix("") / "DGTD").mkdir(parents=True)
    monkeypatch.setattr("builtins.input", lambda *args: pytest.fail("unexpected prompt"))
    cli.main([str(source), "--inspect"])
    assert json.loads(capsys.readouterr().out)["excitation_plan"]


@pytest.mark.parametrize("failure", [None, "solve", "export", "install"])
def test_overwrite_replaces_only_completed_results(tmp_path, monkeypatch, failure):
    from pathlib import Path

    from gprMax.toolboxes.cst import __main__ as cli, runner

    source = _project(tmp_path)
    original = source.read_bytes()
    root = source.with_suffix("")
    for name in ("Result", "DGTD", "Model"):
        (root / name).mkdir(parents=True)
        (root / name / "old").write_text(name)
    (root / "notes.txt").write_text("keep")

    def solve(*, outputfile, **kwargs):
        assert (root / "Result/old").is_file() and (root / "DGTD/old").is_file()
        if failure == "solve":
            raise RuntimeError("solve failed")
        _modes(outputfile.with_name("cst.modes.h5"))

    def fail_export(*args, **kwargs):
        raise RuntimeError("export failed")

    rename = Path.rename

    def fail_install(path, target):
        if target == root / "Result" and (path / "Model.res").exists():
            raise PermissionError("install failed")
        return rename(path, target)

    monkeypatch.setattr(runner.g, "run", solve)
    if failure == "export":
        monkeypatch.setattr(runner, "_publish", fail_export)
    if failure == "install":
        monkeypatch.setattr(Path, "rename", fail_install)
    if failure:
        with pytest.raises((RuntimeError, PermissionError), match=f"{failure} failed"):
            runner.run_project(source, modes_only=True, overwrite=True)
        for name in ("DGTD", "Result"):
            assert (root / name / "old").read_text() == name
    else:
        monkeypatch.setattr("sys.stdin", StringIO("1\n"))
        cli.main([str(source), "--modes-only"])
        assert (root / "DGTD/cst.modes.h5").is_file()
        assert (root / "Result/Model.res").is_file()
        assert not (root / "DGTD/old").exists() and not (root / "Result/old").exists()
    assert source.read_bytes() == original
    assert (root / "Model/old").read_text() == "Model"
    assert (root / "notes.txt").read_text() == "keep"
    assert {item.name for item in root.iterdir()} == {"DGTD", "Result", "Model", "notes.txt"}


def test_overwrite_rejects_files_in_place_of_directories(tmp_path, monkeypatch):
    from gprMax.toolboxes.cst import runner

    source = _project(tmp_path)
    saved = source.with_suffix("") / "Result"
    saved.parent.mkdir()
    saved.write_text("keep")
    monkeypatch.setattr(runner.g, "run", lambda **kwargs: pytest.fail("started solver"))
    with pytest.raises(FileExistsError, match="Result"):
        runner.run_project(source, overwrite=True)
    assert saved.read_text() == "keep"


@pytest.mark.parametrize("preset", (*DGTDMesh.presets, "very_coarse", "very-fine"))
def test_cst_mesh_presets(tmp_path, capsys, preset):
    from gprMax.toolboxes.cst import __main__ as cli

    source = _project(tmp_path)
    cli.main([str(source), "--inspect", "--mesh", preset])
    selected = json.loads(capsys.readouterr().out)["dgtd"]["mesh"]
    scene = build_scene(read_project(source), mesh=preset)
    assert selected == scene.dgtd_domain.mesh.preset == DGTDMesh(preset).preset


def test_inspect_dgtd_settings_without_creating_results(tmp_path, capsys):
    from gprMax.toolboxes.cst import __main__ as cli

    source = _project(tmp_path)
    cli.main(
        [
            str(source),
            "--inspect",
            "--mesh",
            "fine",
            "--pml-db",
            "-60",
            "--refinements",
            "1",
            "--duration-ns",
            "20",
            "--dft-tolerance",
            "0.0005",
            "--energy-db",
            "-50",
        ]
    )
    info = json.loads(capsys.readouterr().out)
    assert info["time_limit_s"] == pytest.approx(20e-9)
    assert info["automatic_limits"] is None
    dg = info["dgtd"]
    assert dg["field_order"] == 2 and dg["refinements"] == 1
    assert dg["mesh"] == "fine" and dg["pml_db"] == -60
    from scipy.constants import c, epsilon_0

    sigma = dg["pml_sigma_max_s_per_m"]
    assert np.exp(-sigma * dg["pml_m"] / (2 * c * epsilon_0)) == pytest.approx(1e-3)
    scene = build_scene(read_project(source), mesh="fine", pml_db=-60)
    from gprMax.dgtd.pml_profiles import Profiles
    from gprMax.dgtd.standalone import _objects

    profiles = Profiles(list(_objects(scene)))
    assert profiles.default.maximum == pytest.approx(sigma)
    assert profiles.port(1).maximum is None
    assert scene.dgtd_domain.mesh.preset == "fine"
    assert scene.dgtd_domain.mesh.max_size < build_scene(read_project(source)).dgtd_domain.mesh.max_size
    assert dg["convergence"]["energy_db"] == -50
    assert dg["convergence"]["dft_tolerance"] == 5e-4
    assert dg["convergence"]["consecutive"] == 3
    cli.main([str(source), "--inspect", "--no-convergence"])
    assert json.loads(capsys.readouterr().out)["dgtd"]["convergence"] is None
    assert not source.with_suffix("").exists()


def test_publish_mode_grid_and_complex_signal(tmp_path):
    source = _project(tmp_path)
    initial = source.read_bytes()
    target = tmp_path / "copy.cst"
    modes, csv = tmp_path / "modes.h5", tmp_path / "curve.csv"
    _modes(modes)
    csv.write_text(
        "frequency_hz,source_port,source_mode,destination_port,destination_mode,"
        "S_real,S_imag,power_wave_valid,coefficient_valid\n"
        "3e9,1,1,1,1,0.5,0.25,1,1\n"
        "2e9,1,1,1,1,0.1,-0.3,1,1\n"
        "2.5e9,1,1,1,1,nan,nan,0,0\n"
    )
    with pytest.warns(UserWarning, match="invalid scattering"):
        publish(source, target, modes=modes, scattering=[csv])
    assert source.read_bytes() == target.read_bytes() == initial
    result = tmp_path / "copy" / "Result"
    tree = (result / "Model.res").read_text()
    assert f"size=i:{tree.count('type=s:XYSIGNAL') + 2}\n" in tree
    assert r"Port Information\Gamma\1(1)" in tree
    assert r"Port Information\Effective Dielectric Constant\1(1)" in tree
    assert r"Balance\Balance [1]" in tree
    assert r"1D Results\S-Parameters\S1,1" in tree
    assert r"2D/3D Results\Port Modes\Port1\e1" in tree
    assert r"2D/3D Results\Port Modes\Port1\h1" in tree
    assert tree.count("type=s:MODEMAP") == 2 and "COLOURMAP" not in tree
    pmm = (result / "Port1_e1.pmm").read_bytes()
    assert struct.unpack_from("<i", pmm, 20)[0] == 3
    offsets = struct.unpack_from("<3i", pmm, len(pmm) - 12)
    assert [struct.unpack_from("<id", pmm, i) for i in offsets] == [
        (0, 2.5e9),
        (1, 2e9),
        (2, 3e9),
    ]
    assert (result / "Port1_e1(#0000).sct").is_file()
    meta = json.loads((result / "Port1_Info1(#0000).mmd").read_text())
    assert meta["port mode meta data"]["mode meta data"][0]["gamma imag (beta)"] == 70
    db = sqlite3.connect(result / "Storage.sdb")
    try:
        blob = db.execute("SELECT bData FROM SigData1").fetchone()[0]
    finally:
        db.close()
    assert struct.unpack("<3Q6d", blob) == (2, 8, 16, 2, 3, 0.1, -0.3, 0.5, 0.25)
    assert publish(source, target, modes=modes) == tmp_path / "copy_1.cst"
    assert (tmp_path / "copy_1/Result/Model.res").is_file()
    assert (result / "Storage.sdb").is_file()
    # A loose result folder without its .cst file can still hold valuable data.
    (tmp_path / "partial").mkdir()
    assert publish(source, tmp_path / "partial.cst", modes=modes) == tmp_path / "partial_1.cst"
    assert not any((tmp_path / "partial").iterdir())
    # A fresh export replaces only the viewer files, even when reading
    # the solver files in the same project.
    stored = tmp_path / "copy/DGTD/cst.modes.h5"
    stored.parent.mkdir()
    _modes(stored)
    assert publish(target, overwrite=True, modes=stored) == target
    assert stored.is_file() and (result / "Model.res").is_file()
    assert "Port Information" in (result / "Model.res").read_text()
    assert "S-Parameters" not in (result / "Model.res").read_text()


@pytest.mark.parametrize("active", [False, True])
def test_lossy_modal_coefficients_are_not_labelled_power_waves(tmp_path, active):
    source = _project(tmp_path)
    target = tmp_path / "lossy.cst"
    modes, csv = tmp_path / "modes.h5", tmp_path / "lossy.csv"
    _modes(modes)
    channels = (
        "port,mode,active_S_real,active_S_imag"
        if active else "source_port,source_mode,destination_port,destination_mode,S_real,S_imag"
    )
    ids = "1,1" if active else "1,1,1,1"
    csv.write_text(
        f"frequency_hz,{channels},power_wave_valid,coefficient_valid\n"
        f"2e9,{ids},0.1,-0.3,0,1\n"
        f"3e9,{ids},0.5,0.25,0,1\n"
    )
    with pytest.warns(UserWarning, match="DGTD Modal Coefficients"):
        publish(source, target, modes=modes, scattering=[csv], active=active)
    result = tmp_path / "lossy" / "Result"
    tree = (result / "Model.res").read_text()
    assert r"1D Results\DGTD Modal Coefficients" in tree
    assert "S-Parameters" not in tree
    with sqlite3.connect(result / "Storage.sdb") as db:
        blob = db.execute("SELECT bData FROM SigData1").fetchone()[0]
    assert struct.unpack("<3Q6d", blob) == (2, 8, 16, 2, 3, 0.1, -0.3, 0.5, 0.25)


def test_invalid_scattering_preserves_mode_results(tmp_path):
    source = _project(tmp_path)
    modes, csv = tmp_path / "modes.h5", tmp_path / "curve.csv"
    _modes(modes)
    csv.write_text(
        "frequency_hz,source_port,source_mode,destination_port,destination_mode,"
        "S_real,S_imag,power_wave_valid,coefficient_valid\n"
        "2e9,1,1,1,1,nan,nan,0,0\n"
    )
    with pytest.warns(UserWarning, match="without S-parameters"):
        publish(source, modes=modes, scattering=[csv])
    result = source.with_suffix("") / "Result"
    tree = (result / "Model.res").read_text()
    assert "S-Parameters" not in tree and tree.count("type=s:MODEMAP") == 2
    assert "Port Information" in (result / "Model.res").read_text()
    assert "S-Parameters" not in (result / "Model.res").read_text()


def test_conservative_huygens_scatter():
    u = np.array([1.0, 3.0, 6.0, 8.0])
    v = np.array([0.0, 1.0, 2.0])
    x, y = np.array([0.3, 4.5, 7.9]), np.array([0.5, 2.0, 1.8])
    samples = np.array([1 + 2j, -3j, 2.5])
    field = _deposit(u, v, x, y, samples)
    np.testing.assert_allclose(
        [field.sum(), (field * u).sum(), (field * v[:, None]).sum()],
        [samples.sum(), samples @ x, samples @ y],
    )


@pytest.mark.parametrize("symmetric", [False, True])
def test_farfield_monitor_and_poynting_power(tmp_path, symmetric):
    model = read_project(_project(tmp_path))
    if not symmetric:
        model.symmetry["x"] = "none"
    with h5py.File(tmp_path / "case.h5", "w") as f:
        f["frequencies"] = [2.75e9]
        f["far_field/pattern/radiated_power"] = [1.0]
        with pytest.raises(ValueError, match="surface DFT"):
            display_mesh(model, f)
        surf = f.create_group("surface_dft")
        normals = np.repeat(np.eye(3), 2, axis=0) * np.tile([-1, 1], 3)[:, None]
        surf["positions"] = normals * 0.015
        surf["normals"] = normals
        surf["area_weights"] = np.ones(6) * 1.0e-3
        surf["magnetic_current"] = np.roll(normals, 1, axis=1)[None, :, :].astype(complex)
        surf["electric_current"] = np.roll(normals, 2, axis=1)[None, :, :].astype(complex)
        mesh = display_mesh(model, f)
        (entry,) = farfield_entries(tmp_path, model, f, mesh, "1")
    assert "type=s:FARFIELD" in entry
    assert r"treepath=s:Farfields\pattern [1]" in entry
    b = (tmp_path / "pattern_1.ffm").read_bytes()
    assert b.startswith(b"**FarfieldMonitor**")
    fmt = "<19i4di13dqqi"
    header = struct.unpack_from(fmt, b, 31 + len("pattern"))
    assert header[12] == (11 if symmetric else 10)
    assert header[19:21] == (2.75e9, 1e9)
    shape = (len(mesh[0]) - (1 if symmetric else 2), len(mesh[1]) - 2, len(mesh[2]) - 2)
    assert header[-3:] == (0, np.prod(shape) - 1, 0)
    k = 31 + len("pattern") + struct.calcsize(fmt)
    power = 0.0
    for face in range(6):
        nu, nv = header[2 * face : 2 * face + 2]
        if symmetric and face == 0:
            assert nu == nv == 0
            continue
        data = np.frombuffer(b, dtype="<f4", count=8 * nu * nv, offset=k).reshape(8, nv, nu)
        k += 8 * nu * nv * 4
        eu, ev = data[:2] + 1j * data[2:4]
        bu, bv = data[4:6] + 1j * data[6:8]
        lengths = [0.015 if symmetric else 0.03, 0.03, 0.03]
        du = lengths[(face // 2 + 1) % 3] / (nu - 1)
        dv = lengths[(face // 2 + 2) % 3] / (nv - 1)
        # Half-width dual cells at the limits of each face.
        w = np.ones((nv, nu))
        w[[0, -1], :] *= 2
        a = (w * eu * bv.conj()).real.sum()
        w[:] = 1
        w[:, [0, -1]] *= 2
        bpart = (w * ev * bu.conj()).real.sum()
        power += (1 if face % 2 else -1) * (a - bpart) / (du * dv)
    assert k == len(b)
    assert power * (2 if symmetric else 1) / (2 * mu_0) == pytest.approx(1.0, abs=2e-5)


def test_frequency_template_and_native_tetrahedra(tmp_path):
    from gprMax.dgtd.reference import ReferenceTet

    modes = tmp_path / "modes.h5"
    _modes(modes)
    history = HISTORY.replace('"Farfield"', '"Efield"')
    target = tmp_path / "view.cst"
    source = _project(tmp_path, history)
    with h5py.File(tmp_path / "solution.h5", "w") as f:
        g = f.create_group("dgtd")
        g.attrs.update(physical_tetrahedra=2, geometry_order=1)
        g["vertices"] = (
            np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 1], [0, 0, -1], [0, 0, 2]]) * 1e-3
        )
        # One reversed cell and an auxiliary guide cell.
        g["tet"] = [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]]
        g["tet_names"] = [b"board", b"free_space"]
        g["tet_group"] = [0, 1, 1]
        x = f.create_group("volume_dft/volume1")
        x["frequency"] = [2.75e9]
        for a in "xyz":
            x[a] = [0.0, 0.001]
        t = x.create_group("tetrahedra")
        t["element_id"] = [0, 1]
        t["barycentric"] = ReferenceTet(2).nodes
        field = np.arange(60).reshape(1, 2, 10, 3) * (1.0 + 2j)
        for j, a in enumerate("xyz"):
            t["E" + a] = field[..., j]
    publish(source, target, modes=modes, solution=tmp_path / "solution.h5")
    assert target.read_bytes() == source.read_bytes()
    result = tmp_path / "view/Result"
    index = (result / "Model.res").read_text()
    assert "type=s:EFIELD3D_TET" in index
    assert "HFIELD3D" not in index
    slim = (result / "3d.slim").read_bytes()
    header = slim[: slim.index(b"end\n")]
    assert b"element node 5\n" in header and b"element tetrahedron 2\n" in header
    assert (result / "meshrelated.info").is_file()
    assert b"element triangle 1" in (result / "Port1.slim").read_bytes()
    pmm = (result / "Port1_e1.pmm").read_bytes()
    assert struct.unpack_from("<2i", pmm, 16) == (16, 3)
    sct = (result / "Port1_e1(#0000).sct").read_bytes()
    assert struct.unpack_from("<d", sct, 109) == (2.5e9,)
    assert struct.unpack_from("<d", (result / "Port1_eInfo1(#0000).pmf").read_bytes(), 328) == (
        2.5e9,
    )
    modal = np.frombuffer(sct, dtype="<c16", offset=450 + 4 + 3 * 3 * 8).reshape(6, 3)
    # Positive normal requires swapping the last two vertices in this example.
    np.testing.assert_allclose(modal[:, 0], np.array([2, 10, 6, 8, 4, 6]) * (1 + 2j))
    assert "Tetrahedral" in (result / "Model.mss").read_text()
    geometry = xml.parse(result / "model.gex")
    assert geometry.find("MeshType").get("type") == "TETRAHEDRAL"
    # An unassigned SLIM volume displays as zero field throughout the air.
    cells = np.frombuffer(slim[-2 * 5 * 4 :], dtype="<i4").reshape(2, 5)
    for uid, name in zip(cells[:, 4], ["board", "Vacuum"]):
        shape = geometry.find(f"./Components/Shape[@material='{name}']")
        assert shape.get("visible") == "1"
        assert shape.find("MeshGroup3D").get("list") == str(uid)
        assert geometry.find(f"./Materials/Material[@name='{name}']") is not None
    (m3t,) = result.glob("*.m3t")
    b = m3t.read_bytes()
    assert struct.unpack_from("<3i", b, 26) == (2, 3, 10)
    assert struct.unpack_from("<3i", b, 38) == (-1, 1, 1)
    assert struct.unpack_from("<d", b, 74) == (2.75e9,)
    fields = np.frombuffer(b, dtype="<f4", offset=247).reshape(2, 2, 10, 3)
    # CST orders the four corners first. DG uses simplex multi-indices.
    np.testing.assert_array_equal(fields[0, 0, :, 0], [0, 12, 21, 27, 3, 6, 9, 15, 18, 24])
    np.testing.assert_array_equal(fields[0, 1, :4, 0], [42, 30, 51, 57])
    # The x-directed midpoint shared by these two elements retains both
    # tangential traces, even though the second tetrahedron was reoriented.
    np.testing.assert_array_equal(fields[0, :, 4, 0], [3, 33])
    np.testing.assert_array_equal(fields[1], 2 * fields[0])


def test_solver_method_and_uniform_frequency_grid(tmp_path):
    commands = (
        HISTORY
        + """
With FDSolver
 .SetMethod "Tetrahedral", "Discrete samples only"
 .ResetSampleIntervals "all"
 .AddSampleInterval "2","3","7","Equidistant","False"
 .AddSampleInterval "2.5","2.5","1","Single","True"
End With
"""
    )
    model = read_project(_project(tmp_path, commands))
    assert model.sweep_points == 7
    with pytest.raises(ValueError, match="tetrahedral"):
        read_project(_project(tmp_path, commands.replace("Tetrahedral", "Hexahedral")))


@pytest.mark.parametrize("series", [True, False])
@pytest.mark.parametrize(
    "r,l,c",
    [
        (50, 0, 0),
        (50, 0, 2e-12),
        (50, 3e-9, 0),
        (10, 3e-9, 2e-12),
        (150, 3e-9, 2e-12),
        (0, 3e-9, 2e-12),
        (0, 3e-9, 0),
    ],
)
def test_cst_lumped_network_admittance(series, r, l, c):
    from gprMax.network_ports import RationalNetworkModel
    from gprMax.toolboxes.cst.terminals import Terminal, admittance

    f = np.array([1e9, 1.7e9, 4e9])
    s = 2j * np.pi * f
    terminal = Terminal((0, 0, 0), (0, 0, 1), r, l, c, series)
    model = RationalNetworkModel("load", **admittance(terminal))
    if series:
        expected = 1 / (r + s * l + (1 / (s * c) if c else 0))
    else:
        expected = (1 / r if r else 0) + s * c + (1 / (s * l) if l else 0)
    np.testing.assert_allclose(model.admittance(f), expected, rtol=1e-12)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_automatic_line_feed_orientation(axis):
    from scipy.constants import c

    from gprMax.toolboxes.cst.project import Project
    from gprMax.toolboxes.cst.terminals import Terminal, resolve_feeds

    p1 = (0.002, 0.003, 0.004)
    p2 = tuple(np.asarray(p1) - 0.004 * np.eye(3)[axis])
    model = Project({}, (2e9, 3e9), discrete={1: Terminal(p1, p2, 50)})
    feed = resolve_feeds(model)["cst_gap_1"]
    assert feed.line and feed.width is None
    assert (feed.axis, feed.start, feed.end) == (axis, p1, p2)
    lo, hi = feed.bounds
    radius = c / (100 * model.band[1])
    np.testing.assert_allclose(hi - lo, np.where(np.arange(3) == axis, 0.004, 2 * radius))
    np.testing.assert_allclose(hi + lo, np.add(p1, p2))
    model.band = (2e9, 6e9)
    assert resolve_feeds(model)["cst_gap_1"].radius == pytest.approx(radius / 2)


def test_automatic_line_on_round_contacts_and_beside_a_load(tmp_path):
    from gprMax.toolboxes.cst.project import Solid
    from gprMax.toolboxes.cst.terminals import Terminal, resolve_feeds

    arm = Solid("arm", "PEC", (-.002, -.002, .002), (.002, .002, .025),
                kind="cylinder", axis=2, radius=.002)
    wire = Terminal((.0006, .0008, -.002), (.0006, .0008, .002), 50)
    model = read_project(_project(tmp_path))
    model.solids = {"arm": arm}
    model.ports.clear()
    model.symmetry = dict.fromkeys("xyz", "none")
    model.discrete = {1: wire}
    line = resolve_feeds(model)["cst_gap_1"]
    assert line.radius == pytest.approx(.00025)
    assert line.support == pytest.approx(.0009)
    model.loads = [Terminal((-.0006, .0008, -.002), (-.0006, .0008, .002), 100)]
    with pytest.warns(UserWarning):
        domain = build_scene(model).dgtd_domain
    planned = resolve_feeds(model)["cst_gap_1"]
    assert planned.radius == pytest.approx(.00015)
    assert domain.make_spec().terminal_columns[0][2:] == pytest.approx((planned.radius, planned.support))


def test_feed_refinement_report(tmp_path, capsys):
    from gprMax.toolboxes.cst.diagnostics import write_summary

    with h5py.File(tmp_path / "simulation.h5", "w") as f:
        f.attrs.update(dt=1e-12, Iterations=101)
        mesh = f.create_group("dgtd")
        mesh.attrs.update(physical_tetrahedra=12, mesh_sha256="improved")
        mesh.create_group("feed_refinement").attrs.update(
            accepted=True,
            reason="accepted",
            base_tetrahedra=10,
            work_ratio=1.25,
        )
    write_summary(tmp_path)
    assert "Feed sizing: accepted" in capsys.readouterr().out
    report = json.loads((tmp_path / "convergence.json").read_text())
    assert report["feed_refinement"] == dict(
        accepted=True, reason="accepted", base_tetrahedra=10, work_ratio=1.25
    )


def test_automatic_line_feed_fits_contact_and_terminal_spacing():
    from gprMax.toolboxes.cst.project import Project, Solid
    from gprMax.toolboxes.cst.terminals import Terminal, feed_report, resolve_feeds

    # A 4 mm gap between two 4 mm square dipole arms. The shunt is 1 mm
    # from the drive. Each circular support leaves 10% clearance.
    port = Terminal((0, 0, -0.002), (0, 0, 0.002), 50)
    load = Terminal((0.001, 0, 0.002), (0.001, 0, -0.002), 100)
    arm = Solid("arm", "PEC", (-0.002, -0.002, 0.002), (0.002, 0.002, 0.025))
    model = Project({}, (2e9, 3e9), solids={"arm": arm}, discrete={1: port}, loads=[load])
    drive, shunt = "cst_gap_1", "cst_load_gap_1"
    info = feed_report(model)
    for gap in (drive, shunt):
        assert info[gap]["radius"] == pytest.approx(0.000125)
        assert info[gap]["support"] == pytest.approx(0.00045)
        assert info[gap]["limited_by"].startswith("spacing")
        assert info[gap]["initial_radius_m"] > info[gap]["radius"]
    model.loads = [port]
    with pytest.raises(ValueError, match="overlaps"):
        resolve_feeds(model)
    model.loads = [Terminal((0.0015, 0, 0.002), (0.0015, 0, -0.002), 100)]
    gap = resolve_feeds(model)[shunt]
    assert gap.radius == pytest.approx(0.000125)
    assert gap.limited_by == "contact with arm"
    assert gap.bounds[1][0] < arm.hi[0]


def test_discrete_line_and_passive_load(tmp_path, capsys):
    import gprMax as g
    from gprMax.dgtd.standalone import _objects
    from gprMax.toolboxes.cst.project import source_channels

    commands = (
        HISTORY.split("With Port")[0].replace('"magnetic"', '"none"')
        + """
With DiscretePort
 .PortNumber "3"
 .Type "SParameter"
 .Impedance "75"
 .SetP1 "False","0","0","2"
 .SetP2 "False","0","0","3"
 .Create
End With
With LumpedElement
 .SetType "RLCSerial"
 .SetR "25"
 .SetL "1e-9"
 .SetC "2e-12"
 .SetP1 "False","2","0","2"
 .SetP2 "False","2","0","3"
 .Create
End With
"""
    )
    model = read_project(_project(tmp_path, commands))
    assert source_channels(model) == [(3, 1)]
    assert model.loads[0].series
    from scipy.constants import c

    from gprMax.toolboxes.cst.__main__ import main

    with pytest.warns(UserWarning, match="finite-radius lines"):
        scene = build_scene(model)
    assert scene.dgtd_domain.mesh.feed_refinement
    objects = list(_objects(scene))
    load = next(o for o in objects if isinstance(o, g.NetworkTerminal))
    assert load.gap is None and load.polarisation == "z"
    feed = next(o for o in objects if isinstance(o, g.TransmissionLine))
    assert feed.gap is None and feed.resistance == 75
    assert feed.p2 == model.discrete[3].p2 and load.p2 == model.loads[0].p2
    assert feed.radius == load.radius == "auto"
    radius = c / (100 * model.band[1])
    assert not any(d.get("tag") for _, d in scene.dgtd_domain.solids)
    with pytest.warns(UserWarning):
        refined = build_scene(model, refinements=2, mesh="fine")
    assert refined.dgtd_domain.mesh.feed_refinement
    assert refined.dgtd_domain.solids == scene.dgtd_domain.solids

    source = _project(tmp_path, commands)
    main([str(source), "--inspect"])
    info = json.loads(capsys.readouterr().out)["feeds"]
    assert set(info) == {"cst_gap_3", "cst_load_gap_1"}
    for item in info.values():
        assert item["shape"] == "line"
        assert item["initial_radius_m"] == pytest.approx(radius)
        assert "width" not in item and item["radius"] == pytest.approx(0.002 / 8)
        assert item["fmax_hz"] == model.band[1]
        assert item["nominal_area_m2"] == pytest.approx(np.pi * item["radius"]**2)
    voltage = commands.replace("SParameter", "Voltage").replace(
        '.Impedance "75"', '.InvertDirection "True"'
    )
    voltage = voltage.replace('.SetL "1e-9"', '.SetL "0"').replace('.SetC "2e-12"', '.SetC "0"')
    with pytest.warns(UserWarning):
        scene = build_scene(read_project(_project(tmp_path, voltage)))
    sources = [o for o in _objects(scene) if isinstance(o, g.VoltageSource)]
    assert len(sources) == 2 and all(o.gap is None for o in sources)
    assert next(o for o in sources if o.resistance == 0).point[2] == pytest.approx(.003)
    drive = next(
        o for o in _objects(scene) if isinstance(o, g.Waveform) and o.kwargs["id"] == "cst_line_3"
    )
    assert drive.kwargs["amp"] == 1  # The reversed endpoints carry the sign.
    with pytest.raises(ValueError, match="axis-aligned"):
        read_project(_project(tmp_path, commands.replace('"0","0","3"', '"1","0","3"')))


@pytest.mark.parametrize("reversed_sheet", [None, 2, 7])
def test_discrete_power_wave_normalization(tmp_path, reversed_sheet):
    from gprMax.toolboxes.cst.curves import read_scattering
    from gprMax.toolboxes.cst.project import Project
    from gprMax.toolboxes.cst.terminals import Terminal, terminal_column

    project = Project(
        {},
        (1e9, 2e9),
        discrete={},
    )
    for port, resistance in [(2, 50), (7, 200)]:
        a, b = (port, 0, 0), (port, 0, 1)
        if port == reversed_sheet:
            project.discrete[port] = Terminal(b, a, resistance, face_axis=0, face_width=0.5)
        else:
            project.discrete[port] = Terminal(a, b, resistance)
    with h5py.File(tmp_path / "simulation.h5", "w") as f:
        for i, port in enumerate((2, 7), 1):
            line = f.create_group(f"tls/tl{i}")
            line.attrs.update(MeshFrequencyLimit=1.6e9, NyquistFrequency=5e10)
            if port == reversed_sheet:
                line.attrs["GapSheetGroup"] = f"cst_gap_{port}"
            line["time"] = np.arange(32) * 1e-11
            pulse = np.eye(1, 32, 4).ravel()
            if reversed_sheet == 2:
                pulse *= -1  # A named sheet drive uses the positive mesh axis.
            line["Vinc"] = pulse if i == 1 else 0 * pulse
            line["Vtotal"] = 1.25 * pulse if i == 1 else 1.5 * np.roll(pulse, 3)
    terminal_column(tmp_path, project, [2], 3)
    series, omitted, modal = read_scattering([tmp_path / "simulation_sparameters.csv"])
    assert not modal
    assert omitted == 0  # The 2 GHz bin exceeds the mesh guideline.
    # Reflection is invariant. Transmission has a 30 ps delay, and
    # reversing either port adds half a cycle at every frequency.
    freq = np.array([1., 1.5, 2.])
    phase = np.exp(-2j * np.pi * freq * 1e9 * 3e-11)
    transmitted = (-0.75 if reversed_sheet else 0.75) * phase
    for port, expected in [(2, np.full(3, 0.25)), (7, transmitted)]:
        np.testing.assert_allclose(
            series[port, 1, 2, 1], np.column_stack((freq, expected.real, expected.imag)), atol=1e-14
        )


def test_discrete_port_keeps_sampling_and_weak_source_checks(tmp_path):
    from gprMax.toolboxes.cst.curves import read_scattering
    from gprMax.toolboxes.cst.project import Project
    from gprMax.toolboxes.cst.terminals import Terminal, terminal_column

    port = Terminal((0, 0, 0), (0, 0, 1), 50)
    project = Project({}, (1e9, 3e9), discrete={1: port})
    with h5py.File(tmp_path / "simulation.h5", "w") as f:
        line = f.create_group("tls/tl1")
        line.attrs.update(MeshFrequencyLimit=0., NyquistFrequency=2e9)
        t = np.arange(32) / 4e9
        drive = np.cos(2 * np.pi * 1e9 * t)
        line["time"], line["Vinc"], line["Vtotal"] = t, drive, 1.25 * drive
    terminal_column(tmp_path, project, [1], 3)
    series, omitted, _ = read_scattering([tmp_path / "simulation_sparameters.csv"])
    # No incident signal at 2 GHz. The 3 GHz alias lies above Nyquist.
    assert omitted == 2
    np.testing.assert_allclose(series[1, 1, 1, 1], [[1, 0.25, 0]], atol=1e-14)


def test_cst_saved_drives_and_synthetic_array(tmp_path):
    from scipy.constants import c

    from gprMax.toolboxes.cst.arrays import array_factor

    commands = (
        HISTORY
        + """
With CombineResults
 .SetLabel "pair"
 .SetExcitationValues "port","1","1","1","90"
 .Run
End With
With FarfieldArray
 .Reset
 .UseArray (True)
 .Arraytype ("rectangular")
 .XSet (2, 20, 0)
 .SetList
End With
"""
    )
    model = read_project(_project(tmp_path, commands))
    assert model.combinations == [("pair", [(1, 1, 1.0, 90.0)])]
    angles = np.array([0.0, 90.0])
    expected = [2, 0]
    np.testing.assert_allclose(
        array_factor(model, c / 0.04, angles, angles * 0), expected, atol=1e-12
    )
    edit = commands.replace('.Arraytype ("rectangular")', '.Arraytype ("edit")').replace(
        ".SetList", ".Antenna (0,0,0,1,0)\n .Antenna (20,0,0,1,0)"
    )
    np.testing.assert_allclose(
        array_factor(read_project(_project(tmp_path, edit)), c / 0.04, angles, angles * 0),
        expected,
        atol=1e-12,
    )


def test_quadrature_discrete_pulse():
    from gprMax.toolboxes.cst.terminals import _dft, _phased_pulse

    times = np.arange(0, 7e-9, 1e-12)
    f = 2e9

    def spectrum(phase, delay):
        wave = _phased_pulse(f, 1, phase, delay)
        return _dft(np.array([wave(t) for t in times]), times, [f])[0]

    np.testing.assert_allclose(spectrum(90, 0) / spectrum(0, 0), 1j, atol=2e-3)
    np.testing.assert_allclose(spectrum(90, 0.25 / f) / spectrum(0, 0), 1, atol=2e-3)


@pytest.mark.parametrize(
    "kind,properties",
    [
        ("Sphere", ".CenterRadius (1)\n .Center (2,1,3)"),
        (
            "Cylinder",
            '.Axis ("y")\n .OuterRadius "1"\n .Xcenter "2"\n .Zcenter "3"\n .Yrange "0","2"',
        ),
    ],
)
def test_round_scatterer(tmp_path, kind, properties):
    from gprMax.toolboxes.cst.native import _round_surface

    commands = (
        HISTORY.split("With Material")[0].replace('"magnetic"', '"none"')
        + f"""
With {kind}
 .Name ("object")
 .Component ("scatter")
 .Material ("PEC")
 {properties}
 .Segments "0"
 .Create
End With
With PlaneWave
 .Store
End With
"""
    )
    model = read_project(_project(tmp_path, commands))
    solid = model.solids["scatter:object"]
    np.testing.assert_allclose(solid.centre, [0.002, 0.001, 0.003])
    assert solid.radius == 0.001
    scene = build_scene(model, mesh="fine")
    assert {k for k, _ in scene.dgtd_domain.solids} == {"CADGeometry"}
    assert scene.dgtd_domain.solids[-1][1]["brep"] == solid.cad().brep
    assert scene.dgtd_domain.mesh.sizing(model.band[1]).curvature_points == 28
    points, triangles = _round_surface(solid)
    a, b, c = (points[triangles] - solid.centre).transpose(1, 0, 2)
    assert np.all((np.cross(b - a, c - a) * a).sum(axis=1) > 0)
    if find_spec("OCP"):
        faceted = read_project(_project(tmp_path, commands.replace('Segments "0"', 'Segments "10"')))
        prism = next(iter(faceted.solids.values()))
        assert prism.kind == "cad"
        assert 0 < prism.volume < solid.volume
        with pytest.raises(ValueError, match="segment count"):
            read_project(_project(tmp_path, commands.replace('Segments "0"', 'Segments "2"')))


def test_voltage_is_not_a_power_wave(tmp_path):
    import gprMax as g

    commands = (
        HISTORY.split("With Port")[0].replace('"magnetic"', '"none"')
        + """
With DiscretePort
 .PortNumber "4"
 .Type "Voltage"
 .Voltage "2"
 .SetP1 "False","0","0","2"
 .SetP2 "False","0","0","3"
 .Create
End With
"""
    )
    model = read_project(_project(tmp_path, commands))
    assert model.voltage_port == 4
    with pytest.warns(UserWarning, match="finite-radius lines"):
        scene = build_scene(model)
    source = next(o for o in scene.dgtd_domain.children if isinstance(o, g.VoltageSource))
    assert source.resistance == 0 and source.id == "cst_line_4"
    assert source.gap is None and source.p2 == model.discrete[4].p2


def test_discrete_signals_use_peak_voltage_and_current_into_the_model():
    from gprMax.toolboxes.cst.project import Project
    from gprMax.toolboxes.cst.signals import balance_signals, discrete_signals, voltage_signals
    from gprMax.toolboxes.cst.terminals import Terminal

    terminals = {p: Terminal((p, 0, 0), (p, 0, 1), z) for p, z in ((1, 50), (2, 200))}
    project = Project({}, (1e9, 2e9), discrete=terminals)
    curves = {(1, 1, 1, 1): [(1, 0, 0.25)], (2, 1, 1, 1): [(1, 0.5, 0)]}
    data = {(label, unit): y[0] for _, label, _, y, unit in discrete_signals(project, curves, False)}
    assert data["ZRef 2(1)", "Ohm"] == 200
    v, i = data["Port 1 [1]", "V"], data["Port 1 [1]", "A"]
    assert v == 10 + 2.5j
    assert i == pytest.approx(0.2 - 0.05j)
    assert data["Zin1", "Ohm"] == pytest.approx(v / i)
    assert data["Port 2 [1]", "V"] == 10
    assert data["Port 2 [1]", "A"] == pytest.approx(-0.05)
    balance, power = balance_signals(project, curves, set())
    assert balance[3][0] ** 2 == pytest.approx(power[3][0])
    assert power[3][0] == pytest.approx(0.3125)
    assert not list(balance_signals(project, curves, {(2, 1, 1, 1)}))
    active = list(discrete_signals(project, {(1, 1): [(1, 0.5, 0)]}, True))
    assert active[0][1] == "Active Zin1" and active[0][3][0] == pytest.approx(150)
    signals = list(voltage_signals(1, 2, 50, [(1, 100, 0)]))
    assert signals[1][3][0] == pytest.approx(0.02)


def test_waveguide_signals_keep_complex_dispersion_and_mode_labels():
    from scipy.constants import c

    from gprMax.toolboxes.cst.signals import mode_signals

    f = np.array([1e9, 2e9])
    beta = np.array([0 - 2j, 40 + 0j])
    z = np.array([100j, 450])
    items = list(mode_signals(2, 3, f, beta, z, np.array([50, 51])))
    assert all(item[1] == "2(3)" for item in items)
    curves = {path.split("\\")[-1]: (x, y) for path, _, x, y, _ in items}
    np.testing.assert_array_equal(curves["Gamma"][1], [2, 40j])
    np.testing.assert_allclose(
        curves["Effective Dielectric Constant"][1], (c * beta / (2 * np.pi * f)) ** 2
    )
    np.testing.assert_allclose(curves["Distance (-40 dB)"], [[1], [np.log(100) / 2]])
    np.testing.assert_array_equal(curves["Wave Impedance"][1], z)
    np.testing.assert_array_equal(curves["Line Impedance"][1], [50, 51])


def test_scattered_power_and_area_use_incident_intensity(tmp_path):
    from gprMax.toolboxes.cst.signals import scattering_signals

    with h5py.File(tmp_path / "flux.h5", "w") as f:
        f["frequencies"] = [1e9, 2e9, 3e9]
        f["rcs_valid"] = [False, True, True]
        f["incident_electric"] = [[0, 0, 0], [0, 2j, 0], [1, 0, 0]]
        f["net_surface_power"] = [1, 0.004, -1]
        f.attrs["impedance"] = 375.
        power, area = scattering_signals(f)
    np.testing.assert_array_equal(power[2], [2])
    np.testing.assert_allclose(power[3], [0.001])
    np.testing.assert_allclose(area[3], [0.75])
    assert area[4] == "m^2"


def test_valid_rcs_frequencies_and_components(tmp_path):
    from gprMax.toolboxes.cst.curves import read_rcs, write_curves

    with h5py.File(tmp_path / "test.h5", "w") as f:
        f["frequencies"] = [2e9, 3e9]
        group = f.create_group("far_field/pattern")
        group["theta"] = [0.0, 180.0]
        group["phi"] = [0.0, 0.0]
        group["rcs_valid"] = [False, True]
        group["fields/rcs"] = [[np.nan, np.nan], [2.0, 1.0]]
        group["rcs_co"] = [[np.nan, np.nan], [1.0, 0.75]]
        group["rcs_cross"] = [[np.nan, np.nan], [1.0, 0.25]]
        curves = read_rcs(f)
    assert curves["Cross theta=180 phi=0 (m^2)"] == [(3.0, 0.25, 0.0)]
    assert len(curves) == 6
    entries = write_curves(tmp_path, curves, area=True)
    assert any("Radar Cross Section" in entry for entry in entries)


def test_automatic_sweep_publishes_each_column_once(tmp_path, monkeypatch):
    from gprMax.toolboxes.cst import runner

    commands = HISTORY.replace('NumberOfModes "1"', 'NumberOfModes "2"')
    path = _project(tmp_path, commands)
    order = []

    def prepare(model, source, **options):
        order.append(source)
        return source

    outputs = []

    def capture(project, target, **options):
        outputs.append(options)
        return target

    monkeypatch.setattr(runner, "build_scene", prepare)
    monkeypatch.setattr(runner.g, "run", lambda **kwargs: None)
    monkeypatch.setattr(runner, "write_summary", lambda folder: {"mesh_sha256": "same"})
    monkeypatch.setattr(runner, "_publish", capture)
    runner.run_project(path, tmp_path / "out.cst")
    assert order == [(1, 1), (1, 2)]
    assert [p.parent.name for p in outputs[0]["scattering"]] == ["port1_mode1", "port1_mode2"]
    assert len(outputs[0]["solution"]) == 2
    assert not outputs[0]["active"]


@pytest.mark.parametrize("mode", ["2", "All"])
def test_explicit_stimulation_survives_excitation_list_reset(tmp_path, mode):
    from gprMax.toolboxes.cst.project import excitation_plan

    commands = HISTORY.replace('NumberOfModes "1"', 'NumberOfModes "2"')
    commands += f"""
With FDSolver
 .Stimulation "1", "{mode}"
 .ResetExcitationList
End With
"""
    model = read_project(_project(tmp_path, commands))
    expected = [(1, 2)] if mode == "2" else [(1, 1), (1, 2)]
    assert excitation_plan(model) == [dict(kind="independent", channels=expected)]
    with pytest.raises(ValueError, match="empty excitation list"):
        read_project(_project(tmp_path, commands.replace(f'"1", "{mode}"', '"List", "List"')))


def test_saved_simultaneous_selection_runs_once(tmp_path, monkeypatch, capsys):
    from gprMax import EigenmodeExcitation
    from gprMax.dgtd.standalone import _objects
    from gprMax.toolboxes.cst import __main__ as cli, runner
    from gprMax.toolboxes.cst.project import excitation_plan

    second = "With Port" + HISTORY.split("With Port")[1].split("With Monitor")[0]
    second = second.replace('PortNumber "1"', 'PortNumber "2"').replace("ymax", "ymin")
    commands = (
        HISTORY
        + second.replace('"4", "4"', '"-4", "-4"')
        + """
With CombineResults
 .SetLabel "pair"
 .SetOffsetType "phase"
 .SetExcitationValues "port","1","1","1","0"
 .SetExcitationValues "port","2","1","0.5","90"
 .AddToExcitationList
End With
With Solver
 .StimulationPort "Selected"
 .ResetExcitationModes
 .ActivateExcitation "Simultaneous","pair","1","True"
End With
"""
    )
    path = _project(tmp_path, commands)
    cli.main([str(path), "--inspect"])
    plan = json.loads(capsys.readouterr().out)["excitation_plan"]
    assert len(plan) == 1 and plan[0]["label"] == "pair"
    scenes, outputs = [], []
    monkeypatch.setattr(runner.g, "run", lambda **kw: scenes.extend(kw["scenes"]))
    monkeypatch.setattr(runner, "write_summary", lambda folder: {"mesh_sha256": "same"})
    monkeypatch.setattr(runner, "_publish", lambda *args, **kw: outputs.append(kw))
    runner.run_project(path)
    assert len(scenes) == len(outputs) == 1
    drives = [o.kwargs for o in _objects(scenes[0]) if isinstance(o, EigenmodeExcitation)]
    assert [(d["port"], d["amplitude"], d["phase_deg"]) for d in drives] == [
        (1, 1, 0),
        (2, 0.5, 90),
    ]
    assert outputs[0]["active"]
    assert outputs[0]["scattering"][0].name == "simulation_active_sparameters.csv"
    # An unselected saved combination must not replace an explicit FD sweep.
    model = read_project(_project(tmp_path, commands + 'FDSolver.Stimulation "All","All"'))
    assert excitation_plan(model) == [dict(kind="independent", channels=[(1, 1), (2, 1)])]
    model.excitations = [("1", "1"), ("pair", "1")]
    assert [case["kind"] for case in excitation_plan(model)] == ["independent", "combination"]


@pytest.mark.parametrize("reactance", [0.25, -0.25])
def test_cst_gain_uses_complex_flux_at_both_ports(tmp_path, reactance):
    from gprMax.dgtd.antenna_power import port_metrics
    from gprMax.dgtd.modal_results import modal_power_matrices
    from gprMax.ntff.interface import write_port_metrics
    from gprMax.toolboxes.cst.farfield import antenna_ports, antenna_powers

    model = read_project(_project(tmp_path))
    model.ports[2] = model.ports[1]
    with h5py.File(tmp_path / "lossy.h5", "w") as f:
        for n, a, b in [(1, 2.0, 1j), (2, 0.0, 0.5)]:
            port = f.create_group(f"eigenmode_ports/port{n}")
            port.attrs.update(ModeIndices=[1], ExcitationModes=[1] if n == 1 else [])
            port["frequency"] = [2.75e9]
            port["incident"], port["outgoing"] = [[a]], [[b]]
            carrying = np.ones((1, 1), bool)
            cross = np.array([[[1 + 1j * reactance]]])
            matrix, valid = modal_power_matrices(cross, carrying, [])
            port["power_matrix"], port["power_matrix_valid"] = matrix, valid
            port["electric_cross_power_matrix"] = cross
            port["coefficient_valid"] = port["power_basis_valid"] = carrying
            port["incident_valid"] = [[n == 1]]
            port["power_wave_valid"] = [[False]]
        radiation = f.create_group("radiation")
        radiation["frequencies"] = [2.75e9]
        radiation["far_field/pattern/radiated_power"] = [3.0]
        powers = antenna_powers(model, radiation)
        # Source interference changes sign with reactance. The unexcited
        # port removes 0.25 W and symmetry doubles all port powers.
        np.testing.assert_allclose(powers["Accepted"], [(3 - 4 * reactance - 0.25) / 4])
        np.testing.assert_allclose(powers["Stimulated"], [1.0])
        np.testing.assert_allclose(powers["Radiated"], [3 / 8])
        # Native NTFF has already included symmetry and the passive port.
        metrics = port_metrics(f, antenna_ports(model), [2.75e9], image_count=2)
        write_port_metrics(radiation["far_field/pattern"], metrics, mask_dtype=bool)
        exported = antenna_powers(model, radiation)
        for key in powers:
            np.testing.assert_allclose(exported[key], powers[key])


def test_cst_power_signals_and_missing_modal_bins(tmp_path):
    from gprMax.toolboxes.cst.curves import write_curves, write_powers
    from gprMax.toolboxes.cst.farfield import antenna_powers

    model = read_project(_project(tmp_path))
    with h5py.File(tmp_path / "test.h5", "w") as f:
        port = f.create_group("eigenmode_ports/port1")
        port.attrs.update(ModeIndices=[1], ExcitationModes=[1])
        port["frequency"] = [2.5e9]
        port["incident"] = [[2.0 + 0j]]
        port["outgoing"] = [[1.0 + 0j]]
        for key in ("power_basis_valid", "power_wave_valid", "coefficient_valid", "incident_valid"):
            port[key] = [[True]]
        port["power_matrix_valid"] = [True]
        port["electric_cross_power_matrix"] = port["power_matrix"] = np.ones((1, 1, 1), complex)
        radiation = f.create_group("radiation")
        radiation["frequencies"] = [2.5e9, 2.75e9]
        radiation["far_field/pattern/radiated_power"] = [4.0, 1.0]
        with pytest.warns(UserWarning, match="missing port power"):
            powers = antenna_powers(model, radiation)
        # A magnetic symmetry plane doubles both incident and accepted power.
        np.testing.assert_allclose(powers["Stimulated"], [1, 0])
        np.testing.assert_allclose(powers["Accepted"], [0.75, 0])
        np.testing.assert_allclose(powers["Radiated"], [0.5, 1])
        write_curves(tmp_path, {(1, 1, 1, 1): [(2.5, 0.5, 0.0)]})
        write_powers(tmp_path, "1", radiation["frequencies"][:], powers)
    with sqlite3.connect(tmp_path / "Storage.sdb") as db:
        names = dict(db.execute("SELECT name, sig_id FROM SigHeader"))
        assert set(names) == {
            "cS1(1)1(1).sig",
            "AcceptedPower_1.sig",
            "StimulatedPower_1.sig",
            "RadiatedPower_1.sig",
        }
        (blob,) = db.execute(
            "SELECT bData FROM SigData1 WHERE sig_id=?", (names["AcceptedPower_1.sig"],)
        ).fetchone()
        assert struct.unpack("<3Q6d", blob) == (2, 8, 16, 2.5, 2.75, 0.75, 0, 0, 0)


def test_circular_waveguide_bore_and_viewer_end_rings(tmp_path):
    from gprMax.toolboxes.cst.native import _round_surface

    commands = HISTORY.split("With Material")[0].replace('"magnetic"', '"none"') + """
With Material
 .Name "Copper"
 .Type "Lossy metal"
 .Kappa "5.8e7"
 .Create
End With
With Cylinder
 .Name "wall"
 .Component "guide"
 .Material "Copper"
 .Axis "z"
 .Xcenter "1"
 .Ycenter "-3"
 .Zrange "0","48"
 .OuterRadius "18"
 .InnerRadius "12"
 .Create
End With
With Port
 .PortNumber "1"
 .Coordinates "Free"
 .Orientation "zmin"
 .NumberOfModes "5"
 .Xrange "-11","13"
 .Yrange "-15","9"
 .Zrange "0","0"
 .Create
End With
"""
    model = read_project(_project(tmp_path, commands))
    tube = model.solids["guide:wall"]
    scene = build_scene(model, source=(1, 1))
    [(kind, wall)] = scene.dgtd_domain.solids
    assert kind == "CADGeometry"
    assert wall["material_id"] == "Copper"
    assert wall["brep"] == tube.cad().brep
    assert not tube.cad().contains([tube.centre]).item()
    vertices, faces = _round_surface(tube)
    triangles = vertices[faces] - tube.centre
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    ends = abs(normals[:, 2]) > 0
    radii = np.linalg.norm(triangles[:, :, :2], axis=2)
    np.testing.assert_allclose(radii[ends].min(axis=1), tube.inner_radius)
    np.testing.assert_allclose(radii[ends].max(axis=1), tube.radius)
    assert (a[ends, 2] * normals[ends, 2] > 0).all()
    inward = (a * normals).sum(axis=1) < 0
    np.testing.assert_array_equal(inward, np.isclose(radii.max(axis=1), tube.inner_radius))
    with pytest.raises(ValueError, match="inner radius"):
        read_project(_project(tmp_path, commands.replace('InnerRadius "12"', 'InnerRadius "18"')))


def test_copper_cylinder_contacts_limit_automatic_line_radius(tmp_path):
    from gprMax.toolboxes.cst.project import Solid
    from gprMax.toolboxes.cst.terminals import Terminal, feed_report

    model = read_project(_project(tmp_path))
    model.ports.clear()
    model.symmetry = dict.fromkeys("xyz", "none")
    model.materials = {"Copper": dict(conductivity=5.8e7)}
    model.solids = {}
    for name, low, high in [("bottom", -0.025, -0.002), ("top", 0.002, 0.025)]:
        model.solids[name] = Solid(
            name, "Copper", (-0.002, -0.002, low), (0.002, 0.002, high), "cylinder", 2, 0.002
        )
    model.discrete = {1: Terminal((0, 0, -0.002), (0, 0, 0.002), 50)}
    feed = feed_report(model)["cst_gap_1"]
    assert feed["radius"] == pytest.approx(0.0005)
    with pytest.warns(UserWarning, match="finite-radius lines"):
        spec = build_scene(model).dgtd_domain.make_spec()
    assert spec.terminal_columns[0][2:] == pytest.approx((feed["radius"], feed["support"]))
