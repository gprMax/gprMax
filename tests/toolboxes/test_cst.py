"""Portable CST history, signal database, field-map and pattern checks."""

import json
import sqlite3
import struct
import zlib
from xml.etree import ElementTree as xml

import h5py
import numpy as np
import pytest
from scipy.constants import mu_0

from gprMax import DGTDVolumeDFT, EigenmodePort
from gprMax.toolboxes.cst import build_scene, publish, read_project
from gprMax.toolboxes.cst.archive import evaluate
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
    raw = json.dumps(payload).encode("ascii")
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


def test_history_to_scene(tmp_path):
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
        scene = build_scene(model, points=5, anchors=(2.1e9, 2.9e9))
        return [obj for obj in _objects(scene) if isinstance(obj, DGTDVolumeDFT)]

    assert volumes() == []
    model.monitors.update(e=("efield", 2.4e9), h=("hfield", 2.4e9), h2=("hfield", 2.5e9))
    (tetrahedral,) = volumes()
    assert tetrahedral.frequencies == (2.4e9, 2.5e9)
    assert tetrahedral.save_tetrahedra and tetrahedral.p1[0] == 0


@pytest.mark.parametrize("points,extra", [(5, ()), (4, ()), (5, (2.1e9, 2.9e9))])
def test_broadband_launch_keeps_display_frequency_and_measurement_grid(tmp_path, points, extra):
    from gprMax.dgtd.modal_refinement import initial_frequencies
    from gprMax.dgtd.standalone import _objects
    from gprMax.eigenmode_config import EigenmodeBandSpec, EigenmodeTrackingConfig

    project = read_project(_project(tmp_path))
    scene = build_scene(project, points=points, anchors=extra, duration=5e-9)
    port = next(obj for obj in _objects(scene) if isinstance(obj, EigenmodePort))
    anchors = port.kwargs["anchors"]
    if points == 5 and not extra:
        assert anchors == "auto"
    else:
        assert len(anchors) > 1  # A singleton forces a constant launch profile.
    band = EigenmodeBandSpec("cst", *project.band, points, significant_range=(1.25e9, 3.75e9))
    frequencies = initial_frequencies(band, anchors, EigenmodeTrackingConfig())
    assert frequencies[0] <= 1.25e9 and frequencies[-1] >= 3.75e9
    assert {*extra, project.mode_frequency, *band.dft_frequencies} <= set(frequencies)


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
    assert automatic.energy_tolerance == 1e-4
    assert automatic.dft_tolerance == 1e-3 and automatic.consecutive == 3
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
    assert limit == pytest.approx(20 * trip, abs=1e-18)
    assert round(limit * 1e9, 3) == 297.773
    for pml in (0.012, 0.035):
        scene = build_scene(model, pml=pml, round_trips=25)
        window = next(x for x in scene.single_use_objects if isinstance(x, TimeWindow))
        assert window.time == pytest.approx(25 * trip, abs=1e-18)

    cli.main([str(source), "--inspect", "--round-trips", "25"])
    info = json.loads(capsys.readouterr().out)
    limits = info["automatic_limits"]
    assert limits["round_trips"] == 25
    assert limits["diagonal_m"] == pytest.approx(diagonal)
    assert limits["domain_limit_s"] > limits["pulse_limit_s"]
    assert info["time_limit_s"] == limits["domain_limit_s"] == window.time
    assert transient_settings(model, duration=20e-9, round_trips=25)[0] == 20e-9
    assert transient_settings(model, round_trips=1)[0] == limits["pulse_limit_s"]
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="round_trips"):
            transient_settings(model, round_trips=invalid)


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
    assert wall.kwargs["fit_frequency_range"] == model.band
    with pytest.raises(ValueError, match="positive conductivity"):
        read_project(_project(tmp_path, commands.replace("5.8e7", "0")))
    with pytest.raises(ValueError, match="useroughness"):
        read_project(_project(tmp_path, commands.replace('.Mue "1"', '.UseRoughness "True"')))


def test_refinement_comparison_and_time_limit(tmp_path, monkeypatch, capsys):
    from gprMax.toolboxes.cst import __main__ as cli
    from gprMax.toolboxes.cst import runner

    source = _project(tmp_path)
    target = tmp_path / "solved.cst"
    levels = []

    def solve(*, scenes, outputfile, **kwargs):
        refinement = scenes[0].dgtd_domain.solver.mesh_refinement
        level = refinement.max_passes if refinement else 0
        if not level:
            assert not scenes[0].dgtd_domain.mesh.feed_refinement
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
                        accepted=True, reason="accepted", candidate_mesh_sha256=f"m{i}"
                    )
            g = mesh.create_group("convergence")
            g.attrs.update(
                reason="converged" if level else "time_window",
                energy_tolerance=1e-4,
                dft_tolerance=1e-3,
                consecutive=3,
                eligible_after_s=1e-11,
                requested_samples=201 if level else 101,
            )
            g["time_s"] = [1e-10]
            g["relative_energy"] = [1e-6]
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
            "--compare-refinements",
        ]
    )
    assert levels == [2, 0, 1]
    directory = tmp_path / "solved" / "DGTD"
    assert json.loads((directory / "materials.json").read_text()) == read_project(source).materials
    report = json.loads((directory / "convergence.json").read_text())
    assert report["reason"] == "converged"
    first, second = json.loads((directory / "mesh_comparison.json").read_text())
    assert not first["both_transients_converged"] and second["both_transients_converged"]
    assert first["channels"][0]["common_points"] == 1
    assert first["channels"][0]["max_abs_delta_s"] == 0.25
    assert second["channels"][0]["max_abs_delta_s"] == 1
    assert "time limit reached before convergence" in capsys.readouterr().out


def test_refuse_unknown_operations_and_corrupted_records(tmp_path):
    with pytest.raises(ValueError, match="Unsupported CST expression"):
        evaluate("__import__('os')", {})
    for operation in ("Add", "Subtract", "Intersect", "Insert"):
        with pytest.raises(ValueError, match="Unsupported CST command.*STEPGeometry"):
            read_project(_project(tmp_path, HISTORY + f'Solid.{operation} "foo", "bar"'))
    with pytest.raises(ValueError, match="Zero-thickness"):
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


@pytest.mark.parametrize("existing", ["DGTD", "Result"])
def test_existing_results_stop_before_the_solver(tmp_path, monkeypatch, existing):
    from gprMax.toolboxes.cst import runner

    source = _project(tmp_path)
    directory = source.with_suffix("") / existing
    directory.mkdir(parents=True)
    saved = directory / "saved"
    saved.write_bytes(b"keep")
    monkeypatch.setattr(runner.g, "run", lambda **kwargs: pytest.fail("started solver"))
    with pytest.raises(FileExistsError, match=existing):
        runner.run_project(source)
    assert saved.read_bytes() == b"keep"
    assert list(source.with_suffix("").iterdir()) == [directory]


def test_inspect_dgtd_settings_without_creating_results(tmp_path, capsys):
    from gprMax.toolboxes.cst import __main__ as cli

    source = _project(tmp_path)
    cli.main([
        str(source), "--inspect", "--order", "3", "--max-size-mm", "2", "--pml-mm", "15",
        "--refinements", "1", "--duration-ns", "20", "--dft-tolerance", "0.0005",
        "--energy-db", "-50", "--consecutive", "4",
    ])
    info = json.loads(capsys.readouterr().out)
    assert info["time_limit_s"] == pytest.approx(20e-9)
    assert info["automatic_limits"] is None
    dg = info["dgtd"]
    assert dg["field_order"] == 3 and dg["refinements"] == 1
    assert dg["max_size_m"] == 0.002 and dg["pml_m"] == 0.015
    assert dg["convergence"]["energy_tolerance"] == 1e-5
    assert dg["convergence"]["dft_tolerance"] == 5e-4
    assert dg["convergence"]["consecutive"] == 4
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
    with pytest.warns(UserWarning, match="invalid power-wave"):
        publish(source, target, modes=modes, scattering=[csv])
    assert source.read_bytes() == target.read_bytes() == initial
    result = tmp_path / "copy" / "Result"
    tree = (result / "Model.res").read_text()
    assert "size=i:3" in tree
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
    for existing in (target, source):
        with pytest.raises(FileExistsError):
            publish(source, existing, modes=modes)
    # A loose result folder without its .cst file can still hold valuable data.
    (tmp_path / "partial").mkdir()
    with pytest.raises(FileExistsError):
        publish(source, tmp_path / "partial.cst", modes=modes)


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
    from gprMax.toolboxes.cst.terminals import Terminal, volume_feeds

    p1 = (0.002, 0.003, 0.004)
    p2 = tuple(np.asarray(p1) - 0.004 * np.eye(3)[axis])
    model = Project({}, (2e9, 3e9), discrete={1: Terminal(p1, p2, 50)})
    feed = volume_feeds(model)["cst_gap_1"]
    assert feed.automatic and feed.width is None
    assert (feed.axis, feed.start, feed.end) == (axis, p1, p2)
    lo, hi = feed.bounds
    radius = c / (100 * model.band[1])
    np.testing.assert_allclose(hi - lo, np.where(np.arange(3) == axis, 0.004, 2 * radius))
    np.testing.assert_allclose(hi + lo, np.add(p1, p2))
    model.band = (2e9, 6e9)
    assert volume_feeds(model)["cst_gap_1"].radius == pytest.approx(radius / 2)


def test_automatic_line_on_round_contacts_and_beside_a_fitted_cylinder(tmp_path):
    from gprMax.toolboxes.cst.project import Solid
    from gprMax.toolboxes.cst.terminals import Terminal, volume_feeds

    arm = Solid("arm", "PEC", (-.002, -.002, .002), (.002, .002, .025),
                kind="cylinder", axis=2, radius=.002)
    wire = Terminal((.0006, .0008, -.002), (.0006, .0008, .002), 50)
    model = read_project(_project(tmp_path))
    model.solids = {"arm": arm}
    model.ports.clear()
    model.symmetry = dict.fromkeys("xyz", "none")
    model.discrete = {1: wire}
    line = volume_feeds(model)["cst_gap_1"]
    assert line.radius == pytest.approx(.00025)
    assert line.support == pytest.approx(.0009)
    model.loads = [Terminal((-.0006, .0008, -.002), (-.0006, .0008, .002), 100)]
    with pytest.warns(UserWarning):
        domain = build_scene(model, load_cylinder_radii={1: .0004}).dgtd_domain
    planned = volume_feeds(model, load_cylinder_radii={1: .0004})["cst_gap_1"]
    assert planned.radius == pytest.approx(.0002)
    assert domain.make_spec().terminal_columns[0][2:] == pytest.approx((planned.radius, planned.support))


def test_feed_refinement_report_and_fixed_mesh_option(tmp_path, monkeypatch):
    from gprMax.toolboxes.cst import __main__ as cli
    from gprMax.toolboxes.cst.diagnostics import write_summary

    source = _project(tmp_path)
    target = tmp_path / "solved.cst"
    flags = []

    def run(project, output, **options):
        flags.append(options["feed_refinement"])
        return output

    monkeypatch.setattr(cli, "run_project", run)
    cli.main([str(source), "--output", str(target)])
    cli.main([str(source), "--output", str(target), "--fixed-feed-mesh"])
    assert flags == [True, False]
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
    report = json.loads((tmp_path / "convergence.json").read_text())
    assert report["feed_refinement"] == dict(
        accepted=True, reason="accepted", base_tetrahedra=10, work_ratio=1.25
    )


def test_automatic_line_feed_fits_contact_and_terminal_spacing():
    from gprMax.toolboxes.cst.project import Project, Solid
    from gprMax.toolboxes.cst.terminals import Terminal, feed_report, volume_feeds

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
    assert volume_feeds(model, feed_widths={1: 0.0012})[shunt].radius == pytest.approx(0.0001)
    assert volume_feeds(model, load_radii={1: 0.0004})[drive].radius == pytest.approx(0.000125)
    with pytest.raises(ValueError, match="overlaps"):
        volume_feeds(model, feed_widths={1: 0.0012}, load_radii={1: 0.0005})
    model.loads = [port]
    with pytest.raises(ValueError, match="overlaps"):
        volume_feeds(model)
    model.loads = [Terminal((0.0015, 0, 0.002), (0.0015, 0, -0.002), 100)]
    gap = volume_feeds(model)[shunt]
    assert gap.radius == pytest.approx(0.000125)
    assert gap.limited_by == "contact with arm"
    assert gap.bounds[1][0] < arm.hi[0]


def test_discrete_and_volume_feed(tmp_path, capsys):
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
    from gprMax.toolboxes.cst.terminals import volume_feeds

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
        refined = build_scene(
            model,
            points=5,
            refinements=2,
            max_size=1e-3,
            curvature_points=24,
            feed_refinement=False,
        )
    assert not refined.dgtd_domain.mesh.feed_refinement
    assert refined.dgtd_domain.solids == scene.dgtd_domain.solids
    with pytest.warns(UserWarning):
        mixed = build_scene(model, feed_radii={3: 6e-4}, load_widths={1: 1e-3})
    explicit = {d["tag"]: (k, d) for k, d in mixed.dgtd_domain.solids if d.get("tag")}
    line = next(o for o in _objects(mixed) if isinstance(o, g.TransmissionLine))
    assert line.radius == 6e-4 and line.gap is None
    kind, resistor = explicit["cst_load_gap_1"]
    assert kind == "Box"
    np.testing.assert_allclose(np.subtract(resistor["p2"], resistor["p1"]), [1e-3] * 3)
    with pytest.warns(UserWarning):
        cylinders = build_scene(model, feed_cylinder_radii={3: 6e-4}, load_cylinder_radii={1: 3e-4})
    radii = {d["tag"]: d["r"] for k, d in cylinders.dgtd_domain.solids if k == "Cylinder"}
    assert radii == {"cst_gap_3": 6e-4, "cst_load_gap_1": 3e-4}
    with pytest.raises(ValueError, match="width or a radius"):
        build_scene(model, feed_cylinder_radii={3: 6e-4}, feed_radii={3: 6e-4})
    with pytest.raises(ValueError, match="discrete ports"):
        build_scene(model, feed_widths={1: 1e-3})
    with pytest.raises(ValueError, match="width or a radius"):
        build_scene(model, feed_widths={3: 1e-3}, feed_radii={3: 1e-3})
    with pytest.raises(ValueError, match="width or a radius"):
        build_scene(model, load_widths={1: 1e-3}, load_radii={1: 1e-3})
    with pytest.raises(ValueError, match="overlaps"):
        build_scene(model, feed_radii={3: 2e-3})
    with pytest.raises(ValueError, match="one-based"):
        build_scene(model, load_radii={0: 1e-3})
    for value in (-1, 0, np.inf, np.nan):
        with pytest.raises(ValueError, match="positive finite"):
            volume_feeds(model, feed_radii={3: value})
        with pytest.raises(ValueError, match="positive finite"):
            volume_feeds(model, load_widths={1: value})

    source = _project(tmp_path, commands)
    main([str(source), "--inspect"])
    info = json.loads(capsys.readouterr().out)["volume_feeds"]
    assert set(info) == {"cst_gap_3", "cst_load_gap_1"}
    for item in info.values():
        assert item["automatic"] and item["shape"] == "line" and item["sides"] is None
        assert item["initial_radius_m"] == pytest.approx(radius)
        assert item["width"] is None and item["radius"] == pytest.approx(0.002 / 8)
        assert item["fmax_hz"] == model.band[1]
        assert item["mesh_area_m2"] is None
        assert item["nominal_area_m2"] == pytest.approx(np.pi * item["radius"]**2)
    main([str(source), "--inspect", "--feed-width-mm", "3", "0.6", "--load-width-mm", "1", "0.3"])
    info = json.loads(capsys.readouterr().out)["volume_feeds"]
    assert info["cst_gap_3"]["width"] == pytest.approx(6e-4)
    assert info["cst_load_gap_1"]["width"] == pytest.approx(3e-4)
    assert not any(item["automatic"] for item in info.values())
    main([str(source), "--inspect", "--feed-radius-mm", "3", "0.6", "--load-radius-mm", "1", "0.3"])
    info = json.loads(capsys.readouterr().out)["volume_feeds"]
    assert info["cst_gap_3"]["radius"] == pytest.approx(6e-4)
    assert not info["cst_gap_3"]["automatic"]
    assert info["cst_gap_3"]["mesh_area_m2"] is None
    assert info["cst_gap_3"]["nominal_area_m2"] == pytest.approx(np.pi * (6e-4) ** 2)
    assert info["cst_load_gap_1"]["radius"] == pytest.approx(3e-4)
    main([str(source), "--inspect", "--feed-cylinder-radius-mm", "3", "0.6"])
    cylinder = json.loads(capsys.readouterr().out)["volume_feeds"]["cst_gap_3"]
    assert cylinder["shape"] == "circular"
    assert 0 < cylinder["mesh_area_m2"] < cylinder["nominal_area_m2"]
    with pytest.raises(SystemExit):
        main([str(source), "--inspect", "--feed-radius-mm", "3.2", "1"])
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
            line.attrs["MeshFrequencyLimit"] = 1.6e9
            if port == reversed_sheet:
                line.attrs["GapSheetGroup"] = f"cst_gap_{port}"
            line["time"] = np.arange(32) * 1e-11
            pulse = np.eye(1, 32, 4).ravel()
            if reversed_sheet == 2:
                pulse *= -1  # A named sheet drive uses the positive mesh axis.
            line["Vinc"] = pulse if i == 1 else 0 * pulse
            line["Vtotal"] = 1.25 * pulse if i == 1 else 1.5 * np.roll(pulse, 3)
    terminal_column(tmp_path, project, [2], 3)
    series, omitted = read_scattering([tmp_path / "simulation_sparameters.csv"])
    assert omitted == 2
    # Reflection is invariant. Transmission has a 30 ps delay, and
    # reversing either port adds half a cycle at every frequency.
    freq = np.array([1., 1.5])
    phase = np.exp(-2j * np.pi * freq * 1e9 * 3e-11)
    transmitted = (-0.75 if reversed_sheet else 0.75) * phase
    for port, expected in [(2, np.full(2, 0.25)), (7, transmitted)]:
        np.testing.assert_allclose(
            series[port, 1, 2, 1], np.column_stack((freq, expected.real, expected.imag)), atol=1e-14
        )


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
    scene = build_scene(model, curvature_points=44)
    assert scene.dgtd_domain.solids[0][0] == kind
    assert scene.dgtd_domain.mesh.curvature_points == 44
    points, triangles = _round_surface(solid)
    a, b, c = (points[triangles] - solid.centre).transpose(1, 0, 2)
    assert np.all((np.cross(b - a, c - a) * a).sum(axis=1) > 0)
    with pytest.raises(ValueError, match="smooth"):
        read_project(_project(tmp_path, commands.replace('Segments "0"', 'Segments "10"')))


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
