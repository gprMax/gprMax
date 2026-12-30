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
from gprMax.toolboxes.cst.native import write_metadata, write_volume

HISTORY = """
ChangeSolverType "HF Time Domain"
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
        "general": {"length": "mm", "frequency": {"unit": "GHz", "minimum": 1, "maximum": 4}},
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
    cartesian, tetrahedral = volumes()
    assert cartesian.frequencies == tetrahedral.frequencies == (2.4e9, 2.5e9)
    assert not cartesian.save_tetrahedra and tetrahedral.save_tetrahedra
    assert cartesian.shape == (65, 65, 33)
    assert tetrahedral.p1[0] == cartesian.p1[0] == 0  # Magnetic symmetry plane.
    assert tetrahedral.p1[1] < cartesian.p1[1]
    assert np.all(np.array(tetrahedral.p2) > cartesian.p2)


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
    from gprMax.toolboxes.cst.scene import transient_settings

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
    default = read_project(_project(tmp_path))
    model = read_project(_project(tmp_path, HISTORY + rules))
    assert model.steady_state_db == -50 and model.pulse_widths == 12
    limit, policy = transient_settings(model)
    assert limit > 8e-9
    assert limit == pytest.approx(0.6 * transient_settings(default)[0], abs=1e-15)
    assert policy.energy_tolerance == 1e-5
    assert policy.interval == 0.5 / model.band[0]
    for level in (0, 1, 2):
        solver = build_scene(model, duration=5e-9, refinements=level).dgtd_domain.solver
        assert solver.convergence == policy
        assert (solver.mesh_refinement.max_passes if level else solver.mesh_refinement) == level
    for bad in (True, -1, 0.5, 3):
        with pytest.raises(ValueError, match="mesh refinements"):
            build_scene(model, refinements=bad)
    with pytest.raises(ValueError, match="time limit"):
        transient_settings(model, np.nan)
    rules += 'Solver.SteadyStateLimit "No Check"\n'
    fixed = read_project(_project(tmp_path, HISTORY + rules))
    assert transient_settings(fixed) == (limit, None)
    enabled = rules.replace('"False"', '"True"').replace(
        "End With\nWith FDSolver",
        '.AddStopCriterion "All Probes", "0.01", "2", "False"\nEnd With\nWith FDSolver',
    )
    with pytest.raises(ValueError, match="Active custom"):
        read_project(_project(tmp_path, HISTORY + enabled))
    cleared = read_project(_project(tmp_path, HISTORY + enabled + "Solver.RemoveAllStopCriteria"))
    assert cleared.steady_state_db is None
    for command in (
        'SteadyStateLimit "-81"',
        'NumberOfPulseWidths "1.5"',
        'SteadyStateDurationType "Time"',
    ):
        with pytest.raises(ValueError):
            read_project(_project(tmp_path, HISTORY + "Solver." + command))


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

    source = _project(tmp_path)
    target = tmp_path / "solved.cst"
    levels = []

    def solve(*, scenes, outputfile, **kwargs):
        refinement = scenes[0].dgtd_domain.solver.mesh_refinement
        level = refinement.max_passes if refinement else 0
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
            f"2e9,1,1,1,1,0.1,{level*0.25},1,1\n"
            f"3e9,1,1,1,1,{level},0,1,{int(level>0)}\n"
        )

    monkeypatch.setattr(cli.g, "run", solve)
    monkeypatch.setattr(cli, "publish", lambda *args, **kwargs: target)
    cli.main([str(source), "--output", str(target), "--refinements", "2", "--compare-refinements"])
    assert levels == [2, 0, 1]
    directory = tmp_path / "solved_dgtd"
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
    with pytest.raises(ValueError, match="Unsupported CST command"):
        read_project(_project(tmp_path, HISTORY + 'Solid.Subtract "foo", "bar"'))
    with pytest.raises(ValueError, match="Zero-thickness"):
        read_project(_project(tmp_path, HISTORY.replace('"1.6"', '"0"')))
    with pytest.raises(ValueError, match="usesubvolume"):
        read_project(
            _project(
                tmp_path, HISTORY.replace("With Monitor", 'With Monitor\n .UseSubvolume "True"')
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
    assert [struct.unpack_from("<id", pmm, i) for i in offsets] == [(0, 2.5e9), (1, 2e9), (2, 3e9)]
    ref = result / "Port1_e1[2.5].prt"
    assert ref.read_bytes() == (result / "adapt_Port1_e1.prt").read_bytes()
    values = np.loadtxt(ref.read_text().splitlines()[29:]).reshape(6, 49, 49)
    np.testing.assert_allclose(values[:, 0, 0], [2, 2, 2, 4, 4, 4])
    assert values[0, 0, -1] == 10 and values[0, -1, 0] == 6
    assert values[0, 12, 12] == 5 and values[0, -1, -1] == 0
    meta = json.loads((result / "Port1_Info1[2.5].mmd").read_text())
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


def test_volume_records_and_invalid_samples(tmp_path):
    project = read_project(_project(tmp_path))
    project.monitors["electric"] = ("efield", 2.5e9)
    with h5py.File(tmp_path / "fields.h5", "w") as volume:
        volume["frequency"] = [2.5e9]
        for a in "xyz":
            volume[a] = [0, 0.001, 0.002]
        xyz = np.arange(81).reshape(3, 3, 3, 3) * (1 + 2j)
        valid = np.ones((3, 3, 3), bool)
        valid[0, -1, 0] = False
        xyz[~valid] = np.nan
        volume["valid"] = valid
        for j, a in enumerate("xyz"):
            volume["E" + a] = xyz[None, ..., j]
        mesh = display_mesh(project, volume, None)
        mesh[1] = np.r_[-0.001, mesh[1], 0.003]
        bounds = write_metadata(tmp_path, project, mesh)
        (entry,) = write_volume(tmp_path, project, volume, bounds, "1", mesh)
    assert "type=s:EFIELD3D" in entry
    assert r"treepath=s:2D/3D Results\E-Field\e-field (f=2.5) [1]" in entry
    (path,) = tmp_path.glob("*.m3d")
    data = path.read_bytes()
    assert struct.unpack_from("<7i", data) == (-100, -1, 45, 45, 45, 0, 1)
    assert struct.unpack_from("<d", data, 208) == (2.5e9,)
    blocks = np.frombuffer(data, dtype="<f4", offset=608).reshape(6, 3, 5, 3).transpose(3, 2, 1, 0)
    np.testing.assert_equal(
        blocks[:, 1:-1, :, :3] + 1j * blocks[:, 1:-1, :, 3:], np.nan_to_num(xyz)
    )
    assert not blocks[:, [0, -1]].any()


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
@pytest.mark.parametrize("frequency_domain", [False, True])
def test_farfield_monitor_and_poynting_power(tmp_path, symmetric, frequency_domain):
    model = read_project(_project(tmp_path))
    if frequency_domain:
        model.solver = "HF Frequency Domain"
    if not symmetric:
        model.symmetry["x"] = "none"
    with h5py.File(tmp_path / "case.h5", "w") as f:
        f["frequencies"] = [2.75e9]
        f["far_field/pattern/radiated_power"] = [1.0]
        with pytest.raises(ValueError, match="surface DFT"):
            display_mesh(model, None, f)
        surf = f.create_group("surface_dft")
        normals = np.repeat(np.eye(3), 2, axis=0) * np.tile([-1, 1], 3)[:, None]
        surf["positions"] = normals * 0.015
        surf["normals"] = normals
        surf["area_weights"] = np.ones(6) * 1.0e-3
        surf["magnetic_current"] = np.roll(normals, 1, axis=1)[None, :, :].astype(complex)
        surf["electric_current"] = np.roll(normals, 2, axis=1)[None, :, :].astype(complex)
        mesh = display_mesh(model, None, f)
        (entry,) = farfield_entries(tmp_path, model, f, mesh, "1")
    assert "type=s:FARFIELD" in entry
    assert r"treepath=s:Farfields\pattern [1]" in entry
    b = (tmp_path / "pattern_1.ffm").read_bytes()
    assert b.startswith(b"**FarfieldMonitor**")
    fmt = "<19i4di13dqqi"
    header = struct.unpack_from(fmt, b, 31 + len("pattern"))
    assert header[12] == (11 if symmetric else 10)
    assert header[19:21] == (2.75e9, 1e9)
    if frequency_domain:
        # The tetrahedral viewer reconstructs its own integration mesh.
        shape = (len(mesh[0]) - (1 if symmetric else 2), len(mesh[1]) - 2, len(mesh[2]) - 2)
        assert header[-3:] == (0, np.prod(shape) - 1, 0)
    else:
        assert header[-3] == (0 if symmetric else 1) + len(mesh[0]) * (1 + len(mesh[1]))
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
    fem = tmp_path / "fd"
    fem.mkdir()
    template = _project(fem, history.replace("HF Time Domain", "HF Frequency Domain"))
    model = read_project(template)
    assert model.solver == "HF Frequency Domain"
    with pytest.raises(ValueError, match="matching"):
        publish(source, target, modes=modes, viewer=source)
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
        x = f.create_group("volume_dft/volume2")
        x["frequency"] = [2.75e9]
        for a in "xyz":
            x[a] = [0.0, 0.001]
        t = x.create_group("tetrahedra")
        t["element_id"] = [0, 1]
        t["barycentric"] = ReferenceTet(2).nodes
        field = np.arange(60).reshape(1, 2, 10, 3) * (1.0 + 2j)
        for j, a in enumerate("xyz"):
            t["E" + a] = field[..., j]
    publish(source, target, modes=modes, solution=tmp_path / "solution.h5", viewer=template)
    assert target.read_bytes() == template.read_bytes()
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
