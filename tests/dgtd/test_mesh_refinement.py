"""Public solve-time mesh refinement, isolated pilots and the work guard."""

import json
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.refinement import Pilot, edge_samples, pilot_settings, pilot_steps

requires_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


@pytest.mark.parametrize(
    "options",
    [
        dict(pilot_preset=None),
        dict(pilot_preset="default"),
        dict(max_passes=True),
        dict(max_passes=1.1),
        dict(max_passes=0),
        dict(pilot_duration=0),
        dict(target_size=-1),
        dict(target_size=np.nan),
        dict(fraction=True),
        dict(fraction=0),
        dict(fraction=1.1),
        dict(max_work_ratio=0.9),
        dict(max_work_ratio=np.inf),
        dict(indicator="bad"),
    ],
)
def test_policy_validation(options):
    with pytest.raises(ValueError):
        g.DGTDMeshRefinement(**options)


def test_solver_defaults_and_pilot_settings():
    assert g.DGTDSolver().mesh_refinement is False
    for invalid in (1, None, "auto", {}):
        with pytest.raises(TypeError, match="mesh_refinement"):
            g.DGTDSolver(mesh_refinement=invalid)
    region = g.SubGridDGTD((0,) * 3, (0.03,) * 3)
    region.add(g.DGTDMesh("fine", max_frequency=2e9, max_size=0.003, match_yee=True))
    region.add(g.DGTDSolver(field_order=4, time_integrator="lts-verlet", mesh_refinement=True))
    policy, mesh, solver = pilot_settings(region, 2e9)
    assert policy.max_passes == 1 and mesh.preset == "extremely_coarse"
    assert mesh.max_frequency == 2e9 and mesh.match_yee and mesh.max_size is None
    assert solver.field_order == 1 and solver.mesh_refinement is False
    assert region.solver.field_order == 4 and region.mesh.preset == "fine"
    assert region.mesh.max_size == 0.003


def test_production_pilot_preserves_sizing_overrides_and_resolves_geometry():
    mesh = g.DGTDMesh("coarse", max_size=0.00205, elements_per_wavelength=7, curvature_points=10)
    policy = g.DGTDMeshRefinement(pilot_preset="production", max_passes=2)
    region = g.DGTDDomain(mesh=mesh, solver=g.DGTDSolver(field_order=2, mesh_refinement=policy))
    _, pilot_mesh, solver = pilot_settings(region, 12e9)
    assert pilot_mesh.sizing(None) == mesh.sizing(12e9)
    assert pilot_mesh.geometry_order == 2 and solver.field_order == 1
    assert mesh.geometry_order == "auto" and mesh.max_frequency is None


def test_fixed_mesh_and_cad_only_are_explicit(tmp_path):
    for name in ("fixed.msh", "model.geo"):
        region = g.DGTDDomain()
        region.add(g.GmshGeometry(tmp_path / name))
        if name.endswith(".geo"):
            region.add(g.DGTDMesh(preset=None))
        region.add(g.DGTDSolver(mesh_refinement=True))
        with pytest.raises(ValueError, match="mesh_refinement"):
            region.make_spec()


def test_short_pilot_budget():
    pulse = g.Waveform(wave_type="ricker", freq=5e9, amp=1, id="test")
    cells = np.array([[0.0, 0.0, 0.0], [0.01, 0.02, 0.03]])
    assert pilot_steps(g.DGTDMeshRefinement(), [pulse], cells, 1e-11, 5000) in (51, 52)
    assert pilot_steps(g.DGTDMeshRefinement(), [pulse], cells, 1e-11, 18) == 18
    user = g.Waveform(wave_type="USER", user_values=[0.0, 1.0, 0.0], id="custom")
    assert pilot_steps(g.DGTDMeshRefinement(), [user], cells, 1e-11, 201) == 41
    manual = g.DGTDMeshRefinement(pilot_duration=7.5e-11)
    assert pilot_steps(manual, [pulse], cells, 1e-11, 200) == 9


def test_pilot_derivatives_use_physical_axes_and_exclude_pml_and_guide():
    vertices = np.array([[1.0, 3.0, 1.0], [1.0, 4.0, 1.0], [3.0, 2.0, 1.0], [0.0, 3.0, 3.0]])
    inverse = np.linalg.inv((vertices[1:] - vertices[0]).T)
    op = SimpleNamespace(physical_count=3, inverse=np.tile(inverse, (4, 1, 1)), yee=[])
    pml = SimpleNamespace(elements=np.array([1]))
    pilot = Pilot(g.DGTDMeshRefinement(), op, 3, 0.01, pml=pml)
    data = np.zeros((4, 4, 6))
    data[:, :, 3] = vertices[:, 1]
    data[1:, :, 3] = vertices[:, 0] * np.array([3, 2, 5])[:, None]
    for index in range(3):
        pilot.sample(data, index)
    ids, scores = pilot.marks(1)
    np.testing.assert_array_equal(ids, [2])
    assert np.all(scores > 0)
    np.testing.assert_array_equal(data[2, :, 3], vertices[:, 0] * 2)
    quiet = Pilot(g.DGTDMeshRefinement(), op, 3, 0.01)
    assert not len(quiet.marks(1)[0])


def test_edge_projection_excludes_shared_diagonal_and_far_marks():
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    projected = np.zeros(2, dtype=bool)
    points = edge_samples(
        vertices, faces, [[0.47, 0.4, 0], [3, 3, 3]], [0.5, 0.1], 0.25, projected=projected
    )
    np.testing.assert_array_equal(projected, [True, False])
    np.testing.assert_allclose(points[:, 0], np.linspace(0, 1, 5))
    np.testing.assert_allclose(points[:, 1:], 0)


def scene_for(policy, *, coupled=False, method="auto", drive=True):
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=36))
    scene.add(g.OMPThreads(n=2))
    bounds = ((0.036,) * 3, (0.048,) * 3)
    if coupled:
        scene.add(g.Domain(p1=(0.09,) * 3))
        scene.add(g.Discretisation(p1=(0.003,) * 3))
        scene.add(g.TimeStepStabilityFactor(f=0.5))
        scene.add(g.PMLThickness(thickness=4))
        scene.add(g.Rx(p1=(0.057, 0.042, 0.042), outputs=["Ez"]))
        region = g.SubGridDGTD(*bounds)
    else:
        region = g.DGTDDomain(*bounds)
    region.add(g.DGTDSolver(time_integrator=method, mesh_refinement=policy))
    # Isolate the pilot from the independent feed refinement in the reference run.
    region.add(g.DGTDMesh(
        "fine", max_frequency=8e9, max_size=0.004, match_yee=coupled, feed_refinement=False
    ))
    region.add(g.Material(id="board", er=2, mr=1, se=0.01, sm=0))
    region.add(g.AddDebyeDispersion(poles=1, er_delta=[0.2], tau=[1e-10], material_ids=["board"]))
    region.add(g.Box(p1=(0.039,) * 3, p2=(0.045,) * 3, material_id="board"))
    if drive:
        region.add(g.Waveform(wave_type="sine", freq=1e9, amp=1, id="pulse"))
        region.add(g.VoltageSource((0.042,) * 3, "z", 500, "pulse", id="feed"))
    region.add(g.Rx(p1=(0.041,) * 3, outputs=["Ez"]))
    scene.add(region)
    return scene


def run(scene, path, *, gpu=None, preview=False, metal=None):
    g.run(
        scenes=[scene],
        outputfile=path,
        geometry_only=preview,
        cpu_precision="double",
        gpu_precision="single" if metal else "double",
        metal=metal,
        gpu=gpu,
        hide_progress_bars=True,
        log_level=40,
    )
    return path.with_suffix(".h5")


@requires_gmsh
@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3", "verlet", "lts-verlet"])
def test_refined_dispersive_port_and_output(tmp_path, method):
    coupled = method.endswith("verlet")
    policy = g.DGTDMeshRefinement(indicator="gradient", target_size=0.0017, max_work_ratio=12)
    scene = scene_for(policy, coupled=coupled, method=method)
    with pytest.warns(UserWarning, match="one-point feed") as notices:
        path = run(scene, tmp_path / "solution")
    # The pilot and final mesh share one feed declaration.
    assert sum("one-point feed" in str(w.message) for w in notices) == 1
    with h5py.File(path) as h:
        dg = h["dgtd"]
        report = dg["mesh_refinement"]
        step = report["pass_1"]
        assert step.attrs["accepted"], dict(step.attrs)
        assert step.attrs["pilot_preset"] == "extremely_coarse"
        assert len(step["marked_centers"]) == len(step["scores"]) > 0
        assert report.attrs["base_mesh_sha256"] != dg.attrs["mesh_sha256"]
        assert step.attrs["candidate_mesh_sha256"] == dg.attrs["mesh_sha256"]
        assert dg.attrs["time_integrator"] == method and dg.attrs["order"] == 2
        assert json.loads(dg.attrs["mesh_sizing"])["max_size"] == 0.004
        if coupled:
            assert dg.attrs["match_yee"]
        for signal in ("rxs/rx1/Ez", "ports/feed/Vtotal"):
            v = (dg if coupled else h)[signal][:]
            assert len(v) == 36 and np.isfinite(v).all() and np.any(v)
            assert v[0] == 0


@requires_gmsh
@pytest.mark.parametrize("coupled", [False, True])
def test_rejected_pilot_preserves_fresh_fields(tmp_path, coupled):
    policy = g.DGTDMeshRefinement(target_size=0.0011, max_work_ratio=1.0, indicator="gradient")
    paths = [
        run(scene_for(value, coupled=coupled), tmp_path / stem)
        for value, stem in [(False, "base"), (policy, "guard")]
    ]
    with h5py.File(paths[0]) as base, h5py.File(paths[1]) as guarded:
        assert "mesh_refinement" not in base["dgtd"]
        step = guarded["dgtd/mesh_refinement/pass_1"]
        assert not step.attrs["accepted"] and step.attrs["reason"] == "work budget exceeded"
        assert base["dgtd"].attrs["mesh_sha256"] == guarded["dgtd"].attrs["mesh_sha256"]
        for key in (
            ["rxs/rx1/Ez", "dgtd/ports/feed/Vtotal"]
            if coupled
            else ["dgtd/final_fields", "ports/feed/Vtotal"]
        ):
            np.testing.assert_allclose(base[key][:], guarded[key][:], rtol=1e-12, atol=1e-14)


@requires_gmsh
def test_quiet_pilot_stops_before_next_pass(tmp_path):
    scene = scene_for(g.DGTDMeshRefinement(max_passes=2), drive=False)
    with h5py.File(run(scene, tmp_path / "quiet")) as h:
        group = h["dgtd/mesh_refinement"]
        assert list(group) == ["pass_1"]
        assert group["pass_1"].attrs["reason"] == "no localized signal"
        assert not np.any(h["dgtd/final_fields"][:])


@requires_gmsh
def test_geometry_only_does_not_start_a_pilot(tmp_path, monkeypatch):
    from gprMax.dgtd import standalone

    def unexpected(*args):
        pytest.fail("Geometry-only preview launched a pilot")

    monkeypatch.setattr(standalone, "_refine", unexpected)
    path = run(scene_for(True), tmp_path / "preview", preview=True)
    assert path.with_suffix(".dgtd.msh").is_file() and not path.exists()


@requires_gmsh
@pytest.mark.parametrize("preset", ["coarse", "production"])
def test_second_pass_respects_requested_mesh_and_global_budget(tmp_path, preset):
    policy = g.DGTDMeshRefinement(
        pilot_preset=preset, max_passes=2, indicator="gradient", max_work_ratio=16
    )
    scene = scene_for(policy)
    with h5py.File(run(scene, tmp_path / "passes")) as h:
        dg = h["dgtd"]
        group = dg["mesh_refinement"]
        first, second = group["pass_1"], group["pass_2"]
        assert first.attrs["accepted"] and first.attrs["pilot_preset"] == preset
        if preset == "production":
            assert first.attrs["pilot_mesh_sha256"] == group.attrs["base_mesh_sha256"]
            assert second.attrs["pilot_mesh_sha256"] == first.attrs["candidate_mesh_sha256"]
        assert second.attrs["pilot_mesh_sha256"] != first.attrs["pilot_mesh_sha256"]
        assert second["targets"][0, 3] < first["targets"][0, 3]
        last = second if second.attrs["accepted"] else first
        assert dg.attrs["mesh_sha256"] == last.attrs["candidate_mesh_sha256"]
        assert last.attrs["work_ratio"] <= policy.max_work_ratio


@requires_gmsh
def test_placed_geo_applies_global_marks_in_local_units(tmp_path):
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=25))
    scene.add(g.OMPThreads(n=2))
    path = tmp_path / "cube.geo"
    path.write_text(
        'SetFactory("OpenCASCADE"); Box(1)={0,0,0,12,12,12};\n'
        's()=Boundary{Volume{1};}; Physical Volume("free_space")={1};\n'
        'Physical Surface("wall")={s()};\n'
    )
    region = g.DGTDDomain()
    region.add(
        g.GmshGeometry(
            path, length_scale=0.001, origin=(-1.0, 0.1, 0.2), boundaries={"wall": "pec"}
        )
    )
    region.add(g.DGTDMesh("normal", max_frequency=7e9, max_size=0.004, min_size=0.0015))
    region.add(
        g.DGTDSolver(
            mesh_refinement=g.DGTDMeshRefinement(
                indicator="gradient", max_work_ratio=16, target_size=0.001
            )
        )
    )
    region.add(g.Waveform(wave_type="sine", freq=1e9, amp=1, id="pulse"))
    region.add(g.VoltageSource((-0.994, 0.106, 0.206), "z", 500, "pulse", id="feed"))
    scene.add(region)
    with h5py.File(run(scene, tmp_path / "placed")) as h:
        step = h["dgtd/mesh_refinement/pass_1"]
        assert step.attrs["accepted"], dict(step.attrs)
        assert np.all(step["targets"][:, 0] < -0.988)
        assert np.all(step["targets"][:, 3] == 0.0015)


@requires_gmsh
@pytest.mark.gpu
@pytest.mark.parametrize("method", ["lts-ab3", "lts-verlet"])
def test_refinement_cuda_parity(tmp_path, gpu_device, method):
    coupled = method == "lts-verlet"
    policy = g.DGTDMeshRefinement(indicator="gradient", target_size=0.0017, max_work_ratio=12)
    key = ("dgtd/" if coupled else "") + "ports/feed/Vtotal"
    results = []
    for device, stem in [(None, "cpu"), ([gpu_device], "cuda")]:
        scene = scene_for(policy, coupled=coupled, method=method)
        with h5py.File(run(scene, tmp_path / stem, gpu=device)) as h:
            step = h["dgtd/mesh_refinement/pass_1"]
            assert step.attrs["accepted"]
            results.append((h["dgtd"].attrs["mesh_sha256"], step["scores"][:], h[key][:]))
    assert results[0][0] == results[1][0]
    for a, b in zip(results[0][1:], results[1][1:]):
        np.testing.assert_allclose(a, b, rtol=5e-9, atol=1e-11)


@requires_gmsh
@pytest.mark.parametrize("coupled", [False, True])
def test_fixed_geometry_runs_one_pilot_and_resets_fields(tmp_path, monkeypatch, coupled):
    from gprMax.dgtd import refinement

    calls = []
    run_pilot = refinement.Pilot

    def capture(*args, **kwargs):
        calls.append(1)
        return run_pilot(*args, **kwargs)

    monkeypatch.setattr(refinement, "Pilot", capture)
    policy = g.DGTDMeshRefinement(indicator="gradient", target_size=0.0017, max_work_ratio=12)
    scene = scene_for(policy, coupled=coupled)
    g.run(
        scenes=[scene],
        outputfile=tmp_path / "shot",
        n=2,
        geometry_fixed=True,
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    assert len(calls) == 1
    a, b = sorted(tmp_path.glob("shot*.h5"))
    with h5py.File(a) as first, h5py.File(b) as second:
        assert first["dgtd/mesh_refinement/pass_1"].attrs["accepted"]
        assert first["dgtd"].attrs["mesh_sha256"] == second["dgtd"].attrs["mesh_sha256"]
        trace = ("dgtd/" if coupled else "") + "ports/feed/Vtotal"
        np.testing.assert_allclose(first[trace][:], second[trace][:], rtol=1e-12, atol=1e-14)


def test_coarse_inset_band_keeps_reflection(tmp_path):
    from examples.dgtd.mesh_refinement.inset import metrics

    with h5py.File(tmp_path / "port.h5", "w") as h:
        port = h.create_group("ports/input")
        port.attrs.update(
            GapLength=0.0016, GapVolumeGroup="drive", ReferenceImpedance=50, Resistance=50
        )
        port["polynomial_intervals_per_wavelength"] = [np.inf, 40]
        port["frequency"] = [0, 1e9]
        port["time"] = np.arange(64) * 1e-12
        port["Vtotal"] = np.eye(1, 64, 1).ravel()
        port["Itotal"] = port["Vtotal"][:] / 100
        row = metrics(h)
        assert row["mesh_limit_GHz"] == 4 and not row["valid_band"]
        np.testing.assert_allclose(row["s11_real"], 1 / 3)
        port.attrs["ReferenceImpedance"] = 75
        with pytest.raises(ValueError, match="reference impedance"):
            metrics(h)


def test_inset_port_reflection():
    from examples.dgtd.mesh_refinement.inset import spectrum

    t = np.arange(64) * 1e-12
    v = np.zeros_like(t)
    v[1] = 1
    port = dict(time=t, Vtotal=v, Itotal=v / 100)
    np.testing.assert_allclose(spectrum(port, np.array([4e9, 5.1e9])), 1 / 3)
    port["Itotal"] = -v / 50
    with pytest.raises(ValueError, match="incident"):
        spectrum(port, np.array([5e9]))


def test_inset_baseline_and_refined_share_physical_model():
    from examples.dgtd.mesh_refinement.inset import build_scene
    from examples.dgtd.mesh_refinement.plot import RESULTS, near_slots

    base = build_scene().dgtd_domain
    refined = build_scene(mesh_refinement=True).dgtd_domain
    assert base.make_spec() == refined.make_spec()
    assert base.solver.mesh_refinement is False and refined.solver.mesh_refinement is True
    with np.load(RESULTS / "comparison.npz") as plotted:
        marks = plotted["marks"]
        hits = near_slots(marks)
        assert hits.sum() > len(marks) // 2
        assert set(np.sign(marks[hits, 0])) == {-1, 1}
        assert plotted["refined_slots"] > plotted["base_slots"]
        assert plotted["refined_cells"] < 1.2 * plotted["base_cells"]


def test_inset_refinement_improves_complex_reflection_against_both_references():
    from examples.dgtd.mesh_refinement.plot import RESULTS, reference_traces

    with np.load(RESULTS / "comparison.npz") as plotted:
        for trace in reference_traces():
            original = np.linalg.norm(plotted["base_s11"] - trace)
            refined = np.linalg.norm(plotted["refined_s11"] - trace)
            assert refined < original

@requires_gmsh
@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.usefixtures("metal_dgtd_device")
@pytest.mark.parametrize("method", ["lts-ab3", "lts-verlet"])
def test_refinement_metal_parity(tmp_path, method):
    """Compare physical gradient marks, the resulting mesh and an independent signal."""
    coupled = method == "lts-verlet"
    policy = g.DGTDMeshRefinement(indicator="gradient", target_size=0.0017, max_work_ratio=12)
    key = ("dgtd/" if coupled else "") + "ports/feed/Vtotal"
    results = []
    for device, stem in [(None, "cpu"), (True, "metal")]:
        scene = scene_for(policy, coupled=coupled, method=method)
        with h5py.File(run(scene, tmp_path / stem, metal=device)) as h:
            step = h["dgtd/mesh_refinement/pass_1"]
            assert step.attrs["accepted"]
            results.append((h["dgtd"].attrs["mesh_sha256"], step["scores"][:], h[key][:]))
    assert results[0][0] == results[1][0]
    for expected, actual in zip(results[0][1:], results[1][1:]):
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-5 * np.max(abs(expected)))


@pytest.mark.parametrize("phase", [0, 4])
def test_staggered_pilot_does_not_alias_a_sixteen_step_period(phase):
    op = SimpleNamespace(physical_count=2, inverse=np.tile(np.eye(3), (2, 1, 1)), yee=[])
    drive = g.Waveform(id="periodic", wave_type="sine", freq=1 / (16e-12), amp=1)
    pilot = Pilot(g.DGTDMeshRefinement(indicator="gradient"), op, 257, 1e-12, objects=[drive])
    fields = np.zeros((2, 4, 6))
    for i in range(257):
        fields[0, 1, 0] = np.sin(np.pi * ((i + phase) % 8) / 8)
        pilot.sample(fields, i)
    assert pilot.count == 33
    np.testing.assert_array_equal(pilot.marks(0.5)[0], [0])


@pytest.mark.parametrize("modal", [True, False])
def test_even_pilot_sampling_is_preserved_when_carrier_phases_are_well_spread(modal):
    from gprMax.dgtd.refinement import pilot_indices

    def indices(f):
        waveform = (
            g.EigenmodeBand(id="band", fmin=0.8 * f, fmax=1.2 * f, points=3)
            if modal else g.Waveform(id="wave", wave_type="sine", freq=f, amp=1)
        )
        return pilot_indices(257, 1e-12, [waveform])

    uniform = set(range(0, 257, 8))
    assert indices(1 / 32e-12) == uniform
    assert indices(1 / 16e-12) != uniform


def test_pilot_budget_includes_slow_media_sample_tables_and_gates():
    from gprMax.dgtd.refinement import pilot_indices

    policy = g.DGTDMeshRefinement()
    vertices = np.eye(2)
    op = SimpleNamespace(bulk=SimpleNamespace(inverse_by_group=np.full((1, 6), 1e8)))
    wave = SimpleNamespace(
        type="user", amp=1,
        userfunc=SimpleNamespace(x=np.array([0, 39e-9, 40e-9]), y=np.array([0, 1, 0])),
    )
    objects = [SimpleNamespace(kwargs=dict(start=5e-9, stop=5.1e-9))]
    steps = pilot_steps(
        policy, objects, vertices, 1e-9, 201, op=op, medium=SimpleNamespace(waveforms=[wave])
    )
    assert steps == 61
    picks = pilot_indices(steps, 1e-9, objects)
    assert len(picks) == 33
    assert {0, 6, steps - 1} <= picks
    assert picks == pilot_indices(steps, 1e-9, objects)


@pytest.mark.parametrize(
    "dtype, noise", [(float, 0), (float, 1e-12), (np.float32, 2 * np.finfo(np.float32).eps)]
)
def test_uniform_planar_gradient_does_not_break_ties_by_mesh_numbering(dtype, noise):
    from gprMax.dgtd.refinement2d import Pilot2D
    from tests.dgtd.test_standalone2d import _pair

    op = _pair("TM", "rk4", p=1)
    for sign in [-1, 1]:
        fields = np.zeros((2, 3, 3), dtype=dtype)
        fields[..., 0] = op.xyz[..., 0]
        fields[1] *= 1 + sign * noise
        pilot = Pilot2D(op, g.DGTDMeshRefinement(fraction=0.5), steps=1)
        pilot.sample(fields)
        points, sizes = pilot.targets(op)
        assert not len(points) and not len(sizes)


@pytest.mark.parametrize("indicator", ["gradient", "divergence"])
def test_planar_pilot_uses_the_mapped_gradient_and_area(indicator):
    from scipy.integrate import quad

    from gprMax.dgtd.refinement2d import Pilot2D
    from tests.dgtd.test_standalone2d import _pair

    op = _pair("TM", "rk4", p=1)
    # x = r (1 + a s), y = s. The test field u = r has a nonuniform
    # physical gradient despite a constant reference derivative.
    a = 0.2

    def mapped(bary):
        r, s = bary[:, 1:].T
        xy = np.stack((r * (1 + a * s), s), axis=-1)
        jac = np.zeros((2, len(r), 2, 2))
        jac[:, :, 0, 0] = 1 + a * s
        jac[:, :, 1, 0] = a * r
        jac[:, :, 1, 1] = 1
        return np.broadcast_to(xy, (2, len(r), 2)), jac

    op.geometry_order, op.map = 2, mapped
    op.mass *= 1 + a / 3
    pilot = Pilot2D(op, g.DGTDMeshRefinement(indicator=indicator), steps=1)
    values = np.zeros((2, 3, 3))
    values[:, 1, op.vector[0]] = 1
    pilot.sample(values)
    if indicator == "gradient":
        assert pilot.transform.shape == (2, 2, 2)
        integral = quad(lambda s: ((1 - s) + a**2 * (1 - s)**3 / 3) / (1 + a * s), 0, 1)[0]
    else:
        integral = quad(lambda s: (1 - s) / (1 + a * s), 0, 1)[0]
    np.testing.assert_allclose(pilot.scores, np.sqrt(integral), rtol=1e-9)
