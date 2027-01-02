"""Joint CAD and field order selection with the mesh-only production clock."""

from dataclasses import replace
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.hp_mesh import Clock, PatchSensor
from gprMax.dgtd.refinement import pilot_settings
from testing.dgtd.hp_refinement.volume.run import cube
from tests.dgtd.test_mesh_refinement import requires_gmsh, run, scene_for


def test_nested_policy():
    assert g.DGTDMeshRefinement().hp_refinement is False
    policy = g.DGTDMeshRefinement(hp_refinement=True, indicator="gradient")
    assert policy.hp_refinement == g.DGTDHPRefinement()
    assert policy.hp_refinement.max_order == 4
    with pytest.raises(ValueError, match="field_order"):
        g.DGTDSolver(field_order=5, mesh_refinement=policy)
    g.DGTDSolver(
        field_order=5,
        mesh_refinement=replace(policy, hp_refinement=g.DGTDHPRefinement(max_order=6)),
    )
    assert policy.hp_refinement.retry_wavelength is False
    assert policy.hp_refinement.save_trial_meshes is False
    with pytest.raises(TypeError, match="save_trial_meshes"):
        g.DGTDHPRefinement(save_trial_meshes=1)
    with pytest.raises(TypeError, match="retry_wavelength"):
        g.DGTDHPRefinement(retry_wavelength=1)
    region = g.DGTDDomain(solver=g.DGTDSolver(mesh_refinement=policy))
    settings, _, solver = pilot_settings(region, 1e9)
    assert settings is policy and solver.field_order == 1 and not solver.mesh_refinement
    with pytest.raises(TypeError, match="hp_refinement"):
        g.DGTDSolver(hp_refinement=True)
    with pytest.raises(TypeError, match="hp_refinement"):
        g.DGTDMeshRefinement(hp_refinement=1)
    with pytest.raises(ValueError, match="field_order"):
        g.DGTDSolver(
            field_order=3,
            mesh_refinement=replace(
                policy, hp_refinement=g.DGTDHPRefinement(max_order=2)
            ),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"calibration": "unknown"},
        {"min_order": 0},
        {"max_order": True},
        {"max_order": None},
        {"min_order": 3, "max_order": 2},
        {"max_coarsening_factor": 0.9},
        {"max_refinement_factor": np.inf},
        {"smoothness_threshold": np.nan},
        {"smoothness_threshold": 1.1},
    ],
)
def test_invalid_policy(kwargs):
    with pytest.raises(ValueError):
        g.DGTDHPRefinement(**kwargs)


def test_patch_sensor_distinguishes_quiet_linear_and_discontinuous():
    op = cube(3, 1)
    sensor = PatchSensor(op, np.arange(op.k))
    fields = np.zeros((op.k, op.n, 6))
    sensor.sample(fields)
    assert not sensor.finish().lit.any()
    fields[..., 2] = 1000 * op.xyz[..., 0]
    sensor.sample(fields)
    data = sensor.finish()
    assert data.lit.any()
    assert np.all(data.roughness[data.lit] < 1e-20)
    cell = np.flatnonzero(data.lit)[0]
    fields[cell] *= -1
    sensor.sample(fields)
    assert sensor.finish().roughness[cell] > 0.1


def test_one_tick_is_a_hard_floor():
    medium = SimpleNamespace()
    clock = Clock(0.125, 1.0, 10)
    with pytest.raises(ValueError, match="fine-step"):
        clock.apply(medium, np.nextafter(0.125, 0))
    clock.apply(medium, 0.125)
    assert (medium.dt, medium.timewindow, medium.iterations) == (1, 9, 10)


def test_joint_clock_keeps_exact_source_gate_endpoint():
    # Multiplying back by the number of intervals loses one ulp. A drive
    # gated to the requested window must still fit the accepted clock.
    original = SimpleNamespace(timewindow=1e-9, iterations=536, dt=1e-9 / 535)
    plan = SimpleNamespace(medium=original, dt=original.dt / 8)
    trial = SimpleNamespace()
    Clock.capture(plan).apply(trial, plan.dt)
    assert trial.timewindow == original.timewindow


def test_hp_wavelength_limit_includes_material_resonances():
    from scipy.constants import epsilon_0, mu_0

    from gprMax.dgtd import _MeshSizing, _RegionSpec
    from gprMax.dgtd.bulk import BulkMedia
    from gprMax.dgtd.hp_mesh import _wave_interval
    from gprMax.materials import DispersiveMaterial

    pole = DispersiveMaterial(0, "pole")
    pole.type, pole.poles = "lorentz", 1
    pole.tau, pole.alpha, pole.deltaer = [1e9], [2e7], [2.0]
    spec = _RegionSpec(None, solid_cad={}, mesh_sizing=_MeshSizing(2e9))
    mesh = {"tet_names": ["pole"], "tet_group": [0]}
    bulk = BulkMedia(mesh, spec, [pole], epsilon_0, mu_0)
    interval = _wave_interval(SimpleNamespace(spec=spec, bulk=bulk), 0)
    resonance, upper = bulk._inverse_wavelength(0, np.array([1e9, 2e9]))
    assert resonance > 10 * upper
    assert 0 < interval <= 0.1 / resonance


def test_order_example_measures_face_connected_groups():
    from examples.dgtd.hp_refinement.silhouettes import dimensions, trial_metrics

    assert dimensions("large") == (240, 120, 60, 36)
    # The first two share an edge. The third touches the second at a point.
    corners = (
        np.array(
            [
                [[0, 0], [1, 0], [0, 1]],
                [[1, 0], [1, 1], [0, 1]],
                [[1, 1], [2, 1], [1, 2]],
                [[0, 8], [1, 8], [0, 9]],
            ]
        )
        / 10
    )
    orders = np.array([6, 6, 6, 4])
    metrics = trial_metrics(corners, orders, 6, "large")
    assert metrics["cap_group_sizes"] == [2, 1]
    assert metrics["air"]["P4"]["triangles"] == 1
    assert metrics["soil"]["P6"]["median_mm2"] == pytest.approx(5000)
    assert not trial_metrics(corners, orders, 5, "large")["cap_group_sizes"]


@pytest.mark.parametrize(
    "changed", ["reference", "dt", "integration_dt", "samples", "backend"]
)
def test_order_example_rejects_mismatched_solve(monkeypatch, tmp_path, changed):
    from examples.dgtd.hp_refinement import run as example

    args = SimpleNamespace(output=tmp_path, threads=1, gpu=None, metal=False)
    base = {
        "mesh": "a",
        "dt": 1,
        "integration_dt": 0.125,
        "samples": 10,
        "backend": "cpu",
        "triangles": 2,
        "loop_s": 1,
        "total_s": 2,
    }
    trial = {**base, "reference": "a", changed: None}
    results = iter((base, trial))
    monkeypatch.setattr(g, "run", lambda **kwargs: None)
    monkeypatch.setattr(example, "read", lambda *_: (next(results), None, None))
    with pytest.raises(ValueError, match="targets_P3"):
        example.solve_trials(args, "targets", lambda *_: None, {"P3": True})


def _planar(policy, family="TM"):
    scene = g.Scene()
    scene.add(g.TimeWindow(time=5e-10))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.DomainMode(mode=family))
    region = g.DGTDDomain((0.0, 0.0, 0.0), (0.08, 0.08, np.inf))
    region.add(
        g.DGTDMesh(
            max_frequency=4e9,
            geometry_order=1,
            elements_per_wavelength=20,
            interface_factor=1,
            growth_rate=1.85,
            feed_refinement=False,
        )
    )
    region.add(g.DGTDSolver(time_integrator="lts-ab3", mesh_refinement=policy))
    region.add(g.PMLThickness(thickness=0))
    region.add(g.Waveform(wave_type="sine", amp=1, freq=1e9, id="pulse"))
    dipole = g.HertzianDipole if family == "TM" else g.MagneticDipole
    region.add(dipole(p1=(0.038, 0.038, np.inf), polarisation="z", waveform_id="pulse"))
    region.add(g.Rx(p1=(0.05, 0.05, np.inf)))
    scene.add(region)
    return scene


@requires_gmsh
@pytest.mark.integration
def test_joint_study_protects_all_recorded_sites_and_reuses_the_plan(tmp_path):
    from tests.dgtd.test_native_studies import _run

    policy = g.DGTDMeshRefinement(
        pilot_preset="coarse", max_work_ratio=6, target_size=0.001,
        hp_refinement=g.DGTDHPRefinement(calibration="off"),
    )
    scene = _planar(policy)
    children = scene.dgtd_domain.children
    src = next(o for o in children if isinstance(o, g.HertzianDipole))
    rx = next(o for o in children if isinstance(o, g.Rx))
    muted = g.Rx((0.024, 0.059, np.inf), id="muted")
    scene.add(muted)
    cases = [
        g.StudyCase("first", [g.ObjectState(src), g.ObjectState(muted, record=False)]),
        g.StudyCase("next", [
            g.ObjectState(src, position=(0.029, 0.026, np.inf)),
            g.ObjectState(rx, position=(0.059, 0.062, np.inf)),
            g.ObjectState(muted, record=False),
        ]),
    ]
    _run(scene, tmp_path / "scan", g.GPRStudy(cases))
    with h5py.File(tmp_path / "scan1.h5") as first, h5py.File(tmp_path / "scan2.h5") as second:
        step = first["dgtd/mesh_refinement/pass_1"].attrs
        assert step["hp_site_cells"] == 4
        assert step["hp_accepted"], dict(step)
        for key in ("mesh_sha256", "integration_dt", "dt"):
            assert first["dgtd"].attrs[key] == second["dgtd"].attrs[key]
        np.testing.assert_array_equal(first["dgtd/hp/orders"][:], second["dgtd/hp/orders"][:])
        recorded = [rx for rx in second["rxs"].values() if rx.attrs["Recorded"]]
        assert len(recorded) == 1
        np.testing.assert_allclose(recorded[0].attrs["Position"], [0.059, 0.062, 0])
        assert np.linalg.norm(recorded[0]["Ez"][:]) > 0


@requires_gmsh
@pytest.mark.integration
def test_fixed_linear_scan_protects_later_dipoles_and_probes(tmp_path):
    from tests.dgtd.test_native_studies import _run

    policy = g.DGTDMeshRefinement(
        pilot_preset="coarse", max_work_ratio=6, target_size=0.001,
        hp_refinement=g.DGTDHPRefinement(calibration="off"),
    )
    scene = _planar(policy)
    scene.add(g.SrcSteps((-0.009, -0.012, 0)))
    scene.add(g.RxSteps((0.009, 0.012, 0)))
    _run(scene, tmp_path / "scan", n=2, geometry_fixed=True)
    with h5py.File(tmp_path / "scan1.h5") as first, h5py.File(tmp_path / "scan2.h5") as second:
        step = first["dgtd/mesh_refinement/pass_1"].attrs
        assert step["hp_site_cells"] == 4
        assert step["hp_accepted"], dict(step)
        np.testing.assert_array_equal(first["dgtd/hp/orders"][:], second["dgtd/hp/orders"][:])
        np.testing.assert_allclose(second["rxs/rx1"].attrs["Position"], [0.059, 0.062, 0])


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("family, field", [("TM", "Ez"), ("TE", "Hz")])
def test_coarsen_at_accepted_mesh_clock(tmp_path, family, field):
    policy = g.DGTDMeshRefinement(
        pilot_preset="coarse", max_work_ratio=6, target_size=0.001
    )
    reference = run(_planar(policy, family), tmp_path / "mesh")
    hp = g.DGTDHPRefinement(calibration="off", save_trial_meshes=True)
    joint = run(_planar(replace(policy, hp_refinement=hp), family), tmp_path / "joint")
    with h5py.File(reference) as a, h5py.File(joint) as b:
        base, final = a["dgtd"], b["dgtd"]
        step = final["mesh_refinement/pass_1"]
        assert step.attrs["accepted"] and step.attrs["hp_accepted"], dict(step.attrs)
        assert "hp" not in base
        assert step.attrs["hp_reference_mesh_sha256"] == base.attrs["mesh_sha256"]
        assert step.attrs["hp_site_cells"] == 2
        assert step.attrs["hp_embedded_vertices"] > 0
        assert "hp_p5_eligible" not in step.attrs
        assert step.attrs["hp_work_ratio"] < 1
        assert final.attrs["triangles"] < base.attrs["triangles"]
        assert set(np.unique(final["hp/orders"])) == {2, 3}
        ceiling = step.attrs["hp_order_ceiling"]
        corners = step[f"hp_p{ceiling}_corners"]
        assert corners.attrs["units"] == "m"
        np.testing.assert_array_equal(
            corners[:], final["vertices"][:, :2][final["tri"][:]]
        )
        np.testing.assert_array_equal(
            step[f"hp_p{ceiling}_orders"][:], final["hp/orders"][:]
        )
        np.testing.assert_array_equal(
            step[f"hp_p{ceiling}_order_counts"][:],
            np.bincount(final["hp/orders"][:], minlength=ceiling + 1)[1:],
        )
        for key in ("dt", "integration_dt"):
            assert final.attrs[key] == base.attrs[key]
        assert a.attrs["Iterations"] == b.attrs["Iterations"]
        for key in ("marked_centers", "targets", "scores"):
            np.testing.assert_array_equal(
                step[key], base["mesh_refinement/pass_1/" + key]
            )
        assert np.isfinite(final["final_fields"][:]).all()
        trace = a[f"rxs/rx1/{field}"][:]
        assert np.linalg.norm(trace - b[f"rxs/rx1/{field}"][:]) < 0.01 * np.linalg.norm(
            trace
        )


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("coupled", [False, True])
def test_unilluminated_volume_retains_reference(tmp_path, coupled):
    policy = g.DGTDMeshRefinement(hp_refinement=True)
    with h5py.File(
        run(scene_for(policy, coupled=coupled, drive=False), tmp_path / "quiet")
    ) as f:
        group = f["dgtd"]
        step = group["mesh_refinement/pass_1"]
        assert not step.attrs["hp_accepted"]
        assert step.attrs["hp_reason"] == "no eligible coarsening patch"
        assert step.attrs["hp_reference_mesh_sha256"] == group.attrs["mesh_sha256"]
        assert step.attrs["hp_reference_fine_dt"] == group.attrs["integration_dt"]
        assert "hp" not in group


def test_attenuation_cap_only_affects_the_lossy_material(tmp_path):
    from gprMax.dgtd.gmsh_reader import BulkField

    path = tmp_path / "bulk.npz"
    np.savez(path, centers=[[0.0, 0.0, 0.0]], factors=[2.0])
    field = BulkField(path)
    field.limit(
        1, {"attenuation_length_m": 0.003, "elements_per_attenuation_length": 2}, 0.001
    )
    assert field.size(1, (0, 0, 0), 1, 0.5) == 1.5
    assert field.size(2, (0, 0, 0), 1, 0.5) == 2


@requires_gmsh
@pytest.mark.integration
@pytest.mark.slow
def test_driven_volume_coarsens_at_the_accepted_clock(tmp_path):
    from examples.dgtd.hp_refinement.volume import compare, scene

    def solve(name, hp):
        return run(scene(14, hp), tmp_path / name)

    reference = solve("mesh", False)
    joint = solve("joint", g.DGTDHPRefinement(calibration="off"))
    results = compare(reference, joint)
    assert results["planner"]["hp_accepted"], results["planner"]
    assert results["storage"] == "compact"
    assert results["tetrahedra"][1] < results["tetrahedra"][0]
    assert max(results["relative_l2"].values()) < 0.01
    assert results["rx1_vector_l2"] < 0.005
    step = results["planner"]
    prefix = f"hp_p{step['hp_order_ceiling']}"
    assert step[prefix + "_mixed_faces"] > 0
    assert step[prefix + "_retained_patch_cells"] >= step["hp_site_cells"]
    assert "hp_p4_eligible" in step and "hp_p5_eligible" not in step


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("coupled", [False, True])
def test_driven_volume_keeps_accepted_mesh_on_infeasible_trial(tmp_path, coupled):
    policy = g.DGTDMeshRefinement(
        indicator="gradient",
        target_size=0.0017,
        max_work_ratio=12,
        pilot_preset="production",
        hp_refinement=True,
    )
    with h5py.File(run(scene_for(policy, coupled=coupled), tmp_path / "drive")) as f:
        group = f["dgtd"]
        step = group["mesh_refinement/pass_1"].attrs
        assert step["accepted"] and step["hp_illuminated"] > 0
        assert not step["hp_accepted"]
        if coupled:
            # The coupled feed and its neighbours exclude all remaining cells.
            assert step["hp_reason"] == "no eligible coarsening patch"
            assert step["hp_geometry_limited"] > 0 and step["hp_p3_eligible"] == 0
        else:
            assert step["hp_p3_eligible"] > 0
            assert step["hp_reason"] == "hp mesh exceeds the reference fine-step limit"
            assert step["hp_p3_reason"] == step["hp_reason"]
            assert step["hp_reference_fine_dt"] == group.attrs["integration_dt"]
            assert step["hp_reference_sync_dt"] == group.attrs["dt"]
        assert step["candidate_mesh_sha256"] == group.attrs["mesh_sha256"]
        assert step["candidate_dt"] == group.attrs["integration_dt"]
        assert "hp" not in group


def test_coupled_clock_preserves_half_step_and_complete_lts_blocks():
    clock = Clock(0.125, 1.5, 12)
    assert clock.coupled(3.0, 0.25, 4) == (12, 4)
    assert clock.coupled(3.0, 0.125, 2) == (12, 2)
    with pytest.raises(ValueError, match="fine-step"):
        clock.coupled(3.0, 0.124, 4)


def test_coupled_work_counts_shared_dipole_without_mutating_the_clock():
    from gprMax.dgtd.hp_mesh import work

    op = cube(1, 2)
    op.spec.time_integrator = "lts-verlet"
    source = g.HertzianDipole((0.5, 0.5, 0.5), "z", "drive")
    plan = SimpleNamespace(op=op, strides=np.full(op.k, 4), dt=0.01)
    # The body diagonal belongs to all six tetrahedra.
    assert work(plan, objects=[source]) == pytest.approx(4 * work(plan))
    np.testing.assert_array_equal(plan.strides, 4)


def test_restarted_coupled_scan_uses_snapped_steps_for_sources_and_arrays(monkeypatch):
    from gprMax import config
    from gprMax.dgtd.point_sources import coupled_objects, stepped_objects

    source = g.HertzianDipole((0.03, 0.04, 0.05), "z", "drive")
    array = g.RxArray((0.04, 0.02, 0.05), (0.05, 0.02, 0.05), (0.01, 0, 0))
    grid = SimpleNamespace(
        dgtd_region=SimpleNamespace(runtime_children=[source, array]),
        srcsteps=np.array([-1, 0, 0]), rxsteps=np.array([0, 2, 0]),
        dl=np.array([0.002, 0.003, 0.004]),
    )
    monkeypatch.setattr(config, "get_model_config", lambda: SimpleNamespace(model_num=2))
    first = coupled_objects(grid, None)
    sites = stepped_objects(first, None, 0, count=3)
    sources = [obj for obj in sites if isinstance(obj, g.HertzianDipole)]
    arrays = [obj for obj in sites if isinstance(obj, g.RxArray)]
    np.testing.assert_allclose([obj.point[0] for obj in sources], [0.026, 0.024, 0.022])
    for name in ("lower_point", "upper_point"):
        np.testing.assert_allclose([getattr(obj, name)[1] for obj in arrays], [0.032, 0.038, 0.044])
    assert source.point[0] == 0.03 and array.lower_point[1] == 0.02


def test_coupled_timing_cache_tracks_the_actual_source_position(monkeypatch):
    from gprMax import config
    from gprMax.dgtd import hp_timing
    from gprMax.study_identity import fingerprint

    source = g.HertzianDipole((0.03, 0.04, 0.05), "z", "drive")
    host = SimpleNamespace(
        dgtd_region=SimpleNamespace(runtime_children=[source]), dt=2e-12, waveforms=[],
        srcsteps=np.array([1, 0, 0]), rxsteps=np.zeros(3), dl=np.full(3, 0.002),
    )
    spec = SimpleNamespace(interface_matching="none", mode=None)
    op = SimpleNamespace(spec=spec, geometry_order=1, medium=None)
    plan = SimpleNamespace(op=op, dt=1e-12, strides=None)
    model = SimpleNamespace(model_num=0)
    monkeypatch.setattr(config, "get_model_config", lambda: model)
    monkeypatch.setattr(hp_timing, "_operator", lambda op: "fixed")
    previous = fingerprint(hp_timing._identity(plan, host))
    model.model_num += 1
    assert fingerprint(hp_timing._identity(plan, host)) != previous


def test_coarsened_tetrahedral_patch_can_pay_for_expanded_p3():
    from gprMax.dgtd import _RegionSpec
    from gprMax.dgtd.hp import configure
    from gprMax.dgtd.hp_mesh import proposals, work

    pilot = cube(5, 1)
    sensor = PatchSensor(pilot, np.arange(pilot.k))
    fields = np.zeros((pilot.k, pilot.n, 6))
    fields[..., 2] = 1 + pilot.xyz[..., 0]
    sensor.sample(fields)
    reference = cube(6, 2)
    reference.spec = _RegionSpec(
        solid_cad={},
        geometry=None,
        geometry_order=1,
        mesh_sizing=g.DGTDMesh("fine", max_frequency=0.2).sizing(None),
    )
    base = SimpleNamespace(op=reference, dt=reference.dt_limit, steps=2, strides=None)
    trial = next(proposals(base, sensor.finish(), g.DGTDHPRefinement(), None))
    coarse = cube(3, 3)
    coarse.spec = trial.spec
    hp = configure(coarse, [], pilot=trial)
    assert set(hp.orders) == {2, 3}
    assert coarse.dt_limit >= base.dt
    assert work(SimpleNamespace(op=coarse, dt=base.dt, strides=None)) < work(base)


def test_joint_remesh_keeps_count_based_absorber_at_reference_depth():
    from gprMax.dgtd import _RegionSpec
    from gprMax.dgtd.hp_mesh import proposals
    from gprMax.dgtd.standalone import _pml_thickness

    reference = cube(6, 2)
    reference.spec = _RegionSpec(
        None, solid_cad={}, geometry_order=1,
        mesh_sizing=g.DGTDMesh("fine", max_frequency=0.2).sizing(None),
    )
    objects = [g.PMLThickness(thickness=(1, 0, 0, 0, 0, 0))]
    widths = _pml_thickness(objects, reference)
    medium = SimpleNamespace(dt=reference.dt_limit, iterations=10)
    base = SimpleNamespace(
        op=reference, dt=medium.dt, medium=medium,
        pml=SimpleNamespace(thickness=widths.reshape(2, 3), elements=()),
    )
    pilot = cube(5, 1)
    sensor = PatchSensor(pilot, np.arange(pilot.k))
    sensor.sample(np.ones((pilot.k, pilot.n, 6)))
    trial = next(proposals(base, sensor.finish(), g.DGTDHPRefinement(), None))
    coarse = cube(3, 3)
    assert _pml_thickness(objects, coarse)[0] > widths[0]
    coarse.spec = trial.spec
    np.testing.assert_array_equal(_pml_thickness(objects, coarse), widths)


def test_foreign_reference_cells_cannot_waive_wavelength_check():
    from gprMax.dgtd import _RegionSpec
    from gprMax.dgtd.hp import configure
    from gprMax.dgtd.hp_mesh import WavelengthLimit, proposals

    pilot = cube(3, 1)
    sensor = PatchSensor(pilot, np.arange(pilot.k))
    sensor.sample(np.ones((pilot.k, pilot.n, 6)))
    reference = cube(4, 2)
    reference.spec = _RegionSpec(
        solid_cad={},
        geometry=None,
        geometry_order=1,
        mesh_sizing=g.DGTDMesh("fine", max_frequency=2).sizing(None),
    )
    base = SimpleNamespace(op=reference, dt=reference.dt_limit, steps=2, strides=None)
    trial = next(proposals(base, sensor.finish(), g.DGTDHPRefinement(), None))
    # Simulate an unresolved thin layer. None of the nearest samples is a
    # valid measure of the spacing on this side of the dielectric interface.
    trial.groups = np.full(len(trial.groups), "soil")
    coarse = cube(2, 3)
    coarse.spec = trial.spec
    with pytest.raises(WavelengthLimit) as error:
        configure(coarse, [], pilot=trial)
    assert len(error.value.centers) == coarse.physical_count
    assert np.all(error.value.groups == "air")


def test_rough_patch_requires_explicit_sufficient_subdivision():
    from gprMax.dgtd import _RegionSpec
    from gprMax.dgtd.hp_mesh import proposals

    op = cube(3, 2)
    op.spec = _RegionSpec(
        solid_cad={},
        geometry=None,
        geometry_order=1,
        mesh_sizing=g.DGTDMesh("fine", max_frequency=0.2).sizing(None),
    )
    pilot = cube(3, 1)
    sensor = PatchSensor(pilot, np.arange(pilot.k))
    fields = np.ones((pilot.k, pilot.n, 6))
    fields[np.flatnonzero(sensor.valid)[0]] *= -1
    sensor.sample(fields)
    samples = sensor.finish()
    rough = samples.lit & (samples.roughness > 0.1)
    assert rough.any()
    base = SimpleNamespace(op=op, dt=op.dt_limit, steps=2)
    for factor, expected in [(1, 1), (1.9, 1), (2, 0.5)]:
        policy = g.DGTDHPRefinement(min_order=1, max_refinement_factor=factor)
        trial = next(proposals(base, samples, policy, None))
        assert np.all(trial.targets.factors[rough] == expected)
        assert np.all(trial.targets.factors[~samples.lit] == 1)


def test_broad_smooth_patch_replaces_many_tetrahedra_at_p4():
    from gprMax.dgtd import _RegionSpec
    from gprMax.dgtd.hp import configure
    from gprMax.dgtd.hp_mesh import proposals, work

    pilot = cube(7, 1)
    sensor = PatchSensor(pilot, np.arange(pilot.k))
    sensor.sample(np.ones((pilot.k, pilot.n, 6)))
    samples = sensor.finish()
    degrees = samples.ceilings(2, 6, 0.1)
    assert set(degrees) == {2, 3, 4, 5, 6}
    assert np.all(degrees[~samples.lit] == 2)
    # One rough cell excludes itself and prevents P4 on its face neighbours.
    cell = np.flatnonzero(degrees == 6)[0]
    samples.roughness[cell] = 0.5
    reduced = samples.ceilings(2, 6, 0.1)
    assert reduced[cell] == 2
    assert (reduced[pilot.plus[cell, :, 0] // pilot.n] == 3).all()

    ref = cube(8, 2)
    ref.spec = _RegionSpec(
        geometry=None,
        solid_cad={},
        geometry_order=1,
        mesh_sizing=g.DGTDMesh("extra_fine", max_frequency=0.2).sizing(None),
    )
    base = SimpleNamespace(op=ref, dt=ref.dt_limit, steps=2, strides=None)
    policy = g.DGTDHPRefinement(max_order=4)
    trials = list(proposals(base, sensor.finish(), policy, None))
    assert [t.spec.order for t in trials] == [3, 4]
    assert [t.targets.factors.max() for t in trials] == [2, 3]
    report = {}
    capped = replace(policy, max_coarsening_factor=2)
    assert len(list(proposals(base, sensor.finish(), capped, None, report))) == 1
    assert report["hp_p4_eligible"] > 0
    assert report["hp_p4_reason"] == "no increase in requested element size"
    ref.spec = replace(
        ref.spec,
        mesh_sizing=replace(ref.spec.mesh_sizing, elements_per_wavelength=14),
    )
    first, wider = proposals(base, sensor.finish(), policy, None)
    assert first.targets.factors.max() == 2
    np.testing.assert_allclose(np.unique(wider.targets.factors), [1, 2, 4.2])
    limited = replace(policy, max_coarsening_factor=2.5)
    _, capped = proposals(base, sensor.finish(), limited, None)
    assert capped.targets.factors.max() == 2.5
    coarse = cube(3, 4)
    coarse.spec = trials[-1].spec
    hp = configure(coarse, [], pilot=trials[-1])
    assert 4 in hp.orders
    assert coarse.dt_limit >= base.dt
    assert coarse.k * 18 < ref.k
    assert work(SimpleNamespace(op=coarse, dt=base.dt, strides=None)) < work(base)


def test_geometry_limits_smooth_fields_at_material_changes_and_pml():
    from gprMax.dgtd.hp_mesh import geometry_ceilings

    op = cube(5, 2)
    plan = SimpleNamespace(op=op)
    uncut = geometry_ceilings(plan, 2, 6)
    cell = np.flatnonzero(uncut == 6)[0]
    peers = op.plus[cell, :, 0] // op.n
    op.volume_names[cell] = "new"
    limited = geometry_ceilings(plan, 2, 6)
    assert limited[cell] == 2
    assert (limited[peers] == 2).all()
    assert (limited == 6).any()
    op.volume_names[cell] = "air"
    plan.pml = SimpleNamespace(elements=[cell])
    limited = geometry_ceilings(plan, 2, 6)
    assert limited[cell] == 2
    assert (limited[peers] == 2).all()


def test_planner_selects_cheapest_feasible_order_at_reference_clock(
    monkeypatch, tmp_path
):
    from gprMax.dgtd import refinement

    spec = SimpleNamespace(mode=None, order=2)

    def plan(p, elements, cost, dt=0.125):
        hp = SimpleNamespace(orders=np.array([p]), protected=np.array([False]))
        op = SimpleNamespace(
            k=elements, spec=spec, mesh_hash=str(p), hp=None if p == 2 else hp
        )
        return SimpleNamespace(op=op, dt=dt, steps=8, strides=None, price=cost)

    base = plan(2, 100, 100)
    candidates = {
        3: plan(3, 60, 90),
        4: plan(4, 40, 70),
        5: plan(5, 30, 80),
        6: plan(6, 20, 50, dt=0.0625),
    }
    trials = [
        SimpleNamespace(spec=SimpleNamespace(order=p), targets=p, nominal=2)
        for p in candidates
    ]
    monkeypatch.setattr(refinement, "proposals", lambda *args: iter(trials))
    monkeypatch.setattr(refinement, "hp_work", lambda p, **kwargs: p.price)
    policy = g.DGTDMeshRefinement(hp_refinement=True)
    planner = refinement.Refinement(
        policy, spec, base, lambda targets, pilot: candidates[targets]
    )
    planner.samples = object()
    report = {}
    planner._joint_trial(report)
    assert planner.selected is candidates[4]
    assert report["hp_order_ceiling"] == 4
    assert report["hp_work_ratio"] == 0.7
    assert report["hp_p6_reason"] == "reference clock changed"

    # A high degree required by a load is not a bulk promotion, even on
    # a smaller mesh with a lower estimated update cost.
    candidates[4].op.hp.protected[:] = True
    planner.selected = base
    report = {}
    planner._joint_trial(report)
    assert planner.selected is candidates[5]
    assert report["hp_p4_reason"] == "no unprotected higher-order cells"
    assert report["hp_p4_promoted_cells"] == 0
    assert report["hp_p4_order_counts"][-1] == 1
    candidates[4].op.hp.protected[:] = False

    # A cheap measured update can overturn the worst analytical rank.
    from gprMax.dgtd import hp_timing

    base.medium = SimpleNamespace(iterations=300, dt=1.0)
    for candidate in candidates.values():
        candidate.medium = base.medium
    times = {100: 1.0, 60: 0.5, 40: 0.65, 30: 0.75}
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(hp_timing, "_key", lambda plans, host: str(plans[0].op.k))
    monkeypatch.setattr(hp_timing, "measure", lambda plan, _: times[plan.op.k])
    planner.selected = base
    report = {}
    planner._joint_trial(report)
    assert planner.selected is candidates[3]
    assert report["hp_p3_replacement_ratio"] == pytest.approx(100 / 60)
    assert report["hp_p3_break_even_ratio"] == pytest.approx(0.5 * 100 / 60)
    assert "hp_p6_step_seconds" not in report


def test_measured_ranking_cache_and_fallback(monkeypatch, tmp_path):
    from gprMax.dgtd import hp_timing

    base = SimpleNamespace(
        medium=SimpleNamespace(iterations=300), op=SimpleNamespace(k=100)
    )
    options = [
        (0.7, 3, SimpleNamespace(op=SimpleNamespace(k=50))),
        (1.1, 4, SimpleNamespace(op=SimpleNamespace(k=25))),
    ]
    report = {}
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(hp_timing, "_key", lambda plans, host: str(plans[0].op.k))
    samples = iter([1.0, 1.05, 0.8, 1.0, 0.98, 1.0, float("nan")])
    monkeypatch.setattr(hp_timing, "measure", lambda *args: next(samples))
    for source in ("measured", "cached"):
        assert hp_timing.choose(base, options, "auto", None, report) == options[1]
        assert report["hp_calibration"] == source
        assert report["hp_time_ratio"] == 0.8
        assert report["hp_p4_break_even_ratio"] == 3.2
    assert hp_timing.choose(base, options, "refresh", None, {}) is None
    assert hp_timing.choose(base, options, "auto", None, {}) is None
    (tmp_path / "gprMax/dgtd/50.json").write_text("[]")
    assert hp_timing.choose(base, options, "auto", None, report) == options[0]
    assert report["hp_calibration"] == "unavailable"
    assert hp_timing.choose(base, options, "off", None, report) == options[0]
    assert report["hp_calibration"] == "off"
    base.medium.iterations = 60
    assert hp_timing.choose(base, options, "auto", None, report) == options[0]
    assert report["hp_calibration"] == "short"


def test_failed_geometry_screen_keeps_accepted_mesh(monkeypatch):
    from gprMax.dgtd import refinement

    def no_patch(*args):
        raise ValueError("unresolved support")

    monkeypatch.setattr(refinement, "proposals", no_patch)
    spec = SimpleNamespace(mode=None, order=2)
    op = SimpleNamespace(mesh_hash="reference", k=20, spec=spec)
    base = SimpleNamespace(op=op, dt=0.125, steps=8, strides=None)
    planner = refinement.Refinement(g.DGTDMeshRefinement(hp_refinement=True), spec, base, None)
    planner.samples = object()
    report = {}
    planner._joint_trial(report)
    assert planner.selected is base
    assert not report["hp_accepted"]
    assert "unresolved support" in report["hp_reason"]


def test_failed_second_pilot_does_not_reuse_first_pass_samples():
    from gprMax.dgtd.refinement import Refinement

    spec = SimpleNamespace(mode=None, order=2, hp_refinement=None)
    op = SimpleNamespace(mesh_hash="reference", k=20, spec=spec)
    base = SimpleNamespace(op=op, dt=0.125, steps=8, strides=None, mesh={})
    policy = g.DGTDMeshRefinement(hp_refinement=True, max_passes=2)
    planner = Refinement(policy, spec, base, None)
    planner.samples = object()
    planner.reports.append({"accepted": True, "reason": "accepted"})
    planner.unavailable(ValueError("pilot failed"))
    assert planner.finish(None) is base
    assert planner.reports[-1]["hp_reason"] == "pilot unavailable"


def _coupled_planar(policy):
    scene = g.Scene()
    scene.add(g.DomainMode(mode="TM"))
    scene.add(g.Domain(p1=(0.12, 0.12, np.inf)))
    scene.add(g.Discretisation(p1=(0.005,) * 3))
    scene.add(g.PMLThickness(thickness=3))
    scene.add(g.TimeWindow(iterations=24))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="line"))
    patch = g.SubGridDGTD((0.04, 0.04, 0), (0.08, 0.08, np.inf))
    patch.add(g.DGTDMesh(preset="coarser", max_frequency=6e9, geometry_order=1))
    patch.add(g.DGTDSolver(time_integrator="lts-verlet", mesh_refinement=policy))
    patch.add(
        g.HertzianDipole(
            p1=(0.057, 0.058, np.inf), polarisation="z", waveform_id="line"
        )
    )
    patch.add(g.Rx(p1=(0.066, 0.061, np.inf), outputs=["Ez"]))
    scene.add(patch)
    return scene


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("kind", ["rk4", "lts-ab3", "lts-verlet", "2d", "2d-coupled"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.gpu),
        pytest.param("metal", marks=pytest.mark.gpu),
    ],
)
def test_scratch_timing_preserves_production(
    monkeypatch, tmp_path, kind, device, request
):
    from gprMax.dgtd import hp_timing, refinement

    def scene(enabled):
        policy = g.DGTDMeshRefinement(hp_refinement=enabled)
        if kind == "2d-coupled":
            return _coupled_planar(policy)
        if kind == "2d":
            return _planar(policy)
        return scene_for(policy, coupled=kind == "lts-verlet", method=kind)

    samples = []

    def time_only(self, report):
        if kind == "2d":
            from gprMax.dgtd.hp_mesh import work

            work(self.selected)
            system = self.selected.hp_system
        key = hp_timing._key([self.selected], self.host)
        samples.append(hp_timing.measure(self.selected, self.host))
        assert key == hp_timing._key([self.selected], self.host)
        if kind == "2d":
            assert self.selected.hp_system is system
            assert system.op is self.selected.op

    monkeypatch.setattr(refinement.Refinement, "_joint_trial", time_only)
    options = {}
    if device == "cuda":
        options["gpu"] = [request.getfixturevalue("gpu_device")]
    elif device == "metal":
        request.getfixturevalue("metal_dgtd_device")
        options["metal"] = True
    before = run(scene(False), tmp_path / "before", **options)
    after = run(scene(True), tmp_path / "after", **options)
    assert len(samples) == 1 and 0 < samples[0] < np.inf
    with h5py.File(before) as a, h5py.File(after) as b:
        key = (
            "dgtd/rxs/rx1/Ez"
            if kind in ("2d-coupled", "lts-verlet")
            else "dgtd/final_fields"
        )
        np.testing.assert_array_equal(a[key][:], b[key][:])


@pytest.mark.parametrize("hybrid", [False, True])
def test_metal_timing_waits_for_completed_work(monkeypatch, hybrid):
    from gprMax.dgtd import hp_timing

    events = []
    queue = SimpleNamespace(synchronise=lambda: events.append("sync"))
    backend = SimpleNamespace(queue=queue, submit=lambda: events.append("submit"))
    if hybrid:
        backend = SimpleNamespace(sync=queue.synchronise)
    times = iter((10.0, 14.0, 34.0, 38.0))
    monkeypatch.setattr(hp_timing, "perf_counter", lambda: next(times))
    timer = hp_timing._Timer(backend)
    timer.run(lambda: events.append("step"))
    barrier = ["sync"] if hybrid else ["submit", "sync"]
    assert events == ["step"] * 3 + barrier + (["step"] * 2 + barrier) * 3
    assert timer.seconds() == 2.0


@pytest.mark.parametrize(
    "samples,interval,expected",
    [(10, 1e-4, 9), (21, 1e-4, 20), (400, 1e-4, 125), (400, 0.011, 9)],
)
def test_backend_timing_bounds_batches_by_cost_and_available_drives(
    monkeypatch, samples, interval, expected
):
    from gprMax.dgtd import hp_timing

    steps = []
    monkeypatch.setattr(hp_timing, "perf_counter", lambda: len(steps) * interval)
    timer = hp_timing._Timer(SimpleNamespace(), samples)
    timer.run(lambda: steps.append(True))
    assert len(steps) == expected < samples
    assert timer.seconds() == pytest.approx(interval)


def test_higher_orders_need_local_support_and_enough_area():
    from gprMax.dgtd.hp_mesh import _trim_promotions

    # A ring of six triangles. The old cells all have unit area.
    ids = np.arange(6)
    centers = np.column_stack((ids, np.zeros_like(ids)))
    neighbors = np.column_stack((np.roll(ids, 1), np.roll(ids, -1), -np.ones_like(ids)))
    previous = SimpleNamespace(
        perimeter=np.ones(6),
        mesh=SimpleNamespace(tri_group=np.zeros(6)),
        map=lambda _: (centers[:, None, :],),
        mass=np.ones((6, 1, 1)),
        hp=SimpleNamespace(orders=np.full(6, 4)),
    )
    op = SimpleNamespace(
        spec=SimpleNamespace(order=5),
        plus=neighbors,
        perimeter=previous.perimeter,
        mesh=previous.mesh,
        mass=np.array([1.39, 1.4, 1.7, 1, 1, 1.7])[:, None, None],
    )
    orders = np.full(6, 5)
    protected = ids == 3
    # P5 has 21 nodes versus 15 at P4. Cell 0 misses the 40% area gain.
    # Cell 2 lacks two unprotected peers. Cell 4 needs P5 for its wavelength.
    length = np.where(ids == 4, 4.5, 3.1)
    _trim_promotions(op, previous, centers, orders, 2, protected, length, np.ones(6))
    np.testing.assert_array_equal(orders, [4, 5, 4, 5, 5, 5])

    # Losing one LTS tier doubles the required area. The wavelength floor
    # still protects cell 4, even though it cannot repay the extra updates.
    op.spec.lts_levels = 4
    orders.fill(5)
    _trim_promotions(
        op,
        previous,
        centers,
        orders,
        2,
        protected,
        length,
        np.ones(6),
        previous_strides=np.full(6, 4),
        rates=np.full((6, 6), 4.0),
        clock=Clock(0.125, 1, 10),
    )
    np.testing.assert_array_equal(orders, [4, 4, 4, 5, 5, 4])


def test_high_order_patch_does_not_cross_material_boundaries():
    from gprMax.dgtd.hp_mesh import _trim_promotions

    op = cube(4, 4)
    cell = np.flatnonzero((op.plus[:, :, 0] >= 0).all(axis=1))[0]
    adjacent = op.plus[cell, :, 0] // op.n
    orders = np.full(op.k, 3)
    orders[[cell, *adjacent]] = 4
    op.volume_names[adjacent[1:]] = "different"
    _trim_promotions(
        op,
        None,
        op.xyz.mean(axis=1),
        orders,
        2,
        np.zeros(op.k, bool),
        np.ones(op.k),
        np.ones(op.k),
    )
    assert orders[cell] == 3


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("retry_fails", [False, True])
def test_local_wavelength_retry_is_bounded_and_preserves_reference(dim, retry_fails):
    from gprMax.dgtd.hp_mesh import BulkTargets, Proposal, WavelengthLimit
    from gprMax.dgtd.refinement import Refinement

    centers = np.zeros((6, dim))
    centers[:, -1] = [0, 0.25, 0.5, 0.75, 1, 3]
    marks = object()
    targets = BulkTargets(marks, centers, np.array([5, 5, 5, 0.5, 1, 5.0]))
    trial = Proposal(
        spec=SimpleNamespace(order=5),
        clock=Clock(0.125, 1, 8),
        targets=targets,
        nominal=2,
        threshold=0.1,
        samples=object(),
        lengths=np.ones(6),
        groups=np.array([0, 0, 1, 0, 0, 0]),
        ceilings=np.full(6, 5),
        factors=np.arange(6),
    )
    attempts = []

    def prepare(field, pilot):
        attempts.append(pilot)
        assert pilot.targets is field
        if len(attempts) == 1 or retry_fails:
            raise WavelengthLimit(centers[:2], [0, 0], [1, 0.1], [4, 3])
        return "feasible"

    planner = SimpleNamespace(
        prepare=prepare, policy=g.DGTDMeshRefinement(hp_refinement=True)
    )
    with pytest.raises(WavelengthLimit):
        Refinement._prepare_joint(planner, trial, {}, "hp_p5")
    assert len(attempts) == 1
    attempts.clear()
    planner.policy = g.DGTDMeshRefinement(
        hp_refinement=g.DGTDHPRefinement(retry_wavelength=True)
    )
    report = {}
    if retry_fails:
        with pytest.raises(WavelengthLimit):
            Refinement._prepare_joint(planner, trial, report, "hp_p5")
    else:
        assert Refinement._prepare_joint(planner, trial, report, "hp_p5") == "feasible"
    assert report == {"hp_p5_wavelength_violations": 2, "hp_p5_reduced_targets": 2}
    first, retry = attempts
    assert first is trial
    assert retry.clock is trial.clock and retry.samples is trial.samples
    assert retry.targets.marks is marks
    np.testing.assert_array_equal(targets.factors, [5, 5, 5, 0.5, 1, 5])
    np.testing.assert_array_equal(retry.targets.factors, [4, 3, 5, 0.5, 1, 5])
