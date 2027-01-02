"""Error and local refinement efficiency estimates for cost-based hp selection."""

from math import factorial

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.hp_selection import Indicators, Sensor, error_estimates
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.materials import Material
from testing.dgtd.hp_refinement.controls import with_orders
from tests.dgtd.test_curved_maxwell import _mesh
from tests.dgtd.test_dgtd import _two_tets
from tests.dgtd.test_mesh_refinement import requires_gmsh, run, scene_for
from tests.dgtd.test_standalone2d import _pair, _scene


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("resolved", [False, True])
def test_equal_volume_unit_wave(dim, resolved):
    op = _pair("TM", "rk4", 6) if dim == 2 else _two_tets(6, "pec")
    hz = 1 / (4 * np.sqrt(2)) if resolved else None
    policy = _DegreePolicy(selector="cost", resolve_frequency=hz)
    errors, smoothness = error_estimates(op, policy)
    theta = np.pi / 4 if resolved else 1.0
    expected = [0.5 * (theta**n / factorial(n)) ** 2 for n in range(1, 8)]
    np.testing.assert_allclose(errors, [expected] * 2)
    np.testing.assert_array_equal(smoothness, 0)


def test_sliver_clock_does_not_shrink_the_estimated_wavelength_span():
    pair = _pair("TM", "rk4", 6)
    # Both triangles have the same longest edge. Moving the far corner
    # close to it reduces only the area and the stable step.
    pair.mesh.points[3] = [0.505, 0.505]
    op = DGOperator2D(pair.mesh, pair.spec, [Material(0, "free_space")], {}, 1.0, 1.0)
    assert op.dt_limits[1] < op.dt_limits[0] / 50
    errors, _ = error_estimates(op, _DegreePolicy(selector="cost"))
    np.testing.assert_allclose(errors[1], 0.01 * errors[0])


def test_curved_geometry_quiet_pilot_falls_back_to_optical_size():
    op = _mesh(6, 3)
    policy = _DegreePolicy(selector="cost")
    data = Sensor(op, np.arange(op.k)).finish()
    assert data.degree == 6
    np.testing.assert_array_equal(data.step_limit, op.dt_limits)
    errors, smoothness = error_estimates(op, policy, data)
    np.testing.assert_array_equal(errors, error_estimates(op, policy)[0])
    np.testing.assert_array_equal(smoothness, 0)
    assert np.isfinite(errors).all() and (errors > 0).all()
    assert (np.diff(errors, axis=1) < 0).all()
    # The dielectric has a shorter wavelength and the largest optical span.
    np.testing.assert_allclose(errors[1, 0], data.volume[1] / data.volume.sum())


def test_transfer_normalizes_pilot_energy_by_volume_and_matches_material():
    op = _pair("TE", "rk4")
    op.mesh.tri_group = ["a", "b"]
    policy = _DegreePolicy(selector="cost")
    # Reverse the centers. A nearest sample across the interface must be ignored.
    pilot = Indicators(
        op.xyz.mean(axis=1)[::-1],
        np.array(["a", "b"]),
        np.array([2.0, 1.0]),
        np.array([0.01, 0.01]),
        np.zeros(2),
        volume=np.array([4.0, 1.0]),
    )
    errors, _ = error_estimates(op, policy, pilot)
    np.testing.assert_allclose(errors[0], errors[1])
    pilot.residual[0] *= 2
    active, _ = error_estimates(op, policy, pilot)
    assert np.all(active[0] > active[1])
    pilot.residual *= 1e-10
    np.testing.assert_allclose(active, error_estimates(op, policy, pilot)[0])
    pilot.smoothness[0] = 1.0
    rough, smoothness = error_estimates(op, policy, pilot)
    np.testing.assert_array_equal(smoothness, pilot.smoothness)
    assert np.all(rough[0] < rough[1]) and np.all(rough > 0)
    op.mesh.tri_group[1] = "absent"
    np.testing.assert_allclose(
        error_estimates(op, policy, pilot)[0][1], error_estimates(op, policy)[0][1]
    )


@pytest.mark.parametrize("dim", [2, 3])
def test_h_efficiency_balances_jump_and_local_clock(dim):
    pilot = Indicators(
        np.zeros((2, dim)),
        np.array(["a", "a"]),
        np.ones(2),
        np.array([0.2, 0.95]),
        np.array([0.0, 0.95]),
        step_limit=np.ones(2),
    )
    policy = _DegreePolicy(selector="cost")
    np.testing.assert_array_equal(pilot.h_marks(0.1, 0.5), [0])
    assert "hp_h_score" not in pilot.report()
    np.testing.assert_array_equal(pilot.h_marks(0.1, 0.5, policy=policy), [1])
    scores = pilot.report()["hp_h_score"]
    assert scores[1] > scores[0] > 0
    pilot.step_limit[1] *= 0.1
    np.testing.assert_array_equal(pilot.h_marks(0.1, 0.5, policy=policy), [0])
    np.testing.assert_allclose(pilot.h_score, scores * [1, 0.1])
    np.testing.assert_array_equal(pilot.h_marks(0.95, 1.0, policy=policy), [])
    np.testing.assert_array_equal(pilot.h_score, 0)
    pilot.h_marks(0.1, 1.0, policy=_DegreePolicy())
    assert "hp_h_score" not in pilot.report()


@requires_gmsh
@pytest.mark.parametrize("mesh_budget", [1, 12])
def test_cost_pilot_remesh_and_work_diagnostics(tmp_path, mesh_budget):
    mesh = g.DGTDMeshRefinement(max_work_ratio=mesh_budget, target_size=0.0011)
    policy = _DegreePolicy(selector="cost", max_work_ratio=0.2)
    scene = scene_for(mesh, method="rk4")
    region = scene.dgtd_domain
    region.solver = with_orders(region.solver, field_order=2, hp_refinement=policy)
    with h5py.File(run(scene, tmp_path / "cost_hp")) as h5:
        dg = h5["dgtd"]
        info = dg["mesh_refinement"]
        step = info["pass_1"]
        assert step.attrs["indicator"] == "hp" and step.attrs["hp_pilot_degree"] == 2
        scores = step["hp_h_score"][:]
        assert np.isfinite(scores).all() and scores.max() > 0
        assert np.all(scores[step["hp_smoothness"][:] <= policy.smoothness_threshold] == 0)
        ranked = np.argsort(-scores, kind="stable")[: len(step["marked_centers"])]
        np.testing.assert_allclose(step["marked_centers"][:], step["hp_centers"][:][ranked])
        np.testing.assert_array_equal(step["scores"][:], scores[ranked])
        if mesh_budget == 1:
            assert not step.attrs["accepted"]
            assert step.attrs["reason"] == "work budget exceeded"
            assert dg.attrs["mesh_sha256"] == info.attrs["base_mesh_sha256"]
        else:
            assert step.attrs["accepted"], dict(step.attrs)
            assert step.attrs["work_ratio"] <= mesh_budget
            assert dg.attrs["mesh_sha256"] == step.attrs["candidate_mesh_sha256"]
        hp = dg["hp"]
        assert hp.attrs["selector"] == "cost" and hp.attrs["strategy"] == "pilot"
        assert hp.attrs["work_ratio"] <= policy.max_work_ratio * (1 + 1e-12)
        assert hp.attrs["work_budget"] == pytest.approx(
            hp.attrs["uniform_work"] * policy.max_work_ratio
        )
        assert hp.attrs["predicted_work"] == pytest.approx(hp["element_work"][:].sum())
        assert hp.attrs["predicted_error"] ** 2 == pytest.approx(hp["squared_error"][:].sum())
        assert np.isfinite(hp["gain_per_work"][:]).all()
        assert np.unique(hp["orders"][:]).tolist() == [1, 2]
        assert np.all(hp["orders"][:][hp["protected"][:]] == 2)
        assert np.isfinite(dg["final_fields"][:]).all()
        assert np.max(np.abs(h5["rxs/rx1/Ez"][:])) > 0


@requires_gmsh
def test_infeasible_candidate_keeps_original_mesh_and_pilot(tmp_path):
    base = None

    def protect(centers):
        # Force only the proposed geometry to uniform maximum degree.
        nonlocal base
        if base is None:
            base = centers.copy()
        return np.full(len(centers), not np.array_equal(centers, base))

    mesh = g.DGTDMeshRefinement(max_work_ratio=12, target_size=0.009)
    hp = _DegreePolicy(selector="cost", max_work_ratio=0.95, protect=protect)
    scene = _scene("TM", "z", refine=mesh)
    scene.add(g.OMPThreads(n=2))
    region = scene.dgtd_domain
    region.solver = with_orders(region.solver, hp_refinement=hp)
    with h5py.File(run(scene, tmp_path / "fallback")) as h5:
        dg = h5["dgtd"]
        report = dg["mesh_refinement"]
        step = report["pass_1"]
        assert not step.attrs["accepted"]
        assert step.attrs["reason"] == "candidate hp work budget exceeded"
        assert step.attrs["hp_max_work_ratio"] == hp.max_work_ratio
        assert "max_work_ratio" in step.attrs["hp_budget_error"]
        assert dg.attrs["mesh_sha256"] == report.attrs["base_mesh_sha256"]
        assert dg["hp"].attrs["strategy"] == "pilot"
        assert dg["hp"].attrs["work_ratio"] <= hp.max_work_ratio
        assert step["scores"][:].max() == step["hp_h_score"][:].max() > 0
        assert np.isfinite(dg["final_fields"][:]).all()
