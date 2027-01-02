"""Production clocks, compact storage and compatibility of calibrated LTS-AB3."""

from dataclasses import replace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import OrderSolver, with_orders
from testing.dgtd.hp_refinement.lts.lts_application import PROFILE
from testing.dgtd.hp_refinement.optimization.run import PROFILE as RK4_PROFILE
from tests.dgtd.test_mesh_refinement import requires_gmsh, run, scene_for

pytestmark = requires_gmsh
POLICY = _DegreePolicy(
    selector="cost",
    cost_profile=PROFILE,
    work_reference="arithmetic",
    min_order=2,
    refine_fraction=1 / 3,
)


def _domain(policy, **options):
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=9))
    scene.add(g.OMPThreads(n=1))
    domain = g.DGTDDomain((0, 0, 0), (0.06, 0.05, 0.06))
    scene.add(domain)
    domain.add(OrderSolver(field_order=3, hp_refinement=policy, **options))
    domain.add(g.DGTDMesh("coarser", max_frequency=3e9, geometry_order=1))
    domain.add(g.Waveform(wave_type="sine", amp=1, freq=3e9, id="drive"))
    domain.add(g.HertzianDipole((0.026, 0.022, 0.022), "z", "drive"))
    domain.add(g.Rx(p1=(0.032, 0.026, 0.022), outputs=["Ez"]))
    return scene


@pytest.mark.parametrize("levels", [1, 2, 4])
def test_calibrated_clock_matches_production(tmp_path, levels):
    path = run(_domain(POLICY, lts_levels=levels), tmp_path / "solution")
    with h5py.File(path) as h:
        dg, hp = h["dgtd"], h["dgtd/hp"]
        assert dg.attrs["time_integrator"] == "lts-ab3"
        assert hp.attrs["cost_integrator"] == "lts-ab3"
        assert hp.attrs["strategy"] == "pilot"
        assert hp.attrs["storage"] == "expanded"
        assert hp.attrs["predicted_error"] <= hp.attrs["arithmetic_error"]
        assert hp.attrs["predicted_work"] <= hp.attrs["work_budget"] * (1 + 1e-12)
        stride = dg["element_time_stride"][:]
        np.testing.assert_array_equal(hp["predicted_stride"][:], stride)
        assert np.all(stride[dg["point_sources/src1/elements"][:]] == 1)
        assert stride.max() <= 1 << (levels - 1)
        assert hp.attrs["active_tiers"] == np.unique(stride).size
        assert hp.attrs["active_degree_tiers"] == len(set(zip(stride, hp["orders"][:])))
        for data, total in (
            ("element_work", "predicted_work"),
            ("history_work", "history_work_total"),
            ("exchange_work", "exchange_work_total"),
            ("element_launch_work", "launch_work"),
        ):
            assert hp[data][:].sum() == pytest.approx(hp.attrs[total])
        assert hp.attrs["history_work_total"] > 0
        assert (hp.attrs["exchange_work_total"] > 0) == (stride.max() > 1)
        assert not hp.attrs["auto_lts_levels"]
        assert hp.attrs["selected_lts_levels"] == levels
        assert hp.attrs["scheduled_work"] == pytest.approx(hp.attrs["predicted_work"])
        assert hp["level_work"].shape == (levels,)
        assert np.linalg.norm(h["rxs/rx1/Ez"][:]) > 0


def test_auto_cap_only_changes_local_clocks(tmp_path):
    control = run(_domain(POLICY), tmp_path / "fixed")
    trial = run(_domain(replace(POLICY, auto_lts_levels=True)), tmp_path / "auto")
    with h5py.File(control) as fixed, h5py.File(trial) as auto:
        hp = auto["dgtd/hp"]
        assert hp.attrs["auto_lts_levels"]
        assert fixed.attrs["dt"] == auto.attrs["dt"]
        assert fixed["dgtd"].attrs["integration_dt"] == auto["dgtd"].attrs["integration_dt"]
        for key in ("orders", "level_work", "predicted_stride"):
            np.testing.assert_array_equal(hp[key][:], fixed[f"dgtd/hp/{key}"][:])
        prices = hp["level_work"][:]
        assert hp.attrs["scheduled_work"] == prices.min()
        selected = int(hp.attrs["selected_lts_levels"])
        assert selected == np.flatnonzero(prices == prices.min())[-1] + 1
        cap = 1 << (selected - 1)
        original = fixed["dgtd/element_time_stride"][:]
        actual = auto["dgtd/element_time_stride"][:]
        np.testing.assert_array_equal(actual, np.minimum(original, cap))
        assert np.any(actual < original)
        assert np.linalg.norm(auto["rxs/rx1/Ez"][:]) > 0


@pytest.mark.parametrize(
    "method,profile",
    [("rk4", PROFILE), ("ab3", PROFILE), ("lts-ab3", RK4_PROFILE)],
)
def test_wrong_profile_integrator_is_not_silently_ignored(tmp_path, method, profile):
    scene = _domain(replace(POLICY, cost_profile=profile), time_integrator=method)
    with pytest.raises(ValueError, match="cost_profile"):
        run(scene, tmp_path / "invalid")


@pytest.mark.parametrize("feature", ["mixed", "convergence", "snapshot"])
def test_expanded_only_features_reject_lts_profile(tmp_path, feature):
    options = {}
    if feature == "mixed":
        options["precision"] = "mixed"
    if feature == "convergence":
        options["convergence"] = g.Convergence()
    scene = _domain(POLICY, **options)
    if feature == "snapshot":
        scene.dgtd_domain.add(
            g.Snapshot((0.01,) * 3, (0.03,) * 3, (0.001,) * 3, "field", iterations=1)
        )
    with pytest.raises(ValueError, match="compact GPU-compatible"):
        run(scene, tmp_path / "expanded")


def test_coupled_verlet_rejects_lts_profile(tmp_path):
    scene = scene_for(False, coupled=True)
    domain = scene.dgtd_region
    domain.solver = with_orders(domain.solver, hp_refinement=POLICY)
    with pytest.raises(ValueError, match="cost_profile"):
        run(scene, tmp_path / "coupled")


@pytest.mark.gpu
@pytest.mark.parametrize(("floor", "auto"), [(2, False), (2, True), (3, False)])
def test_calibrated_compact_cuda_matches_cpu(tmp_path, gpu_device, floor, auto):
    policy = replace(POLICY, min_order=floor, auto_lts_levels=auto)
    control = run(_domain(policy), tmp_path / "cpu")
    device = run(_domain(policy), tmp_path / "cuda", gpu=[gpu_device])
    with h5py.File(control) as base, h5py.File(device) as trial:
        hp = trial["dgtd/hp"]
        assert hp.attrs["storage"] == hp.attrs["history_storage"] == "compact"
        assert hp.attrs["tier_bytes"] > 0
        assert hp.attrs["min_order"] == floor
        assert (hp.attrs["active_dofs"] == hp.attrs["full_dofs"]) == (floor == 3)
        np.testing.assert_array_equal(hp["orders"][:], base["dgtd/hp/orders"][:])
        cap = 1 << (int(hp.attrs["selected_lts_levels"]) - 1)
        np.testing.assert_array_equal(
            np.minimum(hp["predicted_stride"][:], cap), trial["dgtd/element_time_stride"][:]
        )
        for key in ("rxs/rx1/Ez", "dgtd/final_fields"):
            expected, actual = base[key][:], trial[key][:]
            assert np.linalg.norm(expected) > 0
            assert np.linalg.norm(expected - actual) <= 1e-9 * np.linalg.norm(expected)
