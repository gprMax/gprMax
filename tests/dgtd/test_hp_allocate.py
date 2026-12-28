"""Budgeted polynomial selection on actual DGTD operators."""

from dataclasses import replace
from itertools import product

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.hp import configure, preview, write_hp
from gprMax.dgtd.hp_allocate import InfeasibleWorkBudget, choose
from gprMax.dgtd.hp_selection import Indicators, error_estimates
from gprMax.dgtd.hp_work import WorkModel
from testing.dgtd.hp_refinement.selection.run import cases
from testing.dgtd.hp_refinement.volume.run import _advance_cpu, cube
from tests.dgtd.test_hp_coupled import _run, requires_gmsh
from tests.dgtd.test_standalone2d import _pair


@pytest.mark.parametrize(
    "options",
    [
        {"selector": "speed"},
        {"selector": "cost", "orders": [2, 3]},
        {"max_work_ratio": 0.8},
        *(
            {"selector": "cost", "max_work_ratio": x}
            for x in (False, 0, -1, 1.01, np.nan, np.inf, "0.1")
        ),
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError, match="selector|max_work_ratio"):
        g.DGTDHPRefinement(**options)


@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3", "verlet", "lts-verlet"])
@pytest.mark.parametrize("ceiling", [2, 4, 6])
def test_cost_guard_and_repeatability(method, ceiling):
    op = cube(3, ceiling)
    op.spec.time_integrator = method
    policy = g.DGTDHPRefinement(pilot=False, refine_fraction=1 / 3, max_dof_ratio=0.76)
    op.spec.hp_refinement = policy
    reference = configure(op, [])
    assert reference.selection is None
    op.spec.hp_refinement = replace(policy, selector="cost")
    hp = configure(op, [])
    stats = hp.selection
    assert stats["budget_source"] == "legacy"
    assert stats["predicted_work"] <= stats["work_budget"] * (1 + 1e-12)
    assert stats["work_budget"] == stats["legacy_work"]
    assert stats["predicted_error"] <= stats["legacy_error"]
    assert hp.offsets[-1] <= op.k * op.n * policy.max_dof_ratio
    assert np.count_nonzero(hp.orders == ceiling) <= np.ceil(op.k / 3)
    np.testing.assert_array_equal(hp.estimates["legacy_orders"], reference.orders)
    assert hp.estimates["element_work"].sum() == stats["predicted_work"]
    assert hp.estimates["squared_error"].sum() == pytest.approx(stats["predicted_error"] ** 2)
    assert np.isfinite(hp.priority).all() and np.all((hp.priority >= 0) & (hp.priority <= 1))
    assert np.all(hp.estimates["gain_per_work"][hp.orders == ceiling] == 0)
    again = configure(op, [])
    np.testing.assert_array_equal(hp.orders, again.orders)
    assert again.selection == stats


def test_cost_trades_high_degree_for_more_intermediate_cells():
    op = cube(4, 6)
    op.spec.hp_refinement = g.DGTDHPRefinement(pilot=False, refine_fraction=1 / 3, selector="cost")
    hp = configure(op, [])
    legacy = hp.estimates["legacy_orders"]
    assert np.any(hp.orders > legacy) and np.any(hp.orders < legacy)
    assert hp.selection["predicted_error"] < 0.6 * hp.selection["legacy_error"]
    assert hp.selection["predicted_work"] <= hp.selection["legacy_work"]


def test_cost_storage_resolution_and_protection():
    op = cube(3, 6)
    op.spec.hp_refinement = g.DGTDHPRefinement(
        selector="cost",
        pilot=False,
        min_order=2,
        refine_fraction=0.1,
        max_dof_ratio=0.72,
        max_work_ratio=0.55,
        resolve_frequency=0.53,
        protect=lambda centers: centers[:, 0] < 0.08,
    )
    hp = configure(op, [], pml_elements=[3], protected=[5])
    assert hp.protected.sum() > 2
    assert np.all(hp.orders[hp.protected] == 6)
    floor = op.bulk.required_orders(op, 0.53)
    assert floor.max() > 2 and np.all(hp.orders >= floor)
    assert hp.offsets[-1] <= 0.72 * op.k * op.n
    assert hp.selection["work_ratio"] <= 0.55 + 1e-12
    assert hp.selection["budget_source"] == "uniform_fraction"
    assert np.count_nonzero((hp.orders == 6) & ~hp.protected) <= np.ceil(
        0.1 * (~hp.protected).sum()
    )


def test_reject_infeasible_budget_without_relaxing_constraints():
    op = cube(2, 6)
    op.spec.hp_refinement = g.DGTDHPRefinement(
        selector="cost",
        pilot=False,
        max_work_ratio=0.999,
        protect=lambda centers: np.ones(len(centers), bool),
    )
    with pytest.raises(InfeasibleWorkBudget, match="max_work_ratio"):
        configure(op, [])
    assert op.hp is None
    op.spec.hp_refinement = replace(op.spec.hp_refinement, max_work_ratio=1)
    hp = configure(op, [])
    assert not hp.active and hp.selection["work_ratio"] == 1
    np.testing.assert_array_equal(hp.priority, 0)


@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_tiny_map_against_exhaustive_search(method):
    op = _pair("TM", method, 4)
    policy = g.DGTDHPRefinement(selector="cost", min_order=1, refine_fraction=1)
    model = WorkModel(op, policy)
    errors, _ = error_estimates(op, policy)
    counts = np.array([1, 3, 6, 10, 15])
    lo = np.ones(2, dtype=np.int32)
    top = np.array([4, 4])
    options = np.array(list(product(range(1, 5), repeat=2)))
    work = np.array([model.total(x) for x in options])
    losses = np.array([errors[model.cells, x].sum() for x in options])
    for budget in np.unique(work):
        orders = choose(model, errors, lo, top, np.ones(2, bool), 2, counts, budget, 30)
        assert model.total(orders) <= budget * (1 + 1e-12)
        optimum = losses[work <= budget * (1 + 1e-12)].min()
        assert errors[model.cells, orders].sum() == pytest.approx(optimum)


def test_rough_cell_cannot_be_promoted_to_ceiling():
    op = _pair("TE", "rk4", 4)
    op.spec = replace(
        op.spec,
        hp_refinement=g.DGTDHPRefinement(
            selector="cost",
            min_order=1,
            max_work_ratio=1,
            refine_fraction=1,
        ),
    )
    pilot = Indicators(
        op.xyz.mean(axis=1),
        np.asarray(op.mesh.tri_group),
        np.array([25.0, 1.0]),
        np.array([0.98, 0.01]),
        np.zeros(2),
    )
    hp = configure(op, [], pilot=pilot)
    np.testing.assert_array_equal(hp.orders, [3, 4])


def test_diagnostics_and_fixed_scan(tmp_path):
    op = cube(2, 6)
    op.mesh = {}
    op.spec.hp_refinement = g.DGTDHPRefinement(selector="cost", pilot=False)
    hp = configure(op, [])
    with h5py.File(tmp_path / "hp.h5", "w") as file:
        write_hp(file, op)
        out = file["hp"]
        assert out.attrs["selector"] == "cost"
        for field, value in hp.selection.items():
            assert out.attrs[field] == value
        for field, value in hp.estimates.items():
            np.testing.assert_array_equal(out[field][:], value)
    fixed = configure(op, [])
    np.testing.assert_array_equal(fixed.orders, hp.orders)
    assert fixed.selection["current_work"] == hp.selection["predicted_work"]
    assert not fixed.selection["current_over_budget"]

    class Vtk:
        def __init__(self):
            self.fields = {}

        def add_cell_data(self, key, data):
            self.fields[key] = data

        add_field_data = add_cell_data

    vtk = Vtk()
    preview(vtk, op, (op.k, 3))
    assert vtk.fields["hp_selector"] == ["cost"]
    np.testing.assert_array_equal(vtk.fields["EstimatedWork"][:-3], hp.estimates["element_work"])
    np.testing.assert_array_equal(vtk.fields["LegacyOrder"][-3:], 0)


@pytest.mark.integration
@requires_gmsh
@pytest.mark.parametrize("mode", ["TM", "3D"])
def test_cost_coupled(mode, tmp_path):
    hp = g.DGTDHPRefinement(selector="cost", max_dof_ratio=0.95)
    _run(tmp_path / "cost", mode, "lts-verlet", hp=hp)


@pytest.mark.gpu
@pytest.mark.integration
@requires_gmsh
def test_cost_cuda_coupled(tmp_path, gpu_device):
    hp = g.DGTDHPRefinement(selector="cost")
    cpu = _run(tmp_path / "cost", "TM", "lts-verlet", hp=hp)
    cuda = _run(tmp_path / "cuda", "TM", "lts-verlet", hp=hp, gpu=[gpu_device])
    np.testing.assert_allclose(cuda, cpu, rtol=1e-8, atol=1e-11 * np.max(np.abs(cpu)))


@pytest.mark.gpu
@requires_gmsh
@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_cost_p6_cpu_cuda_trajectory(tmp_path, method, gpu_device):
    from .test_hp_volume import _run as volume_run

    hp = g.DGTDHPRefinement(selector="cost", refine_fraction=1 / 3)
    dt, fields, trace = volume_run(tmp_path / "cpu", method, 6, hp, iterations=12)
    h, actual, voltage = volume_run(
        tmp_path / "gpu", method, 6, hp, iterations=12, gpu=[gpu_device]
    )
    with h5py.File(tmp_path / "cpu.h5") as cpu, h5py.File(tmp_path / "gpu.h5") as cuda:
        np.testing.assert_array_equal(cpu["dgtd/hp/orders"][:], cuda["dgtd/hp/orders"][:])
    assert h == dt
    assert np.linalg.norm(actual - fields) < 1e-10 * np.linalg.norm(fields)
    assert np.linalg.norm(voltage - trace) < 1e-10 * np.linalg.norm(trace)


def test_analytic_comparison():
    rows = list(cases(1, 1, [2], [0.3], [1], _advance_cpu, match_p5=True))
    assert len(rows) == 8
    result = {row["policy"]: row for row in rows}
    assert result["P6"]["work_ratio"] == 1.0
    assert result["P6"]["field_error"] < result["P5"]["field_error"]
    assert result["budget-0.3"]["work_ratio"] <= 0.30
    assert result["match-P5"]["work_ratio"] <= result["P5"]["work_ratio"] * (1 + 1e-12)
    for row in rows:
        assert sum(row[f"p{p}"] for p in range(2, 7)) == row["tetrahedra"]
        assert 0.90 < row["energy_ratio"] <= 1.000001
