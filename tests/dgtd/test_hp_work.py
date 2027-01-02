"""Check hp work estimates against the solver's own local CFL limits and clocks."""

from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.hp import configure, write_hp
from gprMax.dgtd.hp_work import WorkModel, reprice
from gprMax.dgtd.lts import ab_step_limits, dyadic_strides
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import with_orders
from testing.dgtd.hp_refinement.volume.run import cube
from tests.dgtd.test_curved_maxwell import _mesh
from tests.dgtd.test_standalone2d import _pair, requires_gmsh


@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_mapped_rates_match_solver(method):
    op = _mesh(5, 3)
    op.spec.time_integrator = method
    pml = SimpleNamespace(peak=np.array([0.0, 0.0, 400.0]))
    orders = np.array([1, 5, 3])
    original = getattr(op, "hp", None)
    model = WorkModel(op, None, pml=pml)
    assert getattr(op, "hp", None) is original
    trial = copy(op)
    trial.hp = SimpleNamespace(orders=orders, active=True)
    trial.dt_limits = trial.element_step_limits()
    if method == "rk4":
        rates = np.maximum(1 / trial.dt_limits, pml.peak)
    else:
        rates = 1 / ab_step_limits(trial, [], pml)
    np.testing.assert_allclose(model.rate[model.cells, orders], rates)
    assert model.cost[0, 5] == (5 if method == "rk4" else 1) * 6 * op.n * (3 * op.n + 4 * op.nf + 1)


@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
def test_planar_work_and_pml(method):
    op = _pair("TM", method, p=6)
    pml = np.zeros((op.k, op.n, 2))
    pml[1, 1] = [50, 10]
    damping = np.array([0, 60])
    model = WorkModel(op, None, pml=pml)
    np.testing.assert_allclose(model.rate, WorkModel(op, None, pml=damping).rate)
    limits = op.element_step_limits(damping)
    if method != "rk4":
        limits *= min(1.0, 0.25 / op.spec.courant)
    np.testing.assert_allclose(model.rate[:, 6], 1 / limits)
    assert model.cost[0, 6] == (5 if method == "rk4" else 1) * 3 * op.n * (2 * op.n + 3 * 7 + 1)


def test_point_source_on_diagonal_pins_all_containing_cells():
    op = cube(1, 4)
    op.spec.time_integrator = "lts-ab3"
    source = g.HertzianDipole(p1=(0.5, 0.5, 0.5), polarisation="z", waveform_id="drive")
    model = WorkModel(op, None, objects=[source])
    assert model.fast.all()
    assert not WorkModel(op, None).fast.any()


@pytest.mark.parametrize("x,fast", [(0.3, [True, False]), (0.5, [True, True])])
def test_planar_work_includes_line_source_owners(x, fast):
    from gprMax.dgtd.refinement import cost

    op = _pair("TM", "lts-verlet", p=3)
    src = g.HertzianDipole((x, 0.5, np.inf), "z", "drive")
    np.testing.assert_array_equal(WorkModel(op, None, objects=[src]).fast, fast)
    op.spec = replace(op.spec, hp_refinement=_DegreePolicy(orders=[1, 2]))
    configure(op, [src])
    plan = SimpleNamespace(op=op, dt=0.02, strides=np.array([2, 4]))
    expected = np.sum(1 / np.where(fast, 1, plan.strides)) / plan.dt
    assert cost(plan) == pytest.approx(expected)
    np.testing.assert_array_equal(plan.strides, [2, 4])


def test_planar_verlet_pins_neighbors():
    op = _pair("TE", "lts-verlet", p=4)
    op.gamma[0, -1] = 1
    fast = np.zeros(op.k, dtype=bool)
    model = WorkModel(op, None, fast=fast)
    assert model.fast.all()
    assert not fast.any()
    orders = np.array([1, 4])
    np.testing.assert_allclose(
        model.local(orders), model.cost[model.cells, orders] * model.rate[model.cells, orders].max()
    )


@pytest.mark.parametrize(
    "method,levels", [("rk4", 1), ("lts-ab3", 2), ("lts-ab3", 4), ("lts-verlet", 4)]
)
def test_marginal_matches_recomputing_every_map(method, levels):
    op = cube(2, 4 if method == "lts-verlet" else 6)
    op.spec.time_integrator = method
    op.spec.lts_levels = levels
    model = WorkModel(op, None, fast=[0, 10])
    assert model.ticks == 2 ** (levels - 1)
    assert np.all(np.diff(model.cost, axis=1) > 0)
    assert np.all(np.diff(model.rate, axis=1) > 0)
    orders = np.random.default_rng(745).integers(1, 5, size=op.k)
    orders[0], orders[-1] = 1, model.maximum
    costs = model.cost[model.cells, orders]
    limits = 1 / model.rate[model.cells, orders]
    dt = limits.min()
    strides = dyadic_strides(limits, dt, model.ticks)
    if levels > 1:
        assert strides[0] > 1
    strides[[0, 10]] = 1
    np.testing.assert_allclose(model.local(orders), costs / (dt * strides.astype(float)))
    np.testing.assert_allclose(model.at_rate(orders, 1 / dt), model.local(orders))
    np.testing.assert_allclose(
        model.at_rate(1, 1 / dt), model.at_rate(np.ones_like(orders), 1 / dt)
    )
    baseline = model.total(orders)
    marginal = model.marginal(orders)
    assert np.isinf(marginal[-1])
    for i, p in enumerate(orders):
        if p == model.maximum:
            continue
        promoted = orders.copy()
        promoted[i] += 1
        floor = (model.cost[i, p + 1] - costs[i]) / (dt * strides[i])
        expected = max(model.total(promoted) - baseline, floor)
        np.testing.assert_allclose(marginal[i], expected, rtol=1e-10)


def test_fixed_scan_reprices_clock_pins_without_changing_selection():
    op = cube(2, 4)
    op.spec.time_integrator = "lts-ab3"
    policy = _DegreePolicy(selector="cost", min_order=1, pilot=False)
    orders = np.ones(op.k, dtype=int)
    orders[0] = 4
    original_model = WorkModel(op, policy)
    original = original_model.local(orders)
    saved = dict(predicted_work=original.sum(), work_budget=original.sum(), predicted_error=0.01)
    estimates = dict(element_work=original)
    # A drive moves from the clock-limiting cell to an interior point on
    # the opposite corner of the graded mesh, then returns to its origin.
    selection, values = saved, estimates
    for cell in (op.k - 1, 0):
        source = g.HertzianDipole(
            p1=tuple(op.xyz[cell].mean(axis=0)), polarisation="z", waveform_id="drive"
        )
        selection, values = reprice(
            op, policy, orders, selection, values, fast=None, objects=[source], pml=None
        )
        expected = WorkModel(op, policy, fast=[cell])
        np.testing.assert_allclose(values["current_element_work"], expected.local(orders))
        assert selection["current_work"] == expected.total(orders)
        assert selection["current_work_ratio"] == pytest.approx(
            expected.total(orders) / expected.total(np.full(op.k, 4))
        )
        assert selection["current_over_budget"] == (cell != 0)
        np.testing.assert_array_equal(values["element_work"], original)
        assert all(selection[key] == val for key, val in saved.items())
        assert "current_work" not in saved and "current_element_work" not in estimates


def test_fixed_planar_mesh_keeps_first_shot_diagnostics_on_disk(tmp_path):
    op = _pair("TM", "rk4", p=4)
    op.spec = replace(op.spec, hp_refinement=_DegreePolicy(selector="cost", pilot=False))
    with h5py.File(tmp_path / "scan.h5", "w") as out:
        configure(op, [])
        write_hp(out.create_group("first"), op)
        damping = np.array([0.0, 1e3])
        configure(op, [], pml=damping)
        write_hp(out.create_group("second"), op)
    with h5py.File(tmp_path / "scan.h5") as out:
        first, second = out["first/hp"], out["second/hp"]
        for key in ("orders", "element_work", "squared_error", "gain_per_work"):
            np.testing.assert_array_equal(second[key][:], first[key][:])
        for key in ("predicted_error", "predicted_work", "work_budget"):
            assert second.attrs[key] == first.attrs[key]
        model = WorkModel(op, None, pml=damping)
        np.testing.assert_allclose(
            second["current_element_work"][:], model.local(first["orders"][:])
        )
        assert second.attrs["current_work"] > second.attrs["work_budget"]
        assert second.attrs["current_over_budget"]


@pytest.mark.integration
@requires_gmsh
@pytest.mark.parametrize("planar", [False, True])
def test_coupled_scan_reprices_frozen_map(tmp_path, planar, monkeypatch):
    from tests.dgtd.test_dgtd_point_sources import _coupled, _run
    from tests.dgtd.test_hp_planar import _coupled_gap

    if planar:
        scene = _coupled_gap(False)
        policy = _DegreePolicy(selector="cost", pilot=False)
    else:
        from testing.dgtd.subgrid_interface_matching.compare import mesh

        # Gmsh can put both shots in cells already on the fine clock. On a
        # uniform lattice each shot lies on an interior face shared by two
        # cells. Allow just one interior promotion so each shot pins a P1 cell.
        lattice = mesh(size=np.full(3, 4), spacing=0.005, midpoint=12)
        monkeypatch.setattr("gprMax.dgtd.runtime.read_mesh", lambda *args, **kwargs: lattice)
        policy = _DegreePolicy(
            selector="cost", pilot=False, refine_fraction=1 / len(lattice["tet"])
        )
        scene, patch = _coupled()
        scene.add(g.SrcSteps((0.005, 0, 0)))
        patch.add(g.HertzianDipole((0.055, 0.057, 0.058), "z", "pulse"))
        patch.add(g.Rx((0.06, 0.063, 0.064), outputs=["Ez"]))
    patch = scene.dgtd_region
    patch.solver = with_orders(patch.solver, field_order=2, hp_refinement=policy)
    _run(scene, tmp_path / "scan", 2)
    with h5py.File(tmp_path / "scan1.h5") as first, h5py.File(tmp_path / "scan2.h5") as second:
        a, b = first["dgtd/hp"], second["dgtd/hp"]
        np.testing.assert_array_equal(a["orders"][:], b["orders"][:])
        np.testing.assert_array_equal(a["element_work"][:], b["element_work"][:])
        assert "current_work" not in a.attrs
        assert b.attrs["current_work"] == pytest.approx(b["current_element_work"][:].sum())
        if planar:
            assert b.attrs["current_work"] == pytest.approx(a.attrs["predicted_work"])
        else:
            # The P2 seam sets the clock. Unpinned P1 cells of the same
            # size can take a stride of two because the CFL ratio is 9/4.
            old, new = [shot["dgtd/point_sources/src1/elements"][:] for shot in (first, second)]
            orders = a["orders"][:]
            released = old[orders[old] == 1]
            pinned = new[orders[new] == 1]
            assert released.size and pinned.size
            assert np.intersect1d(old, new).size == 0
            expected = a["element_work"][:]
            expected[released] /= 2
            expected[pinned] *= 2
            np.testing.assert_array_equal(b["current_element_work"][:], expected)
