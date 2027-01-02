# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

"""Tests for ``subgrids/updates.py`` — the HSG choreography.

The main grid's leapfrog has two halves, so each main time step drives the
subgrid twice: ``hsg_1`` carries it from the main electric update to the main
magnetic update, and ``hsg_2`` mirrors that back.

Within each half the subgrid takes ``(ratio - 1) / 2`` *interpolated* steps
and one final *exact* step, then hands its result outward across the Outer
Surface. That ordering is the entire correctness argument for HSG, and it can
be asserted without any physics by recording the call sequence.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.subgrids.precursor_nodes import (
    PrecursorNodes,
    PrecursorNodesEqualResolution,
    PrecursorNodesFiltered,
)
from gprMax.subgrids.updates import SubgridUpdater, SubgridUpdates, create_updates


@pytest.fixture
def make_model(coupled_grids):
    """A minimal ``Model`` stand-in carrying one coupled subgrid."""

    def _make(filtered=True, count=1, **overrides):
        pairs = [coupled_grids(filtered=filtered, **overrides) for _ in range(count)]
        model = SimpleNamespace(
            G=pairs[0].main,
            subgrids=[p.sub for p in pairs],
        )
        for p in pairs:
            p.sub.filter = filtered
        return model, pairs

    return _make


class TestCreateUpdates:
    def test_returns_subgrid_updates(self, make_model):
        model, _ = make_model()
        assert isinstance(create_updates(model), SubgridUpdates)

    def test_one_updater_per_subgrid(self, make_model):
        model, _ = make_model(count=2)
        assert len(create_updates(model).updaters) == 2

    def test_filtered_subgrid_gets_filtered_precursors(self, make_model):
        model, _ = make_model(filtered=True)
        updater = create_updates(model).updaters[0]
        assert isinstance(updater.precursors, PrecursorNodesFiltered)

    def test_unfiltered_subgrid_gets_plain_precursors(self, make_model):
        model, _ = make_model(filtered=False)
        updater = create_updates(model).updaters[0]
        assert isinstance(updater.precursors, PrecursorNodes)
        assert not isinstance(updater.precursors, PrecursorNodesFiltered)

    def test_equal_resolution_subgrid_gets_direct_precursors(self, make_model):
        model, _ = make_model(filtered=True, ratio=1)
        updater = create_updates(model).updaters[0]
        assert isinstance(updater.precursors, PrecursorNodesEqualResolution)
        assert not isinstance(updater.precursors, PrecursorNodesFiltered)

    def test_non_subgrid_raises(self, make_model, caplog):
        model, _ = make_model()
        model.subgrids = [object()]
        with caplog.at_level("ERROR", logger="gprMax.subgrids.updates"):
            with pytest.raises(ValueError, match="is not a subgrid type"):
                create_updates(model)
        assert len(caplog.records) == 1
        assert caplog.records[0].levelname == "ERROR"
        assert caplog.records[0].exc_info is None

    def test_no_subgrids_gives_no_updaters(self, make_model):
        model, _ = make_model()
        model.subgrids = []
        assert create_updates(model).updaters == []

    def test_updater_holds_the_main_grid(self, make_model):
        model, _ = make_model()
        assert create_updates(model).updaters[0].G is model.G

    def test_updater_holds_the_subgrid(self, make_model):
        model, _ = make_model()
        assert create_updates(model).updaters[0].grid is model.subgrids[0]

    @pytest.mark.parametrize("ratio", [1, 3, 5])
    @pytest.mark.parametrize("filtered", [False, True])
    def test_initial_electric_precursors_are_seeded_before_first_half_step(
        self, make_model, ratio, filtered
    ):
        model, _ = make_model(filtered=filtered, ratio=ratio)
        # A nonzero E(0) must reach the coupling surfaces before hsg_2;
        # pre-start E and both H history levels remain zero.
        model.G.Ex.fill(2)
        model.G.Ey.fill(3)
        model.G.Ez.fill(4)
        precursors = create_updates(model).updaters[0].precursors
        precursors.calc_exact_electric_in_time()
        for name in precursors.fn_e:
            expected = {"ex": 2, "ey": 3, "ez": 4}[name[:2]]
            np.testing.assert_allclose(getattr(precursors, name), expected)
            np.testing.assert_array_equal(getattr(precursors, name + "_0"), 0)
        for name in precursors.fn_m:
            for level in ("_0", "_1"):
                np.testing.assert_array_equal(getattr(precursors, name + level), 0)


class TestSubgridUpdaterState:
    @pytest.fixture
    def updater(self, coupled_grids):
        c = coupled_grids()
        return SubgridUpdater(c.sub, c.precursors, c.main), c

    def test_iteration_starts_at_zero(self, updater):
        u, _ = updater
        assert u.iteration == 0

    def test_wires_up_its_three_collaborators(self, updater):
        u, c = updater
        assert u.grid is c.sub
        assert u.precursors is c.precursors
        assert u.G is c.main

    def test_electric_sources_advance_the_iteration(self, updater, monkeypatch):
        u, _ = updater
        monkeypatch.setattr(type(u).__mro__[1], "update_electric_sources", lambda self, it: None)
        u.update_electric_sources()
        assert u.iteration == 1

    def test_magnetic_sources_do_not_advance_the_iteration(self, updater, monkeypatch):
        u, _ = updater
        monkeypatch.setattr(type(u).__mro__[1], "update_magnetic_sources", lambda self, it: None)
        u.update_magnetic_sources()
        assert u.iteration == 0

    def test_magnetic_edge_devices_follow_all_fine_grid_writers(self, updater, monkeypatch):
        u, _ = updater
        calls = []
        parent = type(u).__mro__[1]
        stages = (
            "update_magnetic_sources",
            "update_eigenmode_sources_magnetic",
            "update_magnetic_edge_devices",
            "observe_eigenmode_ports",
        )
        for stage in stages:
            monkeypatch.setattr(
                parent,
                stage,
                lambda self, it, stage=stage: calls.append((stage, it)),
            )

        u.iteration = 7
        u.update_magnetic_sources()

        assert calls == [(stage, 7) for stage in stages]
        assert u.iteration == 7

    def test_store_outputs_does_not_advance_the_iteration(self, updater, monkeypatch):
        u, _ = updater
        monkeypatch.setattr(type(u).__mro__[1], "store_outputs", lambda self, it: None)
        u.store_outputs()
        assert u.iteration == 0

    def test_store_outputs_uses_the_current_complete_electric_level(self, updater, monkeypatch):
        u, c = updater
        c.sub.iterations = 4
        calls = []
        parent = type(u).__mro__[1]
        monkeypatch.setattr(parent, "store_outputs", lambda self, it: calls.append(("rx", it)))
        monkeypatch.setattr(
            parent, "store_snapshots", lambda self, it: calls.append(("snapshot", it))
        )
        monkeypatch.setattr(
            parent, "observe_sar_electric", lambda self, it: calls.append(("sar", it))
        )

        u.iteration = 2
        u.store_outputs()

        assert calls == [("rx", 2), ("snapshot", 2), ("sar", 2)]

    def test_store_outputs_ignores_the_terminal_coupling_update(self, updater, monkeypatch):
        u, c = updater
        c.sub.iterations = 4
        calls = []
        parent = type(u).__mro__[1]
        monkeypatch.setattr(parent, "store_outputs", lambda self, it: calls.append(it))
        monkeypatch.setattr(parent, "store_snapshots", lambda self, it: calls.append(it))
        monkeypatch.setattr(parent, "observe_sar_electric", lambda self, it: calls.append(it))

        u.iteration = c.sub.iterations
        u.store_outputs()

        assert calls == []


class TestHsgPhaseOne:
    """``hsg_1`` runs from the main electric update to the main magnetic one."""

    @pytest.fixture
    def phase(self, coupled_grids, spy_updater):
        def _make(ratio=3):
            c = coupled_grids(ratio=ratio)
            u = SubgridUpdater(c.sub, c.precursors, c.main)
            calls = spy_updater(u, c.precursors, c.sub)
            return u, calls, c

        return _make

    def test_starts_by_sampling_the_main_electric_field(self, phase):
        u, calls, _ = phase()
        u.hsg_1()
        assert calls[0] == "precursors.update_electric"

    def test_ends_by_pushing_out_across_the_outer_surface(self, phase):
        u, calls, _ = phase()
        u.hsg_1()
        assert calls[-1] == "sub.update_electric_os"

    def test_final_magnetic_sample_is_exact_not_interpolated(self, phase):
        u, calls, _ = phase()
        u.hsg_1()
        assert "precursors.calc_exact_magnetic_in_time" in calls
        # The exact sample is the last magnetic one taken.
        last_exact = len(calls) - 1 - calls[::-1].index("precursors.calc_exact_magnetic_in_time")
        last_interp = (
            len(calls) - 1 - calls[::-1].index("precursors.interpolate_magnetic_in_time")
            if "precursors.interpolate_magnetic_in_time" in calls
            else -1
        )
        assert last_exact > last_interp

    @pytest.mark.parametrize("ratio,expected", [(3, 1), (5, 2), (7, 3)])
    def test_interpolated_step_count_is_half_the_ratio(self, phase, ratio, expected):
        u, calls, _ = phase(ratio=ratio)
        u.hsg_1()
        assert calls.count("precursors.interpolate_magnetic_in_time") == expected

    @pytest.mark.parametrize("ratio,expected", [(3, 2), (5, 3), (7, 4)])
    def test_electric_substeps_equal_interpolated_plus_one(self, phase, ratio, expected):
        """Each loop iteration plus the trailing exact step."""
        u, calls, _ = phase(ratio=ratio)
        u.hsg_1()
        assert calls.count("update_electric_a") == expected

    def test_injects_across_the_inner_surface_each_substep(self, phase):
        u, calls, _ = phase(ratio=5)
        u.hsg_1()
        assert calls.count("sub.update_electric_is") == 3

    def test_pml_is_updated_alongside_the_fields(self, phase):
        u, calls, _ = phase()
        u.hsg_1()
        assert "update_electric_pml" in calls
        assert "update_magnetic_pml" in calls

    def test_equal_resolution_dispatches_electric_pml_without_interpolation(self, phase):
        u, calls, _ = phase(ratio=1)
        u.hsg_1()
        assert "precursors.interpolate_magnetic_in_time" not in calls
        assert "precursors.interpolate_electric_in_time" not in calls
        # Auxiliary slabs are absent at ratio one, but explicit internal
        # absorbers must still receive the ordinary electric correction.
        assert calls.count("update_electric_pml") == 1
        assert calls.index("update_electric_a") < calls.index("update_electric_pml")
        assert calls.index("update_electric_pml") < calls.index("sub.update_electric_is")
        assert "update_magnetic_pml" not in calls

    def test_outer_surface_is_pushed_exactly_once(self, phase):
        u, calls, _ = phase(ratio=5)
        u.hsg_1()
        assert calls.count("sub.update_electric_os") == 1

    def test_outputs_follow_each_complete_electric_update(self, phase):
        u, calls, _ = phase(ratio=5)
        u.hsg_1()
        stores = [index for index, call in enumerate(calls) if call == "store_outputs"]
        assert len(stores) == 3
        assert all(calls[index - 1] == "update_network_terminals" for index in stores)

    def test_does_not_touch_the_magnetic_outer_surface(self, phase):
        u, calls, _ = phase()
        u.hsg_1()
        assert "sub.update_magnetic_os" not in calls


class TestHsgPhaseTwo:
    """``hsg_2`` is the mirror image of ``hsg_1``."""

    @pytest.fixture
    def phase(self, coupled_grids, spy_updater):
        def _make(ratio=3):
            c = coupled_grids(ratio=ratio)
            u = SubgridUpdater(c.sub, c.precursors, c.main)
            u.iteration = ratio  # Ordinary phase, after startup.
            calls = spy_updater(u, c.precursors, c.sub)
            return u, calls, c

        return _make

    def test_starts_by_sampling_the_main_magnetic_field(self, phase):
        u, calls, _ = phase()
        u.hsg_2()
        assert calls[0] == "precursors.update_magnetic"

    def test_ends_by_pushing_out_across_the_outer_surface(self, phase):
        u, calls, _ = phase()
        u.hsg_2()
        assert calls[-1] == "sub.update_magnetic_os"

    def test_final_electric_sample_is_exact(self, phase):
        u, calls, _ = phase()
        u.hsg_2()
        assert "precursors.calc_exact_electric_in_time" in calls

    def test_initial_output_precedes_the_first_magnetic_update(self, phase):
        u, calls, _ = phase()
        u.iteration = 0
        u.hsg_2()
        assert calls.count("update_magnetic") == 1
        assert "update_electric_a" not in calls
        assert calls.index("store_outputs") < calls.index("update_magnetic")

    def test_interpolated_outputs_follow_complete_electric_updates(self, phase):
        u, calls, _ = phase(ratio=5)
        u.hsg_2()
        stores = [index for index, call in enumerate(calls) if call == "store_outputs"]
        assert len(stores) == 2
        assert all(calls[index - 1] == "update_network_terminals" for index in stores)

    @pytest.mark.parametrize("ratio,expected", [(3, 1), (5, 2), (7, 3)])
    def test_interpolated_step_count_is_half_the_ratio(self, phase, ratio, expected):
        u, calls, _ = phase(ratio=ratio)
        u.hsg_2()
        assert calls.count("precursors.interpolate_electric_in_time") == expected

    def test_equal_resolution_dispatches_magnetic_pml_without_interpolation(self, phase):
        u, calls, _ = phase(ratio=1)
        u.hsg_2()
        assert "precursors.interpolate_magnetic_in_time" not in calls
        assert "precursors.interpolate_electric_in_time" not in calls
        assert "update_electric_pml" not in calls
        assert calls.count("update_magnetic_pml") == 1
        assert calls.index("update_magnetic") < calls.index("update_magnetic_pml")
        assert calls.index("update_magnetic_pml") < calls.index("sub.update_magnetic_is")

    @pytest.mark.parametrize("ratio,expected", [(3, 2), (5, 3), (7, 4)])
    def test_magnetic_substeps_equal_interpolated_plus_one(self, phase, ratio, expected):
        u, calls, _ = phase(ratio=ratio)
        u.hsg_2()
        assert calls.count("update_magnetic") == expected

    def test_outer_surface_is_pushed_exactly_once(self, phase):
        u, calls, _ = phase(ratio=5)
        u.hsg_2()
        assert calls.count("sub.update_magnetic_os") == 1

    def test_does_not_touch_the_electric_outer_surface(self, phase):
        u, calls, _ = phase()
        u.hsg_2()
        assert "sub.update_electric_os" not in calls


class TestSubgridUpdatesFanOut:
    """``SubgridUpdates`` simply fans each phase out to every subgrid."""

    class _Recorder:
        def __init__(self):
            self.calls = []

        def hsg_1(self):
            self.calls.append("hsg_1")

        def hsg_2(self):
            self.calls.append("hsg_2")

    def test_phase_one_reaches_every_updater(self, coupled_grids):
        c = coupled_grids()
        recorders = [self._Recorder(), self._Recorder()]
        updates = SubgridUpdates(c.main, recorders)
        updates.hsg_1()
        assert all(r.calls == ["hsg_1"] for r in recorders)

    def test_phase_two_reaches_every_updater(self, coupled_grids):
        c = coupled_grids()
        recorders = [self._Recorder(), self._Recorder()]
        updates = SubgridUpdates(c.main, recorders)
        updates.hsg_2()
        assert all(r.calls == ["hsg_2"] for r in recorders)

    def test_holds_the_main_grid(self, coupled_grids):
        c = coupled_grids()
        assert SubgridUpdates(c.main, []).grid is c.main

    def test_no_updaters_is_a_no_op(self, coupled_grids):
        c = coupled_grids()
        SubgridUpdates(c.main, []).hsg_1()


@pytest.mark.parametrize("ratio,filtered", [(1, False), (3, False), (3, True), (5, True)])
def test_transmission_line_samples_once_per_completed_fine_h_step(
    coupled_grids, monkeypatch, ratio, filtered
):
    """Cover both interpolated H paths and the final exact H path together."""

    c = coupled_grids(ratio=ratio, filtered=filtered)
    updater = SubgridUpdater(c.sub, c.precursors, c.main)
    samples = []

    def write_magnetic(iteration, *args):
        c.sub.Hy[0, 0, 0] = iteration + 1

    def sample_magnetic(iteration, *args):
        samples.append((iteration, c.sub.Hy[0, 0, 0]))

    c.sub.magneticdipoles = [SimpleNamespace(update_magnetic=write_magnetic)]
    c.sub.transmissionlines = [SimpleNamespace(update_magnetic=sample_magnetic)]

    # Keep the actual magnetic source/sampler wrappers and the electric
    # iteration advance, but avoid unrelated field and coupling calculations.
    monkeypatch.setattr(type(updater).__mro__[1], "update_electric_sources", lambda self, it: None)
    for name in (
        "store_outputs",
        "update_electric_a",
        "update_electric_b",
        "update_electric_pml",
        "update_magnetic",
        "update_magnetic_pml",
        "update_network_terminals",
    ):
        monkeypatch.setattr(updater, name, lambda *args: None)
    for name in (
        "update_electric",
        "update_magnetic",
        "interpolate_magnetic_in_time",
        "interpolate_electric_in_time",
        "calc_exact_magnetic_in_time",
        "calc_exact_electric_in_time",
    ):
        monkeypatch.setattr(c.precursors, name, lambda *args: None)
    for name in (
        "update_electric_is",
        "update_magnetic_is",
        "update_electric_os",
        "update_magnetic_os",
    ):
        monkeypatch.setattr(c.sub, name, lambda *args: None)

    monkeypatch.setattr(c.precursors, "predict_magnetic", lambda: True)
    for _ in range(3):
        updater.hsg_2()
        updater.hsg_1()
    updater.finish_subcycling()

    assert updater.iteration == 3 * ratio
    assert samples == [(iteration, iteration + 1) for iteration in range(3 * ratio)]


@pytest.mark.parametrize("filtered", [False, True])
def test_face_lookahead_matches_bulk_without_changing_main(coupled_grids, filtered):
    """Check every face, curl sign, coefficient column and filter tap."""
    from gprMax.updates.cpu_updates import CPUUpdates

    c = coupled_grids(ratio=5, filtered=filtered)
    grid, p = c.main, c.precursors
    grid.set_pml_thickness(4)
    rng = np.random.default_rng(343)
    grid.ID[:] = rng.integers(0, 2, size=grid.ID.shape)
    grid.updatecoeffsH[:] = rng.random(grid.updatecoeffsH.shape)
    fields = (grid.Ex, grid.Ey, grid.Ez, grid.Hx, grid.Hy, grid.Hz)
    for field in fields:
        field[:] = rng.normal(size=field.shape)
    original = [field.copy() for field in fields]
    assert p.predict_magnetic()
    for field, expected in zip(fields, original):
        np.testing.assert_array_equal(field, expected)

    predicted = {name: getattr(p, name + "_1").copy() for name in p.fn_m}
    CPUUpdates(grid).update_magnetic()
    p.update_magnetic()
    for name, values in predicted.items():
        np.testing.assert_allclose(values, getattr(p, name + "_1"), rtol=0, atol=1e-12)


def test_nonbulk_terminal_uses_corrected_history(coupled_grids):
    c = coupled_grids(ratio=5, filtered=True)
    p = c.precursors
    # The default fixture PML reaches the incoming filter.
    c.main.Hx.fill(1)
    p.update_magnetic()
    c.main.Hx.fill(3)
    p.update_magnetic()
    assert not p.predict_magnetic()
    p.interpolate_magnetic_in_time(5 + 2)
    np.testing.assert_allclose(p.hx_front, 3.8)


@pytest.mark.parametrize("filtered", [False, True])
def test_terminal_dipole_requires_active_matching_tap(coupled_grids, filtered):
    c = coupled_grids(ratio=5, filtered=filtered)
    p = c.precursors
    c.main.set_pml_thickness(4)
    c.main.timewindow = 1e-9
    x = p.i0 - (2 if filtered else 1)
    dipole = SimpleNamespace(
        coord=(x, 12, 13), polarisation="y", stop=c.main.timewindow,
        waveformvalues_wholedt=np.array([1.0, 0.0]),
    )
    c.main.magneticdipoles = [dipole]
    # The last array entry alone is not evidence of a disabled drive.
    assert not p.predict_magnetic()
    dipole.coord = (x - 1, 12, 13)
    assert p.predict_magnetic()
    dipole.coord = (x, 12, 13)
    dipole.polarisation = "x"  # normal H is not sampled on this face
    assert p.predict_magnetic()
    dipole.polarisation = "y"
    dipole.stop = 0.5e-9
    assert p.predict_magnetic()
    dipole.stop = c.main.timewindow
    dipole.waveformvalues_wholedt.fill(0)
    assert p.predict_magnetic()


pytestmark = pytest.mark.unit
