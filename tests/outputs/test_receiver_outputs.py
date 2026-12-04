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

"""``fields_outputs.ReceiverOutputs``: CPU storage of receiver outputs."""

import numpy as np
import pytest

from gprMax.fields_outputs import Ix, Iy, Iz, ReceiverOutputs, store_outputs

from .conftest import DL_ANISO, FIELDS

pytestmark = pytest.mark.unit

CURRENTS = {"Ix": Ix, "Iy": Iy, "Iz": Iz}


def as_precision(G, dtype):
    for name in FIELDS:
        setattr(G, name, getattr(G, name).astype(dtype))


def with_dtype(rx, dtype):
    rx.outputs = {name: values.astype(dtype) for name, values in rx.outputs.items()}
    return rx


def expected_value(G, rx, output):
    """What a receiver records: its cell's field value, or the current there."""
    x, y, z = rx.xcoord, rx.ycoord, rx.zcoord
    if output in CURRENTS:
        return CURRENTS[output](x, y, z, G.Hx, G.Hy, G.Hz, G)
    return getattr(G, output)[x, y, z]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_each_output_records_its_own_cell_at_every_step(make_view_grid, make_rx, dtype):
    """Fields change every step, so a wrong cell, step or component fails. (2 precisions)"""
    G = make_view_grid(7, 6, 5, dl=DL_ANISO)
    as_precision(G, dtype)
    G.transmissionlines = []
    outputs = FIELDS + list(CURRENTS)
    G.rxs = [
        with_dtype(make_rx(ID=f"rx{i}", position=position, outputs=outputs), dtype)
        for i, position in enumerate([(1, 2, 3), (4, 1, 2), (5, 4, 1), (2, 5, 4)])
    ]
    expected = {(rx.ID, name): [] for rx in G.rxs for name in outputs}
    rng = np.random.default_rng(3)

    plan = ReceiverOutputs(G)
    for iteration in range(G.iterations):
        for name in FIELDS:
            values = getattr(G, name)
            values[...] = rng.normal(size=values.shape)
        for rx in G.rxs:
            for name in outputs:
                expected[(rx.ID, name)].append(expected_value(G, rx, name))
        plan.store(iteration)

    for rx in G.rxs:
        for name in outputs:
            want = np.array(expected[(rx.ID, name)], dtype=dtype)
            np.testing.assert_array_equal(rx.outputs[name], want, err_msg=f"{rx.ID} {name}")


def test_currents_match_a_hand_calculation(make_view_grid, make_rx):
    G = make_view_grid(6, 6, 6, dl=DL_ANISO, fill=False)
    G.transmissionlines = []
    G.rxs = [make_rx(position=(2, 3, 4), outputs=("Iz",))]
    G.Hx[2, 2, 4], G.Hx[2, 3, 4] = 3.0, 1.0
    G.Hy[2, 3, 4], G.Hy[1, 3, 4] = 5.0, 2.0

    store_outputs(G, 0)

    # Iz = dx * (Hx[x, y-1, z] - Hx[x, y, z]) + dy * (Hy[x, y, z] - Hy[x-1, y, z])
    assert G.rxs[0].outputs["Iz"][0] == pytest.approx(0.001 * (3 - 1) + 0.002 * (5 - 2))


def test_currents_on_grid_edges_are_zero(make_view_grid, make_rx):
    G = make_view_grid(6, 6, 6, dl=DL_ANISO)
    G.transmissionlines = []
    G.rxs = [
        make_rx(ID="x0", position=(0, 2, 2), outputs=("Iy", "Iz", "Ix")),
        make_rx(ID="y0", position=(2, 0, 2), outputs=("Ix", "Iz", "Iy")),
        make_rx(ID="z0", position=(2, 2, 0), outputs=("Ix", "Iy", "Iz")),
    ]
    store_outputs(G, 0)
    x0, y0, z0 = G.rxs
    assert x0.outputs["Iy"][0] == x0.outputs["Iz"][0] == 0
    assert y0.outputs["Ix"][0] == y0.outputs["Iz"][0] == 0
    assert z0.outputs["Ix"][0] == z0.outputs["Iy"][0] == 0
    assert x0.outputs["Ix"][0] == Ix(0, 2, 2, G.Hx, G.Hy, G.Hz, G) != 0


def test_receivers_with_different_outputs_and_shared_cells(make_view_grid, make_rx):
    G = make_view_grid(6, 6, 6, dl=DL_ANISO)
    G.transmissionlines = []
    G.rxs = [
        make_rx(ID="a", position=(3, 3, 3), outputs=("Ex", "Iz")),
        make_rx(ID="b", position=(3, 3, 3), outputs=("Hy",)),
        make_rx(ID="c", position=(1, 4, 2), outputs=("Ex", "Ey", "Iy")),
    ]

    store_outputs(G, 0)

    for rx in G.rxs:
        for name in rx.outputs:
            assert rx.outputs[name][0] == expected_value(G, rx, name), (rx.ID, name)


@pytest.mark.parametrize("block_steps", [1, 2, 5])
def test_outputs_are_complete_after_the_last_step(
    make_view_grid, make_rx, monkeypatch, block_steps
):
    """A block per step, blocks that do not divide the run, and one block for
    the whole run. (3 parameter sets)"""
    monkeypatch.setattr(ReceiverOutputs, "MIN_BLOCK_STEPS", 1)
    monkeypatch.setattr(ReceiverOutputs, "MAX_BLOCK_STEPS", block_steps)
    G = make_view_grid(6, 6, 6, fill=False)
    G.transmissionlines = []
    G.rxs = [make_rx(ID=f"rx{i}", position=(i + 1, 2, 3), outputs=("Ex",)) for i in range(3)]

    plan = ReceiverOutputs(G)
    for iteration in range(G.iterations):
        G.Ex[...] = float(iteration)
        plan.store(iteration)

    assert plan.block_steps == block_steps
    for rx in G.rxs:
        assert list(rx.outputs["Ex"]) == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_the_latest_store_of_a_step_is_kept(make_view_grid, make_rx):
    G = make_view_grid(6, 6, 6, fill=False)
    G.transmissionlines = []
    G.rxs = [make_rx(position=(2, 3, 4), outputs=("Ex",))]

    plan = ReceiverOutputs(G)
    for value, iteration in enumerate([3, 1, 1, 0, 4]):
        G.Ex[2, 3, 4] = float(value + 1)
        plan.store(iteration)

    assert list(G.rxs[0].outputs["Ex"]) == [4.0, 3.0, 0.0, 1.0, 5.0]


def test_a_repeated_step_is_never_staged_twice(make_view_grid, make_rx):
    """NumPy leaves the winner of a repeated index in one assignment undefined."""
    G = make_view_grid(6, 6, 6)
    G.transmissionlines = []
    G.rxs = [make_rx(position=(2, 3, 4), outputs=("Ex",))]
    plan = ReceiverOutputs(G)
    plan.store(1)
    G.Ex[2, 3, 4] = 5.0
    plan.store(1)

    assert plan.pending == [1]
    plan.flush()
    assert G.rxs[0].outputs["Ex"][1] == 5.0


def staging_receivers(make_view_grid, make_rx, iterations=1000):
    G = make_view_grid(6, 6, 6)
    G.iterations = iterations
    G.transmissionlines = []
    G.rxs = [make_rx(ID=f"rx{i}", position=(1, 1, i), outputs=("Ex", "Ey", "Iz")) for i in range(5)]
    return G, 15 * np.dtype(np.float64).itemsize


def test_staging_memory_is_limited(make_view_grid, make_rx, monkeypatch):
    G, bytes_per_step = staging_receivers(make_view_grid, make_rx)
    monkeypatch.setattr(ReceiverOutputs, "MIN_BLOCK_STEPS", 1)
    monkeypatch.setattr(ReceiverOutputs, "STAGING_BYTES", 2 * bytes_per_step)

    plan = ReceiverOutputs(G)

    assert plan.block_steps == 2
    staged = sum(group[-1].nbytes for group in plan.groups)
    assert staged == 2 * bytes_per_step <= ReceiverOutputs.STAGING_BYTES


def test_many_receivers_still_stage_the_minimum_block(make_view_grid, make_rx, monkeypatch):
    """Otherwise a large receiver set would copy to every receiver at every step."""
    G, bytes_per_step = staging_receivers(make_view_grid, make_rx)
    monkeypatch.setattr(ReceiverOutputs, "STAGING_BYTES", bytes_per_step)

    plan = ReceiverOutputs(G)

    assert plan.block_steps == ReceiverOutputs.MIN_BLOCK_STEPS
    staged = sum(group[-1].nbytes for group in plan.groups)
    assert staged == ReceiverOutputs.MIN_BLOCK_STEPS * bytes_per_step


def test_a_short_run_stages_no_more_steps_than_it_has(make_view_grid, make_rx):
    G, bytes_per_step = staging_receivers(make_view_grid, make_rx, iterations=5)

    plan = ReceiverOutputs(G)

    assert plan.block_steps == 5
    staged = sum(group[-1].nbytes for group in plan.groups)
    assert staged == 5 * bytes_per_step


def test_receiver_arrays_are_never_replaced(make_view_grid, make_rx):
    """Ports keep references to their receivers' arrays and read them after the solve."""
    G = make_view_grid(6, 6, 6)
    G.transmissionlines = []
    G.rxs = [make_rx(ID=f"rx{i}", position=(i + 1, 2, 3), outputs=("Ex", "Hz")) for i in range(3)]
    held = {(rx.ID, name): values for rx in G.rxs for name, values in rx.outputs.items()}

    plan = ReceiverOutputs(G)
    for iteration in range(G.iterations):
        plan.store(iteration)

    for rx in G.rxs:
        for name, values in rx.outputs.items():
            assert values is held[(rx.ID, name)]
        assert rx.outputs["Ex"][2] == G.Ex[rx.xcoord, rx.ycoord, rx.zcoord]


def test_flush_completes_a_run_that_stops_early(make_view_grid, make_rx):
    G = make_view_grid(6, 6, 6)
    G.transmissionlines = []
    G.rxs = [make_rx(position=(2, 3, 4), outputs=("Ex",))]
    plan = ReceiverOutputs(G)
    plan.store(0)
    plan.store(1)

    plan.flush()

    assert list(G.rxs[0].outputs["Ex"][:2]) == [G.Ex[2, 3, 4]] * 2
    assert plan.pending == []


def test_field_arrays_replaced_after_the_plan_is_built_are_read(make_view_grid, make_rx):
    """``FDTDGrid.reset_fields`` replaces the field arrays."""
    G = make_view_grid(6, 6, 6)
    G.transmissionlines = []
    G.rxs = [make_rx(position=(2, 3, 4), outputs=("Ex", "Iz"))]
    plan = ReceiverOutputs(G)
    G.initialise_field_arrays()
    G.Ex[2, 3, 4] = 7.0
    G.Hx[2, 2, 4] = 1.0

    plan.store(0)
    plan.flush()

    assert G.rxs[0].outputs["Ex"][0] == 7.0
    assert G.rxs[0].outputs["Iz"][0] == Iz(2, 3, 4, G.Hx, G.Hy, G.Hz, G) != 0


def test_transmission_line_totals_are_stored(make_view_grid, make_tl):
    G = make_view_grid(6, 6, 6)
    G.rxs = []
    tl = make_tl(antpos=2)
    G.transmissionlines = [tl]

    ReceiverOutputs(G).store(1)

    assert tl.Vtotal[1] == tl.voltage[2]
    assert tl.Itotal[1] == tl.current[2]
