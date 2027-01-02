"""Compare hp observation support to physical receiver and port rows."""

from dataclasses import replace

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.current_loop import current_row
from gprMax.dgtd.field_monitors import FieldLocator
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_coupled import protected_planar
from gprMax.dgtd.hp_goal import influence
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.planar.run import build
from testing.dgtd.hp_refinement.volume.run import cube


def _plane():
    grid = np.linspace(0, 1, 5)
    return build(grid, grid, "TM", (3, 3), "rk4").op


@pytest.mark.parametrize("trace", ["lowest", "average"])
def test_planar_receiver_support_matches_production_at_shared_vertex(trace):
    from gprMax.dgtd.hp_goal import _receivers
    from gprMax.dgtd.monitors2d import FieldMonitors2D

    op = _plane()
    op.spec = replace(op.spec, receiver_trace=trace)
    rx = g.Rx((0.5, 0.5, np.inf), outputs=["Ez"])
    matrix = FieldMonitors2D(op, [rx], 1.0, 1, None).receiver_matrix
    expected = np.sum(matrix.toarray().reshape(op.k, op.n) ** 2, axis=1)
    assert np.count_nonzero(expected) == (1 if trace == "lowest" else 6)
    actual = np.zeros(op.k)
    for cells, weights in _receivers(op, [rx]):
        np.add.at(actual, cells, weights)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize("with_field", [False, True])
def test_circulation_support_uses_loop_legs(planar, with_field):
    op = _plane() if planar else cube(4, 3)
    policy = _DegreePolicy(selector="cost", goal="receivers")
    outputs = ["Iz", "Ez"] if with_field else ["Iz"]
    rx = g.Rx((0.5, 0.5, np.inf if planar else 0.42), outputs=outputs, current_loop=0.6)
    _, seed, _ = influence(op, [rx], policy)
    locator = None if planar else FieldLocator(op)
    point = np.array([0.5, 0.5, 0 if planar else 0.42])
    row = current_row(op, point, "Iz", np.full(3, 0.6), locator=locator)
    expected = np.sum(row.toarray().reshape(op.k, -1) ** 2, axis=1)
    if planar:
        cells, bary = op.locate(point[None, :2])
        weights = op.ref.basis(bary)
    else:
        cells, weights = locator.locate(point[None])
    assert expected[cells[0]] == 0
    if with_field:
        expected[cells[0]] += np.sum(weights**2)
    np.testing.assert_allclose(seed, expected / expected.sum())
    assert np.count_nonzero(seed) > 1


@pytest.mark.parametrize("planar", [True, False])
def test_receiver_array_matches_individual_points(planar):
    op = _plane() if planar else cube(3, 3)
    policy = _DegreePolicy(selector="cost", goal="receivers")
    z = np.inf if planar else 0.43
    array = g.RxArray(p1=(0.125, 0.125, z), p2=(0.625, 0.625, z), dl=(0.25, 0.25, 0))
    coords = (0.125, 0.375, 0.625)
    probes = [g.Rx(p1=(x, y, z)) for x in coords for y in coords]
    weights, seed, _ = influence(op, [array], policy)
    expected, rows, _ = influence(op, probes, policy)
    np.testing.assert_allclose(seed, rows)
    np.testing.assert_allclose(weights, expected)
    assert array.lower_point == (0.125, 0.125, z) and array.upper_point == (0.625, 0.625, z)


def _network():
    # Congruent interior positions keep the two integrated voltage rows
    # identical up to a translation by two z cells on the graded mesh.
    return [
        g.NetworkTerminal((0.06, 0.095, 0.22), "z", "load", "a"),
        g.NetworkTerminal((0.06, 0.095, 0.72), "z", "load", "b"),
    ]


@pytest.mark.parametrize("za,zb", [(25.0, 100.0), (100.0, 25.0)])
def test_power_wave_weight_uses_output_impedance_by_terminal_id(za, zb):
    op = cube(4, 3)
    op.spec.feed_frequency = 3e9
    policy = _DegreePolicy(selector="cost", goal="s_parameters")
    a, b = _network()
    # Identical z gap lengths. Reverse the outputs to test ID lookup.
    objects = [
        a,
        b,
        g.NetworkPort("b", reference_impedance=zb),
        g.NetworkPort("a", reference_impedance=za),
    ]
    support = FieldLocator(op).locate(np.array([a.point, b.point]))[0]
    _, seed, _ = influence(op, objects, policy)
    np.testing.assert_allclose(seed[support], [zb / (za + zb), za / (za + zb)])
    _, unweighted, _ = influence(op, objects, replace(policy, goal="ports"))
    np.testing.assert_allclose(unweighted[support], 0.5)
    # An unmonitored terminal retains the 50 ohm default.
    _, partial, _ = influence(op, objects[:-1], policy)
    np.testing.assert_allclose(partial[support], [zb / (50 + zb), 50 / (50 + zb)])


@pytest.mark.parametrize("impedance", [0, -1, np.nan])
def test_network_impedance_must_be_positive(impedance):
    op = cube(2, 2)
    op.spec.feed_frequency = 3e9
    objects = [*_network(), g.NetworkPort("a", reference_impedance=impedance)]
    with pytest.raises(ValueError, match="reference_impedance"):
        influence(op, objects, _DegreePolicy(selector="cost", goal="s_parameters"))


@pytest.mark.parametrize("planar", [True, False])
def test_modal_goal_uses_reference_plane_and_combines_with_array(planar):
    policy = _DegreePolicy(selector="cost", goal="s_parameters", pilot=False)
    if planar:
        op = build(
            np.array([0, 0.125, 0.375, 0.75, 1]), np.linspace(0, 1, 5), "TM", (3, 3), "rk4"
        ).op
        op.spec = replace(op.spec, hp_refinement=policy)
    else:
        # Place the first interior x cut at .125, as in the planar mesh.
        op = cube(4, 3, grade=1.25)
        op.spec.hp_refinement = policy
    # The reference is at x=.375. The launch plane is separate at x=.125.
    port = g.EigenmodePort(
        port=1,
        p1=(0.375, 0, np.inf if planar else 0),
        p2=(0.375, 1, np.inf if planar else 1),
        modes=(1,),
        direction="+",
        launch_offset=0.25,
    )
    objects = [port, g.PMLThickness(thickness_m=(0.1, 0, 0, 0, 0, 0))]
    protected = protected_planar(op, objects) if planar else ()
    hp = configure(op, objects, protected=protected)
    seed = hp.estimates["goal_seed"]
    cut = np.count_nonzero(op.xyz[:, :, 0] == 0.375, axis=1) == (2 if planar else 3)
    if not planar:
        # Vector port projections sample the forward trace only.
        cut &= op.xyz[:, :, 0].max(axis=1) > 0.375
    np.testing.assert_array_equal(seed > 0, cut)
    assert np.all(hp.protected[cut])
    assert seed.sum() == pytest.approx(1.0)
    z = np.inf if planar else 0.25
    array = g.RxArray(p1=(0.79, 0.2, z), p2=(0.79, 0.8, z), dl=(0, 0.3, 0))
    combined, merged, _ = influence(op, [*objects, array], replace(policy, goal="all"))
    np.testing.assert_allclose(merged[cut], seed[cut] * 0.5)
    assert merged[~cut].sum() == pytest.approx(0.5)
    assert np.isfinite(combined).all()
