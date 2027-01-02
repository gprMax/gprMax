"""Geometry, measurement support and cost checks shared by joint hp trials."""

from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.dgtd.hp_grading import pays_for_degree, prune_isolated
from gprMax.dgtd.hp_mesh import Clock, _curved, _shape_limits
from gprMax.dgtd.hp_points import PointPatch
from gprMax.dgtd.hp_shape import (
    _gradients,
    _penalty,
    _rate,
    edge_caps,
    footprint,
    relocate,
    replacements,
)
from gprMax.dgtd.reference import Simplex
from testing.dgtd.hp_refinement.volume.run import cube


def simplex(dim):
    return np.vstack((np.zeros(dim), np.eye(dim)))


def test_sizing_kernel_rejects_unsafe_partitions():
    from gprMax.dgtd.gmsh_reader import _grading_kernel

    kernel = _grading_kernel()
    if kernel is None:
        pytest.skip("The compiled sizing kernel is unavailable")
    tree = SimpleNamespace(
        m=3, boxsize=None, data=np.zeros((2, 3)), indices=np.arange(2)
    )
    tree.tree = SimpleNamespace(split_dim=3)
    with pytest.raises(ValueError, match="partition"):
        kernel(tree)
    tree.tree = SimpleNamespace(split_dim=-1, start_idx=0, end_idx=3)
    with pytest.raises(ValueError, match="leaf"):
        kernel(tree)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_grading_distance_matches_bounded_scipy_query(monkeypatch, dim):
    from gprMax.dgtd import gmsh_reader

    rng = np.random.default_rng(130)
    points = rng.uniform(-2, 2, size=(237, 3))
    points[:, dim:] = 0
    points[100:] = points[0]
    nearest = gmsh_reader.grading_distance(points)
    monkeypatch.setattr(gmsh_reader, "_grading_kernel", lambda: None)
    baseline = gmsh_reader.grading_distance(points)
    for query in np.vstack([points[:5], rng.uniform(-1, 1, size=(25, 3))]):
        distance = baseline(*query, np.inf)
        for limit in (0.0, distance, np.nextafter(distance, np.inf), np.inf):
            assert nearest(*query, limit) == baseline(*query, limit)


@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("p", range(1, 7))
def test_direct_curl_rows_preserve_coo_reduction(monkeypatch, family, p):
    import sys

    from tests.dgtd.test_standalone2d import _pair

    # Centred Verlet fluxes are only available up to the subgrid P4 limit.
    for method in ("rk4", "verlet") if p <= 4 else ("rk4",):
        matrix = _pair(family, method, p).curl
        with monkeypatch.context() as context:
            context.setitem(sys.modules, "gprMax.cython.dgtd_assembly", None)
            baseline = _pair(family, method, p).curl
        for key in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(getattr(matrix, key), getattr(baseline, key))


def test_gpr_timing_matches_the_shots_used_in_the_trace():
    from examples.dgtd.hp_refinement.plotting import shot_times

    shots = {
        "targets": {
            "mesh": {"loop_s": 20, "total_s": 25},
            "joint": {"loop_s": 10, "total_s": 19},
        }
    }
    target = shot_times(shots, "targets")
    np.testing.assert_array_equal(target["total_s"], [25, 19])
    shots["background"] = {
        "mesh": {"loop_s": 5, "total_s": 7},
        "joint": {"loop_s": 4, "total_s": 14},
    }
    echo = shot_times(shots, "targets")
    np.testing.assert_array_equal(echo["loop_s"], [25, 14])
    np.testing.assert_array_equal(echo["total_s"], [32, 33])


def test_cavity_section_counts_shared_faces_only_once():
    from examples.dgtd.hp_refinement.volume import section

    op = cube(3, 2)
    polygons, cells = section(op.xyz)
    assert len(polygons) == len(np.unique(cells))
    area = 0.0
    for (u, v), index in zip(map(np.transpose, polygons), cells, strict=True):
        x, y, _ = op.xyz[index].T
        assert (x - y).min() < 0 <= (x - y).max()
        area += (u @ np.roll(v, -1) - v @ np.roll(u, -1)) / 2
    assert area == pytest.approx(np.sqrt(2))


@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_bulk_shape_at_required_degree_matches_solver_limit(method):
    from gprMax import DGTDMesh
    from gprMax.dgtd.hp_work import _rates

    op = cube(2, 4)
    op.spec.time_integrator = method
    op.spec.courant = 0.25
    op.spec.mesh_sizing = DGTDMesh("fine", max_frequency=0.2).sizing(None)
    op.spec.length_scale = 0.001
    dt = op.dt_limit / 5
    expected = _rates(op, method, (), None) * dt
    op.spec.order = 2
    shape = _shape_limits(SimpleNamespace(op=op, dt=dt), 4)["air"]
    p = 2 + np.arange(op.k) % 3
    weights = np.asarray(shape["weights"])[p - 2]
    rate, _ = _rate(_gradients(op.xyz / op.spec.length_scale), weights)
    np.testing.assert_allclose(rate, expected[np.arange(op.k), p], rtol=1e-12)


@pytest.mark.parametrize(
    "before,after",
    [
        ([[0, 1, 2], [0, 2, 3]], [[1, 2, 3], [3, 0, 1]]),
        (
            [[0, 1, 2, 3], [1, 0, 2, 4]],
            [[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]],
        ),
    ],
)
def test_reconnect_only_closed_patches_with_the_same_boundary(before, after):
    before, after = np.asarray(before), np.asarray(after)
    unchanged = before[:1] + 20
    # Reversed local vertex numbers on an unchanged simplex are immaterial.
    old = np.vstack([unchanged, before])
    new = np.vstack([after, unchanged[:, ::-1]])
    remove, restore = replacements(old, new)
    assert remove == list(range(len(after)))
    assert restore == [1, 2]
    assert replacements(before, after[:-1]) == ([], [])
    assert replacements(before, after + 1) == ([], [])
    assert replacements(before, before[::-1, ::-1]) == ([], [])


def test_smooth_patch_can_meet_a_lower_degree_directly():
    adjacent = np.array([[1, -1], [0, 2], [1, 3], [2, 4], [3, 5], [4, -1]])
    orders = np.array([2, 4, 4, 2, 4, 4])
    material = np.array([0, 0, 0, 0, 0, 1])
    required = np.array([True, False, False, True, False, True])
    prune_isolated(orders, adjacent, material, np.zeros(6, bool), required)
    # The P4 pair stays. The fifth cell has no same-material P4 neighbour,
    # while the last cell must retain its wavelength floor.
    np.testing.assert_array_equal(orders, [2, 4, 4, 2, 3, 4])


@pytest.mark.parametrize("dim", [2, 3])
def test_footprint_uses_interior_points_and_respects_inactive_cells(dim):
    x = simplex(dim)
    corners = np.stack([x, x + 2, x + 4])
    active = np.array([True, True, False])
    ceiling = np.array([4, 4, 4])
    # This point lies in the bounding ball but outside the simplex.
    outside = x.mean(0).copy()
    outside[0] = -0.01
    points = np.stack([outside, x.mean(0) + 2, x.mean(0) + 4])
    footprint(corners, active, points, np.array([2, 3, 2]), ceiling)
    np.testing.assert_array_equal(ceiling, [4, 3, 4])

    # A smooth nearest neighbour cannot hide a rough pilot cell in the corner.
    ref = corners.mean(1), np.array([4, 4, 3]), np.full(3, 0.1)
    pilot = np.vstack([ref[0], x.mean(0) * 0.1]), np.array([4, 4, 4, 2])
    caps, required = edge_caps(corners, ref, pilot, 2, 0.25)
    np.testing.assert_allclose(caps, [0.5, 1, 0.75])
    np.testing.assert_array_equal(required, [2, 4, 3])


@pytest.mark.parametrize("dim,trace", [(2, False), (3, False), (3, True)])
def test_shape_objective_matches_directional_derivative(dim, trace):
    rng = np.random.default_rng(81)
    x = simplex(dim)[None] + rng.normal(scale=0.07, size=(4, dim + 1, dim))
    direction = rng.normal(size=x.shape)
    weights = np.array([0.1, 0.6, 0.5, 0.4, 0.3] if trace else [0.45])
    caps = np.array([1, 1.2, np.inf, 0.87])
    _, grad = _penalty(x, weights, caps)
    eps = 1e-6
    plus, minus = (
        _penalty(x + sign * eps * direction, weights, caps)[0] for sign in (1, -1)
    )
    assert (plus - minus) / (2 * eps) == pytest.approx(
        np.sum(grad * direction), rel=2e-8
    )


@pytest.mark.parametrize("dim", [2, 3])
def test_relocation_only_moves_free_interior_nodes(dim):
    points = simplex(dim)
    points[-1, -1] *= 0.2
    cells = np.arange(dim + 1)[None]
    free = np.zeros(len(points), dtype=bool)
    weights = np.array([1.04 / np.linalg.norm(_gradients(points[cells]), axis=2).sum()])
    assert not len(relocate(points, cells, free, weights)[0])
    free[-1] = True
    ids, moved = relocate(points, cells, free, weights)
    np.testing.assert_array_equal(ids, [dim])
    result = points.copy()
    result[ids] = moved
    assert np.linalg.det(result[1:] - result[0]) > 0
    assert _rate(_gradients(result[cells]), weights)[0][0] < 1
    assert not len(relocate(result, cells, free, weights)[0])


@pytest.mark.parametrize("dim", [2, 3])
def test_first_degree_needs_area_or_volume_and_pays_for_a_faster_tier(dim):
    p = 3
    n = 4
    sizes = np.array([0.99, 1.01, 1.99, 2.01]) * (p + dim) / p
    op = SimpleNamespace(
        xyz=np.empty((n, dim + 1, dim)),
        spec=SimpleNamespace(lts_levels=4),
    )
    if dim == 2:
        op.perimeter = np.ones(n)
        op.mass = sizes[:, None, None]
    else:
        op.curved = None
        op.ref = SimpleNamespace(mass=np.array([1]))
        op.inverse = np.tile(np.eye(dim), (n, 1, 1))
        op.inverse[:, 0, 0] = 1 / sizes
    near = np.tile([0, 1, 2], (n, 1))
    matching = np.tile([True, True, False], (n, 1))
    rates = np.full((n, p + 1), 2.0)
    rates[2:, p] = 4.0
    # The large third neighbour is a different material and must not count.
    chosen = pays_for_degree(
        op,
        p,
        near,
        matching,
        np.array([1, 1, 100]),
        np.full(3, 4),
        rates,
        Clock(0.125, 1, 8),
    )
    np.testing.assert_array_equal(chosen, [False, True, False, True])


@pytest.mark.parametrize("dim", [2, 3])
def test_site_match_checks_geometry_and_material_not_vertex_numbers(dim):
    x = simplex(dim)
    cells = np.stack([x, x + 2])
    names = np.array(["air", "soil"])
    patch = PointPatch(None, None, cells.mean(1), cells, names, 1)
    op = SimpleNamespace(
        xyz=cells[::-1, ::-1].copy(), physical_count=2, volume_names=names[::-1].copy()
    )
    if dim == 2:
        op.perimeter = np.ones(2)
        op.mesh = SimpleNamespace(tri_group=op.volume_names)
    np.testing.assert_array_equal(patch.match(op), [1, 0])
    op.xyz[0, 0, 0] += 0.05
    np.testing.assert_array_equal(patch.match(op), [1])
    op.xyz[1, 0, 0] += 0.05
    with pytest.raises(ValueError, match="source or receiver"):
        patch.match(op)
    op.xyz[1] = x
    op.volume_names[1] = "soil"
    with pytest.raises(ValueError, match="source or receiver"):
        patch.match(op)


def test_quadratic_planar_geometry_distinguishes_straight_and_bent_edges():
    x = simplex(2)
    op = SimpleNamespace(
        perimeter=np.ones(2), geometry_order=2, xyz=np.stack([x, x + 2])
    )
    basis = Simplex(2, 2)
    op.geometry_nodes = basis.nodes @ op.xyz
    mid = np.flatnonzero((basis.nodes == 0.5).any(axis=1))[0]
    op.geometry_nodes[1, mid, 0] += 1e-3
    np.testing.assert_array_equal(_curved(op), [1])


@pytest.mark.parametrize("trace", ["lowest", "average"])
def test_site_match_rechecks_trace_owner_after_renumbering(trace):
    from dataclasses import replace

    import gprMax as g
    from gprMax.dgtd.operator2d import DGOperator2D
    from tests.dgtd.test_standalone2d import _pair

    op = _pair("TM", "rk4")
    op.spec = replace(op.spec, receiver_trace=trace)
    op.mesh.vertex_entities = np.zeros(4, dtype=int)
    objects = [g.Rx((0.5, 0.5, np.inf))]
    patch = PointPatch.collect(op, objects, op.plus)
    # The same two triangles meet on the diagonal, but the other triangle
    # now has the lowest element index.
    mesh = SimpleNamespace(**vars(op.mesh))
    mesh.tri = mesh.tri_nodes = mesh.tri[::-1]
    trial = DGOperator2D(mesh, op.spec, op.bulk.materials, {}, 1.0, 1.0)
    if trace == "average":
        assert patch.sites == 2
        np.testing.assert_array_equal(patch.match(trial), [1, 0])
    else:
        assert patch.sites == 1
        with pytest.raises(ValueError, match="source or receiver"):
            patch.match(trial)
