"""Direct SAR clipping checks with analytic shapes and independent half-space vertices."""

from itertools import combinations, permutations, product

import numpy as np
import pytest
from gprMax.cython.sar_tetra import pieces, volumes
from scipy.spatial import ConvexHull


def _both_methods(tetrahedra, lower, upper):
    volumes_only = volumes(tetrahedra, lower, upper)
    rows, clipped = pieces(tetrahedra, lower, upper)
    assert clipped.shape == (len(rows), 4, 3)
    assert np.all(np.diff(rows) >= 0)
    det = np.linalg.det(clipped[:, 1:] - clipped[:, :1])
    assert np.all(det > 0)
    assert np.all(clipped >= lower[rows, None] - 1e-14)
    assert np.all(clipped <= upper[rows, None] + 1e-14)
    total = np.bincount(rows, weights=det / 6, minlength=len(tetrahedra))
    np.testing.assert_allclose(total, volumes_only, rtol=5e-12, atol=1e-16)
    return volumes_only


def test_simplex_cuts_both_windings_and_tangencies():
    simplex = np.vstack((np.zeros(3), np.eye(3)))
    lo = np.array(
        [[0] * 3, [0.1] * 3, [0] * 3, [0.2, 0.3, 0.5], [0, 0, 1], [0] * 3], float
    )
    hi = np.array([[1] * 3, [0.2] * 3, [0.5] * 3, [1] * 3, [2] * 3, [1, 1, 0]], float)
    # A cube of side 1/2 removes three disjoint half-scale corner tetrahedra.
    expected = [1 / 6, 0.1**3, (1 - 3 * 0.5**3) / 6, 0, 0, 0]
    for tet in (simplex, simplex[::-1]):
        xyz = np.tile(tet, (len(lo), 1, 1))
        np.testing.assert_allclose(
            _both_methods(xyz, lo, hi), expected, rtol=2e-14, atol=0
        )


def test_shared_diagonals_preserve_cube_volume_and_first_moment():
    corners = np.array(list(product((0.0, 1.0), repeat=3)))
    mesh = corners[[[0, a, a + b, 7] for a, b, _ in permutations((1, 2, 4))]]
    # Include shared edges on the box faces and a thin clipped layer.
    for lower, upper in (([0.5] * 3, [1] * 3), ([0.1, 0.2, 0.3], [0.9, 0.8, 0.300001])):
        lo = np.tile(np.asarray(lower, float), (6, 1))
        hi = np.tile(np.asarray(upper, float), (6, 1))
        mass = _both_methods(mesh, lo, hi).sum()
        np.testing.assert_allclose(mass, np.prod(hi[0] - lo[0]), rtol=1e-10)
        _, cut = pieces(mesh, lo, hi)
        weights = np.linalg.det(cut[:, 1:] - cut[:, :1]) / 6
        centroid = weights @ cut.mean(axis=1) / mass
        np.testing.assert_allclose(centroid, (hi[0] + lo[0]) / 2, rtol=1e-10)


def _half_space_volume(xyz, lo, hi):
    """Enumerate plane triples, retaining vertices inside all ten half spaces."""
    bary = np.linalg.inv(np.vstack([xyz.T, np.ones(4)]))
    normal = np.vstack((bary[:, :3], np.eye(3), -np.eye(3)))
    offset = np.concatenate((-bary[:, 3], lo, -hi))
    triples = np.array(list(combinations(range(10), 3)))
    triples = triples[np.abs(np.linalg.det(normal[triples])) > 1e-10]
    x = np.linalg.solve(normal[triples], offset[triples, None])[..., 0]
    x = x[np.all(x @ normal.T >= offset - 1e-11, axis=1)]
    if len(x) < 4 or np.linalg.matrix_rank(x - x[0], tol=1e-10) < 3:
        return 0
    return ConvexHull(x).volume


def test_random_clips_match_independent_box_and_tetrahedron_half_spaces():
    rng = np.random.default_rng(41)
    xyz = rng.uniform(-1, 1, (96, 4, 3))
    # Lattice coincidences stress cap topology when an earlier cut
    # already placed a vertex or an edge on a subsequent plane.
    xyz[:48] = np.round(xyz[:48] * 2) / 2
    xyz = xyz[np.abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1])) > 1e-5]
    lo = np.full((len(xyz), 3), -0.5)
    hi = -lo
    expected = [_half_space_volume(t, a, b) for t, a, b in zip(xyz, lo, hi)]
    np.testing.assert_allclose(
        _both_methods(xyz, lo, hi), expected, rtol=1e-10, atol=1e-14
    )


def test_empty_and_coplanar_pairs_produce_no_pieces():
    xyz = np.array([[[0, 0.5, 0], [-0.5, 1, 0.5], [-0.5, 1, -0.5], [1, -0.5, 0]]])
    for size in (0, 1):
        lo = np.zeros((size, 3))
        hi = np.ones_like(lo)
        rows, cut = pieces(xyz[:size], lo, hi)
        assert rows.size == 0 and cut.shape == (0, 4, 3)
        np.testing.assert_array_equal(volumes(xyz[:size], lo, hi), np.zeros(size))


@pytest.mark.parametrize("kernel", (volumes, pieces))
def test_reject_inconsistent_batches_before_indexing(kernel):
    xyz = np.ones((1, 4, 3))
    with pytest.raises(ValueError, match="paired tetrahedra"):
        kernel(xyz, np.zeros((2, 3)), np.ones((1, 3)))
    with pytest.raises(ValueError, match="finite"):
        kernel(xyz, np.full((1, 3), np.nan), np.ones((1, 3)))
