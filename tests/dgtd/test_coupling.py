"""Geometry, trace ownership and Yee storage in the tetrahedral sample maps."""

from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.dgtd.coupling import YeeCoupling, _sample_owners
from gprMax.dgtd.geometry import map_points, reference_points
from gprMax.dgtd.operator import DGOperator
from tests.dgtd.test_curved_maxwell import _mesh
from tests.dgtd.test_dgtd import _nonmatching_box


@pytest.mark.parametrize("magnetic", [False, True])
@pytest.mark.parametrize("origin", [(0, 0, 0), (-3.25, 1.5, -5.75)])
def test_yee_sample_rows(magnetic, origin):
    """A discontinuous field distinguishes the two traces on a shared face."""
    mesh, grid, spec = _nonmatching_box(3)
    grid.domain_origin = np.asarray(origin)
    mesh["vertices"] += grid.domain_origin
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    link = YeeCoupling(op, grid, 1.0)
    fields = np.random.default_rng(7).normal(size=(op.k, op.n, 6))
    for count in (op.k, 1):
        # Restrict the physical domain to one cell to exercise points in holes.
        op.physical_count = count
        ids, matrix = link._samples(op, grid, magnetic)
        components, *indices = np.unravel_index(ids, (3, *grid.Ex.shape))
        offsets = 0.5 * np.eye(3)[components]
        points = grid.domain_origin + np.array(indices).T + (0.5 - offsets if magnetic else offsets)
        expected = np.zeros(len(ids))
        for row, point in enumerate(points):
            bary = reference_points(op, np.arange(count), point)
            cells = np.flatnonzero(np.all(bary >= -1e-9, axis=1))
            if len(cells):
                k = cells[0]
                expected[row] = op.ref.basis(bary[k]) @ fields[k, :, components[row] + 3 * magnetic]
        assert np.all(np.diff(ids) > 0)
        assert np.any(np.diff(matrix.indptr) == 0) == (count == 1)
        np.testing.assert_allclose(matrix @ fields.ravel(), expected, atol=1e-13)


def test_curved_and_affine_cells():
    op = _mesh(2, 3)
    bary = np.array([[0.2, 0.3, 0.5, 0], [0.15, 0.25, 0.4, 0.2]])
    points = map_points(op, np.arange(3), bary)
    # The first point lies on the curved face between cells 0 and 1.
    owners, local = _sample_owners(op, np.vstack((points[0, 0], points[:, 1], [5, 5, 5])))
    np.testing.assert_array_equal(owners, [0, 0, 1, 2, -1])
    np.testing.assert_allclose(local[:-1], bary[[0, 1, 1, 1]], atol=1e-12)


def test_first_owner_across_batches():
    # Many overlapping search spheres force multiple batches of candidate pairs.
    vertices = np.vstack((np.zeros(3), np.eye(3)))
    xyz = np.tile(vertices, (2050, 1, 1))
    xyz[-1] += 2
    op = SimpleNamespace(physical_count=len(xyz), xyz=xyz, inverse=np.tile(np.eye(3), (len(xyz), 1, 1)))
    points = np.full((45, 3), 0.25)
    points[-1] += 2
    owners, local = _sample_owners(op, points)
    np.testing.assert_array_equal(owners[:-1], 0)
    assert owners[-1] == len(xyz) - 1
    np.testing.assert_allclose(local, 0.25)
