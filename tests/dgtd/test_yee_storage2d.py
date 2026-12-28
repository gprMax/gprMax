"""The matched planar stencil uses only live samples and counts each dual area once."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import c

from gprMax.dgtd.matching import MatchingProfile
from gprMax.dgtd.matching2d import matching_candidates
from gprMax.dgtd.yee_storage import Storage
from gprMax.dgtd.yee_storage2d import YeeStorage2D, trace_transform
from gprMax.mode2d import mode2d_geometry


@pytest.mark.unit
@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("er,se", [(1, 0.0), (4, 0.0), (4, 0.005), (4, 0.01)])
def test_material_profiles_preserve_column_totals(family, er, se):
    spec = SimpleNamespace(
        interface_matching="auto",
        time_integrator="lts-verlet",
        order=2,
        mode=mode2d_geometry(f"2D {family}x"),
    )
    medium = SimpleNamespace(er=er, se=se, mr=1, sm=0)
    profiles, _ = matching_candidates(spec, (0.005, 0.005), 0.005 / (c * np.sqrt(2)), medium)
    assert [profile.name for profile in profiles] == ["broadband", "compact", "none"]
    for profile in profiles[:2]:
        n = profile.halo
        np.testing.assert_allclose(
            profile.rows.sum(axis=0), [n - 0.5, n, n - 0.5, n], rtol=0, atol=2e-7
        )
        assert np.min(profile.rows) > 0 and not profile.rows.flags.writeable
        assert abs(profile.weight) <= 0.05
        if family == "TM":
            np.testing.assert_array_equal(profile.rows[:, 3], np.ones(n))
        else:
            np.testing.assert_array_equal(profile.rows[:, 2], np.r_[0.5, np.ones(n - 1)])


@pytest.mark.unit
@pytest.mark.parametrize(
    "changes",
    [dict(er=3), dict(se=0.0101), dict(sm=1), dict(mr=1.1), dict(poles=1)],
)
def test_material_outside_calibration_requires_geometric_coupling(changes):
    spec = SimpleNamespace(interface_matching="auto", time_integrator="verlet", order=2)
    medium = SimpleNamespace(**(dict(er=4, se=0.01, mr=1, sm=0) | changes))
    args = spec, (0.005, 0.005), 0.005 / (c * np.sqrt(2)), medium
    profiles, _ = matching_candidates(*args)
    assert [p.name for p in profiles] == ["none"]
    spec.interface_matching = "compact"
    with pytest.raises(ValueError, match="requires"):
        matching_candidates(*args)


def _fixture(family, axis, count):
    mode = mode2d_geometry(f"2D {family}{axis}")
    w = mode.invariant_axis
    shape = tuple(np.roll([19, 17, 2], w + 1))
    grid = SimpleNamespace(dgtd=SimpleNamespace(mode=mode), Ex=np.empty(shape), Hx=np.empty(shape))
    # Distinct, positive coefficients expose a swap of any C, M, R or B column.
    rows = 1 + np.arange(1, 4 * count + 1).reshape(count, 4) / 100
    rows[0, ::2] /= 2
    link = SimpleNamespace(
        lo=np.roll([5, 5, 0], w + 1),
        hi=np.roll([12, 10, 1], w + 1),
        active_axes=((w + 1) % 3, (w + 2) % 3),
        tm=family == "TM",
        matching=MatchingProfile("test", rows),
    )
    return grid, link


@pytest.mark.unit
@pytest.mark.parametrize("axis", list("xyz"))
@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("count", [3, 4])
def test_planar_storage_is_invariant_section(family, axis, count):
    """Compare against a transverse slice far from both ends of an extruded box."""
    grid, link = _fixture(family, axis, count)
    plane = YeeStorage2D(link, grid)
    mode = grid.dgtd.mode
    w = mode.invariant_axis
    shape = list(grid.Ex.shape)
    lo, hi = link.lo.copy(), link.hi.copy()
    shape[w], lo[w], hi[w] = 19, 5, 13
    for magnetic, part, required in (
        (False, plane.e, plane.required_e),
        (True, plane.h, plane.required_h),
    ):
        full = Storage(lo, hi, tuple(shape), magnetic, plane.rows)
        component, *xyz = np.unravel_index(full.ids, (3, *shape))
        active = link.active_axes if magnetic == link.tm else (w,)
        selected = (xyz[w] == 9) & np.isin(component, active)
        coords = np.stack(xyz)[:, selected]
        coords[w] = mode.live_index
        ids = np.ravel_multi_index((component[selected], *coords), (3, *grid.Ex.shape))
        np.testing.assert_array_equal(part.ids, ids)
        np.testing.assert_allclose(part.fraction, full.fraction[selected])
        np.testing.assert_allclose(part.mass, full.mass[selected])

        # The outermost stencil reaches beyond the last corrected row.
        c, *xyz = np.unravel_index(required, (3, *grid.Ex.shape))
        assert np.all(np.isin(c, active))
        assert np.all(xyz[w] == mode.live_index)
        assert np.isin(part.ids, required).all()
        if not magnetic:
            for a in link.active_axes:
                assert xyz[a].min() == link.lo[a] - count
                assert xyz[a].max() == link.hi[a] + count


@pytest.mark.unit
@pytest.mark.parametrize("family", ["TM", "TE"])
def test_reciprocal_trace_does_not_mix_sides_or_corners(family):
    grid, link = _fixture(family, "y", 4)
    storage = YeeStorage2D(link, grid)
    shared = storage.e.ids[storage.e.fraction < 1]
    ids = np.random.default_rng(546).permutation(shared)
    edges = np.stack(np.unravel_index(ids, (3, *grid.Ex.shape)), axis=1)
    matrix = trace_transform(link, edges, 0.1).toarray()
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(matrix.sum(axis=1), 1)
    assert np.linalg.eigvalsh(matrix).max() <= 1.4
    assert np.count_nonzero(matrix - np.eye(len(ids))) > 0
    u, v = link.active_axes
    for i, (c, *cell) in enumerate(edges):
        corner = link.tm and all(cell[d] in (link.lo[d], link.hi[d]) for d in (u, v))
        if corner:
            assert np.count_nonzero(matrix[i]) == 1
        for j in np.flatnonzero(matrix[i] < 0):
            assert c == edges[j, 0]
            assert np.abs(cell - edges[j, 1:]).sum() == 1
            assert matrix[i, j] == -0.1
