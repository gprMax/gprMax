"""Bound the slow vacuum curl for any convex blend of the matching masses."""

import itertools

import numpy as np
import pytest

from gprMax.dgtd.matching import BROADBAND, EDGE, PERIMETER, SPATIAL


def prism(rows=None):
    """Return local electric and magnetic masses and integrated face incidence.

    Axis 0 points away from the interface. The terminal plane at x=depth
    carries half of the ordinary tangential electric and normal magnetic
    masses. Shared transverse edges/faces also get their geometric fractions.
    The same fractions multiply face circulations, so assembly restores the
    unweighted Yee circulation on a whole magnetic face.
    """
    matched = rows is not None
    depth = len(rows) if matched else 1
    shape = np.array([depth, 1, 1])
    c, m, r, b = (np.array(rows) if matched else np.ones((1, 4))).T
    electric, magnetic = {}, {}
    for axis in range(3):
        unit = np.eye(3, dtype=int)[axis]
        for x, y, z in itertools.product(*map(range, shape + 1 - unit)):
            if matched and axis != 0 and x == 0:
                continue
            if axis == 0:
                mass = 0.25 / b[x]
            else:
                mass = 0.25 if x in (0, depth) else 0.5 * c[x]
            electric[axis, x, y, z] = mass
        for x, y, z in itertools.product(*map(range, shape + unit)):
            if matched and axis == 0 and x == 0:
                continue  # Its circulation consists entirely of fast E.
            if axis == 0:
                mass, share = (0.5, 0.5) if x in (0, depth) else (1 / r[x], 1.0)
            else:
                mass, share = 0.5 * m[x], 0.5
            magnetic[axis, x, y, z] = (mass, share)

    k = np.zeros((len(magnetic), len(electric)))
    index = {key: i for i, key in enumerate(electric)}
    for i, ((axis, *p), (_, share)) in enumerate(magnetic.items()):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        for direction, component, sign in ((a, b, 1), (b, a, -1)):
            for offset, orientation in ((0, -1), (1, 1)):
                q = p.copy()
                q[direction] += offset
                j = index.get((component, *q))
                if j is not None:
                    k[i, j] = sign * orientation * share
    return np.array(list(electric.values())), np.array(list(magnetic.values()))[:, 0], k


def _squared_rate(e, h, k):
    return np.linalg.svd(k / np.sqrt(h[:, None] * e), compute_uv=False)[0] ** 2


@pytest.mark.unit
def test_ordinary_cell_at_courant_limit():
    e, h, k = prism()
    assert _squared_rate(e, h, k) == pytest.approx(12)
    for face in k:
        # Once the tangential E on one face vanishes, equality cannot persist.
        keep = face == 0
        assert _squared_rate(e[keep], h, k[:, keep]) == pytest.approx(10)


@pytest.mark.unit
@pytest.mark.parametrize(
    "rows", [SPATIAL, PERIMETER, EDGE, BROADBAND], ids=["three-row", "perimeter", "edge", "interior"]
)
def test_slow_curl_prism(rows):
    e, h, k = prism(rows)
    # Assembly and mass interpolation are linear in this block. Strict
    # positivity at each endpoint excludes a local slow mode at 4/T².
    block = np.block([[np.diag(12 * e), k.T], [k, np.diag(h)]])
    assert np.linalg.eigvalsh(block)[0] > 1e-8
    assert _squared_rate(e, h, k) < 12


@pytest.mark.unit
@pytest.mark.parametrize("rows,weight", [(BROADBAND, 1.0), (EDGE, 0.5), (PERIMETER, 0.25)])
def test_coupled_line_prism(rows, weight):
    """The tile factor (1+u)(1+v)/4 interpolates these three endpoint weights."""
    from gprMax.dgtd.matching import phase_blocks

    e, h, k = prism(rows)
    me, mh = np.diag(e), np.diag(h)
    et, ht, hn, en = weight * phase_blocks()
    # Normal E edges have four incident prisms, normal H faces have one.
    # Each tangential line has two. The shared (row 0) E edges are omitted.
    for offset in range(4):
        line = offset + np.array([4, 8, 12])
        me[np.ix_(line, line)] += en / 4
    mh[:3, :3] += hn
    for offset in (0, 1, 8, 9):
        line = offset + np.array([16, 18, 20])
        me[np.ix_(line, line)] += et / 2
        line = offset + np.array([6, 8, 10])
        mh[np.ix_(line, line)] += ht / 2
    block = np.block([[12 * me, k.T], [k, mh]])
    assert np.linalg.eigvalsh(block)[0] > 1e-8
    curl = np.linalg.solve(np.linalg.cholesky(mh), k)
    scaled = np.linalg.solve(np.linalg.cholesky(me), curl.T)
    assert np.linalg.svd(scaled, compute_uv=False)[0] ** 2 < 12


@pytest.mark.unit
def test_aperture_psd_and_transverse_symmetry():
    """Adding projected PSD blocks to the edge profile preserves its slow bound."""
    from gprMax.dgtd.matching import APERTURE_PHASE, aperture_groups, phase_blocks

    blocks = phase_blocks(APERTURE_PHASE)
    np.testing.assert_allclose(blocks.sum(axis=2), 0, atol=1e-16)
    eigenvalues = np.linalg.eigvalsh(blocks)
    assert eigenvalues.min() > -1e-15 and np.all(eigenvalues[:, 1] > 0)
    for width in range(1, 130):
        for n in (width, width + 1):
            groups = aperture_groups(np.arange(n), width)
            np.testing.assert_array_equal(groups, groups.max() - groups[::-1])
            counts = np.bincount(groups)
            assert 1 <= counts.min() and counts.max() <= 17


@pytest.mark.unit
@pytest.mark.parametrize("magnetic", [False, True])
def test_aperture_plane_wave_response(magnetic):
    """Retain all of a uniform wave and the specified fraction of each slope."""
    from gprMax.dgtd.matching import aperture_modes

    x, y = np.indices((10, 8)).reshape(2, -1)
    weights = (1 + np.minimum(x, 9 - x)) * (1 + np.minimum(y, 7 - y)) / 20
    _, p = aperture_modes(x, y, (10, 8), weights, along_x=True, magnetic=magnetic)
    np.testing.assert_allclose(p @ p.sum(axis=0), weights, atol=1e-15)
    for coord, eta in zip((x, y), (0.18, 0.55) if magnetic else (0.55, 0.18)):
        def fraction(q):
            return np.linalg.norm(p.T @ np.exp(1j * q * coord)) ** 2 / weights.sum()

        variance = np.average((coord - np.average(coord, weights=weights)) ** 2, weights=weights)
        q = 1e-4
        np.testing.assert_allclose((1 - fraction(q)) / q**2, (1 - eta) * variance, rtol=2e-6)
        assert all(0 <= fraction(k) <= 1 for k in np.linspace(0.05, np.pi, 30))


@pytest.mark.unit
@pytest.mark.parametrize("magnetic", [False, True])
@pytest.mark.parametrize("widths", [(1, 2, 1), (4, 1, 7), (17, 9, 6), (23, 26, 18)])
def test_aperture_mass_times_woodbury_inverse(magnetic, widths):
    """Test asymmetric edge weights, degenerate modes and multiple patches."""
    from gprMax.dgtd.yee_storage import Storage

    lo = np.full(3, 5)
    hi = lo + widths
    s = Storage(lo, hi, tuple(hi + 5), magnetic, BROADBAND, PERIMETER, EDGE, coherent=True)
    ids = s.lines.ravel()
    d = s.mass[s.indices(ids)].reshape(-1, 3)
    assert np.unique(ids).size == ids.size
    assert np.all(s.fraction[s.indices(ids)] == 1)
    assert np.isfinite(s.projection).all()
    for j in (1, 2):
        sums = np.bincount(s.groups, weights=s.projection[:, j])
        np.testing.assert_allclose(sums, 0, atol=3e-13)
    gather, scatter = s._aperture_inverse(d[:, :, None])
    rhs = np.random.default_rng(2654).normal(size=d.shape)
    solution = rhs / d + (scatter @ (gather @ rhs.ravel())).reshape(d.shape)
    modal = np.zeros_like(s.additions)
    np.add.at(modal, s.groups, s.projection[:, :, None] * solution[:, None, :])
    correction = np.einsum("nm,nmi->ni", s.projection, (modal @ s.additions)[s.groups])
    np.testing.assert_allclose(solution * d + correction, rhs, atol=1e-13, rtol=1e-13)
