"""Numerical parity of native-degree GPU tetrahedra and common-space DG."""

from itertools import permutations

import numpy as np
import pytest

from gprMax.dgtd.backends import CUDAKernels, OpenMP
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_maxwell import CompactMaxwell, _face_tables
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.reference import ReferenceTet
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.materials import Material
from testing.dgtd.hp_refinement.volume.run import cube


def _volume(maximum):
    # The Cartesian mesh has sorted tetrahedra. Randomize each tetrahedron's
    # vertex order independently to exercise all six triangle permutations.
    domain = cube(3, maximum)
    rng = np.random.default_rng(246)
    orders = rng.integers(1, maximum + 1, domain.k)
    tri = np.array(
        [np.delete(domain.tets[k], f) for k, f in np.argwhere(domain.plus[:, :, 0] == -1)]
    )
    mesh = dict(
        vertices=domain.vertices,
        tet=rng.permuted(domain.tets, axis=1),
        tet_names=np.array(["air"]),
        tet_group=np.zeros(domain.k, int),
        tri=tri,
        tri_names=np.array(["pec"]),
        tri_group=np.zeros(len(tri), int),
    )
    op = DGOperator(mesh, domain.spec, [Material(0, "air")], {}, 1.0, 1.0)
    op.spec.hp_refinement = _DegreePolicy(orders=orders)
    configure(op, [])
    op.medium[:, :4] = rng.uniform(0.2, 1.1, (op.k, 4))
    op.medium[:, 4] = np.sqrt(op.medium[:, 0] / op.medium[:, 1])
    op.plus[(op.plus[:, :, 0] == -1) & (op.faces[:, :, 2] < -0.9)] = -2
    op.wall[op.faces[:, :, 1] > 0.99, 0] = 1
    op.wall_coeff = np.array([0.0, 0.74])
    return op


def test_oriented_donor_tables():
    op = _volume(6)
    refs = {p: ReferenceTet(p) for p in range(1, 7)}
    links, indices, table = _face_tables(op, refs)
    pairs = set()
    orientations = set()
    for k, f in zip(*np.where(op.plus[:, :, 0] >= 0)):
        donor, offset, start, transfer = links[k, f]
        assert offset == op.hp.offsets[donor]
        p, q = op.hp.orders[[k, donor]]
        pairs.add((p, q))
        left = refs[p]
        right = refs[q]
        count = indices[start]
        assert count == right.triangle.count
        ids = indices[start + 1 : start + 1 + count]
        # Every donor node is on this physical face, in receiver orientation.
        vertices = right.triangle.powers.argmax(axis=0)
        orientations.add(tuple(right.powers[ids[vertices]].argmax(axis=1)))
        xyz = right.nodes[ids] @ op.xyz[donor]
        expected = right.triangle.nodes @ np.delete(op.xyz[k], f, axis=0)
        np.testing.assert_allclose(xyz, expected, atol=2e-15)
        if transfer < 0:
            assert p == q
        else:
            end = transfer + count * left.triangle.count
            matrix = table[transfer:end].reshape(count, -1).T
            np.testing.assert_allclose(
                matrix @ xyz, left.nodes[left.faces[f]] @ op.xyz[k], atol=1e-13
            )
    assert orientations == set(permutations(range(4), 3))
    assert pairs.issuperset(permutations(range(1, 7), 2))


@pytest.mark.parametrize("maximum,centered", [(2, False), (6, False), (6, True)])
def test_openmp_compact_maxwell(maximum, centered):
    op = _volume(maximum)
    hp = op.hp
    if centered:
        op.wall[:, :, 0] = -1
    rng = np.random.default_rng(87)
    state = rng.normal(size=(hp.offsets[-1], 6))
    rhs = np.empty(op.size)
    backend = OpenMP(2)
    backend.maxwell(
        op, (hp.prolongation @ state).ravel(), np.zeros(1), np.zeros(24 * op.k * op.nf), rhs
    )()
    reference = hp.restriction @ rhs.reshape(-1, 6)
    compact = CompactMaxwell(backend, op)
    rate = np.zeros_like(state)
    cells = rng.permutation(op.k).astype(np.int32)[: op.k // 3]
    compact.bind(state.ravel(), None, rate.ravel(), elements=cells)()
    active = np.repeat(np.isin(np.arange(op.k), cells), np.diff(hp.offsets))
    np.testing.assert_array_equal(rate[~active], 0)
    np.testing.assert_allclose(rate[active], reference[active], atol=5e-10, rtol=1e-11)
    compact.bind(state.ravel(), None, rate.ravel())()
    assert np.linalg.norm(rate - reference) < 2e-12 * np.linalg.norm(reference)


@pytest.mark.gpu
@pytest.mark.parametrize("maximum,centered", [(2, False), (6, False), (6, True)])
def test_compact_maxwell(maximum, centered, gpu_device, monkeypatch):
    from types import SimpleNamespace

    from pycuda import driver, gpuarray

    import gprMax.config as config

    op = _volume(maximum)
    hp = op.hp
    if centered:
        op.wall[:, :, 0] = -1
    rng = np.random.default_rng(87)
    state = rng.normal(size=(hp.offsets[-1], 6))
    rhs = np.empty(op.size)
    OpenMP(1).maxwell(
        op, (hp.prolongation @ state).ravel(), np.zeros(1), np.zeros(24 * op.k * op.nf), rhs
    )()
    reference = hp.restriction @ rhs.reshape(-1, 6)
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        backend = CUDAKernels(gpuarray)
        compact = CompactMaxwell(backend, op)
        u, rate = backend.buffer(state), backend.zeros(state.size)
        for invalid in ([-1], [op.k], [0.5], [2**32]):
            with pytest.raises(ValueError, match="cell indices"):
                compact.bind(u, None, rate, elements=invalid)
        cells = rng.permutation(op.k).astype(np.int32)[: op.k // 3]
        partial = compact.bind(u, None, rate, elements=cells)
        partial()
        active = np.repeat(np.isin(np.arange(op.k), cells), np.diff(hp.offsets))
        actual = rate.get().reshape(-1, 6)
        np.testing.assert_array_equal(actual[~active], 0)
        np.testing.assert_allclose(actual[active], reference[active], atol=5e-10, rtol=1e-11)
        advance = compact.bind(u, None, rate)
        advance(5)
        np.testing.assert_array_equal(rate.get(), actual.ravel())
        advance(6)
        actual = rate.get().reshape(-1, 6)
        assert np.linalg.norm(actual - reference) < 2e-12 * np.linalg.norm(reference)
        np.testing.assert_allclose(actual, reference, atol=5e-10, rtol=1e-11)
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
@pytest.mark.parametrize("centered", [True, False])
def test_metal_oriented_compact_maxwell(centered, metal_dgtd_device):
    """P1–P6 pairs cover every donor orientation, including a wall and PMC."""
    from gprMax.dgtd.metal import Metal

    op = _volume(6)
    hp = op.hp
    if centered:
        op.wall[:, :, 0] = -1
    rng = np.random.default_rng(87)
    state = rng.normal(size=(hp.offsets[-1], 6))
    rhs = np.empty(op.size)
    OpenMP(1).maxwell(
        op, (hp.prolongation @ state).ravel(), np.zeros(1), np.zeros(24 * op.k * op.nf), rhs
    )()
    reference = hp.restriction @ rhs.reshape(-1, 6)
    backend = Metal.standalone(op, metal_dgtd_device)
    compact = CompactMaxwell(backend, op)
    u, rate = backend.buffer(state), backend.zeros(state.size)
    cells = rng.permutation(op.k).astype(np.int32)[: op.k // 3]
    compact.bind(u, None, rate, elements=cells)()
    active = np.repeat(np.isin(np.arange(op.k), cells), np.diff(hp.offsets))
    partial = rate.get().reshape(-1, 6).copy()
    np.testing.assert_array_equal(partial[~active], 0)
    advance = compact.bind(u, None, rate)
    advance(5)
    np.testing.assert_array_equal(rate.get(), partial.ravel())
    advance(6)
    actual = rate.get().reshape(-1, 6)
    np.testing.assert_array_equal(partial[active], actual[active])
    for order in range(1, 7):
        rows = np.repeat(hp.orders == order, np.diff(hp.offsets))
        error = np.linalg.norm((actual - reference)[rows])
        assert error < 2e-6 * np.linalg.norm(reference[rows])
