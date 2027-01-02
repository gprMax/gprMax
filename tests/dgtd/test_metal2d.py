"""Lossless planar column packing and GPU sparse products at index boundaries."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from gprMax.dgtd.metal import Metal, _planar_slices
from tests.dgtd.test_standalone2d import _pair


def _matrix(columns, *, unsorted=False):
    # Include empty rows, partial SIMD groups and every possible tail length.
    rng = np.random.default_rng(17)
    lengths = np.arange(1031) % 37
    indptr = np.r_[0, np.cumsum(lengths)]
    indices = rng.integers(0, columns, size=indptr[-1])
    indices[-4:] = [0, 65535, min(65536, columns - 1), columns - 1]
    data = rng.standard_normal(len(indices)).astype(np.float32)
    matrix = csr_matrix((data, indices, indptr), shape=(len(lengths), columns))
    if not unsorted:
        matrix.sort_indices()
    return matrix


@pytest.mark.parametrize("columns", [65536, 65537, 131072])
def test_planar_column_round_trip(columns):
    matrix = _matrix(columns)
    rows, packed, values = _planar_slices(matrix)
    low = packed.view(np.uint16)
    for row, begin, end, split in rows:
        slots = np.arange(begin, end, 32)
        decoded = low[slots].astype(np.int32) + 65536 * (slots >= split)
        entries = slice(*matrix.indptr[row : row + 2])
        np.testing.assert_array_equal(decoded, matrix.indices[entries])
        np.testing.assert_array_equal(values[slots], matrix.data[entries])


@pytest.mark.parametrize("columns,unsorted", [(131073, False), (131072, True)])
def test_planar_column_fallback(columns, unsorted):
    assert _planar_slices(_matrix(columns, unsorted=unsorted)) is None


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize(
    "columns,unsorted,compact",
    [(65536, False, True), (131072, False, True), (131073, False, False), (131072, True, False)],
)
def test_planar_metal_product(metal_dgtd_device, columns, unsorted, compact):
    matrix = _matrix(columns, unsorted=unsorted)
    backend = Metal.standalone(_pair("TM", "ab3"), metal_dgtd_device)
    x = np.random.default_rng(43).standard_normal(columns).astype(np.float32)
    y = backend.zeros(matrix.shape[0])
    backend.planar_matrix(matrix, backend.buffer(x), y)()
    assert ("planar_sliced" in backend.pipelines) == compact
    np.testing.assert_allclose(y.get(), matrix @ x.astype(float), rtol=2e-6, atol=2e-6)


@pytest.mark.gpu
def test_planar_shear_midpoint_and_read_write_guard(metal_dgtd_device):
    """A damped row can have zero curl. Neither row may read another writer."""
    backend = Metal.standalone(_pair("TM", "verlet"), metal_dgtd_device)
    initial = np.array([3.0, 5.0, -2.0, 7.0])
    state = backend.buffer(initial)
    matrix = csr_matrix(([0.5, -1.0], ([1, 1], [0, 2])), shape=(4, 4))
    materials = [(np.array([1, 3]), 0, np.array([1, -2, 0.8]))]
    shear = backend.planar_shear(matrix, state, 0.25, materials)
    assert shear is not None
    shear(0.0)
    expected = initial.copy()
    expected[1::2] += 0.25 * 0.8 * ((matrix @ initial)[1::2] - 2 * initial[1::2])
    np.testing.assert_allclose(state.get(), expected, rtol=1e-6)
    # Material-only row 3 is also a writer, even though its CSR row is empty.
    matrix.indices[1] = 3
    assert backend.planar_shear(matrix, state, 0.25, materials) is None
    assert backend.planar_shear(matrix, state, 0.25, [(np.array([1]), 1, None)]) is None


@pytest.mark.gpu
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("profiled", [False, True])
def test_planar_incident_loads(metal_dgtd_device, coupled, profiled):
    """Check offsets, shared contour corners and gates on a subset of the rows."""
    from gprMax.dgtd.ports2d import LinePort, Ports2D
    from gprMax.dgtd.waves2d import PlaneWave2D, Waves2D

    op = _pair("TE", "verlet" if coupled else "lts-ab3")
    op.inverse_mass[:] = [[2, 3, 4], [5, 7, 11]]
    backend = Metal.standalone(op, metal_dgtd_device)
    rng = np.random.default_rng(19)
    wave = PlaneWave2D.__new__(PlaneWave2D)
    wave.profile = None
    wave.field = np.array([0.2, -0.8, 0.5])
    wave.dt, wave.start, wave.stop = 1.0, 0.5, 4.25
    wave.table = rng.standard_normal(8)
    wave.lifts = [
        (np.array(dofs), csr_matrix(rng.normal(size=(4, 6))), np.array([[0.25, 0.75]]))
        for dofs in ([0, 3, 8, 10], [3, 8, 20, 29])
    ]
    if profiled:
        from gprMax.dgtd.incident_profile import IncidentProfile

        profile = wave.profile = IncidentProfile.__new__(IncidentProfile)
        profile.dt = wave.dt
        profile.arrival = np.array([0.75, 1.25])
        profile.rows = np.arange(2)
        profile.trace = rng.normal(size=(6, 2, 2))
        wave.components = np.array([0, 0, 1])
        wave.lifts = [(rows, matrix, np.array([[0, 1]])) for rows, matrix, _ in wave.lifts]
    waves = Waves2D.__new__(Waves2D)
    waves.waves = [wave]
    port = LinePort.__new__(LinePort)
    port.dt = 1.0
    port.dofs = np.array([0, 3, 8, 18, 20, 31])
    port.drive_signals = rng.normal(size=(3, 6))
    port.drive_basis = rng.normal(size=(3, len(port.dofs)))
    ports = Ports2D.__new__(Ports2D)
    ports.modal = [port]
    ids = np.array([0, 3, 10, 18, 20, 29, 31])
    active = np.isin(np.arange(op.size), ids)
    options = dict(active=active, step=0.5) if coupled else dict(ids=ids)
    rhs = backend.zeros(op.size if coupled else len(ids))
    inject = backend.planar_sources(op, rhs, (ports, waves), **options)
    # Bind again for the same source on a different RHS. Both bindings
    # share the physical samples, but they write only their own rows.
    backend.planar_sources(op, backend.zeros(rhs.size), (ports, waves), **options)
    assert len(backend.incident_tables) == len(backend.modal_tables) == 1
    for time in (0.625, 0.75, 1.125, 2.5, 4.875, 5.75, 6.5):
        fields = np.zeros((op.k, op.n, 3))
        ports.add(fields, time)
        if coupled:
            waves.add_interval(fields, time, 0.5)
        else:
            waves.add(fields, time)
        expected = (fields * op.inverse_mass[:, None, :]).ravel()
        expected = expected * active if coupled else expected[ids]
        rhs.set(np.ones(rhs.size))
        inject(time)
        np.testing.assert_allclose(rhs.get(), 1 + expected, rtol=2e-6, atol=3e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["TM", "TE"])
def test_planar_energy(metal_dgtd_device, family):
    """Include a partial SIMD group and distinct physical masses and weights."""
    op = _pair(family, "rk4", p=4)
    op.inverse_mass[:] = [[2, 3, 4], [5, 7, 11]]
    op.mass[1] *= 1.75
    backend = Metal.standalone(op, metal_dgtd_device)
    energy = backend.bind_energy(np.arange(op.k), op.mass, 0.5 / op.inverse_mass)
    fields = np.random.default_rng(79).normal(size=(op.k, op.n, 3))
    state = backend.buffer(np.r_[fields.ravel(), np.full(32, np.nan)])
    np.testing.assert_allclose(energy(state), op.energy(fields), rtol=1e-6)
