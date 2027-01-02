"""Mapped field sampling, flux injection, observation, damping and energy."""

from itertools import combinations, permutations, product
from types import SimpleNamespace

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.convergence import ConvergenceMonitor
from gprMax.dgtd.field_monitors import FieldLocator
from gprMax.dgtd.geometry import (
    face_geometry,
    geometry_basis,
    mass_matrices,
    quadrature,
    reference_points,
)
from gprMax.dgtd.flux_ntff import FacePairs
from gprMax.dgtd.native_pml import CUBIC_DAMPING, NativePML
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.plane_wave import PlaneWave, interface_faces
from gprMax.materials import Material


def _box(q, *, source=False, bowed_wall=False, tagged_caps=False):
    """Bend a shared edge of a unit cube on a selected interior or boundary face."""
    ref = geometry_basis(q)
    cells = (3, 3, 3) if source else (1, 1, 2)
    lattice = q * np.array(cells)
    vertices = np.indices(lattice + 1).reshape(3, -1).T / lattice
    paths = np.array(
        [
            np.vstack((np.zeros(3, int), np.cumsum(np.eye(3, dtype=int)[list(axes)], axis=0)))
            for axes in permutations(range(3))
        ]
    )
    coords = np.concatenate([corner + paths for corner in product(*map(range, cells))])
    geometry = np.ravel_multi_index((ref.powers @ coords).transpose(2, 0, 1), lattice + 1)
    tet = geometry[:, ref.nodes.argmax(0)]
    faces = np.concatenate([np.sort(tet[:, f], axis=1) for f in combinations(range(4), 3)])
    tri, counts = np.unique(faces, axis=0, return_counts=True)
    tri = tri[counts == 1]
    tri_nodes = np.rint(ref.triangle.nodes @ vertices[tri] * lattice).astype(int)
    tri_geometry = np.ravel_multi_index(tri_nodes.transpose(2, 0, 1), lattice + 1)
    if bowed_wall:
        # The two bottom triangles keep all their corners in the z=0 plane.
        vertices[np.ravel_multi_index((1, 1, 0), lattice + 1), 2] += 0.03
    elif source:
        # Slide a TF/SF node tangentially so its normal is fixed but its
        # surface Jacobian and both incident lifts are nonuniform.
        vertices[np.ravel_multi_index((q, q + 1, q + 1), lattice + 1)] += [0, -0.01, 0.016]
    else:
        vertices[np.ravel_multi_index((1, 1, 1), lattice + 1)] += [0.02, -0.018, 0.035]
    mesh = dict(
        vertices=vertices,
        tet=tet,
        tri=tri,
        tet_group=np.zeros(len(tet), int),
        tet_names=np.array(["air"]),
        tri_group=np.zeros(len(tri), int),
        tri_names=np.array(["pec"]),
    )
    mesh[f"tet{ref.count}"] = geometry
    mesh[f"tri{ref.triangle.count}"] = tri_geometry
    if tagged_caps:
        mesh["termination_faces"] = tri
    spec = SimpleNamespace(order=q, courant=0.5, materials={}, boundaries={})
    return DGOperator(mesh, spec, [Material(0, "air")], {}, 1.0, 1.0)


def _monitor(op, backend):
    return ConvergenceMonitor(
        g.Convergence(frequencies=(1.0,), interval=0.1),
        op,
        backend,
        SimpleNamespace(modal=[], lumped=[], networks=[]),
        [],
        SimpleNamespace(monitors={}),
        SimpleNamespace(projection=object(), snapshots={}),
        0.1,
        10,
    )


@pytest.mark.parametrize("q", [2, 3])
def test_bowed_wall_at_box_extreme_is_not_a_flat_cap(q):
    op = _box(q, bowed_wall=True)
    assert len(op.scatterer_vertices) == 2 * geometry_basis(q).triangle.count
    assert op.scatterer_vertices[:, 2].max() >= 0.03
    assert not len(_box(q, bowed_wall=True, tagged_caps=True).scatterer_vertices)


def test_distorted_cubic_inverse_backtracks_per_point():
    # This monotone map has its smallest derivative at r=0.3. For x=0.3
    # the affine seed lands there and the full first Newton step exceeds 800.
    ref = geometry_basis(3)
    xyz = ref.nodes[:, 1:].copy()
    r = xyz[:, 0].copy()
    xyz[:, 0] = ((r - 0.3) ** 3 + 0.027 + 1e-4 * r) / 0.3701
    op = SimpleNamespace(
        geometry_order=3,
        geometry_nodes=xyz[None],
        xyz=np.array([np.eye(4)[:, 1:]]),
        inverse=np.eye(3)[None],
        curved=SimpleNamespace(lookup=np.array([0])),
    )
    probes = np.array([[0.3, 0.05, 0.05], [0.02, 0.4, 0.1], [0.0, 0.0, 0.0]])
    bary = reference_points(op, np.zeros(len(probes), int), probes)
    assert (bary >= -1e-12).all()
    np.testing.assert_allclose(ref.basis(bary) @ xyz, probes, rtol=0, atol=3e-13)


@pytest.mark.parametrize("q", [2, 3])
def test_mapped_probes_and_energy(q):
    op = _box(q)
    assert len(op.curved.ids) == 6 < op.k
    points = np.random.default_rng(37).uniform(size=(80, 3))
    cells, values = FieldLocator(op).locate(points)
    assert np.all(cells >= 0)
    np.testing.assert_allclose(
        np.einsum("qi,qic->qc", values, op.geometry_nodes[cells]), points, atol=4e-13
    )
    # A linear physical field is exactly representable on this isoparametric mesh.
    field = np.zeros((op.k, op.n, 6))
    field[:, :, 2] = op.geometry_nodes[:, :, 2]
    assert _monitor(op, OpenMP(1)).energy(field) == pytest.approx(1 / 6, abs=1e-13)


@pytest.mark.parametrize("q", [2, 3])
def test_mapped_ntff_integrates_cartesian_fields(q):
    op = _box(q, source=True)
    lo, hi = (1 / 3,) * 3, (2 / 3,) * 3
    surface = g.NTFFSurface(p1=lo, p2=hi, id="box")
    pairs = FacePairs(op, surface)
    xyz, normals, area = pairs.xyz, pairs.normals, pairs.area
    nodes = op.geometry_nodes.reshape(-1, 3)[pairs.nodes[pairs.rows, 0]]
    projected = np.einsum("qn,qnc->qc", pairs.basis, nodes)
    np.testing.assert_allclose(projected, xyz, atol=5e-13, rtol=0)
    np.testing.assert_allclose(
        (area[:, None] * normals * projected).sum(axis=0),
        np.prod(np.subtract(hi, lo)),
        rtol=2e-12,
    )
    assert np.any(op.curved.lookup[pairs.inside] >= 0)


@pytest.mark.parametrize("q", [2, 3])
def test_projected_pml_has_correct_integral_and_dissipative_mass(q):
    op = _box(q)
    layer = NativePML(op, (0, 0, 0.5, 0, 0, 0))
    offsets, damping = layer._operators()
    assert len(damping) == 6 and np.all(offsets[:, 2] >= 0)
    physical = mass_matrices(op, layer.elements) @ damping
    np.testing.assert_allclose(physical, physical.transpose(0, 2, 1), atol=2e-14)
    assert np.linalg.eigvalsh(physical).min() > 0
    assert physical.sum() == pytest.approx(CUBIC_DAMPING / 4, rel=2e-12)


@pytest.mark.parametrize("q", [2, 3])
def test_incident_lift_on_plane_with_nonuniform_geometry(q):
    op = _box(q, source=True)
    obj = g.DiscretePlaneWaveVector(
        p1=(1 / 3,) * 3,
        p2=(2 / 3,) * 3,
        psi=90,
        waveform_id="ramp",
        m_vec=(1, -2, 3),
        material_id="air",
    )
    rhs = np.zeros(op.size)
    waveforms = {"ramp": SimpleNamespace(calculate_value=lambda t, dt: 0.3 + 2 * t)}
    wave = PlaneWave(obj, op, OpenMP(1), rhs, waveforms, 0.001, 3.0, ())
    wave.stage(2.0)
    cells, faces, sign = interface_faces(op, obj)
    assert np.any(op.curved.lookup[cells] >= 0)
    # Check the physical facet integral for every excited cell against the
    # mass-weighted source term, independently of the lift matrices.
    bary, weights = quadrature(2, 12)
    xyz, normal, jac = face_geometry(op, cells, faces, bary)
    amplitude = 0.3 + 2 * (2 - (xyz - wave.origin) @ wave.direction)
    e = wave.electric
    h = np.cross(wave.direction, e)
    flux = 0.5 * (e - (normal @ e)[..., None] * normal + np.cross(normal, h))
    terms = np.concatenate((flux, -np.cross(normal, flux)), axis=2)
    expected = np.zeros((op.k, 6))
    np.add.at(
        expected, cells, sign[:, None] * np.einsum("kq,kqc->kc", weights * jac * amplitude, terms)
    )
    actual = mass_matrices(op, np.arange(op.k)) @ rhs.reshape(op.k, op.n, 6)
    np.testing.assert_allclose(actual.sum(axis=1), expected, atol=3e-13, rtol=0)


@pytest.mark.gpu
def test_cuda_mapped_convergence_and_pml(gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA

    op = _box(3)
    state, rhs = np.random.default_rng(98).normal(size=(2, op.size))
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    ctx = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(1), dgtd_geometry=SimpleNamespace(op=op)
        )
        cpu = OpenMP(1)
        cuda = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        expected = _monitor(op, cpu).energy(state.reshape(op.k, op.n, 6))
        actual = _monitor(op, cuda).energy(cuda.buffer(state))
        assert actual == pytest.approx(expected, rel=2e-13)
        rates = []
        for backend in (cpu, cuda):
            out = backend.buffer(rhs.copy())
            layer = NativePML(op, (0, 0, 0.5, 0, 0, 0))
            step = layer.bind(backend, backend.buffer(state.copy()), out)
            for _ in range(3):
                step(0.0, 1.0, 1e-4)
            rates.append(out.get() if backend is cuda else out)
        np.testing.assert_allclose(*rates, atol=2e-12, rtol=2e-13)
    finally:
        ctx.pop()
        ctx.detach()
