"""Mapped volume and surface identities, dissipative walls and GPU time tiers."""

from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.dgtd.backends import CUDA, OpenMP
from gprMax.dgtd.geometry import (
    face_geometry,
    geometry_basis,
    map_points,
    mass_matrices,
    reference_points,
)
from gprMax.dgtd.lts import ABStepper, ab_step_limits, verlet_strides
from gprMax.dgtd.mapped import _lifts, _ordered_faces
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.rk4 import RK_A, RK_B, RK_C
from gprMax.dgtd.verlet_walls import bind_walls
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from gprMax.materials import Material


def _mesh(p, q, wall="pec", centered=False, host=None, copies=1):
    # A material jump across a curved common face. The third cell is
    # affine, exercising mixed launches and a flat face of a curved cell.
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [0, -1, 0]], float)
    tets = np.array([[0, 1, 2, 3], [2, 0, 1, 4], [0, 1, 3, 5]])
    ref = geometry_basis(q)
    nodes = ref.nodes @ xyz[tets]
    x, y, z = nodes.transpose(2, 0, 1)
    nodes[:, :, 2] += 0.24 * x * np.maximum(y, 0) * (1 + (q - 2) * (x - y))
    vertices, inv = np.unique(np.round(nodes.reshape(-1, 3), 14), axis=0, return_inverse=True)
    geom = inv.reshape(len(tets), -1)
    tet = geom[:, ref.nodes.argmax(0)]
    faces = np.concatenate([np.delete(tet, i, axis=1) for i in range(4)])
    _, idx, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    tri = faces[idx[counts == 1]]
    mesh = dict(
        vertices=vertices,
        tet=tet,
        tri=tri,
        tet_names=np.array(["air", "glass"]),
        tet_group=np.array([0, 1, 0]),
        tri_names=np.array(["wall"]),
        tri_group=np.zeros(len(tri), int),
    )
    mesh[f"tet{ref.count}"] = geom
    if copies > 1:
        mesh["vertices"] = np.vstack([vertices + [2 * n, 0, 0] for n in range(copies)])
        for key in ("tet", "tri", f"tet{ref.count}"):
            mesh[key] = np.vstack([mesh[key] + n * len(vertices) for n in range(copies)])
        for key in ("tet_group", "tri_group"):
            mesh[key] = np.tile(mesh[key], copies)
    spec = SimpleNamespace(order=p, boundaries={"wall": wall}, materials={}, courant=0.75)
    glass = Material(1, "glass")
    glass.er = 3.4
    op = DGOperator(
        mesh, spec, [host if host is not None else Material(0, "air"), glass], {}, 1.0, 1.0
    )
    if centered:
        op.wall[:, :, 0] = -1
    return op


@pytest.mark.unit
@pytest.mark.parametrize("p,q", [(1, 2), (2, 2), (3, 3), (4, 3)])
def test_physical_metric_and_mass_adjoint(p, q):
    op = _mesh(p, q, centered=True)
    c = op.curved
    np.testing.assert_array_equal(c.ids, [0, 1])
    assert np.all(c.rate_scale >= 1) and min(op.dt_limits) > 0
    b = np.array([[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])
    xyz = map_points(op, c.ids, b)
    back = reference_points(op, np.repeat(c.ids, 2), xyz.reshape(-1, 3))
    np.testing.assert_allclose(back, np.tile(b, (2, 1)), atol=1e-12)
    if p >= q:
        points = map_points(op, c.ids, op.ref.nodes)
        expected = np.broadcast_to(np.eye(3)[:, None, :], (len(c.ids), 3, op.n, 3))
        np.testing.assert_allclose(c.derivative @ points[:, None], expected, atol=5e-12)
    for i, k in enumerate(c.ids):
        signed = np.zeros((3, op.n, op.n))
        for f, ids in enumerate(op.ref.faces):
            _, normal, area = face_geometry(op, np.array([k]), np.array([f]), c.bary)
            w = normal[0] * (c.weights * area[0])[:, None]
            signed[np.ix_(np.arange(3), ids, ids)] += np.einsum(
                "qi,qj,qa->aij", c.trace, c.trace, w
            )
        stiff = c.mass[i] @ c.derivative[i]
        np.testing.assert_allclose(stiff + stiff.transpose(0, 2, 1), signed, atol=1e-13)
    assert np.isfinite(ab_step_limits(op, (), None)).all()
    assert np.all(verlet_strides(op, op.dt_limit) <= 8)
    rng = np.random.default_rng(923)
    u = rng.normal(size=(op.k, op.n, 6))
    rhs = np.empty_like(u)
    OpenMP(1).maxwell(op, u.ravel(), np.zeros(1), np.zeros(24 * op.k * op.nf), rhs.ravel())()
    mass = mass_matrices(op, np.arange(op.k))
    weight = (mass @ u) / op.bulk.inverse_mass(np.arange(op.k))[:, None]
    assert abs(np.sum(rhs * weight)) < 1e-13 * np.linalg.norm(rhs) * np.linalg.norm(weight)


@pytest.mark.unit
@pytest.mark.parametrize("p,q", [(1, 2), (2, 2), (3, 3), (4, 3)])
def test_upwind_flux_uses_common_quadrature(p, q):
    op = _mesh(p, q)
    nodes, plus, geometry = _ordered_faces(op)
    lift = _lifts(op, nodes)
    c = op.curved
    # The shared face is opposite local vertex 3 in each element. Its
    # vertex order is cyclically permuted on the glass side.
    np.testing.assert_array_equal(plus[0, 3], op.n + nodes[1, 3])
    np.testing.assert_allclose(geometry[0, 3, :, :3], -geometry[1, 3, :, :3], atol=1e-13)
    np.testing.assert_allclose(geometry[0, 3, :, 3], geometry[1, 3, :, 3], rtol=1e-13)
    for k in range(2):
        expected = np.zeros((op.n, c.nq))
        expected[nodes[k, 3]] = c.trace.T
        np.testing.assert_allclose(c.mass[k] @ lift[k, 3].T, expected, atol=2e-13)


def _trajectory(backend, op):
    dt = 0.002
    op.prepare_walls(dt, RK_C)
    state = backend.buffer(np.random.default_rng(132).normal(size=op.size))
    rhs, residual = backend.zeros(op.size), backend.zeros(op.size)
    storage = [backend.zeros(max(1, op.history_size)) for _ in range(2)]
    flux = (
        backend.zeros(24 * op.k * op.nf) if isinstance(backend, OpenMP) or op.history_size else None
    )
    drive = backend.zeros(1)
    action = backend.maxwell(op, state, drive, flux, rhs, storage)
    advance = backend.integrator(state, residual, rhs)
    plan = SimpleNamespace(dt=dt, steps=4, strides=np.tile([1, 2, 1], op.k // 3))
    steps = ABStepper(backend, op, plan, state, rhs, drive, flux, storage)

    def rk():
        for i, (a, b) in enumerate(zip(RK_A, RK_B)):
            action(i)
            advance(a, b, dt)
        if op.history_size:
            action(5)

    for _ in range(4):
        steps.half_step(rk)
    return [v.get() if hasattr(v, "gpudata") else v for v in (state, *storage)]


@pytest.mark.unit
@pytest.mark.parametrize("p", [1, 2])
def test_mixed_parallel_time_steps_match_serial(p):
    # With 32 affine cells even the P1 volume has 128 nodes, enough to
    # activate the OpenMP loops in both the RK startup and the AB steps.
    op = _mesh(p, 2, copies=32)
    assert (op.k - len(op.curved.ids)) * op.n >= 128
    reference = _trajectory(OpenMP(1), op)[0]
    for _ in range(3):
        np.testing.assert_array_equal(_trajectory(OpenMP(4), op)[0], reference)


def _wall():
    return SurfaceImpedanceModel("wall", A=[[-4.0]], B=[2.0], C=[0.8], D=0.3)


@pytest.mark.unit
@pytest.mark.parametrize("q", [2, 3])
def test_curved_wall_quadrature_and_midpoint_passivity(q):
    op = _mesh(2, q, _wall())
    fields, h, _ = _trajectory(OpenMP(1), op)
    assert np.isfinite(fields).all() and np.linalg.norm(h) > 0
    state = np.random.default_rng(63).normal(size=op.size)
    rhs = np.zeros_like(state)
    walls = bind_walls(OpenMP(1), op, state, rhs, 0.01, None, [])
    assert len(walls) == 1
    walls[0].apply()
    u = state.reshape(op.k, op.n, 6)[:, :, 3:]
    du = rhs.reshape(op.k, op.n, 6)[:, :, 3:]
    mass = mass_matrices(op, np.arange(op.k))
    assert np.sum((u + 0.005 * du) * (mass @ du)) < 0
    assert np.isfinite(walls[0].history).all() and np.linalg.norm(walls[0].history) > 0


@pytest.mark.unit
def test_magnetic_wall_trial_in_anisotropic_port_backing():
    """Check the trial midpoint against the coupled H, wall and PML equations."""
    from copy import copy

    from gprMax.dgtd.native_pml import NativePML, VerletBacking

    host = Material(0, "air")
    axes = tuple(Material(i + 2, name) for i, name in enumerate("xyz"))
    for axis, mu, loss in zip(axes, (1.0, 2.0, 3.0), (0.3, 0.7, 0.2)):
        axis.mr, axis.sm = mu, loss
    host.directional_materials = axes
    law = _wall()
    op = _mesh(2, 2, law, host=host)
    layer = NativePML(op, (0, 0, 0, 0, 0, 0.5), elements=[0])
    # The explicit curl contains only the centered PEC part of the wall.
    curl = copy(op)
    curl.wall = op.wall.copy()
    curl.wall[curl.wall[:, :, 0] > 0] = (-2, 0, 0)
    curl.dynamic_laws, curl.history_size, curl.wall_coeff = {}, 0, np.zeros(1)
    cpu, dt = OpenMP(1), 0.01
    state, free = np.random.default_rng(7).normal(size=(2, op.size))
    rhs = free.copy()
    backing = VerletBacking(
        cpu, curl, [layer], state, rhs, np.zeros(24 * op.k * op.nf), np.zeros(1), dt
    )
    walls = bind_walls(cpu, op, state, rhs, dt / 2, backing, [layer])
    op.bulk.bind_verlet(cpu, curl, state, rhs, dt, backing=backing)
    # Observe the rate just before the upwind curl uses its midpoint.
    trial = []
    backing.steps[1].insert(0, lambda: trial.append(rhs.copy()))
    backing.apply(1)
    assert not np.any(walls[0].history)
    h = state.reshape(op.k, op.n, 6)[0, :, 3:]
    rate = trial[0].reshape(op.k, op.n, 6)[0, :, 3:]
    mid = h + dt / 4 * rate
    inv_mu = op.bulk.inverse_mass([0])[0, 3:]
    raw = (free.reshape(op.k, op.n, 6)[0, :, 3:] + op.medium[0, 3] * h) / op.medium[0, 1]
    z = law.discretise(dt / 2).Z0
    c = op.curved
    for f in np.flatnonzero(op.wall[0, :, 0] > 0):
        nodes = op.ref.faces[f]
        _, normal, area = face_geometry(op, [0], [f], c.bary)
        trace = c.trace @ mid[nodes]
        ht = trace - normal[0] * (trace * normal[0]).sum(axis=1, keepdims=True)
        load = np.zeros_like(raw)
        load[nodes] = c.trace.T @ ((area[0] * c.weights)[:, None] * ht)
        raw -= z * np.linalg.solve(c.mass[c.lookup[0]], load)
    stretch = np.eye(op.n) + dt / 4 * layer.damping[0]
    raw[:, :2] = np.linalg.solve(stretch, raw[:, :2])
    raw[:, 2] = stretch @ raw[:, 2]
    expected = inv_mu * (raw - np.array([m.sm for m in axes]) * mid)
    np.testing.assert_allclose(rate, expected, rtol=2e-12, atol=2e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("p,q,centered", [(2, 2, False), (3, 3, False), (4, 3, True)])
def test_curved_tiers_cuda(monkeypatch, gpu_device, p, q, centered):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config

    op = _mesh(p, q, "pec" if centered else _wall(), centered)
    expected = _trajectory(OpenMP(1), op)
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(1), dgtd_geometry=SimpleNamespace(op=op)
        )
        actual = _trajectory(CUDA(SimpleNamespace(grid=grid, source_module=SourceModule)), op)
        for host, device in zip(expected, actual):
            np.testing.assert_allclose(device, host, rtol=1e-10, atol=1e-12)
    finally:
        context.pop()
        context.detach()
