"""Analytic operators, oriented electromagnetic fluxes and end-to-end Yee exchange."""

import json
from importlib.util import find_spec
from itertools import combinations, permutations
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.coupling import YeeCoupling
from gprMax.dgtd.lts import ABStepper, _trace_bound, verlet_strides
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.reference import ReferenceTet
from gprMax.dgtd.rk4 import RK_A, RK_B, RK_C
from gprMax.dgtd.runtime import DGTDRuntime
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from gprMax.materials import Material
from gprMax.surface_impedance_presets import (
    fit_metal_surface_impedance,
    good_conductor_surface_impedance,
)


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_reference_polynomial_exactness_and_discrete_integration_by_parts(p):
    ref = ReferenceTet(p)
    xyz = ref.nodes[:, 1:]
    scalar = (xyz @ [1, -2, 3] + 1) ** p
    grad = p * (xyz @ [1, -2, 3] + 1) ** (p - 1)
    for axis in range(3):
        np.testing.assert_allclose(
            ref.derivative[axis] @ scalar, grad * [1, -2, 3][axis], atol=2e-11
        )
        surface = np.zeros_like(ref.mass)
        for f, normal in enumerate(([1, 1, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1])):
            surface[np.ix_(ref.faces[f], ref.faces[f])] += normal[axis] * ref.triangle.mass
        md = ref.mass @ ref.derivative[axis]
        np.testing.assert_allclose(md + md.T, surface, atol=4e-14)


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_ab_trace_bound_covers_unequal_face_masses(p):
    from scipy.linalg import eigvalsh

    ref = ReferenceTet(p)
    scales = np.array([[1, 1, 1, 1], [0.1, 50, 0.7, 49], [0, 0, 1, 0]])
    bounds = _trace_bound(ref, scales)
    for weights, bound in zip(scales, bounds):
        trace = np.zeros_like(ref.mass)
        for weight, nodes in zip(weights, ref.faces):
            trace[np.ix_(nodes, nodes)] += weight * ref.triangle.mass
        exact = eigvalsh(trace, ref.mass)[-1]
        assert exact <= bound * (1 + 1e-12)
        if len(set(weights)) == 1:
            np.testing.assert_allclose(bound, exact, rtol=1e-12)


def _two_tets(p, wall, eps0=1.0, mu0=1.0):
    tet = np.array([[0, 1, 2, 3], [2, 0, 1, 4]])
    tri = np.array([np.delete(ids, f) for ids in tet for f in (0, 1, 2)])
    mesh = dict(
        vertices=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        ),
        tet=tet,
        tet_names=np.array(["air"]),
        tet_group=np.zeros(2, int),
        tri=tri,
        tri_names=np.array(["wall"]),
        tri_group=np.zeros(6, int),
    )
    spec = SimpleNamespace(order=p, boundaries={"wall": wall}, materials={}, courant=0.75)
    return DGOperator(mesh, spec, [Material(0, "air")], {}, eps0, mu0)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_projected_corner_damping_is_positive_in_the_mass_norm(order):
    from gprMax.dgtd.native_pml import NativePML

    op = _two_tets(order, "pec")
    layer = NativePML(op, (0.3, 0.4, 0.7, 0, 0, 0.6))
    offsets, blocks = layer._operators()
    assert offsets.shape == (2, 6) and (offsets >= 0).all()
    weighted = op.ref.mass @ blocks
    scale = np.linalg.norm(weighted, axis=(1, 2))
    assert np.all(scale > 0)
    normalized = weighted / scale[:, None, None]
    np.testing.assert_allclose(normalized, normalized.transpose(0, 2, 1), atol=1e-14)
    assert np.linalg.eigvalsh(normalized).min() > -1e-14


@pytest.mark.parametrize("wall", ["pec", "pmc", SurfaceImpedanceModel("wall", D=0.25)])
def test_source_free_upwind_flux_energy_balance(wall):
    op = _two_tets(4, wall)
    rng = np.random.default_rng(364)
    state = rng.normal(size=op.size)
    rhs = np.zeros_like(state)
    OpenMP(2).maxwell(op, state, np.zeros(1), np.zeros(4 * op.k * op.nf * 6), rhs)()
    # Volumes here have |J|=1, epsilon=mu=1.
    u = state.reshape(op.k, op.n, 6)
    udot = rhs.reshape(op.k, op.n, 6)
    rate = np.einsum("kic,ij,kjc->", u, op.ref.mass, udot)
    expected = 0.0
    for k in range(op.k):
        for f in range(4):
            face = u[k, op.ref.faces[f]]
            n = op.faces[k, f, :3]
            area2 = op.faces[k, f, 3]
            et = face[:, :3] - np.outer(face[:, :3] @ n, n)
            ht = face[:, 3:] - np.outer(face[:, 3:] @ n, n)
            mass = op.ref.triangle.mass * area2

            def norm2(v):
                return np.sum(v * (mass @ v))

            if f == 3:
                other = state.reshape(-1, 6)[op.plus[k, f]]
                expected -= 0.25 * (
                    norm2(np.cross(n, face[:, :3] - other[:, :3]))
                    + norm2(np.cross(n, face[:, 3:] - other[:, 3:]))
                )
            elif wall == "pec":
                expected -= norm2(et)
            elif wall == "pmc":
                expected -= norm2(ht)
            else:
                expected -= (norm2(et) + wall.D * norm2(ht)) / (1 + wall.D)
    np.testing.assert_allclose(rate, expected, rtol=1e-12)


@pytest.mark.parametrize("p", [1, 2, 4])
@pytest.mark.parametrize("pole", [None, 4.0, 3e4])
def test_verlet_wall_midpoint_power_balance(p, pole):
    """Three faces per tet share one implicit magnetic update at each corner."""
    from gprMax.dgtd.verlet_walls import bind_walls

    resistance, gain = 0.25, 0.8
    law = (
        SurfaceImpedanceModel("wall", D=resistance)
        if pole is None
        else (SurfaceImpedanceModel("wall", A=[[-pole]], B=[1.0], C=[gain], D=resistance))
    )
    op = _two_tets(p, law)
    step = 0.025
    state = np.random.default_rng(340).normal(size=op.size)
    rate = np.zeros_like(state)
    (wall,) = bind_walls(OpenMP(1), op, state, rate, step, None, ())
    k, f = np.where(op.wall[:, :, 0] > 0)
    areas = op.faces[k, f, 3]
    mass = op.ref.triangle.mass

    def norm2(field):
        return np.einsum("f,fic,ij,fjc->", areas, field, mass, field)

    for _ in range(8):
        rate.fill(0)
        old = None if pole is None else wall.history.copy()
        wall.apply()
        midpoint = (state + 0.5 * step * rate).reshape(op.k, op.n, 6)
        change = np.einsum("kic,ij,kjc->", midpoint, op.ref.mass, rate.reshape(midpoint.shape))
        magnetic = midpoint[k[:, None], op.ref.faces[f], 3:]
        q = np.cross(magnetic, op.faces[k, f, None, :3])
        heat = resistance * norm2(q)
        if pole is not None:
            before, after = (x.reshape(len(k), op.nf, 2) for x in (old, wall.history))
            change += 0.5 * gain / step * (norm2(after) - norm2(before))
            heat += pole * gain * norm2(0.5 * (before + after))
        assert heat > 0
        np.testing.assert_allclose(change, -heat, rtol=1e-12)
        state += step * rate


def _check_impedance_in_port_absorber(backend, *, tolerance=1e-12):
    """The H, wall and axial filter equations must hold at one midpoint."""
    from gprMax.dgtd.native_pml import NativePML
    from gprMax.dgtd.verlet_walls import bind_walls

    law = SurfaceImpedanceModel("wall", A=[[-4]], B=[1.0], C=[0.7], D=0.35)
    op = _two_tets(2, law)
    step = 0.012
    layer = NativePML(op, (0, 0, 0, 0, 0, 0.75))
    np.testing.assert_array_equal(layer.elements, [0])
    rng = np.random.default_rng(236)
    initial = rng.standard_normal(op.size)
    free = rng.standard_normal(op.size)
    state = backend.buffer(initial.copy())
    rhs = backend.buffer(free.copy())
    stretch = layer.bind_verlet(backend, state, rhs, 2 * step)
    backing = SimpleNamespace(active=layer.peak > 0, trial=[[], []])
    walls = bind_walls(backend, op, state, rhs, step, backing, [layer])
    stretch(1, step)
    for wall in walls:
        wall.apply()
    rate = rhs.get() if hasattr(rhs, "get") else rhs
    q = layer.q.get() if hasattr(layer.q, "get") else layer.q
    # Start from zero wall history. The trapezoidal law has voltage Z0*I.
    z = law.discretise(step).Z0
    midpoint = (initial + step / 2 * rate).reshape(op.k, op.n, 6)
    r = free.reshape(op.k, op.n, 6)[:, :, 3:].copy()
    for k, f in zip(*np.nonzero(op.wall[:, :, 0] > 0)):
        h = midpoint[k, op.ref.faces[f], 3:]
        normal = op.faces[k, f, :3]
        tangential = h - np.outer(h @ normal, normal)
        r[k] -= z * op.faces[k, f, 3] * (op.ref.lift[f] @ tangential)
    v = q.reshape(6, op.n)[3:].T
    damped = layer.damping[0] @ (v / 2)
    r[0, :, :2] -= damped[:, :2]
    np.testing.assert_allclose(v / step, r[0], rtol=tolerance, atol=tolerance)
    r[0, :, 2] += damped[:, 2]
    np.testing.assert_allclose(
        rate.reshape(op.k, op.n, 6)[:, :, 3:], r, rtol=tolerance, atol=tolerance
    )


def test_verlet_impedance_in_port_absorber():
    _check_impedance_in_port_absorber(OpenMP(1))


@pytest.mark.gpu
def test_metal_verlet_impedance_in_port_absorber(metal_dgtd_device):
    from gprMax.dgtd.metal import Metal

    # The Metal library specializes its kernels to this P2 nodal layout.
    backend = Metal.standalone(_two_tets(2, "pec"), metal_dgtd_device)
    _check_impedance_in_port_absorber(backend, tolerance=32 * np.finfo(np.float32).eps)


@pytest.mark.gpu
def test_cuda_verlet_impedance_in_port_absorber(gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(1))
        _check_impedance_in_port_absorber(
            CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        )
    finally:
        context.pop()
        context.detach()


def test_dynamic_wall_recovers_complex_impedance_with_a_stiff_pole():
    # Prescribe a sinusoidal outgoing characteristic on a plane face. This tests
    # the actual flux/history kernels against Z(i*omega), independent of a cavity.
    wall = SurfaceImpedanceModel("wall", A=[[-4, 1], [0, -30000]], B=[2, 0.4], C=[0.8, 1], D=0.3)
    op = _two_tets(1, wall)
    dt = 1 / 100
    op.prepare_walls(dt, RK_C)
    state = np.zeros(op.size)
    flux = np.zeros(4 * op.k * op.nf * 6)
    evaluate = OpenMP(1).maxwell(op, state, np.zeros(1), flux, np.empty_like(state))
    electric, current = [], []
    # Face opposite vertex 1 of the first tet has normal -x. Drive its tangential Ey.
    for step in range(700):
        for stage, fraction in enumerate((*RK_C, 1.0)):
            outgoing = np.cos(2 * np.pi * dt * (step + fraction))
            state[1::6] = outgoing
            evaluate(stage)
            if stage == 0 and step >= 500:
                q = -flux.reshape(op.k, 4, op.nf, 6)[0, 1, 0, 1] / op.faces[0, 1, 3]
                current.append(q)
                electric.append(outgoing - q)
    phase = np.exp(-2j * np.pi * dt * np.arange(len(current)))
    measured = (phase @ electric) / (phase @ current)
    np.testing.assert_allclose(measured, wall.impedance(1.0), rtol=4e-4)


@pytest.mark.parametrize("strides", [(1, 1), (1, 2), (2, 1), (1, 4), (8, 1), (1, 8, 4, 2, 1, 4)])
def test_ab3_temporal_order_against_exact_semidiscrete_maxwell(strides, record_testsuite_property):
    from scipy.linalg import expm

    if len(strides) == 2:
        op = _two_tets(2, "pec")
    else:
        # A single trace node feeds neighbors with different strides.
        mesh, grid, spec = _nonmatching_box(2)
        spec.boundaries["yee"] = "pec"
        op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    # A material jump and the reversed shared triangle exercise both upwind traces.
    op.medium[1] = (0.25, 1, 0.03, 0, 0.5)
    backend = OpenMP(1)
    state = backend.zeros(op.size)
    rhs = backend.zeros(op.size)
    flux = backend.zeros(4 * op.k * op.nf * 6)
    trace = backend.zeros(1)
    wall = [backend.zeros(1), backend.zeros(1)]
    evaluate = backend.maxwell(op, state, trace, flux, rhs, wall)
    matrix = np.empty((op.size, op.size))
    for i in range(op.size):
        state.fill(0)
        state[i] = 1
        evaluate(0)
        matrix[:, i] = rhs
    initial = np.random.default_rng(720).standard_normal(op.size)
    end = 0.12
    exact = expm(end * matrix) @ initial
    errors = []
    span = max(strides)
    for count in (32 * span, 64 * span, 128 * span):
        state[:] = initial
        h = end / count
        plan = SimpleNamespace(dt=h, steps=span, strides=np.array(strides))
        stepper = ABStepper(backend, op, plan, state, rhs, trace, flux, wall)
        stage = backend.integrator(state, backend.zeros(op.size), rhs)

        def rk_tick():
            for s, (a, b) in enumerate(zip(RK_A, RK_B)):
                evaluate(s)
                stage(a, b, h)

        for _ in range(count // span):
            stepper.half_step(rk_tick)
        errors.append(np.linalg.norm(state - exact))
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    record_testsuite_property("ab3_temporal_orders_" + "_".join(map(str, strides)), orders.tolist())
    assert np.min(orders) > 2.85, (errors, orders)


@pytest.mark.parametrize("ratio", (2, 4, 8))
def test_mixed_rate_face_returns_same_integrated_star_on_both_sides(ratio):
    op = _two_tets(3, "pmc")
    op.medium[1] = (0.25, 1, 0, 0, 0.5)
    backend = OpenMP(1)
    state = np.random.default_rng(932).standard_normal(op.size)
    flux = backend.zeros(4 * op.k * op.nf * 6)
    plan = SimpleNamespace(dt=0.001, steps=ratio, strides=np.array([1, ratio]))
    stepper = ABStepper(
        backend,
        op,
        plan,
        state,
        backend.zeros(op.size),
        backend.zeros(1),
        flux,
        [backend.zeros(1), backend.zeros(1)],
    )
    # Start with constant history on both sides.
    stepper.half_step(lambda: None)
    stepper.half_step(lambda: None)
    stars = {1: [], 2: []}

    def record(elem):
        f = 3
        normal = op.faces[elem, f, :3]
        u = stepper.mean.reshape(op.k, op.n, 6)[elem, op.ref.faces[f]]
        dq = flux.reshape(op.k, 4, op.nf, 6)[elem, f, :, :3] / op.faces[elem, f, 3]
        electric = u[:, :3] - np.outer(u[:, :3] @ normal, normal) + op.medium[elem, 4] * dq
        current = -np.cross(normal, u[:, 3:]) - dq
        stars[elem + 1].append(np.column_stack((electric, current)))

    stepper.groups[1][1].append(lambda: record(0))
    stepper.groups[ratio][1].append(lambda: record(1))
    stepper.half_step(lambda: pytest.fail("Unexpected RK startup"))
    assert len(stars[1]) == ratio and len(stars[2]) == 1
    left = np.mean(stars[1], axis=0)
    # Match barycentric node order and reverse the oriented current on the second tet.
    order = {node: i for i, node in enumerate(op.ref.faces[3])}
    right = stars[2][0][[order[node - op.n] for node in op.plus[0, 3]]]
    np.testing.assert_allclose(left[:, :3], right[:, :3], rtol=0, atol=2e-15)
    np.testing.assert_allclose(left[:, 3:], -right[:, 3:], rtol=0, atol=2e-15)


def _copper_spectrum(backend, path):
    fit = fit_metal_surface_impedance("copper", 1e9, 10e9, 3)
    model = SurfaceImpedanceModel("copper", A=fit.A, B=fit.B, C=fit.C, D=fit.D)
    mu0 = 4e-7 * np.pi
    op = _two_tets(1, model, 1 / (mu0 * 299792458**2), mu0)
    h = 1e-12
    op.prepare_walls(h, RK_C)
    state = backend.zeros(op.size)
    host_state = np.zeros(op.size)
    trace = backend.zeros(1)
    flux = backend.zeros(4 * op.k * op.nf * 6)
    wall = [backend.zeros(op.history_size) for _ in range(2)]
    plan = SimpleNamespace(dt=h, steps=2, strides=np.array([1, 2]))
    stepper = ABStepper(backend, op, plan, state, backend.zeros(op.size), trace, flux, wall)
    frequencies = np.array([1e9, 5e9, 10e9])
    fitted = model.impedance(frequencies)
    physical = good_conductor_surface_impedance(frequencies, fit.conductivity_s_per_m)
    result = {
        "frequency_hz": frequencies.tolist(),
        "conductivity_s_per_m": fit.conductivity_s_per_m,
        "fit_ohm": np.column_stack((fitted.real, fitted.imag)).tolist(),
        "half_space_ohm": np.column_stack((physical.real, physical.imag)).tolist(),
    }
    for elem, stride in enumerate((1, 2)):
        dt = stride * h
        face = np.flatnonzero(op.faces[elem, :, 0] < -0.9999).item()
        nodes = elem * op.n + op.ref.faces[face]
        predict, (faces, _), save = stepper.groups[stride]

        def prescribe(i):
            host_state[6 * nodes + 1] = np.cos(2 * np.pi * frequencies * (i * dt))
            if hasattr(state, "set"):
                state.set(host_state)
            else:
                state[:] = host_state

        for i in (-2, -1):
            prescribe(i)
            save(0)
        # Discard 4 ns of transient; integrate an integer number of periods of each tone.
        start = round(4e-9 / dt)
        electric = np.zeros(3, dtype=complex)
        current = np.zeros(3, dtype=complex)
        for i in range(start + round(1e-9 / dt)):
            prescribe(i)
            predict(0)
            faces()
            if i >= start:
                v = flux.get() if hasattr(flux, "get") else flux
                q = -v.reshape(op.k, 4, op.nf, 6)[elem, face, :, 1] / op.faces[elem, face, 3]
                times = (i - np.arange(3))[:, None] * dt
                w = np.array([23, -16, 5]) @ np.cos(2 * np.pi * times * frequencies) / 12
                phase = np.exp(-2j * np.pi * frequencies * (i * dt))
                electric += (w - op.medium[elem, 4] * q) * phase
                current += q * phase
            save(0)
        measured = electric / current
        result[str(stride)] = dict(
            dt_s=dt,
            impedance_ohm=np.column_stack((measured.real, measured.imag)).tolist(),
            relative_error_vs_fit=(abs(measured / fitted - 1)).tolist(),
            relative_error_vs_half_space=(abs(measured / physical - 1)).tolist(),
        )
        assert np.all(measured.real > 0)
        np.testing.assert_allclose(measured, fitted, rtol=6e-4)
        np.testing.assert_allclose(measured, physical, rtol=0.016)
    path.write_text(json.dumps(result, indent=2))


def test_ab3_copper_impedance_both_tiers(tmp_path):
    _copper_spectrum(OpenMP(1), tmp_path / "copper_openmp.json")


@pytest.mark.gpu
def test_cuda_ab3_copper_impedance_both_tiers(tmp_path, gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(1))
        _copper_spectrum(
            CUDA(SimpleNamespace(grid=grid, source_module=SourceModule)),
            tmp_path / "copper_cuda.json",
        )
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "p,strides,steps",
    [(1, (1, 1), 4), (2, (1, 2), 6), (3, (2, 2), 6), (4, (2, 1), 4), (2, (1, 8), 8)],
)
def test_standalone_ab_cpu_cuda_field_and_wall_states(p, strides, steps, gpu_device, monkeypatch):
    """Check RK startup and AB tiers with fitted walls and overlapping PML directions."""
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA
    from gprMax.dgtd.native_pml import NativePML

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    wall = SurfaceImpedanceModel("wall", A=[[-4.0]], B=[2.0], C=[0.8], D=0.3)
    op = _two_tets(p, wall)
    op.medium[1, 2:4] = (0.03, 0.01)
    plan = SimpleNamespace(dt=0.0005, steps=steps, strides=np.array(strides))
    op.prepare_walls(plan.dt, RK_C)
    initial = np.random.default_rng(912).uniform(-1, 1, op.size)

    def integrate(backend, replay=False):
        state = backend.buffer(initial.copy())
        rhs, residual = (backend.zeros(state.size) for _ in range(2))
        trace = backend.zeros(1)
        flux = backend.zeros(4 * op.k * op.nf * 6)
        storage = [backend.zeros(op.history_size) for _ in range(2)]
        evaluate = backend.maxwell(op, state, trace, flux, rhs, storage)
        update = backend.integrator(state, residual, rhs)
        layer = NativePML(op, (0.3, 0.4, 0.7, 0, 0, 0.6))
        stretch = layer.bind(backend, state, rhs)
        step = ABStepper(backend, op, plan, state, rhs, trace, flux, storage)
        layer.bind_ab(backend, op, step, plan, rhs)

        def rk_tick():
            for i, (a, b) in enumerate(zip(RK_A, RK_B)):
                evaluate(i)
                stretch(a, b, plan.dt)
                update(a, b, plan.dt)
            evaluate(5)

        graph = None
        for _ in range(11):
            if replay and step.started and graph is None:
                from gprMax.dgtd.cuda_graph import capture

                graph = capture(backend, [lambda: step.half_step(rk_tick)], min_actions=1)
                assert graph is not None
            if graph is None:
                step.half_step(rk_tick)
            else:
                graph()
        if replay:
            graph.close()
        return [
            array.get() if hasattr(array, "gpudata") else array.copy()
            for array in (state, layer.q, *storage)
        ]

    reference = integrate(OpenMP(1))
    assert np.any(reference[1].reshape(op.k, 2, -1)[:, 1])
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(1), dgtd_geometry=SimpleNamespace(op=op)
        )
        backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        actual = integrate(backend)
        for host, device in zip(reference, actual):
            np.testing.assert_allclose(device, host, rtol=2e-11, atol=2e-13)
        if backend.graph_driver is not None:
            for a, b in zip(actual, integrate(backend, replay=True), strict=True):
                np.testing.assert_array_equal(a, b)
    finally:
        context.pop()
        context.detach()


def _nonmatching_box(order):
    # Six tetrahedra fill a 2x2x2 Yee box. Every side triangle crosses Yee edges.
    xyz = np.array([[i & 1, (i >> 1) & 1, i >> 2] for i in range(8)]) * 2 + 2
    tets = np.array([[0, 1 << a, (1 << a) + (1 << b), 7] for a, b, _ in permutations(range(3))])
    faces, counts = np.unique(
        [sorted(f) for tet in tets for f in combinations(tet, 3)], axis=0, return_counts=True
    )
    mesh = dict(
        vertices=xyz.astype(float),
        tet=tets,
        tet_names=np.array(["air"]),
        tet_group=np.zeros(6, int),
        tri=faces[counts == 1],
        tri_names=np.array(["yee"]),
        tri_group=np.zeros((counts == 1).sum(), int),
    )
    spec = SimpleNamespace(order=order, boundaries={}, materials={}, courant=0.75, match_yee=False)
    air = Material(2, "air")
    grid = SimpleNamespace(
        dgtd=spec,
        dl=np.ones(3),
        materials=[air],
        ID=np.full((6, 7, 7, 7), 2),
        solid=np.full((7, 7, 7), 2),
        Ex=np.zeros((7, 7, 7)),
        Hx=np.zeros((7, 7, 7)),
        size=np.full(3, 6),
        pmls={
            "internal_specs": [],
            "thickness": {axis + side: 0 for axis in "xyz" for side in ("0", "max")},
        },
        impedance_surfaces=None,
        voltagesources=[],
        hertziandipoles=[],
        magneticdipoles=[],
        transmissionlines=[],
        magneticfrillsources=[],
        networkterminals=[],
        eigenmodesources=[],
        eigenmodereceivers=[],
        discreteplanewaves=[],
        sar_monitors=[],
    )
    return mesh, grid, spec


def test_nonmatching_yee_interface_reproduces_whitney_trace():
    mesh, grid, spec = _nonmatching_box(2)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    link = YeeCoupling(op, grid, 1.0)

    # E = (y, z, x) lies in the Whitney space on every tile, including
    # those at a crease. Each DG face spans more than one Yee tile.
    axis, *xyz = np.unravel_index(link.edge_ids, (3, *grid.Ex.shape))
    edges = np.choose((axis + 1) % 3, xyz)
    tet, face = np.array(op.yee).T
    points = op.ref.nodes[op.ref.faces[face]] @ op.xyz[tet]
    tangential = 1 - np.abs(op.faces[tet, face, :3])
    expected = points[:, :, [1, 2, 0]] * tangential[:, None, :]
    trace = (link.drive @ edges).reshape(expected.shape)
    np.testing.assert_allclose(trace, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("order", (1, 2, 3, 4))
def test_nonmatching_yee_interface_cancels_discrete_power(order):
    mesh, grid, spec = _nonmatching_box(order)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    link = YeeCoupling(op, grid, 1.0)
    rng = np.random.default_rng(201)
    fields = rng.normal(size=op.size)
    edges = rng.normal(size=len(link.edge_ids))
    trace = np.zeros(link.drive.shape[0])
    rhs = np.zeros_like(fields)
    evaluate = OpenMP(2).maxwell(op, fields, trace, np.zeros(op.k * 4 * op.nf * 6), rhs)
    evaluate()
    unforced = rhs.copy()
    trace[:] = link.drive @ edges
    evaluate()
    jac = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
    dg_power = np.einsum(
        "k,kic,ij,kjc->",
        jac,
        fields.reshape(op.k, op.n, 6),
        op.ref.mass,
        (rhs - unforced).reshape(op.k, op.n, 6),
    )
    component, *coords = np.unravel_index(link.edge_ids, (3, *grid.Ex.shape))
    coords = np.array(coords)
    on_face = ((coords == 2) | (coords == 4)) & (np.arange(3)[:, None] != component)
    exterior_fraction = 1 - 0.5 ** on_face.sum(0)
    yee_power = (exterior_fraction * edges) @ (link.feedback @ fields)
    assert abs(dg_power) > 1e-4
    np.testing.assert_allclose(dg_power, -yee_power, rtol=1e-12)

    # Isolate the magnetic lift in the actual DG kernel. Its sparse copy
    # in the slow impulse must use the same face signs and node ordering.
    omega = link.prepare_exchange(op, host_dt=1.0)
    assert link.filter_weight > 0
    np.testing.assert_allclose(link.magnetic_lift @ edges, rhs - unforced, atol=1e-12)
    gram = -(link.curl @ link.faraday_shared + link.feedback @ link.magnetic_lift)
    np.testing.assert_allclose(omega**2, np.max(abs(gram).sum(axis=1)), rtol=1e-14)
    assert link.filter_weight * omega**2 <= 1 + 1e-14
    link.prepare_exchange(op, host_dt=1e-6)
    assert link.filter_weight == 0 and link.magnetic_lift is None


def test_subgrid_exchange_turns_on_smoothly_at_host_nyquist(monkeypatch):
    monkeypatch.setattr(gprMax.config, "m0", 1.0)
    mesh, grid, spec = _nonmatching_box(2)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    link = YeeCoupling(op, grid, 1.0)
    omega = link.prepare_exchange(op, host_dt=1.0)

    def strength(ratio):
        # Ratio of the squared frequency bound to squared host Nyquist.
        dt = np.pi * np.sqrt(ratio) / omega
        assert link.prepare_exchange(op, dt) == omega
        return link.filter_weight * omega**2

    assert strength(1 - 1e-8) == 0
    assert 0 < strength(1 + 1e-8) < 1e-12
    assert strength(1.125) == pytest.approx(0.5 * 1.125 / 4)
    assert strength(1.25) == pytest.approx(1.25 / 4)
    assert strength(5) == pytest.approx(1)


def test_subgrid_faraday_is_the_yee_curl_and_the_power_adjoint(monkeypatch):
    mesh, grid, spec = _nonmatching_box(2)
    monkeypatch.setattr(gprMax.config, "m0", 1.0)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    link = YeeCoupling(op, grid, 1.0)
    rng = np.random.default_rng(133)
    e = rng.normal(size=(3, *grid.Ex.shape))
    h = rng.normal(size=len(link.h_ids))
    inside = e.ravel()[link.edge_ids]
    outside = e.ravel()[link.outer_e_ids]
    split = link.faraday_shared @ inside + link.faraday_exterior @ outside
    faraday = np.empty_like(e)
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        faraday[c] = np.roll(e[a], -1, axis=b) - e[a] - np.roll(e[b], -1, axis=a) + e[b]
    np.testing.assert_allclose(split, faraday.ravel()[link.h_ids], atol=2e-15)
    from testing.dgtd.subgrid_stability.run_dgtd import _exterior_fractions

    me, mh = _exterior_fractions(grid.Ex.shape, link)
    returned = inside @ (np.ravel(me)[link.edge_ids] * (link.curl @ h))
    supplied = h @ (np.ravel(mh)[link.h_ids] * (link.faraday_shared @ inside))
    assert abs(returned) > 1e-5
    np.testing.assert_allclose(returned, -supplied, rtol=1e-13)


def test_exterior_curl_pairs_with_the_actual_staggered_faraday_stencil():
    mesh, grid, spec = _nonmatching_box(2)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    link = YeeCoupling(op, grid, 1.0)
    rng = np.random.default_rng(41)
    electric = np.zeros((3, *grid.Ex.shape))
    edge = rng.normal(size=len(link.edge_ids))
    electric.ravel()[link.edge_ids] = edge
    magnetic = rng.normal(size=electric.shape)
    axis, *xyz = np.unravel_index(link.edge_ids, electric.shape)
    side = ((np.array(xyz) == 2) | (np.array(xyz) == 4)) & (np.arange(3)[:, None] != axis)
    edge_mass = 1 - 0.5 ** side.sum(0)
    edge_work = (edge * edge_mass) @ (link.curl @ magnetic.ravel()[link.h_ids])
    coords = np.indices(grid.Ex.shape).transpose(1, 2, 3, 0)

    def in_dg(cell):
        return np.all((link.lo <= cell) & (cell < link.hi), axis=-1)

    magnetic_work = 0.0
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        minus_curl = (np.roll(electric[a], -1, axis=b) - electric[a]) - (
            np.roll(electric[b], -1, axis=a) - electric[b]
        )
        mass = 1 - 0.5 * in_dg(coords) - 0.5 * in_dg(coords - np.eye(3, dtype=int)[c])
        magnetic_work += np.sum(mass * magnetic[c] * minus_curl)
    assert abs(edge_work) > 1e-4
    np.testing.assert_allclose(magnetic_work, -edge_work, rtol=1e-13)


@pytest.mark.parametrize("conductivity", ["se", "sm"])
@pytest.mark.parametrize("value", [-0.01, np.inf, np.nan])
def test_subgrid_requires_a_passive_yee_background(conductivity, value):
    mesh, grid, spec = _nonmatching_box(2)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    setattr(grid.materials[0], conductivity, value)
    with pytest.raises(ValueError, match="passive"):
        YeeCoupling(op, grid, 1.0)


def test_material_check_only_covers_the_yee_coupling_area():
    mesh, grid, spec = _nonmatching_box(2)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    # Interior slots are overwritten by DG field samples.
    grid.solid[3, 3, 3] = 7
    grid.ID[:, 3, 3, 3] = 7
    link = YeeCoupling(op, grid, 1.0)
    for offset, ids in ((0, link.edge_ids), (3, link.h_ids)):
        target = grid.ID[offset : offset + 3].ravel()
        target[ids[0]] = 7
        with pytest.raises(ValueError, match="homogeneous"):
            link.check_ownership(grid)
        target[ids[0]] = 2
    grid.solid[4, 3, 3] = 7
    with pytest.raises(ValueError, match="homogeneous"):
        link.check_ownership(grid)


def test_subgrid_rejects_a_yee_source_on_the_outer_cell():
    mesh, grid, spec = _nonmatching_box(2)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    grid.hertziandipoles.append(SimpleNamespace(coord=np.array([1, 3, 3])))
    with pytest.raises(ValueError, match="Yee sources outside"):
        YeeCoupling(op, grid, 1.0)


@pytest.mark.parametrize("nodes", [4, 10, 20, 35])
def test_openmp_verlet_tiers_and_shared_edges(nodes):
    """Advance disjoint, non-contiguous tiers and compare every DOF to a scalar update."""
    from gprMax.dgtd.lts import _restrict, _shear

    op = SimpleNamespace(k=537, n=nodes)
    cpu = OpenMP(2)
    rng = np.random.default_rng(17)
    width = op.k * nodes * 6
    initial, rhs = rng.normal(size=(2, width + 47))
    full, local, reference = (initial.copy() for _ in range(3))
    uniform = cpu.verlet_stage(full, rhs, width)
    edges = cpu.verlet_stage(local[width:], rhs[width:], 0)
    for magnetic, dt in ((1, 0.125), (0, 0.25)):
        offset = 3 * magnetic
        for component in range(offset, offset + 3):
            reference[component:width:6] += dt * rhs[component:width:6]
        if not magnetic:
            reference[width:] += dt * rhs[width:]
        uniform(magnetic, dt)
        edges(magnetic, dt)
        for start in (0, 1):
            group = np.arange(start, op.k, 2, dtype=np.int32)
            restricted = cpu.zeros(width)
            _restrict(cpu, op, group, local[:width], restricted)()
            rows = restricted.reshape(op.k, -1)
            np.testing.assert_array_equal(rows[group], local[:width].reshape(op.k, -1)[group])
            assert not rows[1 - start :: 2].any()
            _shear(cpu, op, group, local[:width], rhs[:width], offset, dt)()
        np.testing.assert_array_equal(full, reference)
        np.testing.assert_array_equal(local, reference)


def test_magnetic_damping_belongs_to_only_one_verlet_group():
    mesh, grid, spec = _nonmatching_box(2)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    op.dt_limits[:] = 3.0
    op.dt_limits[0] = 1.5
    op.medium[0, 3] = 0.01
    strides = verlet_strides(op, 1.0)
    neighbors = op.plus[0, :, 0]
    expected = {0, *(neighbors[neighbors >= 0] // op.n)}
    assert set(np.flatnonzero(strides == 1)) == expected
    assert np.any(strides == 2)


def _subgrid_runtime(
    monkeypatch, integrator, strides=(1, 2, 2, 1, 1, 2), steps=8, order=2, *, edge_decay=False
):
    monkeypatch.setattr(gprMax.config, "m0", 1.0)
    mesh, grid, spec = _nonmatching_box(order)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    op.wall[:, :, 0][op.plus[:, :, 0] >= 0] = -1
    if edge_decay:
        grid.materials[0].er, grid.materials[0].mr = 4.0, 2.0
        grid.materials[0].se, grid.materials[0].sm = 80.0, 60.0
    link = YeeCoupling(op, grid, 1.0)
    if edge_decay:
        # Isolate the interface diagonal without changing the time schedule.
        for matrix in (link.curl, link.feedback, link.faraday_shared):
            matrix.data.fill(0)
    grid.dt = 1 / np.sqrt(3) if edge_decay else 0.04
    dt = grid.dt / (2 * steps)
    grid.dgtd_region = gprMax.SubGridDGTD()
    grid.dgtd_geometry = SimpleNamespace(
        op=op, link=link, steps=steps, dt=dt, integrator=integrator
    )
    if integrator == "lts-verlet":
        grid.dgtd_geometry.strides = np.array(strides, dtype=np.uint8)
    rng = np.random.default_rng(19)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        setattr(grid, name, rng.normal(size=grid.Ex.shape))
    runtime = DGTDRuntime(grid, OpenMP(1))
    runtime.state[: op.size] = rng.normal(size=op.size)
    runtime.state[op.size :] = np.stack([grid.Ex, grid.Ey, grid.Ez]).ravel()[link.edge_ids]
    return grid, runtime


@pytest.mark.parametrize("integrator", ["verlet", "lts-verlet"])
def test_shared_yee_loss_is_applied_once_per_shear(monkeypatch, integrator):
    grid, runtime = _subgrid_runtime(monkeypatch, integrator, edge_decay=True)
    edges = runtime.state[grid.dgtd_geometry.op.size :]
    e, h = edges.copy(), runtime.boundary_h.copy()
    runtime._half_step()
    # Every clipped edge has the same sigma/epsilon. Each fine tick
    # contains one electric drift and two magnetic half kicks.
    for field, initial, rate, count in (
        (edges, e, 80 / 4, runtime.steps),
        (runtime.boundary_h, h, 60 / 2, 2 * runtime.steps),
    ):
        x = rate * grid.dt / (4 * count)
        np.testing.assert_allclose(field, initial * ((1 - x) / (1 + x)) ** count, rtol=2e-14)


@pytest.mark.parametrize("integrator", ["verlet", "lts-verlet"])
def test_verlet_reuses_only_identical_magnetic_rates(monkeypatch, integrator):
    # The reference evaluates both half kicks independently. A batch may
    # share a curl evaluation, but must still apply both increments.
    _, batched = _subgrid_runtime(monkeypatch, integrator)
    _, reference = _subgrid_runtime(monkeypatch, integrator)
    ticks = reference.steps // 2 if integrator == "lts-verlet" else reference.steps
    calls = []
    batched.verlet[0].append(lambda: calls.append(1))
    batched._half_step()
    for _ in range(ticks):
        reference._advance(1)
    assert len(calls) == ticks + 1
    np.testing.assert_array_equal(batched.state, reference.state)
    np.testing.assert_array_equal(batched.boundary_h, reference.boundary_h)


@pytest.mark.parametrize("integrator", ["verlet", "lts-verlet"])
def test_subgrid_step_is_reversible_under_magnetic_field_reversal(monkeypatch, integrator):
    # With fixed exterior E, advancing, reversing H and advancing again
    # recovers the initial state up to the sign of each magnetic component.
    grid, runtime = _subgrid_runtime(monkeypatch, integrator)
    op = grid.dgtd_geometry.op
    initial = runtime.state.copy()
    initial_h = runtime.boundary_h.copy()
    for _ in range(2):
        runtime.magnetic()
        runtime.electric()
        assert np.linalg.norm(runtime.boundary_h - initial_h) > 1e-4
        runtime.state[: op.size].reshape(-1, 6)[:, 3:] *= -1
        runtime.boundary_h *= -1
    np.testing.assert_allclose(runtime.state, initial, rtol=0, atol=3e-14)
    np.testing.assert_allclose(runtime.boundary_h, initial_h, rtol=0, atol=3e-14)


def test_metal_sliced_projection_preserves_rows():
    """Include empty rows, repeated lengths and an incomplete final SIMD group."""
    from scipy.sparse import csr_matrix

    from gprMax.dgtd.metal import _sliced_rows

    rng = np.random.default_rng(11)
    dense = rng.normal(size=(71, 19)).astype(np.float32)
    dense[rng.random(dense.shape) < 0.6] = 0
    dense[::7] = 0
    matrix = csr_matrix(dense)
    rows, indices, values = _sliced_rows(matrix)
    np.testing.assert_array_equal(np.sort(rows[:, 0]), np.arange(len(dense)))
    for row, begin, end in rows:
        start, stop = matrix.indptr[row : row + 2]
        np.testing.assert_array_equal(indices[begin:end:32], matrix.indices[start:stop])
        np.testing.assert_array_equal(values[begin:end:32], matrix.data[start:stop])


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("order", [2, 3, 4])
def test_metal_multilevel_verlet_reversal(monkeypatch, metal_dgtd_device, order):
    """A nonmatching 8:1 interface must reverse even when both middle tiers are empty."""
    import Metal as metal

    from gprMax.dgtd.metal import MetalRuntime
    from gprMax.grid.metal_grid import MetalGrid
    from gprMax.updates.metal_updates import MetalCommandQueue

    device = metal_dgtd_device
    grid, cpu = _subgrid_runtime(monkeypatch, "lts-verlet", (1, 8, 1, 1, 8, 8), order=order)
    gpu_grid = SimpleNamespace(**vars(grid), storage=metal.MTLResourceStorageModeShared)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        setattr(gpu_grid, name, getattr(grid, name).astype(np.float32))
    MetalGrid.htod_field_arrays(gpu_grid, device)
    updates = SimpleNamespace(
        grid=gpu_grid, metal=metal, dev=device, opts=metal.MTLCompileOptions.new(),
        cmdqueue=MetalCommandQueue(device.newCommandQueue()),
    )
    runtime = MetalRuntime(updates)
    initial, initial_h = cpu.state.copy(), cpu.boundary_h.copy()
    runtime.state.get()[:] = initial
    np.testing.assert_array_equal(runtime.boundary_h.get(), initial_h.astype(np.float32))
    cpu.magnetic()
    cpu.electric()

    # Compare every DOF after one step, then check reversal independently
    # of OpenMP. The seeded fields have unit scale and round on every shear.
    tolerance = 32 * np.finfo(np.float32).eps
    for step in range(2):
        runtime.magnetic()
        runtime.electric()
        state, boundary_h = runtime.state.get(), runtime.boundary_h.get()
        if step == 0:
            assert np.linalg.norm(boundary_h - initial_h) > 1e-4
            np.testing.assert_allclose(state, cpu.state, rtol=0, atol=tolerance)
            np.testing.assert_allclose(boundary_h, cpu.boundary_h, rtol=0, atol=tolerance)
        state[: grid.dgtd_geometry.op.size].reshape(-1, 6)[:, 3:] *= -1
        boundary_h *= -1
    np.testing.assert_allclose(state, initial, rtol=0, atol=tolerance)
    np.testing.assert_allclose(boundary_h, initial_h, rtol=0, atol=tolerance)


@pytest.mark.parametrize("strides", [(1, 2, 4, 8, 2, 8), (1, 8, 1, 1, 8, 8)])
def test_multilevel_verlet_energy_and_reversibility(monkeypatch, strides):
    """All four levels and a direct 8:1 interface with empty middle tiers."""
    from testing.dgtd.subgrid_stability.run_dgtd import SubgridEnergy

    grid, runtime = _subgrid_runtime(monkeypatch, "lts-verlet", strides)
    monitor = SubgridEnergy(grid, 1.0)
    # Isolate the nested block including the shared Yee edges from the
    # outer Yee impulse. Reversal alone would miss a wrong level duration.
    fields = np.zeros((6, *grid.Ex.shape))
    initial = runtime.state.copy()
    initial_h = runtime.boundary_h.copy()
    physical = runtime.state[: monitor.op.size].reshape(-1, 6)
    monkeypatch.setattr(gprMax.config, "e0", 1.0)

    def invariant():
        # The fast subsystem owns the shared E samples until Yee readout.
        fields[:3].ravel()[monitor.link.edge_ids] = runtime.state[monitor.op.size :]
        return monitor.measure(fields, runtime.state, runtime.boundary_h)[2]

    energy = invariant()
    assert runtime.ticks_per_half == 1
    for _ in range(2):
        for _ in range(8):
            runtime._advance(8)
            np.testing.assert_allclose(invariant(), energy, rtol=5e-14)
        physical[:, 3:] *= -1
        runtime.boundary_h *= -1
    np.testing.assert_allclose(runtime.state, initial, atol=1e-13, rtol=0)
    np.testing.assert_allclose(runtime.boundary_h, initial_h, atol=1e-13, rtol=0)


def test_four_level_verlet_converges_to_uniform_step(monkeypatch):
    def solve(method, count):
        _, runtime = _subgrid_runtime(monkeypatch, method, (1, 2, 4, 8, 2, 8), count)
        for _ in range(4):
            runtime._half_step()
        return np.r_[runtime.state, runtime.boundary_h]

    reference = solve("verlet", 512)
    errors = [np.linalg.norm(solve("lts-verlet", n) - reference) for n in (8, 16, 32)]
    assert np.all(np.log2(np.array(errors[:-1]) / errors[1:]) > 1.95), errors


def test_subgrid_verlet_conserves_staggered_energy(monkeypatch):
    # With no exterior kick the KDK invariant pairs the two staggered
    # magnetic states on either side of the integer-time electric field.
    from testing.dgtd.subgrid_stability.run_dgtd import _exterior_fractions

    grid, runtime = _subgrid_runtime(monkeypatch, "verlet")
    op, link = grid.dgtd_geometry.op, grid.dgtd_geometry.link
    me, mh = _exterior_fractions(grid.Ex.shape, link)
    jac = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
    fields = runtime.state[: op.size].reshape(op.k, op.n, 6)
    edges = runtime.state[op.size :]

    def energy():
        initial, h = fields.copy(), runtime.boundary_h.copy()
        rate, kick, _ = runtime.verlet
        for action in rate + kick:
            action()
        volume = np.einsum("k,kic,ij,kjc->", jac, fields, op.ref.mass, 2 * initial - fields)
        electric = np.ravel(me)[link.edge_ids] @ edges**2
        magnetic = np.ravel(mh)[link.h_ids] @ (runtime.boundary_h * (2 * h - runtime.boundary_h))
        fields[:], runtime.boundary_h[:] = initial, h
        return 0.5 * (volume + electric + magnetic)

    initial = energy()
    assert initial > 0
    for _ in range(8):
        runtime._advance(128)
        np.testing.assert_allclose(energy(), initial, rtol=5e-14)


BOX = """
SetFactory("OpenCASCADE");
Box(1) = {36,36,36,12,12,12};
Physical Volume("core") = {1};
s() = Boundary{ Volume{1}; };
Physical Surface("yee") = {s()};
Mesh.MeshSizeMin = 12;
Mesh.MeshSizeMax = 12;
"""


SHEET = """
SetFactory("OpenCASCADE");
Box(1) = {36,36,36,6,12,12};
Box(2) = {42,36,36,6,12,12};
v() = BooleanFragments{ Volume{1}; Delete; }{ Volume{2}; Delete; };
s() = CombinedBoundary{ Volume{v()}; };
w() = Surface In BoundingBox{41.999,35.999,35.999,42.001,48.001,48.001};
Physical Volume("core") = {v()};
Physical Surface("yee") = {s()};
Physical Surface("coating") = {w()};
Mesh.MeshSizeMin = 12;
Mesh.MeshSizeMax = 12;
"""


def _run(
    path,
    geometry,
    *,
    p=2,
    material="free_space",
    subgrid_er=None,
    gpu=None,
    metal=None,
    iterations=85,
    match_yee=False,
    wall=None,
    geometry_only=False,
    n=1,
    time_integrator="auto",
    timestep_factor=None,
    mesh_sizing=None,
):
    model = gprMax.Scene()
    for obj in (
        gprMax.Domain(p1=(0.09,) * 3),
        gprMax.Discretisation(p1=(0.003,) * 3),
        gprMax.TimeWindow(iterations=iterations),
        gprMax.OMPThreads(2),
        gprMax.PMLThickness(thickness=4),
        gprMax.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"),
        gprMax.HertzianDipole(p1=(0.024, 0.042, 0.042), polarisation="z", waveform_id="pulse"),
        gprMax.Rx(p1=(0.060, 0.042, 0.042), id="outer"),
    ):
        model.add(obj)
    if timestep_factor is not None:
        model.add(gprMax.TimeStepStabilityFactor(f=timestep_factor))
    subgrid = None
    if geometry:
        subgrid = gprMax.SubGridDGTD()
        subgrid.add(
            gprMax.GmshGeometry(
                geometry,
                length_scale=0.001,
                materials={"core": material},
                boundaries={"coating": wall} if wall else {},
            )
        )
        if Path(geometry).suffix == ".msh" or mesh_sizing is None:
            subgrid.add(gprMax.DGTDMesh(preset=None, match_yee=match_yee))
        else:
            subgrid.add(gprMax.DGTDMesh(max_frequency=mesh_sizing, match_yee=match_yee))
        subgrid.add(gprMax.DGTDSolver(field_order=p, time_integrator=time_integrator))
        if subgrid_er is not None:
            subgrid.add(gprMax.Material(er=subgrid_er, se=0, mr=1, sm=0, id=material))
        elif material == "lossy_glass":
            subgrid.add(gprMax.Material(er=4, se=0.2, mr=1, sm=7100, id="lossy_glass"))
    model.add(gprMax.Material(er=4, se=0, mr=1, sm=0, id="glass"))
    if wall == "copper":
        model.add(
            gprMax.SurfaceImpedance(
                id="copper", preset="copper", fit_frequency_range=(1e9, 10e9), fit_order=3
            )
        )
    model.add(gprMax.Rx(p1=(0.042,) * 3, id="inner"))
    if subgrid:
        model.add(subgrid)
    gprMax.run(
        scenes=[model],
        outputfile=path,
        autotranslate=True,
        geometry_only=geometry_only,
        n=n,
        geometry_fixed=n > 1,
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
        gpu_precision="single" if metal else "double",
        metal=metal,
        **({} if gpu is None else {"gpu": [gpu]}),
    )
    if geometry_only:
        return path.with_suffix(".dgtd.msh")
    filename = path.with_name(path.name + str(n)) if n > 1 else path
    with h5py.File(filename.with_suffix(".h5")) as out:
        inner = "rxs/rx2/Ez"
        fields = [np.array(out[key]) for key in ("rxs/rx1/Ez", inner)]
        if subgrid:
            dgtd = out["dgtd"]
            attrs = dgtd.attrs
            assert attrs["interface_flux"] == "alternating"
            assert attrs["interface_time"] == "symmetric"
            assert attrs["yee_host"] == "main"
            assert attrs["nodes_per_element"] == (p + 1) * (p + 2) * (p + 3) // 6
            assert attrs["backend"] == ("Metal" if metal else "CUDA" if gpu is not None else "OpenMP")
            assert attrs["match_yee"] == match_yee
            assert attrs["coupling"] == "dgtd_subgrid"
            assert attrs["time_integrator"] == (
                "lts-verlet" if time_integrator == "auto" else time_integrator
            )
            assert attrs["interior_flux"] == "centered"
            assert attrs["substeps_per_half_step"] >= 1
            np.testing.assert_allclose(
                2 * attrs["substeps_per_half_step"] * attrs["dt"], out.attrs["dt"], atol=0
            )
            expected_er = 1 if material == "free_space" else 4
            assert dgtd["volume_properties"][0, 0] == (subgrid_er or expected_er)
            if material == "lossy_glass":
                np.testing.assert_allclose(dgtd["volume_properties"][0], [4, 0.2, 1, 7100])
            if wall == "copper":
                assert "coating" in attrs["impedance_sha256"]
                assert len(json.loads(dgtd["impedance_models"].asstr()[()])["coating"]["A"]) == 3
    return fields


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize(
    "courant,inner_limit,seed", [(0.5, 0.03, 1), (1.0, 0.20, 1), (1.0, 0.20, 54)]
)
def test_subgrid_main_grid_mesh_and_receivers(tmp_path, courant, inner_limit, seed):
    geo = tmp_path / "box.geo"
    # Seed 54 gives a second tetrahedralization sensitive to aliasing at full Courant.
    geo.write_text(BOX + f"\nMesh.RandomSeed = {seed};\n")
    mesh = _run(tmp_path / "box", geo, geometry_only=True, match_yee=True)
    assert mesh.is_file()
    # Compare the same physical duration. The interior probe is more sensitive
    # to the coarse time step than the exterior transmitted field.
    options = dict(timestep_factor=courant, iterations=int(85 / courant))
    reference = _run(tmp_path / "yee", None, **options)
    air = _run(tmp_path / "subgrid", mesh, match_yee=True, **options)
    for expected, actual, limit in zip(reference, air, (0.03, inner_limit)):
        assert np.linalg.norm(actual - expected) < limit * np.linalg.norm(expected)


def _single_cell_mesh(tmp_path):
    """Fix the six tetrahedra in one 3 mm Yee cell independently of the Gmsh version."""
    mesh, _, _ = _nonmatching_box(4)
    vertices = 42 + (mesh["vertices"] - 2) * 1.5
    path = tmp_path / "cell.msh"
    with path.open("w") as f:
        print("$MeshFormat\n2.2 0 8\n$EndMeshFormat", file=f)
        print('$PhysicalNames\n2\n2 1 "yee"\n3 2 "core"\n$EndPhysicalNames', file=f)
        print("$Nodes\n8", file=f)
        for i, xyz in enumerate(vertices, 1):
            print(i, *xyz, file=f)
        print("$EndNodes\n$Elements\n18", file=f)
        for i, tri in enumerate(mesh["tri"], 1):
            print(i, 2, 2, 1, 1, *(tri + 1), file=f)
        for i, tet in enumerate(mesh["tet"], 13):
            if np.linalg.det(vertices[tet[1:]] - vertices[tet[0]]) < 0:
                tet[[0, 1]] = tet[[1, 0]]
            print(i, 4, 2, 2, 2, *(tet + 1), file=f)
        print("$EndElements", file=f)
    return path


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("integrator", ["auto", "verlet"])
def test_full_courant_high_permittivity_p4_subgrid(tmp_path, integrator):
    # The slow dielectric alone allows one substep, which destabilizes Verlet.
    fields = _run(
        tmp_path / "high_er",
        _single_cell_mesh(tmp_path),
        p=4,
        material="core",
        subgrid_er=625,
        iterations=100,
        timestep_factor=1.0,
        time_integrator=integrator,
    )
    with h5py.File(tmp_path / "high_er.h5") as out:
        attrs = out["dgtd"].attrs
        assert attrs["substeps_per_half_step"] >= 2
        assert attrs["dt"] <= attrs["edge_dt_limit"]
    for ez in fields:
        assert np.max(abs(ez[-20:])) < np.max(abs(ez[:-20])) < 1e3


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("single_cell", [False, True], ids=["vacuum", "high_er"])
def test_full_courant_subgrid_exchange_cpu_cuda(tmp_path, gpu_device, single_cell):
    options = dict(timestep_factor=1.0)
    if single_cell:
        mesh = _single_cell_mesh(tmp_path)
        options.update(p=4, material="core", subgrid_er=625)
    else:
        geo = tmp_path / "box.geo"
        geo.write_text(BOX)
        mesh = _run(tmp_path / "box", geo, geometry_only=True, match_yee=True)
        options.update(match_yee=True)
    cpu = _run(tmp_path / "cpu", mesh, **options)
    cuda = _run(tmp_path / "cuda", mesh, gpu=gpu_device, **options)
    for name in ("cpu", "cuda"):
        with h5py.File(tmp_path / f"{name}.h5") as h:
            assert h["dgtd"].attrs["exchange_filter_s2"] > 0
    for expected, actual in zip(cpu, cuda):
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10 * np.max(abs(expected)))


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_subgrid_quartic_vacuum_cpu_cuda(tmp_path, gpu_device):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    options = dict(p=4, iterations=50)
    cpu = _run(tmp_path / "cpu", geo, **options)
    cuda = _run(tmp_path / "cuda", geo, gpu=gpu_device, **options)
    for expected, actual in zip(cpu, cuda):
        assert np.linalg.norm(expected) > 1e-6
        np.testing.assert_allclose(
            actual, expected, rtol=1e-8, atol=1e-10 * np.max(np.abs(expected))
        )


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_pulse_through_gmsh_box_and_scattering_back_to_yee(tmp_path):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    reference = _run(tmp_path / "yee", None)
    background = _run(tmp_path / "air", geo)
    glass = _run(tmp_path / "glass", geo, material="glass")
    for ref, air, dielectric in zip(reference, background, glass):
        assert np.linalg.norm(ref) > 0
        assert np.linalg.norm(air - ref) / np.linalg.norm(ref) < 0.15
        assert np.linalg.norm(dielectric - air) / np.linalg.norm(air) > 0.04


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_conductive_subgrid_attenuates_the_transmitted_pulse(tmp_path):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    glass = _run(tmp_path / "glass", geo, material="glass", iterations=160)
    lossy = _run(tmp_path / "lossy", geo, material="lossy_glass", iterations=160)
    for expected, attenuated in zip(glass, lossy):
        assert 0 < np.linalg.norm(attenuated) < np.linalg.norm(expected)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_conductive_subgrid_cpu_cuda(tmp_path, gpu_device):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    cpu = _run(tmp_path / "cpu", geo, material="lossy_glass")
    cuda = _run(tmp_path / "cuda", geo, material="lossy_glass", gpu=gpu_device)
    for expected, actual in zip(cpu, cuda):
        assert np.linalg.norm(expected) > 1e-6
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10 * np.max(abs(expected)))


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_opaque_pec_hole_in_gmsh_volume(tmp_path):
    geo = tmp_path / "hollow.geo"
    geo.write_text(
        """
        SetFactory("OpenCASCADE");
        Box(1) = {36,36,36,12,12,12};
        Box(2) = {39,39,39,6,6,6};
        air() = BooleanDifference{ Volume{1}; Delete; }{ Volume{2}; Delete; };
        metal_sides() = Surface In BoundingBox{38.999,38.999,38.999,45.001,45.001,45.001};
        box_sides() = Surface In BoundingBox{35.999,35.999,35.999,48.001,48.001,48.001};
        box_sides() -= metal_sides();
        Physical Volume("core") = {air()};
        Physical Surface("yee") = {box_sides()};
        Physical Surface("coating") = {metal_sides()};
        Mesh.MeshSizeMin = 6;
        Mesh.MeshSizeMax = 6;
        """
    )
    exterior, inside_metal = _run(tmp_path / "hole", geo, wall="pec", iterations=65)
    reference, inside_air = _run(tmp_path / "baseline", None, iterations=65)
    assert np.max(np.abs(inside_air)) > 1e-6
    np.testing.assert_array_equal(inside_metal, 0)
    assert np.linalg.norm(exterior - reference) > 0.01 * np.linalg.norm(reference)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("sizing", [None, 15e9], ids=["cad", "physics"])
def test_p4_subgrid_subcycling_cpu_cuda(tmp_path, gpu_device, sizing):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    options = dict(p=4, material="glass", iterations=45, mesh_sizing=sizing)
    cpu = _run(tmp_path / "cpu", geo, **options)
    gpu = _run(tmp_path / "cuda", geo, gpu=gpu_device, **options)
    for expected, actual in zip(cpu, gpu):
        assert np.max(np.abs(expected)) > 1e-6
        np.testing.assert_allclose(
            actual, expected, rtol=1e-8, atol=1e-10 * np.max(np.abs(expected))
        )


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("sizing", [None, 12e9])
def test_gmsh_matching_faces_and_geometry_only_roundtrip(tmp_path, sizing):
    geo = tmp_path / "sheet.geo"
    geo.write_text(SHEET)
    result = _run(
        tmp_path / "mesh", geo, wall="pmc", match_yee=True, geometry_only=True, mesh_sizing=sizing
    )
    assert result.is_file()
    _run(
        tmp_path / "mesh_solve",
        result,
        wall="pmc",
        match_yee=True,
        iterations=3,
        mesh_sizing=sizing,
    )
    with h5py.File(tmp_path / "mesh_solve.h5") as h5:
        group = h5["dgtd"]
        assert group.attrs["mesh_mode"] == "imported" and "mesh_sizing" not in group.attrs
        names = list(group["tri_names"].asstr()[:])
        triangles = group["tri"][...][group["tri_group"][:] == names.index("yee")]
        assert len(triangles) == 6 * 4 * 4 * 2
        coords = group["vertices"][...][triangles] / 0.003
        np.testing.assert_allclose(coords, np.rint(coords), rtol=0, atol=1e-12)
        assert np.max(np.ptp(coords, axis=1)) < 1 + 1e-12


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("method", ["auto", "verlet"])
def test_subgrid_fitted_impedance_sheet_relative_to_pec(tmp_path, method):
    geo = tmp_path / "sheet.geo"
    geo.write_text(SHEET)
    # Resolve the small copper response against PEC with identical clocks,
    # mesh and volume fluxes.
    options = dict(iterations=160, timestep_factor=0.5, time_integrator=method)
    copper = _run(tmp_path / "copper", geo, wall="copper", **options)
    pec = _run(tmp_path / "pec", geo, wall="pec", **options)
    with h5py.File(tmp_path / "copper.h5") as fitted, h5py.File(tmp_path / "pec.h5") as control:
        assert fitted.attrs["dt"] == control.attrs["dt"]
        assert fitted["dgtd"].attrs["dt"] == control["dgtd"].attrs["dt"]
        assert fitted["dgtd"].attrs["mesh_sha256"] == control["dgtd"].attrs["mesh_sha256"]
    for actual, reference in zip(copper, pec):
        assert np.linalg.norm(actual - reference) > 1e-6 * np.linalg.norm(reference)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("method", ["verlet", "lts-verlet"])
def test_two_sided_fitted_copper_cpu_cuda_and_reused_mesh(tmp_path, gpu_device, method):
    geo = tmp_path / "sheet.geo"
    geo.write_text(SHEET)
    options = dict(wall="copper", iterations=60, p=2, time_integrator=method)
    cpu = _run(tmp_path / "cpu", geo, **options)
    cuda = _run(tmp_path / "cuda", geo, gpu=gpu_device, n=2, **options)
    for expected, actual in zip(cpu, cuda):
        assert np.max(np.abs(expected)) > 1e-6
        np.testing.assert_allclose(
            actual, expected, rtol=1e-8, atol=1e-10 * np.max(np.abs(expected))
        )
    with h5py.File(tmp_path / "cuda1.h5") as first, h5py.File(tmp_path / "cuda2.h5") as second:
        np.testing.assert_array_equal(first["rxs/rx2/Ez"][:], second["rxs/rx2/Ez"][:])


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("method", ["verlet", "lts-verlet"])
def test_two_sided_fitted_copper_metal(tmp_path, metal_dgtd_device, method):
    geo = tmp_path / "sheet.geo"
    # A short interior edge creates a real tier split away from the copper,
    # whose adjacent tetrahedra stay on the fine clock.
    refinement = "Point(99)={38,38,38}; Point(100)={38.5,38,38}; Point{99,100} In Volume{1};\n"
    geo.write_text(SHEET + (refinement if method == "lts-verlet" else ""))
    options = dict(wall="copper", iterations=100, time_integrator=method)
    cpu = _run(tmp_path / "cpu", geo, **options)
    metal = _run(tmp_path / "metal", geo, metal=True, **options)
    with h5py.File(tmp_path / "cpu.h5") as host, h5py.File(tmp_path / "metal.h5") as h5:
        assert h5["dgtd"].attrs["mesh_sha256"] == host["dgtd"].attrs["mesh_sha256"]
        if method == "lts-verlet":
            strides = h5["dgtd/element_time_stride"][:]
            assert np.max(strides) > 1
            np.testing.assert_array_equal(strides, host["dgtd/element_time_stride"][:])
    for expected, actual in zip(cpu, metal):
        assert np.max(abs(expected)) > 1e-6
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5 * np.max(abs(expected)))


def _matched_box(monkeypatch, order=2, *, pad=4, cells=4):
    mesh, grid, spec = _nonmatching_box(order)
    mesh["vertices"] = (mesh["vertices"] - 2) * (cells / 2) + pad
    shape = (2 * pad + cells + 1,) * 3
    grid.Ex, grid.Hx = np.zeros(shape), np.zeros(shape)
    grid.ID = np.full((6, *shape), 2, dtype=np.uint32)
    grid.solid = np.full(shape, 2)
    grid.size = np.array(shape) - 1
    grid.maxpoles = 0
    grid.updatecoeffsE = np.ones((3, 5))
    grid.updatecoeffsH = np.ones((3, 5))
    monkeypatch.setattr(gprMax.config, "m0", 1.0)
    monkeypatch.setattr(gprMax.config, "e0", 1.0)
    grid.dt = 1 / (gprMax.config.c * np.sqrt(3))
    spec.interface_matching = "compact"
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    op.wall[:, :, 0][op.plus[:, :, 0] >= 0] = -1
    return grid, op


@pytest.mark.parametrize("profile", ["compact", *gprMax.dgtd.BROADBAND_PROFILES])
@pytest.mark.parametrize("order", (1, 2, 3, 4))
def test_matched_power_and_exchange(monkeypatch, order, profile):
    grid, op = _matched_box(monkeypatch, order)
    grid.dgtd.interface_matching = profile
    monkeypatch.setattr(gprMax.config, "c", 1.0)
    dt = 1 / np.sqrt(3)
    grid.dt = dt
    link = YeeCoupling(op, grid, 1.0)
    omega = link.prepare_exchange(op, dt)
    rng = np.random.default_rng(8921)
    edges = rng.normal(size=link.edge_ids.size)
    boundary = rng.normal(size=link.h_ids.size)
    volume = rng.normal(size=op.size)
    trace = np.zeros(link.drive.shape[0])
    rate = np.zeros_like(volume)
    kernel = OpenMP(1).maxwell(op, volume, trace, np.zeros(24 * op.k * op.nf), rate)
    kernel()
    previous = rate.copy()
    trace[:] = link.drive @ edges
    kernel()
    det = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
    dg = np.einsum(
        "k,kic,ij,kjc->",
        det,
        volume.reshape(op.k, op.n, 6),
        op.ref.mass,
        (rate - previous).reshape(op.k, op.n, 6),
    )
    e, h = link.storage.e, link.storage.h
    me = e.mass[e.indices(link.edge_ids)]
    mh = h.mass[h.indices(link.h_ids)]
    np.testing.assert_allclose((edges * me) @ (link.feedback @ volume), -dg, atol=3e-12)
    work = (edges * me) @ (link.curl @ boundary)
    returned = (boundary * mh) @ (link.faraday_shared @ edges)
    np.testing.assert_allclose(work, -returned, atol=2e-13)
    assert min(e.mass.min(), h.mass.min()) > 0
    assert 0 <= link.filter_weight * omega**2 <= 1 + 1e-15
    if link.filter_weight:
        np.testing.assert_allclose(link.magnetic_lift @ edges, rate - previous, atol=2e-12)
        gram = -(link.curl @ link.faraday_shared + link.feedback @ link.magnetic_lift)
        np.testing.assert_allclose(omega**2, abs(gram).sum(axis=1).max(), rtol=3e-14)


@pytest.mark.parametrize("magnetic", (False, True))
def test_phase_mass_update_against_direct_solve(monkeypatch, magnetic):
    """Check signs, scatter addresses and the full line solve on both staggerings."""
    grid, op = _matched_box(monkeypatch, cells=8)
    grid.dgtd.interface_matching = "broadband-phase"
    monkeypatch.setattr(gprMax.config, "c", 1.0)
    grid.dt = 1 / np.sqrt(3)
    link = YeeCoupling(op, grid, 1.0)
    storage = link.storage.h if magnetic else link.storage.e
    rng = np.random.default_rng(1539)
    source, target = ("E", "H") if magnetic else ("H", "E")
    other, field = rng.normal(size=(2, 3, *grid.Ex.shape))
    for i, axis in enumerate("xyz"):
        setattr(grid, source + axis, other[i])
        setattr(grid, target + axis, field[i])

    def difference(values, axis):
        return values - np.roll(values, -1 if magnetic else 1, axis=axis)

    rate = np.empty_like(field)
    for i in range(3):
        a, b = (i + 1) % 3, (i + 2) % 3
        rate[i] = difference(other[b], a) - difference(other[a], b)
    ids = storage.lines
    diagonal = storage.mass[storage.indices(ids.ravel())].reshape(ids.shape)
    expected = field.copy()
    for j, block in enumerate(storage.additions):
        keep = storage.groups == j
        u = storage.projection[keep]
        mass = np.diag(diagonal[keep].ravel()) + np.kron(u @ u.T, block)
        dest = ids[keep].ravel()
        expected.ravel()[dest] += np.linalg.solve(mass, rate.ravel()[dest])
    field.ravel()[ids] += rate.ravel()[ids] / diagonal
    for action in storage.bind_lines(grid, link, OpenMP(1), magnetic):
        action()
    np.testing.assert_allclose(field, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("side", (-1, 1))
def test_three_row_staggered_weights_and_host_lookup(monkeypatch, axis, side):
    grid, op = _matched_box(monkeypatch)
    from gprMax.dgtd.matching import SPATIAL

    physical = grid.ID.copy()
    link = YeeCoupling(op, grid, 1.0)
    link.prepare_exchange(op, 0.5)
    table = link.storage.bulk(grid, link)
    np.testing.assert_array_equal(physical, grid.ID)
    np.testing.assert_array_equal(grid.updatecoeffsE, 1.0)
    np.testing.assert_array_equal(grid.updatecoeffsH, 1.0)
    face = link.lo[axis] if side < 0 else link.hi[axis]
    for j, (c, m, r, b) in enumerate(SPATIAL):
        for magnetic in (False, True):
            storage = link.storage.h if magnetic else link.storage.e
            fast = link.h_ids if magnetic else link.edge_ids
            coeff = table.updatecoeffsH if magnetic else table.updatecoeffsE
            for component in range(3):
                integer = (component == axis) == magnetic
                coord = np.full(3, 6)
                coord[axis] = face + side * j - int(not integer and side < 0)
                idx = np.ravel_multi_index((component, *coord), (3, *grid.Ex.shape))
                i = storage.indices(np.array([idx]))[0]
                fraction = 0.5 if integer and j == 0 else 1.0
                expected = (
                    (fraction**2 / r if integer else m) if magnetic else (c if integer else 1 / b)
                )
                assert storage.mass[i] == pytest.approx(expected)
                row = coeff[table.ID[(component + 3 * magnetic, *coord)]]
                np.testing.assert_allclose(row[1:4], 0 if idx in fast else 1 / expected)
                assert row[0] == 1
    shared = np.ravel_multi_index((0, 5, 4, 4), (3, *grid.Ex.shape))
    storage = link.storage.e
    edge = storage.indices(np.array([shared]))[0]
    assert storage.fraction[edge] == 0.75
    assert storage.mass[edge] == pytest.approx(0.25 + SPATIAL[0, 0])


@pytest.mark.parametrize(
    "obstacle",
    [
        "solid", "staggered", "outer-E", "outer-H", "source", "frill",
        "tfsf", "port", "impedance", "ntff", "pml", "sar",
    ],
)
def test_three_row_checks_whole_shell_and_reused_grid(monkeypatch, obstacle):
    grid, op = _matched_box(monkeypatch)
    link = YeeCoupling(op, grid, 1.0)
    coord = np.array([1, 6, 6])
    if obstacle == "solid":
        grid.solid[2, 6, 6] = 0
    elif obstacle == "staggered":
        grid.ID[0, 1, 6, 6] = 0
    elif obstacle == "outer-E":
        # Last Faraday curl needs unweighted Ey on x = lo - 3.
        index = np.ravel_multi_index((1, 1, 6, 6), grid.ID[:3].shape)
        assert index not in link.storage.e.ids
        grid.ID[1, 1, 6, 6] = 0
    elif obstacle == "outer-H":
        # Unweighted Hz read by Ex at the edge of the exterior prism.
        index = np.ravel_multi_index((2, 1, 3, 6), grid.ID[3:].shape)
        assert index not in link.storage.h.ids
        grid.ID[5, 1, 3, 6] = 0
    elif obstacle == "source":
        grid.hertziandipoles = [SimpleNamespace(coord=coord)]
    elif obstacle == "frill":
        grid.magneticfrillsources = [
            SimpleNamespace(coord=coord - [1, 0, 0], _drive_terms=[(1, *coord, 1.0, 0.0)])
        ]
    elif obstacle == "tfsf":
        grid.discreteplanewaves = [SimpleNamespace(corners=[1, 0, 0, 12, 12, 12])]
    elif obstacle == "port":
        grid.eigenmodereceivers = [
            SimpleNamespace(
                normal_axis=0,
                plane_index=1,
                transverse_axes=(1, 2),
                transverse_start=(2, 2),
                transverse_stop=(10, 10),
            )
        ]
    elif obstacle == "impedance":
        grid.impedance_surfaces = SimpleNamespace(edge_info=np.array([[1, *coord]]))
    elif obstacle == "ntff":
        grid.ntff_surface_specs = {"test": SimpleNamespace(lower=(1, 0, 0), upper=(12, 12, 12))}
    elif obstacle == "pml":
        grid.pmls["internal_specs"] = [SimpleNamespace(xs=0, ys=0, zs=0, xf=2, yf=10, zf=10)]
    elif obstacle == "sar":
        grid.sar_monitors = [SimpleNamespace(sampling_cells=coord[None, :])]
    with pytest.raises(ValueError, match="Yee|DGTD|three-row|PML"):
        link.check_ownership(grid)
    grid.dgtd.interface_matching = "auto"
    grid.dgtd.time_integrator = "verlet"
    grid.dt = 1 / (gprMax.config.c * np.sqrt(3))
    fallback = YeeCoupling(op, grid, 1.0)
    assert fallback.profile == "none" and fallback.storage is None and fallback.halo == 1
    assert fallback.can_reuse(grid) == (obstacle not in ("source", "frill"))
    grid.dgtd.interface_matching = "none"
    assert YeeCoupling(op, grid, 1.0).halo == 1


def test_auto_rechecks_moving_sources_and_never_bypasses_whitney_checks(monkeypatch):
    grid, op = _matched_box(monkeypatch)
    grid.dgtd.interface_matching = "auto"
    grid.dgtd.time_integrator = "verlet"
    grid.dt = 1 / (gprMax.config.c * np.sqrt(3))
    link = YeeCoupling(op, grid, 1.0)
    assert link.profile == "broadband" and link.can_reuse(grid)
    grid.hertziandipoles = [SimpleNamespace(coord=np.array([0, 6, 6]))]
    assert not link.can_reuse(grid)
    compact = YeeCoupling(op, grid, 1.0)
    assert compact.profile == "compact" and compact.trace_type == "whitney"
    assert "broadband unavailable" in compact.selection_reason
    grid.hertziandipoles.clear()
    assert not compact.can_reuse(grid)
    assert YeeCoupling(op, grid, 1.0).profile == "broadband"
    grid.hertziandipoles = [SimpleNamespace(coord=np.array([2, 6, 6]))]
    assert not link.can_reuse(grid)
    outside = YeeCoupling(op, grid, 1.0)
    assert outside.profile == "none"
    grid.hertziandipoles.clear()
    assert not outside.can_reuse(grid)
    assert YeeCoupling(op, grid, 1.0).profile == "broadband"
    grid.dgtd_hsg_bounds = [(np.zeros(3), np.full(3, 2))]
    assert YeeCoupling(op, grid, 1.0).profile == "none"
    grid.dgtd_hsg_bounds = [(np.zeros(3), np.full(3, 3))]
    with pytest.raises(ValueError, match="one-cell"):
        YeeCoupling(op, grid, 1.0)
    grid.dgtd_hsg_bounds = []
    grid.hertziandipoles = [SimpleNamespace(coord=np.array([3, 6, 6]))]
    with pytest.raises(ValueError, match="Place Yee sources"):
        YeeCoupling(op, grid, 1.0)


def test_auto_uses_available_space_and_host_geometry(monkeypatch):
    grid, op = _matched_box(monkeypatch, pad=3)
    grid.dgtd.interface_matching = "auto"
    grid.dgtd.time_integrator = "verlet"
    grid.dt = 1 / (gprMax.config.c * np.sqrt(3))
    assert YeeCoupling(op, grid, 1.0).profile == "compact"
    grid.pmls["thickness"]["x0"] = 1
    assert YeeCoupling(op, grid, 1.0).profile == "none"
    grid.pmls["thickness"]["x0"] = 0
    grid.dl[1] = 0.5
    op.vertices[:, 1] *= 0.5
    assert YeeCoupling(op, grid, 1.0).profile == "none"


def test_three_row_clearance_and_cubic_cells(monkeypatch):
    grid, op = _matched_box(monkeypatch, pad=3)
    assert YeeCoupling(op, grid, 1.0).halo == 3
    dt = grid.dt
    grid.dt *= 0.9
    with pytest.raises(ValueError, match="full Courant"):
        YeeCoupling(op, grid, 1.0)
    grid.dt = dt
    grid.pmls["thickness"]["x0"] = 1
    with pytest.raises(ValueError, match="three exterior"):
        YeeCoupling(op, grid, 1.0)
    grid.dl[1] = 2.0
    with pytest.raises(ValueError, match="cubic"):
        YeeCoupling(op, grid, 1.0)
    grid, op = _matched_box(monkeypatch, pad=1)
    grid.dgtd.interface_matching = "none"
    assert YeeCoupling(op, grid, 1.0).halo == 1


@pytest.mark.parametrize("dx", [1e-3, 3e-7, 1e-8, 1e-9])
@pytest.mark.parametrize("profile", ["auto", "compact", "broadband"])
def test_matching_accepts_rounded_courant_step(monkeypatch, dx, profile):
    """FDTDGrid floors dt to 27 decimal places, a large relative change for small cells."""
    grid, op = _matched_box(monkeypatch)
    grid.dgtd.interface_matching = profile
    grid.dgtd.time_integrator = "verlet"
    grid.dl = np.full(3, dx)
    grid.dx = grid.dy = grid.dz = dx
    op.vertices *= dx
    monkeypatch.setattr(gprMax.config, "get_model_config", lambda: SimpleNamespace(mode="3D"))
    constants = SimpleNamespace(em_consts={"c": gprMax.config.c})
    monkeypatch.setattr(gprMax.config, "sim_config", constants, raising=False)
    FDTDGrid.calculate_dt(grid)
    assert YeeCoupling(op, grid, 1.0).profile == ("broadband" if profile == "auto" else profile)

    # A deliberately reduced step must still be rejected at every cell size.
    grid.dt *= 1 - 1e-6
    if profile == "auto":
        assert YeeCoupling(op, grid, 1.0).profile == "none"
    else:
        with pytest.raises(ValueError, match="full Courant"):
            YeeCoupling(op, grid, 1.0)


@pytest.mark.parametrize("profile", gprMax.dgtd.BROADBAND_PROFILES)
def test_broadband_footprint_and_clock(monkeypatch, profile):
    grid, op = _matched_box(monkeypatch, pad=4)
    grid.dgtd.interface_matching = profile
    monkeypatch.setattr(gprMax.config, "c", 1.0)
    grid.dt = 1 / np.sqrt(3)
    link = YeeCoupling(op, grid, 1.0)
    assert link.halo == 4
    grid.solid[0, 6, 6] = 0
    with pytest.raises(ValueError, match="4 cells deep"):
        YeeCoupling(op, grid, 1.0)
    grid.solid[0, 6, 6] = link.background_id
    grid.pmls["thickness"]["x0"] = 1
    with pytest.raises(ValueError, match="four exterior"):
        YeeCoupling(op, grid, 1.0)
    grid.pmls["thickness"]["x0"] = 0
    grid.dt *= 0.9
    with pytest.raises(ValueError, match="full Courant"):
        YeeCoupling(op, grid, 1.0)


@pytest.mark.parametrize("name, value", [
    ("maxpoles", 1), ("poles", 1), ("directional_materials", [2, 3, 4]),
    ("er", 0), ("mr", -1), ("er", np.nan),
])
def test_three_row_rejects_unsupported_background(monkeypatch, name, value):
    grid, op = _matched_box(monkeypatch)
    setattr(grid if name == "maxpoles" else grid.materials[0], name, value)
    reason = "nondispersive" if name in ("maxpoles", "poles") else "passive isotropic"
    with pytest.raises(ValueError, match=reason):
        YeeCoupling(op, grid, 1.0)


@pytest.mark.parametrize("profile", ["compact", *gprMax.dgtd.BROADBAND_PROFILES])
@pytest.mark.parametrize("conductivity", ["se", "sm"])
def test_explicit_matching_requires_lossless_exterior(monkeypatch, profile, conductivity):
    grid, op = _matched_box(monkeypatch)
    grid.dgtd.interface_matching = profile
    setattr(grid.materials[0], conductivity, 1e-5)
    with pytest.raises(ValueError, match="lossless exterior"):
        YeeCoupling(op, grid, 1.0)


@pytest.mark.parametrize("er, mr", [(4, 1), (1, 2)])
def test_explicit_matching_requires_vacuum(monkeypatch, er, mr):
    grid, op = _matched_box(monkeypatch)
    grid.materials[0].er, grid.materials[0].mr = er, mr
    with pytest.raises(ValueError, match="vacuum"):
        YeeCoupling(op, grid, 1.0)
