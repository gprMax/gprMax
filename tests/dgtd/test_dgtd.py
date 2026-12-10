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
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from gprMax.materials import Material
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.coupling import YeeCoupling
from gprMax.dgtd.lts import ABSchedule, ABStepper
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.reference import ReferenceTet
from gprMax.dgtd.rk4 import RK_A, RK_B, RK_C
from gprMax.dgtd.runtime import DGTDRuntime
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


def test_ab_schedule_honours_local_limits_and_groups_yee_edges():
    op = SimpleNamespace(
        k=4, dt_limit=0.13, dt_limits=np.array([0.13, 0.24, 0.26, 0.4]), yee=[(2, 0), (3, 1)]
    )
    plan = ABSchedule(op, 1.0, np.inf, True)
    assert plan.steps == 8 and plan.dt == 0.125 and plan.edges_slow
    np.testing.assert_array_equal(plan.strides, [1, 1, 2, 2])
    op.yee.append((1, 2))
    assert not ABSchedule(op, 1.0, np.inf, True).edges_slow
    op.yee = [(3, 0)]
    np.testing.assert_array_equal(ABSchedule(op, 1.0, 0.16, True).strides, [1, 1, 2, 1])
    assert ABSchedule(op, 0.125, np.inf, True).steps == 1
    uniform = ABSchedule(op, 1.0, np.inf, False)
    assert uniform.dt == plan.dt
    assert np.all(uniform.strides == 1)


@pytest.mark.parametrize("strides", [(1, 1), (1, 2), (2, 1)])
def test_ab3_temporal_order_against_exact_semidiscrete_maxwell(strides, record_testsuite_property):
    from scipy.linalg import expm

    op = _two_tets(2, "pec")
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
    for count in (32, 64, 128):
        state[:] = initial
        h = end / count
        plan = SimpleNamespace(dt=h, steps=2, strides=np.array(strides), edges_slow=False)
        stepper = ABStepper(backend, op, None, plan, state, rhs, trace, flux, None, wall)
        stage = backend.integrator(state, backend.zeros(op.size), rhs)

        def rk_tick():
            for s, (a, b) in enumerate(zip(RK_A, RK_B)):
                evaluate(s)
                stage(a, b, h)

        for _ in range(count // 2):
            stepper.half_step(rk_tick)
        errors.append(np.linalg.norm(state - exact))
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    record_testsuite_property(f"ab3_temporal_orders_{strides[0]}_{strides[1]}", orders.tolist())
    assert np.min(orders) > 2.85, (errors, orders)


def test_mixed_rate_face_returns_same_integrated_star_on_both_sides():
    op = _two_tets(3, "pmc")
    op.medium[1] = (0.25, 1, 0, 0, 0.5)
    backend = OpenMP(1)
    state = np.random.default_rng(932).standard_normal(op.size)
    flux = backend.zeros(4 * op.k * op.nf * 6)
    plan = SimpleNamespace(dt=0.001, steps=2, strides=np.array([1, 2]), edges_slow=False)
    stepper = ABStepper(
        backend,
        op,
        None,
        plan,
        state,
        backend.zeros(op.size),
        backend.zeros(1),
        flux,
        None,
        [backend.zeros(1), backend.zeros(1)],
    )
    # Supply constant prehistory at each tier, then exercise two unequal fine steps.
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
    stepper.groups[2][1].append(lambda: record(1))
    stepper.half_step(lambda: pytest.fail("Unexpected RK startup"))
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
    plan = SimpleNamespace(dt=h, steps=2, strides=np.array([1, 2]), edges_slow=False)
    stepper = ABStepper(
        backend, op, None, plan, state, backend.zeros(op.size), trace, flux, None, wall
    )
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
    "p,strides,steps,edges_slow",
    [(1, (1, 1), 1, False), (2, (1, 2), 6, False), (3, (2, 2), 2, True), (4, (2, 1), 2, True)],
)
def test_cooperative_cuda_ab_matches_all_field_and_wall_states(
    p, strides, steps, edges_slow, gpu_device, monkeypatch
):
    """Exercise both bank parities, float Yee imports, and all nodes and wall histories."""
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule
    from scipy.sparse import csr_matrix, eye, hstack

    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA
    from gprMax.dgtd.cuda_ab import CudaABStepper

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    wall = SurfaceImpedanceModel("wall", A=[[-4.0]], B=[2.0], C=[0.8], D=0.3)
    op = _two_tets(p, wall)
    op.medium[1, 2:4] = (0.03, 0.01)
    plan = SimpleNamespace(dt=0.0005, steps=steps, strides=np.array(strides), edges_slow=edges_slow)
    op.prepare_walls(plan.dt, RK_C)
    initial = np.random.default_rng(912).uniform(-1, 1, op.size + 3)
    link = SimpleNamespace(
        drive=eye(3, format="csr"),
        feedback=hstack((csr_matrix((3, op.size)), -eye(3)), format="csr"),
    )
    ids = np.arange(3, dtype=np.int64)

    def integrate(backend, grid=None):
        state = backend.buffer(initial.copy())
        rhs, residual = (backend.zeros(state.size) for _ in range(2))
        trace, forcing = backend.zeros(3), backend.zeros(3)
        flux = backend.zeros(4 * op.k * op.nf * 6) if grid is None else None
        storage = [backend.zeros(op.history_size) for _ in range(2)]
        evaluate = backend.maxwell(op, state, trace, flux, rhs, storage)
        update = backend.integrator(state, residual, rhs)
        edge_rhs = backend.matrix(link.feedback, state, rhs[op.size :], forcing)
        if grid is not None:
            step = CudaABStepper(backend, op, link, plan, state, rhs, trace, forcing, storage)
            read = step.edge_reader(grid, ids, state[op.size :])
        else:
            step = ABStepper(backend, op, link, plan, state, rhs, trace, flux, forcing, storage)

        def rk_tick():
            for i, (a, b) in enumerate(zip(RK_A, RK_B)):
                evaluate(i)
                edge_rhs()
                update(a, b, plan.dt)
            evaluate(5)

        for half in range(11):
            if half % 2 == 0:
                imported = np.cos(ids + half).astype(np.float32)
                if grid is None:
                    state[op.size :] = imported
                else:
                    for i, axis in enumerate("xyz"):
                        getattr(grid, "E" + axis + "_dev").set(imported[i : i + 1])
                    read()
            step.half_step(rk_tick)
        return [array.get() if grid is not None else array.copy() for array in (state, *storage)]

    reference = integrate(OpenMP(1))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(1, dtype=np.float32))
        for axis in "xyz":
            setattr(grid, "E" + axis + "_dev", gpuarray.zeros(1, dtype=np.float32))
        actual = integrate(CUDA(SimpleNamespace(grid=grid, source_module=SourceModule)), grid)
        for host, device in zip(reference, actual):
            np.testing.assert_allclose(device, host, rtol=2e-11, atol=2e-13)
        if p == 2:
            eager = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
            eager.graph_driver = None
            for host, device in zip(reference, integrate(eager, grid)):
                np.testing.assert_allclose(device, host, rtol=2e-11, atol=2e-13)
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
        local_to_global=lambda coord: coord,
        materials=[air],
        ID=np.full((6, 7, 7, 7), 2),
        solid=np.full((7, 7, 7), 2),
        Ex=np.zeros((7, 7, 7)),
        Hx=np.zeros((7, 7, 7)),
        n_boundary_cells_x=0,
        n_boundary_cells_y=0,
        n_boundary_cells_z=0,
        nwx=6,
        nwy=6,
        nwz=6,
        pmls={"internal_specs": []},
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


def test_nonmatching_yee_interface_cancels_discrete_power():
    mesh, grid, spec = _nonmatching_box(4)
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
    yee_power = (exterior_fraction * edges) @ (link.feedback @ np.r_[fields, edges])
    assert abs(dg_power) > 1e-4
    np.testing.assert_allclose(dg_power, -yee_power, rtol=1e-12)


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


@pytest.mark.parametrize("order", (1, 2, 3, 4))
def test_characteristic_port_dissipates_only_projected_electric_jump(order):
    mesh, grid, spec = _nonmatching_box(order)
    # Different impedances on adjacent faces also exercise edge/corner assembly.
    glass = Material(3, "glass")
    glass.er = 4.0
    grid.materials.append(glass)
    mesh["tet_names"] = np.array(["air", "glass"])
    mesh["tet_group"][1::2] = 1
    rng = np.random.default_rng(703)
    powers = []
    for method in ("alternating", "characteristic"):
        spec.interface_flux = method
        op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
        link = YeeCoupling(op, grid, 1.0)
        if not powers:
            u = rng.normal(size=(op.k, op.n, 6))
            e = rng.normal(size=len(link.edge_ids))
        projected = link.drive @ e
        rhs = np.zeros(op.size)
        OpenMP(1).maxwell(op, u.ravel(), projected, np.zeros(op.k * 4 * op.nf * 6), rhs)()
        jac = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
        medium = np.repeat(1 / op.medium[:, :2], 3, axis=1)
        dg = np.einsum("k,kc,kic,ij,kjc->", jac, medium, u, op.ref.mass, rhs.reshape(u.shape))
        axis, *xyz = np.unravel_index(link.edge_ids, (3, *grid.Ex.shape))
        side = ((np.array(xyz) == 2) | (np.array(xyz) == 4)) & (np.arange(3)[:, None] != axis)
        mass = 1 - 0.5 ** side.sum(0)
        powers.append(dg + (mass * e) @ (link.feedback @ np.r_[u.ravel(), e]))
    loss = 0.0
    for ix, (k, f) in enumerate(op.yee):
        n = op.faces[k, f, :3]
        electric = u[k, op.ref.faces[f], :3]
        jump = electric - (electric @ n)[:, None] * n - projected.reshape(-1, op.nf, 3)[ix]
        loss += (
            jac[k]
            * op.faces[k, f, 3]
            * np.sum(jump * (op.ref.triangle.mass @ jump))
            / op.medium[k, 4]
        )
    assert powers[0] <= 0 and loss > 0
    np.testing.assert_allclose(powers[1] - powers[0], -loss, rtol=3e-12)


@pytest.mark.parametrize("method", ("rk4", "lts-ab3"))
def test_symmetric_exchange_matches_leapfrog_work_per_yee_step(method):
    mesh, grid, spec = _nonmatching_box(2)
    spec.interface_flux, spec.interface_time = "characteristic", "symmetric"
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    link = YeeCoupling(op, grid, 1.0)
    grid.dt = 0.04
    dt = grid.dt / 16
    plan = None if method == "rk4" else ABSchedule(op, grid.dt / 2, dt, True)
    op.prepare_walls(dt, RK_C)
    grid.dgtd_region = gprMax.SubGridDGTD()
    grid.dgtd_geometry = SimpleNamespace(op=op, link=link, steps=8, dt=dt, ab=plan)
    rng = np.random.default_rng(19)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        setattr(grid, name, rng.normal(size=grid.Ex.shape))
    runtime = DGTDRuntime(grid, OpenMP(1))
    runtime.state[: op.size] = rng.normal(size=op.size)
    axis, *xyz = np.unravel_index(link.edge_ids, (3, *grid.Ex.shape))
    side = ((np.array(xyz) == 2) | (np.array(xyz) == 4)) & (np.arange(3)[:, None] != axis)
    edge_mass = 1 - 0.5 ** side.sum(0)
    exterior_h = np.array([getattr(grid, "H" + a) for a in "xyz"]).ravel()[link.h_ids]
    curl = link.curl @ exterior_h
    internal = []
    advance = runtime._half_step

    def observe_internal():
        internal.append(runtime.state[op.size :].copy())
        advance()
        internal.append(runtime.state[op.size :].copy())

    runtime._half_step = observe_internal
    for _ in range(3):
        internal.clear()
        initial = np.array([getattr(grid, "E" + a) for a in "xyz"]).ravel()[link.edge_ids]
        runtime.magnetic()
        runtime.electric()
        final = runtime.state[op.size :]
        work = 0.5 * edge_mass @ (internal[0] ** 2 - initial**2 + final**2 - internal[-1] ** 2)
        expected = 0.5 * grid.dt * ((initial + final) * edge_mass) @ curl
        assert abs(expected) > 1e-4
        np.testing.assert_allclose(work, expected, atol=2e-13)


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
    ratio=1,
    material="free_space",
    gpu=None,
    iterations=85,
    match_yee=False,
    wall=None,
    geometry_only=False,
    n=1,
    time_integrator="rk4",
    timestep_factor=None,
    mesh_sizing=None,
    direct=False,
    interface_flux="alternating",
    interface_time="held",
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
        subgrid = gprMax.SubGridDGTD(interface_flux=interface_flux, interface_time=interface_time)
        subgrid.add(gprMax.GmshGeometry(
            geometry, length_scale=0.001, materials={"core": material},
            boundaries={"coating": wall} if wall else {},
        ))
        if Path(geometry).suffix == ".msh" or mesh_sizing is None:
            subgrid.add(gprMax.DGTDMesh(preset=None, match_yee=match_yee))
        else:
            subgrid.add(gprMax.DGTDMesh(max_frequency=mesh_sizing, match_yee=match_yee))
        subgrid.add(gprMax.DGTDSolver(field_order=p, time_integrator=time_integrator))
    owner = (
        model
        if direct
        else gprMax.SubGridHSG(p1=(0.030,) * 3, p2=(0.054,) * 3, id="fine", ratio=ratio, dgtd=subgrid)
    )
    owner.add(gprMax.Material(er=4, se=0, mr=1, sm=0, id="glass"))
    if wall == "copper":
        owner.add(
            gprMax.SurfaceImpedance(
                id="copper", preset="copper", fit_frequency_range=(1e9, 10e9), fit_order=3
            )
        )
    owner.add(gprMax.Rx(p1=(0.042,) * 3, id="inner"))
    if direct and subgrid:
        model.add(subgrid)
    elif not direct:
        model.add(owner)
    gprMax.run(
        scenes=[model],
        outputfile=path,
        subgrid=not direct,
        autotranslate=True,
        geometry_only=geometry_only,
        n=n,
        geometry_fixed=n > 1,
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
        gpu_precision="double",
        **({} if gpu is None else {"gpu": [gpu]}),
    )
    if geometry_only:
        return path.with_suffix(".dgtd.msh" if direct else ".fine.dgtd.msh")
    filename = path.with_name(path.name + str(n)) if n > 1 else path
    with h5py.File(filename.with_suffix(".h5")) as out:
        inner = "rxs/rx2/Ez" if direct else "subgrids/fine/rxs/rx1/Ez"
        fields = [np.array(out[key]) for key in ("rxs/rx1/Ez", inner)]
        if subgrid:
            dgtd = out["dgtd" if direct else "subgrids/fine/dgtd"]
            attrs = dgtd.attrs
            assert attrs["interface_flux"] == interface_flux
            assert attrs["interface_time"] == interface_time
            assert attrs["yee_host"] == ("main" if direct else "huygens")
            assert attrs["nodes_per_element"] == (p + 1) * (p + 2) * (p + 3) // 6
            assert attrs["backend"] == ("CUDA" if gpu is not None else "OpenMP")
            assert attrs["match_yee"] == match_yee
            assert attrs["time_integrator"] == time_integrator
            assert dgtd["volume_properties"][0, 0] == (4 if material == "glass" else 1)
            if wall == "copper":
                assert "coating" in attrs["impedance_sha256"]
                assert len(json.loads(dgtd["impedance_models"].asstr()[()])["coating"]["A"]) == 3
                if time_integrator == "rk4":
                    assert attrs["substeps_per_half_step"] < 100
    return fields


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_direct_characteristic_main_grid_mesh_and_receivers(tmp_path):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    options = dict(
        direct=True, interface_flux="characteristic", interface_time="symmetric", match_yee=True
    )
    mesh = _run(tmp_path / "box", geo, geometry_only=True, **options)
    assert mesh.is_file()
    reference = _run(tmp_path / "yee", None, direct=True)
    air = _run(tmp_path / "direct", mesh, **options)
    for expected, actual in zip(reference, air):
        assert np.linalg.norm(actual - expected) < 0.15 * np.linalg.norm(expected)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("method", ("rk4", "lts-ab3"))
def test_direct_characteristic_quartic_cpu_cuda(tmp_path, gpu_device, method):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    options = dict(
        p=4,
        iterations=50,
        direct=True,
        interface_flux="characteristic",
        interface_time="symmetric",
        time_integrator=method,
    )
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
@pytest.mark.parametrize(
    "method,sizing",
    [("rk4", None), ("lts-ab3", None), ("lts-ab3", 15e9)],
    ids=["rk4", "lts-ab3", "lts-ab3-physics"],
)
def test_p4_refining_hsg_cpu_cuda(tmp_path, gpu_device, method, sizing):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    options = dict(
        p=4, ratio=3, material="glass", iterations=45, time_integrator=method, mesh_sizing=sizing
    )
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
        group = h5["subgrids/fine/dgtd"]
        assert group.attrs["mesh_mode"] == "imported" and "mesh_sizing" not in group.attrs
        names = list(group["tri_names"].asstr()[:])
        triangles = group["tri"][...][group["tri_group"][:] == names.index("yee")]
        assert len(triangles) == 6 * 4 * 4 * 2
        coords = group["vertices"][...][triangles] / 0.003
        np.testing.assert_allclose(coords, np.rint(coords), rtol=0, atol=1e-12)
        assert np.max(np.ptp(coords, axis=1)) < 1 + 1e-12


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_two_sided_fitted_copper_cpu_cuda_and_reused_mesh(tmp_path, gpu_device):
    geo = tmp_path / "sheet.geo"
    geo.write_text(SHEET)
    options = dict(wall="copper", iterations=60, p=2)
    cpu = _run(tmp_path / "cpu", geo, **options)
    cuda = _run(tmp_path / "gpu", geo, gpu=gpu_device, n=2, **options)
    for expected, actual in zip(cpu, cuda):
        assert np.max(np.abs(expected)) > 1e-6
        np.testing.assert_allclose(
            actual, expected, rtol=1e-8, atol=1e-10 * np.max(np.abs(expected))
        )


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("sizing", [None, 15e9], ids=["cad", "physics"])
def test_lts_copper_pulse_relative_to_pec(tmp_path, gpu_device, sizing):
    geo = tmp_path / "sheet.geo"
    geo.write_text(
        SHEET
        + """
    p = newp; Point(p) = {42,42,42,1.5}; Point{p} In Surface{w(0)};
    Field[1] = Ball; Field[1].XCenter=42; Field[1].YCenter=42; Field[1].ZCenter=42;
    Field[1].Radius=2; Field[1].Thickness=2; Field[1].VIn=1.5; Field[1].VOut=6;
    Background Field=1; Mesh.MeshSizeMin=1.5; Mesh.MeshSizeMax=6;
    """
    )
    # gprMax applies a 0.99 parent CFL cap to SIBC scenes. Sample the PEC control
    # at exactly the same physical times to resolve the much smaller copper signal.
    options = dict(iterations=75, timestep_factor=0.99, mesh_sizing=sizing)
    signals = {}
    for method in ("ab3", "lts-ab3"):
        for wall in ("copper", "pec"):
            signals[method, wall] = _run(
                tmp_path / f"{method}_{wall}", geo, wall=wall, time_integrator=method, **options
            )
    gpu = _run(
        tmp_path / "cuda",
        geo,
        wall="copper",
        time_integrator="lts-ab3",
        gpu=gpu_device,
        n=2,
        **options,
    )
    with h5py.File(tmp_path / "lts-ab3_copper.h5") as local, h5py.File(
        tmp_path / "ab3_pec.h5"
    ) as ref:
        a, b = (f["subgrids/fine/dgtd"].attrs for f in (local, ref))
        if sizing:
            assert json.loads(a["mesh_sizing"])["wall_surfaces"] == 1
        assert local.attrs["dt"] == ref.attrs["dt"] and a["dt"] == b["dt"]
        assert (
            a["mesh_sha256"] == b["mesh_sha256"] and min(a["fast_elements"], a["slow_elements"]) > 0
        )
    for j in (0, 1):
        uniform = signals["ab3", "copper"][j] - signals["ab3", "pec"][j]
        local = signals["lts-ab3", "copper"][j] - signals["lts-ab3", "pec"][j]
        assert np.linalg.norm(uniform) > 1e-6 * np.linalg.norm(signals["ab3", "pec"][j])
        assert np.linalg.norm(local - uniform) < 0.01 * np.linalg.norm(uniform)
        np.testing.assert_allclose(
            gpu[j], signals["lts-ab3", "copper"][j], rtol=1e-8, atol=1e-10 * np.max(abs(gpu[j]))
        )
    with h5py.File(tmp_path / "cuda1.h5") as first, h5py.File(tmp_path / "cuda2.h5") as second:
        np.testing.assert_array_equal(
            first["subgrids/fine/rxs/rx1/Ez"][:], second["subgrids/fine/rxs/rx1/Ez"][:]
        )
