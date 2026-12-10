"""Native DG terminal work and network loads, including GPU transfers."""

from itertools import permutations, product
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.materials import Material
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.native_ports import NativePorts
from gprMax.dgtd.operator import DGOperator


def _box():
    verts = np.array(list(product((0, 2.0), (0, 1.0), (0, 1.0))))
    tets = np.array([[0, a, a + b, 7] for a, b, c in permutations((1, 2, 4))])
    faces, counts = np.unique(
        np.sort(np.array([np.delete(k, n) for k in tets for n in range(4)])), axis=0, return_counts=True
    )
    exterior = faces[counts == 1]
    mesh = dict(
        vertices=verts,
        tet=tets,
        tet_names=np.array(["gap"]),
        tet_group=np.zeros(6, int),
        tri=exterior,
        tri_names=np.array(["pec"]),
        tri_group=np.zeros(len(exterior), int),
    )
    spec = SimpleNamespace(order=2, materials={"gap": "air"}, boundaries={}, courant=0.7)
    return DGOperator(mesh, spec, [Material(0, "air")], {}, 1.0, 1.0)


def _copy(buffer, values):
    if hasattr(buffer, "set"):
        buffer.set(values)
    else:
        buffer[:] = values


def _check_ports(backend, tmp_path):
    op = _box()
    dt, steps = 0.025, 200
    freq = 0.4
    source = SimpleNamespace(calculate_value=lambda t, dt: np.cos(2 * np.pi * freq * t))
    state, rhs = backend.zeros(op.size), backend.zeros(op.size)
    u = np.zeros((op.k, op.n, 6))
    for constructor, resistance in [
        (gprMax.VoltageSource, 6.0),
        (gprMax.TransmissionLine, 6.0),
        (gprMax.VoltageSource, 0.0),
    ]:
        source_obj = constructor(
            p1=(1, 0.5, 0.5), gap="gap", polarisation="x", waveform_id="src", resistance=resistance
        )
        _copy(state, np.zeros(op.size))
        _copy(rhs, np.zeros(op.size))
        term = NativePorts([source_obj], op, backend, state, rhs, dt, steps, {"src": source})
        # Prescribe uniform terminal voltage V=1.5 or V=1 for the hard source.
        u.fill(0.0)
        voltage = 1.5 if resistance else 1.0
        u[:, :, 0] = -voltage / 2
        _copy(state, u.flatten())
        if not resistance:
            u[:, :, 0] = -0.5  # Free evolution would produce dV/dt=1.
            _copy(rhs, u.flatten())
        term.sample(0, 0.0)
        term.stage(0.0)
        slope = rhs.get() if hasattr(rhs, "get") else rhs
        slope = slope.reshape(op.k, op.n, 6)
        total_current = ((2 if constructor is gprMax.TransmissionLine else 1) - voltage) / 6
        expected = -total_current if resistance else 0.0
        np.testing.assert_allclose(slope[:, :, 0], expected, atol=3e-5)
        np.testing.assert_allclose(term.lumped[0].projection.read()[0, 0], voltage)
        with h5py.File(tmp_path / "terminal.h5", "w") as data:
            term.write_hdf5(data)
            output = data["tls/tl1" if constructor is gprMax.TransmissionLine else "ports/port1"]
            assert np.isfinite(output["Itotal"][0])
            if constructor is gprMax.VoltageSource:
                np.testing.assert_allclose(source_obj.result.s11, output["S11"][:], equal_nan=True)
        if resistance:
            term.bind_interval_fields(backend, state)
            _copy(rhs, np.zeros(op.size))
            term.interval(0.0, dt)
            slope = rhs.get() if hasattr(rhs, "get") else rhs
            mean = np.sinc(2 * freq * dt)
            current = ((2 if constructor is gprMax.TransmissionLine else 1) * mean - voltage) / 6
            np.testing.assert_allclose(slope.reshape(op.k, op.n, 6)[:, :, 0], -current, atol=1e-9)


def test_native_dg_ports_openmp(tmp_path):
    _check_ports(OpenMP(1), tmp_path)


def _check_network(backend, tmp_path):
    """A closed gap driven from a G+C+pole network has a matrix-exponential solution."""
    from scipy.linalg import expm
    from gprMax.dgtd.rk4 import RK_A, RK_B, RK_C

    op = _box()
    source = SimpleNamespace(calculate_value=lambda t, dt: 1.0)
    dt, steps = 0.025, 41
    for name, g, c, p, r in [
        ("resistor", 0.3, 0.0, (), ()),
        ("reactive", 0.1, 0.25, (-2 + 1j, -2 - 1j), (0.4 + 0.1j, 0.4 - 0.1j)),
    ]:
        model = gprMax.RationalNetwork("load", conductance=g, capacitance=c, poles=p, residues=r)
        terminal = gprMax.NetworkTerminal((1.0, 0.5, 0.5), "x", "load", "feed", gap="gap")
        excitation = gprMax.NetworkExcitation("feed", "src")
        output = gprMax.NetworkPort("feed", spectrum_limit="nyquist")
        objects = [model, terminal, excitation, output]
        state, rhs, residual = (backend.zeros(op.size) for _ in range(3))
        step = backend.integrator(state, residual, rhs)
        ports = NativePorts(objects, op, backend, state, rhs, dt, steps, {"src": source})
        for k in range(steps):
            t = k * dt
            ports.sample(k, t)
            if k == steps - 1:
                rhs.fill(0.0)
                ports.stage(t)
                break
            for a, b, s in zip(RK_A, RK_B, RK_C):
                rhs.fill(0.0)
                ports.stage(t + s * dt, a, b, dt)
                step(a, b, dt)
        with h5py.File(tmp_path / f"{name}.h5", "w") as data:
            ports.write_hdf5(data)
            group = data["ports/feed"]
            beta = ports.networks[0].beta
            m = np.zeros((1 + len(p), 1 + len(p)), complex)
            m[0, 0] = -g * beta / (1 + c * beta)
            m[0, 1:] = -beta / (1 + c * beta)
            m[1:, 0], m[1:, 1:] = r, np.diag(p)
            init = np.zeros(len(m))
            init[0] = -1.0
            solution = np.array([expm(m * t) @ init for t in output.result.time])
            expected_v = 1 + solution[:, 0].real
            expected_i = (g * solution[:, 0].real + solution[:, 1:].real.sum(axis=1)) / (1 + c * beta)
            np.testing.assert_allclose(group["Vtotal"], expected_v, rtol=2e-7, atol=1e-10)
            np.testing.assert_allclose(group["Inetwork"], expected_i, rtol=2e-7, atol=1e-9)
            np.testing.assert_allclose(group["Iterminal_spectrum"], -group["Inetwork_spectrum"][:])
            assert group["valid_S11"][:].any()
        with pytest.raises(ValueError, match="own gap"):
            NativePorts(
                [*objects, gprMax.NetworkTerminal((1, 0.5, 0.5), "x", "load", "other", gap="gap")],
                op,
                backend,
                state,
                rhs,
                dt,
                steps,
                {"src": source},
            )


def test_native_network_openmp(tmp_path):
    _check_network(OpenMP(1), tmp_path)


def test_delayed_hard_source_imposes_gap_voltage_at_its_start():
    op = _box()
    state = np.zeros(op.size)
    source = gprMax.VoltageSource(
        p1=(1, 0.5, 0.5), gap="gap", polarisation="x", waveform_id="src", resistance=0.0, start=0.5, stop=0.8
    )
    ports = NativePorts(
        [source],
        op,
        OpenMP(1),
        state,
        np.zeros(op.size),
        0.01,
        100,
        {"src": SimpleNamespace(calculate_value=lambda t, dt: 1.0)},
    )
    ports.pre_stage(0.49)
    assert not state.any()
    ports.pre_stage(0.5)
    np.testing.assert_allclose(state[0::6], -0.5)
    with pytest.raises(ValueError, match="overlap the native PML"):
        ports.assert_outside_pml(op, np.array([0]))


@pytest.mark.gpu
def test_native_dg_ports_cuda(tmp_path, gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule
    from gprMax import config
    from gprMax.dgtd.backends import CUDA

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    with_context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(1))
        backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        _check_ports(backend, tmp_path)
        _check_network(backend, tmp_path)
    finally:
        with_context.pop()
        with_context.detach()
