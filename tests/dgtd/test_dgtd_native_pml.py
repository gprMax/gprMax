"""Normal-incidence propagation and return from the outer PEC of a Cartesian UPML."""

from itertools import combinations, permutations
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from gprMax import VoltageSource
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.native_pml import NativePML, VerletBacking
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.rk4 import RK_A, RK_B
from gprMax.materials import Material


def _guide():
    # PEC plates normal to y and PMC symmetry planes normal to x support TEM(Ey,Hx).
    nz = 24
    xyz = np.indices((2, 2, nz + 1)).reshape(3, -1).T / nz
    indices = np.arange(len(xyz)).reshape(2, 2, nz + 1)
    tets = []
    for k in range(nz):
        for order in permutations(range(3)):
            coords = np.vstack(
                (np.zeros(3, int), np.cumsum(np.eye(3, dtype=int)[list(order)], axis=0))
            )
            coords[:, 2] += k
            tets.append(indices[tuple(coords.T)])
    tet = np.array(tets)
    all_faces = np.concatenate([np.sort(tet[:, f], axis=1) for f in combinations(range(4), 3)])
    tri, count = np.unique(all_faces, axis=0, return_counts=True)
    tri = tri[count == 1]
    pmc = np.ptp(xyz[tri, 0], axis=1) == 0
    mesh = dict(
        vertices=xyz,
        tet=tet,
        tri=tri,
        tet_group=np.zeros(len(tet), int),
        tet_names=np.array(["air"]),
        tri_group=pmc.astype(int),
        tri_names=np.array(["pec", "pmc"]),
    )
    return DGOperator(
        mesh,
        SimpleNamespace(order=2, courant=0.75, boundaries={}, materials={}),
        [Material(0, "air")],
        {},
        1.0,
        1.0,
    )


def _return_energy(op, thickness, duration=1.38, include_layer=False):
    backend = OpenMP(1)
    state, rhs, residual = (backend.zeros(op.size) for _ in range(3))
    flux = backend.zeros(24 * op.k * op.nf)
    maxwell = backend.maxwell(op, state, backend.zeros(1), flux, rhs)
    rk = backend.integrator(state, residual, rhs)
    fields = state.reshape(op.k, op.n, 6)
    z = (op.ref.nodes @ op.xyz)[:, :, 2]
    fields[:, :, 1] = np.exp(-(((z - 0.3) / 0.11) ** 2))
    fields[:, :, 3] = -fields[:, :, 1]
    pml = NativePML(op, (0, 0, 0, 0, 0, thickness))
    update = pml.bind(backend, state, rhs)
    steps = int(np.ceil(duration / min(op.dt_limit, pml.dt_limit)))
    dt = duration / steps
    for _ in range(steps):
        for i, (a, b) in enumerate(zip(RK_A, RK_B)):
            maxwell(i)
            if update:
                update(a, b, dt)
            rk(a, b, dt)
    inside = slice(None) if include_layer else z.mean(axis=1) < 0.65
    return np.einsum("kic,ij,kjc->", fields[inside], op.ref.mass, fields[inside])


def test_pml_reduces_returned_tem_pulse_energy():
    op = _guide()
    assert _return_energy(op, 0.25) < 0.005 * _return_energy(op, 0)


def test_thin_layer_is_quiet_after_four_transits():
    # Only 1.2 mesh intervals. Diagonal multiplication at interpolation
    # nodes gave a growing mode here even when the time step was halved.
    op = _guide()
    energy = _return_energy(op, 0.05, duration=4.14, include_layer=True)
    assert energy < 1e-6


def test_stretch_integral_and_combined_ab_limit():
    from gprMax.dgtd.lts import _trace_bound, ab_step_limits
    from gprMax.dgtd.native_pml import CUBIC_DAMPING

    op = _guide()
    layer = NativePML(op, (0, 0, 0, 0, 0, 0.25))
    _, blocks = layer._operators()
    jac = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
    volume_integral = jac[layer.elements] @ (op.ref.mass @ blocks).sum(axis=(1, 2))
    area = np.prod(np.ptp(op.vertices[:, :2], axis=0))
    np.testing.assert_allclose(volume_integral / area, CUBIC_DAMPING / 4, rtol=1e-13)

    rate = _trace_bound(op.ref, op.faces[:, :, 3])
    steps = ab_step_limits(op, [], layer)
    assert np.all(steps * (rate + layer.peak) <= 0.5 + 1e-15)
    assert steps.min() < min(ab_step_limits(op, []).min(), 0.35 * layer.dt_limit)
    np.testing.assert_array_equal(steps[layer.peak == 0], ab_step_limits(op, [])[layer.peak == 0])


def test_verlet_backing_predictor_restores_only_its_own_field():
    """A midpoint trial must not advance the field or count Ohmic loss twice."""
    rng = np.random.default_rng(3)
    op = SimpleNamespace(k=251, n=10, medium=rng.integers(0, 8, (251, 5)) / 8)
    group = np.arange(1, op.k, 2, dtype=np.int32)
    state, rate = rng.integers(-8, 9, (2, op.k, op.n, 2, 3)).astype(float)
    swap = VerletBacking._swap(OpenMP(2), op, group, state.ravel(), rate.ravel())
    original = state.copy()
    for magnetic in (0, 1):
        key = (group, slice(None), magnetic)
        trial = original.copy()
        trial[key] += 0.125 * rate[key]
        swap(magnetic, 0.125)
        np.testing.assert_array_equal(state, trial)
        # Stand in for the curl evaluated at the predicted field.
        rate[:] = rng.integers(-8, 9, rate.shape)
        expected = rate.copy()
        expected[key] += op.medium[group, 2 + magnetic, None, None] * (trial[key] - original[key])
        swap(magnetic, 0.0)
        np.testing.assert_array_equal(state, original)
        np.testing.assert_array_equal(rate, expected)


def test_verlet_port_backing_after_tem_pulse():
    """After the reflected pulse, check the absorber itself for late growth."""
    op = _guide()
    op.wall[:, :, 0] = -1
    cpu = OpenMP(1)
    state, rhs = cpu.zeros(op.size), cpu.zeros(op.size)
    flux, trace = cpu.zeros(24 * op.k * op.nf), cpu.zeros(1)
    fields = state.reshape(op.k, op.n, 6)
    z = (op.ref.nodes @ op.xyz)[:, :, 2]
    fields[:, :, 1] = np.exp(-(((z - 0.3) / 0.11) ** 2))
    fields[:, :, 3] = -fields[:, :, 1]

    def energy():
        return np.einsum("kic,ij,kjc->", fields, op.ref.mass, fields)

    initial = energy()
    pml = NativePML(op, (0, 0, 0, 0, 0, 0.25))
    dt = min(op.dt_limit, pml.dt_limit)
    layer = VerletBacking(cpu, op, [pml], state, rhs, flux, trace, dt)
    assert (op.wall[~layer.active, :, 0] == -1).all()
    evaluate = cpu.maxwell(op, state, trace, flux, rhs)
    shear = cpu.verlet_stage(state, rhs, op.size)
    decay = []
    for _ in range(3):
        for _ in range(int(np.ceil(1.4 / dt))):
            for magnetic, step in ((1, dt / 2), (0, dt), (1, dt / 2)):
                evaluate()
                layer.apply(magnetic)
                shear(magnetic, step)
        decay.append(energy() / initial)
    assert decay[2] < decay[1] < decay[0] < 5e-6


@pytest.mark.gpu
def test_metal_verlet_port_backing(metal_dgtd_device):
    """Check both midpoint predictions and committed stretch histories."""
    from gprMax.dgtd.metal import Metal

    op = _guide()
    initial = np.random.default_rng(538).normal(size=op.size)

    def advance(backend):
        op.wall[:, :, 0] = -1
        state, rhs = backend.buffer(initial.copy()), backend.zeros(op.size)
        flux, trace = backend.zeros(24 * op.k * op.nf), backend.zeros(1)
        pml = NativePML(op, (0, 0, 0, 0, 0, 0.25))
        dt = min(op.dt_limit, pml.dt_limit)
        backing = VerletBacking(backend, op, [pml], state, rhs, flux, trace, dt)
        evaluate = backend.maxwell(op, state, trace, flux, rhs)
        shear = backend.verlet_stage(state, rhs, op.size)
        for _ in range(3):
            for magnetic, step in ((1, dt / 2), (0, dt), (1, dt / 2)):
                evaluate()
                backing.apply(magnetic)
                shear(magnetic, step)
        return np.asarray(state).copy(), np.asarray(pml.q).copy()

    reference = advance(OpenMP(1))
    actual = advance(Metal.standalone(op, metal_dgtd_device))
    for target, values in zip(reference, actual):
        assert np.linalg.norm(target) > 0
        np.testing.assert_allclose(values, target, atol=3e-6 * np.max(abs(target)), rtol=3e-6)


def _driven(backend, op, scheme, path):
    from gprMax.dgtd.standalone import _advance

    # An excited resistor near the UPML sends significant fields into the layer;
    # varying the tier on adjacent tets exercises the shared-face flux register.
    pml = NativePML(op, (0, 0, 0, 0, 0, 0.25))
    op.spec.feed_frequency = 3e9
    source = VoltageSource((0.016, 0.021, 0.70), "y", 10.0, "sine", id="src")
    pulse = SimpleNamespace(ID="sine", calculate_value=lambda t, dt: np.sin(12 * t))
    h = 0.0003
    stride = 2 if scheme == "lts-ab3" else 1
    ab = None
    if scheme != "rk4":
        tiers = np.where(np.arange(op.k) % 2, stride, 1)
        ab = SimpleNamespace(dt=h, steps=stride, strides=tiers)
    medium = SimpleNamespace(
        dt=stride * h,
        iterations=1 + 480 // stride,
        waveforms=[pulse],
        ab=ab,
        rcs_incident_floor_db=-40,
    )
    with h5py.File(path, "w") as h5:
        h5.create_group("dgtd")
        _advance(backend, op, medium, [source], pml, h5)
        return h5["dgtd/final_fields"][()]


@pytest.mark.parametrize("scheme", ["ab3", "lts-ab3"])
def test_ab_with_native_source_and_pml(tmp_path, scheme):
    op = _guide()
    ref = _driven(OpenMP(1), op, "rk4", tmp_path / "ref.h5")
    actual = _driven(OpenMP(1), op, scheme, tmp_path / "ab.h5")
    assert np.linalg.norm(ref) > 0
    assert np.linalg.norm(actual - ref) / np.linalg.norm(ref) < 2e-4


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", ["rk4", "lts-ab3"])
def test_metal_native_source_and_pml(tmp_path, metal_dgtd_device, scheme):
    from gprMax.dgtd.metal import Metal

    op = _guide()
    reference = _driven(OpenMP(1), op, scheme, tmp_path / "cpu.h5")
    backend = Metal.standalone(op, metal_dgtd_device)
    actual = _driven(backend, op, scheme, tmp_path / "metal.h5")
    assert np.linalg.norm(reference) > 0
    # Both the field and the stretch history round to single precision
    # at each of the 480 fine steps, including the RK stages of AB startup.
    assert np.linalg.norm(actual - reference) < 2e-5 * np.linalg.norm(reference)


@pytest.mark.gpu
def test_cuda_native_source_lts_pml(tmp_path, gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA

    op = _guide()
    ref = _driven(OpenMP(1), op, "lts-ab3", tmp_path / "cpu.h5")
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(1), dgtd_geometry=SimpleNamespace(op=op)
        )
        gpu = _driven(
            CUDA(SimpleNamespace(grid=grid, source_module=SourceModule)),
            op,
            "lts-ab3",
            tmp_path / "gpu.h5",
        )
        np.testing.assert_allclose(gpu, ref, atol=1e-13, rtol=5e-11)
    finally:
        context.pop()
        context.detach()
