"""Normal-incidence propagation and return from the outer PEC of a Cartesian UPML."""

from itertools import combinations, permutations
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from gprMax import VoltageSource
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.native_pml import NativePML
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


def _return_energy(op, thickness):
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
    steps = int(np.ceil(1.38 / min(op.dt_limit, pml.dt_limit)))
    dt = 1.38 / steps
    for _ in range(steps):
        for i, (a, b) in enumerate(zip(RK_A, RK_B)):
            maxwell(i)
            if update:
                update(a, b, dt)
            rk(a, b, dt)
    inside = z.mean(axis=1) < 0.65
    return np.einsum("kic,ij,kjc->", fields[inside], op.ref.mass, fields[inside])


def test_pml_reduces_returned_tem_pulse_energy():
    op = _guide()
    assert _return_energy(op, 0.25) < 0.005 * _return_energy(op, 0)


def _driven(backend, op, scheme, path):
    from gprMax.dgtd.standalone import _advance

    # An excited resistor near the UPML sends significant fields into the layer;
    # varying the tier on adjacent tets exercises the shared-face flux register.
    pml = NativePML(op, (0, 0, 0, 0, 0, 0.25))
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
