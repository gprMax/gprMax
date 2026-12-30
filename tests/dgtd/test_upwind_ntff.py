"""Synchronized upwind NTFF on a fitted box with discontinuous DG fields."""

from itertools import permutations
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.native_ntff import NativeNTFF
from gprMax.dgtd.reference import ReferenceTet


def fitted(order):
    # The unit cube and its six neighboring cubes use matching diagonals.
    eye = np.eye(3)
    cubes = np.vstack((np.zeros((1, 3)), eye, -eye))
    unit = np.array(
        [np.vstack((np.zeros(3), np.cumsum(eye[list(p)], axis=0))) for p in permutations(range(3))]
    )
    xyz = (unit[None] + cubes[:, None, None]).reshape(-1, 4, 3)
    ref = ReferenceTet(order)
    plus = np.full((len(xyz), 4, ref.triangle.count), -1, np.int32)
    nodes = ref.nodes @ xyz
    faces = {}
    for cell, points in enumerate(xyz):
        for f, ids in enumerate(ref.faces):
            face = tuple(sorted(map(tuple, np.delete(points, f, axis=0))))
            if face in faces:
                other, index = faces[face]
                other_ids = ref.faces[index]
                d = np.linalg.norm(nodes[cell, ids, None, :] - nodes[other, other_ids, :], axis=2)
                plus[cell, f] = other * ref.count + other_ids[d.argmin(axis=1)]
                plus[other, index] = cell * ref.count + ids[d.argmin(axis=0)]
            else:
                faces[face] = (cell, f)
    return SimpleNamespace(
        xyz=xyz,
        ref=ref,
        plus=plus,
        n=ref.count,
        physical_count=len(xyz),
        inverse=np.linalg.inv((xyz[:, 1:] - xyz[:, :1]).transpose(0, 2, 1)),
        medium=np.tile([1.0, 1.0, 0.0, 0.0, 2.75], (len(xyz), 1)),
        scatterer_vertices=np.empty((0, 3)),
    )


def objects(frequencies, lo=0.0):
    return [
        g.NTFFSurface((lo,) * 3, (1.0,) * 3, "box"),
        g.NTFFFrequencyTransform("box", "f", frequencies),
    ]


@pytest.mark.parametrize("order", [1, 2, 4])
def test_riemann_trace_on_six_orientations(tmp_path, order):
    op = fitted(order)
    frequencies = np.array([0.0, 1.0, 2.0])
    dt = 0.025
    monitor = NativeNTFF(op, objects(frequencies), dt, 9, trace="upwind")
    surface = monitor.monitors["f"]
    assert surface.window.shape == (9,) and surface.window.strides == (0,)
    rng = np.random.default_rng(18)
    left, right = rng.normal(size=(2, 4, 6))

    def linear(x, m):
        return x @ m[:3] + m[3]

    nodes = op.ref.nodes @ op.xyz
    values = linear(nodes, right)
    values[:6] = linear(nodes[:6], left)
    weights = np.zeros(len(frequencies), complex)
    for i in range(9):
        amp = np.sin(i * 0.7)
        monitor.record(amp * values, i * dt)
        weights += amp * dt * np.exp(-2j * np.pi * frequencies * i * dt)
    assert surface.total.shape == (3, 12 * op.ref.triangle.count, 4)
    x = surface.xyz
    n = surface.normals
    a, b = linear(x, left), linear(x, right)
    de, dh = np.split(a - b, 2, axis=1)
    e, h = np.split(0.5 * (a + b), 2, axis=1)
    e -= surface.impedance / 2 * np.cross(n, dh)
    h += np.cross(n, de) / (2 * surface.impedance)
    result = surface.currents()
    np.testing.assert_allclose(
        result.electric_current, weights[:, None, None] * np.cross(n, h), atol=5e-14
    )
    np.testing.assert_allclose(
        result.magnetic_current, -weights[:, None, None] * np.cross(n, e), atol=5e-14
    )
    with h5py.File(tmp_path / "result.h5", "w") as output:
        monitor.write(output)
        root = output["ntff/box/frequency/f"]
        assert root.attrs["trace"] == "upwind"
        np.testing.assert_array_equal(root["surface_dft/electric_current"], result.electric_current)


def test_upwind_needs_conforming_homogeneous_neighbors():
    op = fitted(2)
    with pytest.raises(ValueError, match="conforming"):
        NativeNTFF(op, objects([1.0], 0.15), 0.01, 2, trace="upwind")
    neighbor = op.plus[:6].max() // op.n
    with pytest.raises(ValueError, match="PML"):
        NativeNTFF(op, objects([1.0]), 0.01, 2, trace="upwind", pml_nodes=[neighbor * op.n])
    op.medium[neighbor, 4] = 1.25
    with pytest.raises(ValueError, match="material contrasts"):
        NativeNTFF(op, objects([1.0]), 0.01, 2, trace="upwind")
    with pytest.raises(ValueError, match="ntff_trace"):
        g.DGTDSolver(ntff_trace="unknown")


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_upwind_batches(gpu_device, dtype):
    from pycuda import driver, gpuarray

    op = fitted(2)
    obs = objects(np.linspace(0, 45, 67))
    context = driver.Device(gpu_device).make_context()
    try:
        cpu, gpu = (NativeNTFF(op, obs, 0.01, 7, trace="upwind") for _ in range(2))
        random = np.random.default_rng(307)
        for i in range(7):
            state = random.normal(size=(len(op.xyz), op.n, 6)).astype(dtype)
            cpu.record(state, i * 0.01)
            gpu.record(gpuarray.to_gpu(state), i * 0.01)
        a, b = cpu.monitors["f"].currents(), gpu.monitors["f"].currents()
        for key in ("electric_current", "magnetic_current"):
            np.testing.assert_allclose(getattr(a, key), getattr(b, key), atol=2e-14)
    finally:
        context.pop()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_synchronized_lts_farfield(tmp_path, device, request):
    pytest.importorskip("gmsh")
    gpu = None if device == "cpu" else [request.getfixturevalue("gpu_device")]
    scene = g.Scene()
    scene.add(g.OMPThreads(n=2))
    scene.add(g.TimeWindow(time=0.15e-9))
    region = g.DGTDDomain((0.04,) * 3)
    region.add(g.DGTDMesh("coarse", max_frequency=2e9, min_size=0.007, max_size=0.009))
    region.add(
        g.DGTDSolver(
            field_order=2,
            time_integrator="lts-ab3",
            ntff_trace="upwind",
            convergence=g.Convergence(interval=2e-11),
        )
    )
    lo, hi = (0.01,) * 3, (0.03,) * 3
    region.add(g.Box(p1=lo, p2=hi, material_id="free_space"))
    region.add(g.Waveform(wave_type="ricker", amp=1, freq=20e9, id="pulse"))
    region.add(
        g.VoltageSource(
            p1=(0.019, 0.018, 0.022), polarisation="z", waveform_id="pulse", resistance=500
        )
    )
    region.add(g.NTFFSurface(lo, hi, "box"))
    region.add(g.NTFFFrequencyTransform("box", "rad", (2.0e9,)))
    region.add(
        g.NTFFFarField(
            theta=(0.0, 45.0, 90.0),
            phi=(0.0, 0.0, 0.0),
            transform_id="rad",
            id="ff",
            outputs=("Etheta", "Ephi"),
        )
    )
    scene.add(region)
    g.run(
        scenes=[scene],
        outputfile=tmp_path / "small",
        gpu=gpu,
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(tmp_path / "small.h5") as result:
        info = result["ntff/box/frequency/rad"]
        assert info.attrs["trace"] == "upwind"
        assert "volume_dft" not in result
        assert len(result["dgtd/convergence/time_s"]) >= 2
        for name in ("electric_current", "magnetic_current"):
            a = info["surface_dft"][name][:]
            assert np.isfinite(a).all() and np.any(a)
        pattern = info["far_field/ff/fields/Etheta"][:]
        assert np.isfinite(pattern).all() and np.any(pattern)
