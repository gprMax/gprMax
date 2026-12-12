"""Plane-wave orientation, closed total-field injection and its scattered-field trace."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import c

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.plane_wave import PlaneWave, bind_plane_waves, interface_faces, wave_axes
from gprMax.dgtd.rk4 import RK_A, RK_B, RK_C
from gprMax.materials import Material
from tests.dgtd.test_dgtd_coax import native_mesh


def source(kind=g.DiscretePlaneWaveVector, **options):
    return kind(p1=(0.25,) * 3, p2=(0.75,) * 3, psi=90, waveform_id="ramp", **options)


def test_physical_wavevector_and_fdtd_polarization():
    k, e = wave_axes(source(g.DiscretePlaneWaveAxial, axis="x"))
    np.testing.assert_allclose(k, [1, 0, 0], atol=1e-15)
    np.testing.assert_allclose(e, [0, 0, 1], atol=1e-15)
    vector = source(m_vec=(-1, 2, 0))
    angles = source(g.DiscretePlaneWaveAngles, theta=90, phi=np.rad2deg(np.arctan2(2, -1)))
    np.testing.assert_allclose(wave_axes(vector), wave_axes(angles), atol=1e-15)


def test_integrate_delayed_wave_at_knots_and_gates():
    wave = PlaneWave.__new__(PlaneWave)
    wave.dt, wave.start, wave.stop = 1.0, 0.25, 1.75
    wave.table = np.array([2.0, 4.0, 0.0, 0.0])
    # The active signal is linear 2 -> 4 -> 2 with a knot at 1.25.
    times = np.array([-1.0, 0.0, 0.75, 1.25, 1.75])
    np.testing.assert_allclose(wave.mean(times, 1.0), [0, 2.0625, 3.25, 1.5, 0])
    np.testing.assert_allclose(wave.mean(times, 0.5), [0, 1.125, 3.5, 3, 0])


def operator(tmp_path):
    region = g.DGTDDomain((0,) * 3, (1,) * 3)
    obj = source(m_vec=(1, -2, 3))
    region.add(obj)
    region.add(g.DGTDMesh(max_frequency=1))
    spec = region.make_spec()
    mesh = native_mesh(tmp_path, spec.solid_cad)
    return DGOperator(mesh, spec, [Material(0, "free_space")], {}, 1.0, 1.0), obj


def check_advance(backend, op, obj):
    state, rhs, residual = (backend.zeros(op.size) for _ in range(3))
    waveforms = {"ramp": SimpleNamespace(calculate_value=lambda t, dt: 0.3 + 2 * t)}
    dt = op.dt_limit * 0.5
    wave = PlaneWave(obj, op, backend, rhs, waveforms, dt, 3.0, ())
    xyz = op.ref.nodes @ op.xyz
    inside = np.all((op.xyz >= wave.lo - 1e-10) & (op.xyz <= wave.hi + 1e-10), axis=(1, 2))
    delay = (xyz - wave.origin) @ wave.direction / wave.speed
    polarization = np.r_[wave.electric, np.cross(wave.direction, wave.electric)]

    def exact(t):
        return (inside[:, None, None] * (0.3 + 2 * (t - delay[:, :, None])) * polarization).ravel()

    t = 2.0
    device = hasattr(state, "gpudata")
    if device:
        state.set(exact(t))
    else:
        state[:] = exact(t)
    flux = None if device else backend.zeros(op.k * 4 * op.nf * 6)
    maxwell = backend.maxwell(op, state, backend.zeros(1), flux, rhs)
    integrate = backend.integrator(state, residual, rhs)
    for _ in range(8):
        for i, (a, b, stage_fraction) in enumerate(zip(RK_A, RK_B, RK_C)):
            maxwell(i)
            wave.stage(t + stage_fraction * dt)
            integrate(a, b, dt)
        t += dt
    np.testing.assert_allclose(state.get() if device else state, exact(t), rtol=0, atol=1e-12)


def test_oblique_retarded_wave_exact_inside_zero_outside(tmp_path):
    check_advance(OpenMP(1), *operator(tmp_path))


def test_virtual_copy_is_excluded_and_intersecting_aperture_is_diagnosed(tmp_path):
    op, obj = operator(tmp_path)
    expected = interface_faces(op, obj)
    # An auxiliary guide may project back into the physical antenna coordinates.
    neighbor = np.where(op.plus >= 0, op.plus + op.size // 6, op.plus)
    op.plus = np.concatenate((op.plus, neighbor))
    op.xyz = np.concatenate((op.xyz, op.xyz))
    for got, reference in zip(interface_faces(op, obj), expected):
        np.testing.assert_array_equal(got, reference)
    port = g.EigenmodePort(port=1, direction="+", modes=1, p1=(0.25, 0.4, 0.4), p2=(0.25, 0.6, 0.6))
    with pytest.raises(ValueError, match="port 1 aperture intersects"):
        bind_plane_waves([port, obj], op, None, None, {}, 0.1, 1.0)


@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3", "verlet", "lts-verlet"])
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("device", [None, pytest.param("cuda", marks=pytest.mark.gpu)])
def test_scattering_receivers_and_rcs(tmp_path, method, device, request):
    coupled = method.endswith("verlet")
    scene = g.Scene()
    scene.add(g.OMPThreads(2))
    scene.add(g.TimeWindow(time=1.2e-10))
    if coupled:
        scene.add(g.Domain(p1=(0.09,) * 3))
        scene.add(g.Discretisation(p1=(0.003,) * 3))
        scene.add(g.TimeStepStabilityFactor(f=0.5))
        scene.add(g.PMLThickness(thickness=4))
    region_type = g.SubGridDGTD if coupled else g.DGTDDomain
    region = region_type((0.03,) * 3, (0.06,) * 3)
    stopping = None if coupled else g.DGTDConvergence(interval=2e-11)
    region.add(g.DGTDSolver(time_integrator=method, convergence=stopping))
    region.add(g.DGTDMesh("coarse", min_size=0.003, max_size=0.005))
    region.add(g.MaterialFromDatabase(database="fundamental", material="vacuum", id="background"))
    region.add(g.Box(p1=region.p1, p2=region.p2, material_id="background"))
    region.add(g.Waveform(wave_type="sine", amp=1, freq=2e9, id="pulse"))
    region.add(
        g.DiscretePlaneWaveAxial(
            axis="x", psi=90, waveform_id="pulse", p1=(0.039,) * 3, p2=(0.051,) * 3
        )
    )
    region.add(g.Rx(p1=(0.045,) * 3, outputs=["Ez"]))
    region.add(g.Rx(p1=(0.054, 0.045, 0.045), outputs=["Ez"]))
    region.add(g.RxArray(p1=(0.045,) * 3, p2=(0.054, 0.045, 0.045), dl=(0.009, 0, 0)))
    region.add(
        g.Snapshot(
            p1=(0.044,) * 3,
            p2=(0.046,) * 3,
            dl=(0.002,) * 3,
            time=0.08e-9,
            filename="centre",
            fileext=".h5",
            outputs=["Ez", "Hy"],
        )
    )
    region.add(g.NTFFSurface(p1=(0.036,) * 3, p2=(0.054,) * 3, id="scatter"))
    region.add(g.NTFFFrequencyTransform(surface_id="scatter", id="band", frequencies=[2e9]))
    region.add(g.NTFFFarField(transform_id="band", theta=90, phi=180, id="back", outputs=["rcs"]))
    region.add(
        g.NTFFFarFieldArray(
            transform_id="band",
            theta_start=45,
            theta_stop=90,
            theta_step=45,
            phi_start=0,
            phi_stop=180,
            phi_step=90,
            id="array",
            outputs=["rcs"],
        )
    )
    scene.add(region)
    gpu = [request.getfixturevalue("gpu_device")] if device else None
    g.run(
        scenes=[scene],
        outputfile=tmp_path / "scatter",
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
        gpu_precision="double",
        gpu=gpu,
    )
    with h5py.File(tmp_path / "scatter.h5") as h:
        if not coupled:
            check = h["dgtd/convergence"]
            assert check.attrs["reason"] == "time_window"
            assert check.attrs["completed_samples"] == check.attrs["requested_samples"]
            assert len(check["time_s"]) > 1
        assert h["dgtd"].attrs["time_integrator"] == method
        if coupled:
            assert h["dgtd"].attrs["coupling"] == "dgtd_subgrid"
        native = h["dgtd"] if coupled else h
        measured = native["rxs/rx1/Ez"][:]
        t = np.arange(len(measured)) * h.attrs["dt"]
        expected = np.sin(2 * np.pi * 2e9 * np.maximum(t - 0.006 / c, 0))
        # The sine leading edge is continuous with an abrupt derivative.
        assert np.max(abs(measured - expected)) < 0.04
        assert np.max(abs(native["rxs/rx2/Ez"][:])) < 0.025
        assert native.attrs["nrx"] == 4
        for i in (1, 2):
            # Scalar and array projections can sum the same nodal terms in different orders.
            np.testing.assert_allclose(
                native[f"rxs/rx{i}/Ez"][:],
                native[f"rxs/rx{i + 2}/Ez"][:],
                rtol=0,
                atol=8 * np.finfo(float).eps,
            )
        folder = tmp_path / "scatter_snaps"
        if coupled:
            folder /= region.id
        with h5py.File(folder / "centre.h5") as snap:
            index = snap.attrs["iteration"]
            for component in ("Ez", "Hy"):
                np.testing.assert_allclose(
                    snap[component][0, 0, 0],
                    native[f"rxs/rx3/{component}"][index],
                    rtol=1e-10,
                    atol=1e-13,
                )
        xf = native["ntff/scatter/frequency/band"]
        assert xf["rcs_valid"][0]
        assert abs(xf["incident_electric"][0, 2]) > 0
        rcs = xf["far_field/back/fields/rcs"][0, 0]
        np.testing.assert_allclose(
            rcs, xf["far_field/back/rcs_co"][0, 0] + xf["far_field/back/rcs_cross"][0, 0]
        )
        assert 0 <= rcs < 1e-5 * 0.012**2
        grid = xf["far_field/array"]
        assert grid["fields/rcs"].shape == (1, 6)
        np.testing.assert_allclose(grid["fields/rcs"][0, -1], rcs, rtol=1e-10)


@pytest.mark.gpu
def test_oblique_tfsf_cuda(tmp_path, gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA

    op, obj = operator(tmp_path)
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    ctx = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(1), dgtd_geometry=SimpleNamespace(op=op)
        )
        check_advance(CUDA(SimpleNamespace(grid=grid, source_module=SourceModule)), op, obj)
    finally:
        ctx.pop()
        ctx.detach()
