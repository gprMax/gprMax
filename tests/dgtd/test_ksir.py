"""Physical normal derivatives and exterior Kirchhoff fields on DG surfaces."""

import h5py
import numpy as np
import pytest

from tests.dgtd.gmsh_support import require_gmsh

import gprMax as g
from gprMax.dgtd.native_ntff import NativeNTFF, _SurfaceTrace
from tests.dgtd.test_curved_observables import _box
from tests.dgtd.test_dgtd_native_ntff import cube


@pytest.mark.parametrize("q", [2, 3])
def test_curved_gradient(q):
    op = _box(q, source=True)
    trace = _SurfaceTrace(op, g.NTFFSurface((1 / 3,) * 3, (2 / 3,) * 3, "box"), derivative=True)
    # Isoparametric interpolation of physical x,y,z differentiates to the identity.
    ids = trace.indices[::6].reshape(-1, trace.n) // 6
    field = op.geometry_nodes.reshape(-1, 3)[ids[trace.rows]]
    np.testing.assert_allclose(
        np.einsum("qn,qnc->qc", trace.derivative, field), trace.normals, atol=1e-11
    )


def _objects():
    return [
        g.NTFFSurface((0.1,) * 3, (0.9,) * 3, "box"),
        g.KSIRFrequencyTransform("box", "f", [0.1]),
        g.KSIRFrequencyRx((3.5, 0.5, 0.5), "f", outputs=["Ez"]),
        g.KSIRFrequencyRxArray((3.5, 0.5, 0.5), (4.5, 0.5, 0.5), (1, 0, 0), "f"),
        g.KSIRFrequencyRxSpherical(3, 90, 0, "f", outputs=["Etheta"]),
        g.KSIRFarField(90, 0, "f", id="cut", outputs=["Ez"]),
    ]


def _volume_integral():
    # div(grad G) = -k^2 G throughout the box for an exterior observer.
    # For a constant trace the surface integral is therefore a volume integral.
    x, weights = np.polynomial.legendre.leggauss(16)
    a, b, c = np.meshgrid(*(3 * (0.4 * x,)), indexing="ij")
    r = np.sqrt((3 - a) ** 2 + b**2 + c**2)
    k = 0.2 * np.pi
    return (
        -(k**2)
        / (4 * np.pi)
        * (0.4**3)
        * np.einsum("i,j,k,ijk", weights, weights, weights, np.exp(-1j * k * r) / r)
    )


def test_exterior_receivers_and_saved_replay(tmp_path):
    op = cube()
    monitor = NativeNTFF(op, _objects(), 0.1, 100)
    fields = np.zeros((op.physical_count, op.n, 6))
    fields[..., 2] = 10.0
    monitor.record(fields, 0)
    path = tmp_path / "ksir.h5"
    with h5py.File(path, "w") as h5:
        monitor.write(h5)
        group = h5["ntff/box/frequency/f"]
        data = group["receivers"]
        ref = _volume_integral()
        np.testing.assert_allclose(data["rx1/fields/Ez"][:], ref, rtol=5e-7)
        np.testing.assert_allclose(data["rx2/fields/Ez"][:, 0], ref, rtol=5e-7)
        np.testing.assert_allclose(data["rx3/fields/Etheta"][:], -ref, rtol=5e-7)
        assert data["rx3"].attrs["coordinate_system"] == "spherical"
        k = 0.2 * np.pi
        reference = -(k**2) / (4 * np.pi) * 0.8**3 * np.sinc(k * 0.4 / np.pi)
        np.testing.assert_allclose(group["far_field/cut/fields/Ez"][:], reference, rtol=1e-8)
    saved = g.evaluate_saved_surface_dft(path, "f", 90, 0)
    np.testing.assert_allclose(saved.range_normalized_fields["Ez"], reference, rtol=1e-8)


@pytest.mark.parametrize("point", [(0.1, 0.5, 0.5), (0.3, 0.5, 0.5)])
def test_inside_rejected(point):
    with pytest.raises(ValueError, match="strictly outside"):
        NativeNTFF(cube(), [*_objects(), g.KSIRFrequencyRx(point, "f")], 0.1, 100)


def test_incompatible_transform_rejected():
    objects = _objects()
    objects[1] = g.NTFFFrequencyTransform("box", "f", [0.1])
    with pytest.raises(ValueError, match="KSIRFrequencyTransform"):
        NativeNTFF(cube(), objects, 0.1, 100)


def _time_objects():
    return [
        g.NTFFSurface((0.1,) * 3, (0.9,) * 3, "box"),
        g.KSIRFrequencyTransform("box", "freq", [0.5], save_surface_dft=False),
        g.KSIRFrequencyRxSpherical(2, 75, 35, "freq", outputs=["Etheta", "Hphi"]),
        g.KSIRTimeRxSpherical(
            2, 75, 35, "box", outputs=["Etheta", "Hphi"], time_origin="first_arrival"
        ),
        g.KSIRTimeRxArray((3, 0.5, 0.5), (4, 0.5, 0.5), (1, 0, 0), "box", outputs=["Ex"]),
        g.KSIRTimeRx((3, 0.5, 0.5), "box", outputs=["Ex"], time_origin="first_arrival"),
        g.NTFFFrequencyTransform("box", "love", [0.5], save_surface_dft=False),
        g.NTFFFarField(75, 35, "love", outputs=["Etheta", "Hphi"]),
        g.NTFFTimeFarFieldArray(75, 75, 1, 35, 35, 1, "box", outputs=["Etheta", "Hphi"]),
    ]


def _compare_time(path, convert=lambda state: state, *, subgrid=False):
    op = cube()
    dt = 0.01
    monitor = NativeNTFF(op, _time_objects(), dt, 680, subgrid=subgrid)
    rng = np.random.default_rng(31)
    field = rng.normal(size=(op.physical_count, op.n, 6))
    # A converged transient stops before the planned final sample.
    for i in range(600):
        time = i * dt
        pulse = np.exp(-(((time - 3) / 0.45) ** 2))
        monitor.record(convert(field * pulse), time)
    with h5py.File(path, "w") as h5:
        monitor.write(h5)
        group = h5["ntff/box"]
        for key in ("time_far_field/ff1", "frequency/love"):
            assert group[key].attrs["trace"] == ("centered" if subgrid else "upwind")
        for time, freq in (
            (group["time/rx1"], group["frequency/freq/receivers/rx1"]),
            (group["time_far_field/ff1"], group["frequency/love/far_field/ff1"]),
        ):
            t = time["times"][:]
            if "time_origins" in time:
                t += time["time_origins"][0]
            for component in ("Etheta", "Hphi"):
                record = time[f"fields/{component}"][0]
                reference = freq[f"fields/{component}"][0, 0]
                assert abs(reference) > 1e-4
                value = dt * np.dot(record, np.exp(-1j * np.pi * t))
                np.testing.assert_allclose(value, reference, rtol=1e-3)
        array, point = group["time/rx2"], group["time/rx3"]
        start = int(round(point["time_origins"][0] / dt))
        length = point["fully_supported_lengths"][0]
        assert length == 600 and start > 0
        assert array["fields/Ex"].shape[0] == 2
        np.testing.assert_allclose(
            array["fields/Ex"][0, start : start + length], point["fields/Ex"][0, :length]
        )


@pytest.mark.parametrize("subgrid", (False, True))
def test_direct_time_projection(tmp_path, subgrid):
    _compare_time(tmp_path / "time.h5", subgrid=subgrid)


@pytest.mark.gpu
@pytest.mark.parametrize("subgrid", (False, True))
def test_direct_time_projection_cuda(tmp_path, gpu_device, subgrid):
    import pycuda.driver as cuda
    from pycuda.gpuarray import to_gpu

    cuda.init()
    context = cuda.Device(gpu_device).make_context()
    try:
        _compare_time(tmp_path / "time.h5", to_gpu, subgrid=subgrid)
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
@pytest.mark.parametrize("count", [1, 2, 23])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_time_history_stays_on_device(tmp_path, gpu_device, count, dtype, monkeypatch):
    """Check first, centred and final derivatives, including an early stop."""
    from pycuda import driver, gpuarray

    context = driver.Device(gpu_device).make_context()
    try:
        _check_time_history(
            tmp_path, count, dtype, monkeypatch, gpuarray.GPUArray, gpuarray.to_gpu, "cuda", 2e-12
        )
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
@pytest.mark.parametrize("count", [1, 2, 23])
def test_metal_time_history_stays_on_device(tmp_path, metal_dgtd_device, count, monkeypatch):
    from gprMax.dgtd.metal import Metal, _Field

    op = cube()
    op.k, op.nf = op.physical_count, op.ref.faces.shape[1]
    backend = Metal.standalone(op, metal_dgtd_device)
    _check_time_history(
        tmp_path, count, np.float32, monkeypatch, _Field, backend.buffer, "metal", 2e-5
    )


def _check_time_history(tmp_path, count, dtype, monkeypatch, array, upload, name, tolerance):
    op = cube()
    objects = [
        g.NTFFSurface((0.1,) * 3, (0.9,) * 3, "box"),
        g.KSIRTimeRx((3, 0.5, 0.5), "box", outputs=["Ey", "Hz"], time_origin="first_arrival"),
    ]
    groups = ["time/rx1"]
    if count > 2:
        objects.append(g.NTFFTimeFarField(64, 22, "box"))
        groups.append("time_far_field/ff1")
    fields = np.random.default_rng(16).normal(size=(count, op.physical_count, op.n, 6)).astype(dtype)
    steps = count if count == 2 else 40
    reference = NativeNTFF(op, objects, 0.1, steps)
    monitor = NativeNTFF(op, objects, 0.1, steps)
    with monkeypatch.context() as spy:
        def unexpected(*args, **kwargs):
            pytest.fail("DGTD time observer read a field during stepping")

        spy.setattr(array, "get", unexpected)
        for i, state in enumerate(fields):
            reference.record(state.astype(float), i * 0.1)
            monitor.record(upload(state), i * 0.1)
        if count == steps:
            with pytest.raises(ValueError, match="configured sample count"):
                monitor.record(upload(fields[-1]), count * 0.1)
    with h5py.File(tmp_path / "time.h5", "w") as out:
        reference.write(out.create_group("cpu"))
        monitor.write(out.create_group(name))
        for path in groups:
            cpu = out["cpu/ntff/box/" + path]
            device = out[name + "/ntff/box/" + path]
            assert device.attrs["collection_backend"] == name + "_device"
            np.testing.assert_array_equal(device["times"][:], cpu["times"][:])
            for component in cpu["fields"]:
                expected = cpu["fields"][component][:]
                np.testing.assert_allclose(
                    device["fields"][component][:], expected,
                    rtol=tolerance, atol=0.1 * tolerance * abs(expected).max(),
                )


@pytest.mark.parametrize("obj", _time_objects()[1:6] + _time_objects()[-1:])
def test_planar_time_and_ksir_requests_are_explicitly_rejected(obj):
    domain = g.DGTDDomain((0, 0, 0), (1, 1, np.inf))
    domain.add(obj)
    with pytest.raises(ValueError, match="requires 3D"):
        domain.make_spec(mode="TM")


@pytest.mark.parametrize("method", ["rk4", "verlet"])
@pytest.mark.parametrize("backend", [
    "cpu", pytest.param("cuda", marks=pytest.mark.gpu), pytest.param("metal", marks=pytest.mark.gpu),
])
def test_public_radiation_scene(method, tmp_path, request, backend):
    require_gmsh()
    from tests.dgtd.test_plane_wave import _scattering_scene

    options = {}
    if backend == "cuda":
        options.update(gpu=[request.getfixturevalue("gpu_device")], gpu_precision="double")
    elif backend == "metal":
        request.getfixturevalue("metal_dgtd_device")
        options.update(metal=True)

    scene, region = _scattering_scene(method)
    region.add(g.KSIRFrequencyTransform("scatter", "ksir", [2e9]))
    region.add(g.KSIRFrequencyRx((0.08, 0.045, 0.045), "ksir", outputs=["Ez"]))
    region.add(
        g.KSIRTimeRx((0.08, 0.045, 0.045), "scatter", outputs=["Ez"], time_origin="first_arrival")
    )
    region.add(g.NTFFTimeFarField(90, 0, "scatter", id="direct"))
    region.add(g.NTFFLayeredBackground("uniform", "x", ["background"], []))
    region.add(g.NTFFLayeredFrequencyTransform("scatter", "stack", "uniform", [2e9]))
    region.add(g.NTFFFarField(90, 180, "stack", outputs=["Ez"]))
    region.add(g.NTFFLayeredTimeTransform("scatter", "layered_time", "uniform"))
    region.add(g.NTFFLayeredTimeFarField(90, 0, "layered_time", id="layered"))
    path = tmp_path / "radiation"
    g.run(
        scenes=[scene],
        outputfile=path,
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
        **options,
    )
    with h5py.File(path.with_suffix(".h5")) as h5:
        root = h5["dgtd"] if method == "verlet" else h5
        surface = root["ntff/scatter"]
        for key in ("frequency/ksir/receivers/rx1", "time/rx1"):
            values = surface[key + "/fields/Ez"][:]
            assert np.all(np.isfinite(values)) and np.any(values)
        traces = surface["time_far_field"]
        direct = traces["direct/fields/Etheta"][:]
        layered = traces["layered/fields/Etheta"][:]
        if backend == "metal":
            assert traces["direct"].attrs["collection_backend"] == "metal_device"
            assert traces["layered"].attrs["collection_backend"] == "metal_device_layered"
            # Direct deposition combines J and M per patch. The response train
            # sums them in separate FP32 passes, including near zero crossings.
            assert np.max(abs(direct)) > 0
            np.testing.assert_allclose(layered, direct, rtol=0, atol=5e-6 * np.max(abs(direct)))
        else:
            np.testing.assert_allclose(layered, direct, atol=1e-18)
        reference = surface["frequency/stack/far_field/ff1/fields/Ez"][:]
    monitor = "dgtd/ntff/stack" if method == "verlet" else "stack"
    saved = g.evaluate_saved_surface_dft(path.with_suffix(".h5"), monitor, 90, 180)
    np.testing.assert_allclose(saved.range_normalized_fields["Ez"], reference)


def test_shortest_complete_collocated_history(tmp_path):
    op = cube()
    objects = [
        g.NTFFSurface((0.1,) * 3, (0.9,) * 3, "box"),
        g.NTFFTimeFarField(0.0, 0.0, "box"),
    ]
    observer = NativeNTFF(op, objects, 0.1, 100)
    minimum = observer.time_monitors[0].minimum_samples
    assert 1 < minimum < 100
    with pytest.raises(ValueError, match="retarded surface history"):
        NativeNTFF(op, objects, 0.1, minimum - 1)
    for i in range(minimum):
        observer.record(np.zeros((op.physical_count, op.n, 6)), i * 0.1)
    with h5py.File(tmp_path / "short.h5", "w") as h5:
        observer.write(h5)
        assert len(h5["ntff/box/time_far_field/ff1/times"]) == 1


@pytest.mark.gpu
@pytest.mark.parametrize("subgrid", (False, True))
def test_metal_direct_time_projection(tmp_path, metal_dgtd_device, subgrid):
    from gprMax.dgtd.metal import Metal

    op = cube()
    op.k, op.nf = op.physical_count, op.ref.faces.shape[1]
    backend = Metal.standalone(op, metal_dgtd_device)
    _compare_time(tmp_path / "metal.h5", backend.buffer, subgrid=subgrid)
