"""Symmetry image completion at tetrahedral Huygens boxes."""

import h5py
import numpy as np
import pytest

from tests.dgtd.gmsh_support import require_gmsh

import gprMax as g
from gprMax.dgtd.native_ntff import NativeNTFF
from gprMax.ntff.closures import SymmetryPlane
from tests.dgtd.test_dgtd_native_ntff import cube


def _observer():
    op = cube((0, 0.6, 0.1), (0.4, 1, 0.9))
    op.symmetry_planes = (
        SymmetryPlane("x0", 0, 0, "pec"),
        SymmetryPlane("ymax", 1, 1, "pmc"),
    )
    surface = g.NTFFSurface((0, 0.6, 0.1), (0.4, 1, 0.9), "box")
    children = [
        surface,
        g.KSIRFrequencyTransform("box", "f", [0.1]),
        g.KSIRFarField(90, 0, "f", outputs=["Ex", "Ey", "Hz"]),
        g.NTFFFrequencyTransform("box", "love", [0.1]),
        g.NTFFFarField(45, 10, "love", outputs=["Etheta", "Ephi"]),
    ]
    return op, children


def _check(path, convert=lambda x: x):
    op, children = _observer()
    observer = NativeNTFF(op, children, 0.1, 20)
    fields = np.ones((op.physical_count, op.n, 6)) * 10
    observer.record(convert(fields), 0)
    with h5py.File(path, "w") as h5:
        observer.write(h5)
        root = h5["ntff/box/frequency"]
        group = root["f"]
        assert group.attrs["closure"] == "symmetry"
        assert group.attrs["symmetry_image_count"] == 4
        np.testing.assert_allclose(group.attrs["origin"], [0, 1, 0.5])
        data = group["surface_dft"]
        assert data["area_weights"][:].sum() == pytest.approx(6 * 0.8**2)
        # x0 PEC flips tangential E and normal H. ymax PMC has opposite parity.
        expected = np.array(
            [[1, 1, 1, 1, 1, 1], [1, -1, -1, -1, 1, 1], [1, -1, 1, -1, 1, -1], [1, 1, -1, 1, 1, -1]]
        )
        values = data["field"][0].reshape(4, -1, 6)
        np.testing.assert_allclose(
            values, np.broadcast_to(expected[:, None], values.shape), atol=1e-12
        )
        k = 0.2 * np.pi
        ref = -(k**2) / (4 * np.pi) * 0.8**3 * np.sinc(k * 0.4 / np.pi)
        np.testing.assert_allclose(group["far_field/ff1/fields/Ex"][:], ref, rtol=1e-8)
        # Test the reconstructed surface currents against the E/H parity.
        love = root["love/surface_dft"]
        normals = data["normals"][:]
        for key, current in (
            ("electric_current", np.cross(normals, data["field"][0, :, 3:])),
            ("magnetic_current", -np.cross(normals, data["field"][0, :, :3])),
        ):
            np.testing.assert_allclose(love[key][0], current, atol=1e-12)
    saved = g.evaluate_saved_surface_dft(path, "f", 90, 0)
    assert saved.mathematically_closed
    np.testing.assert_allclose(saved.range_normalized_fields["Ex"], ref, rtol=1e-8)


def test_image_completion_and_replay(tmp_path):
    _check(tmp_path / "symmetry.h5")


@pytest.mark.gpu
def test_image_completion_cuda(tmp_path, gpu_device):
    import pycuda.driver as cuda
    from pycuda.gpuarray import to_gpu

    cuda.init()
    context = cuda.Device(gpu_device).make_context()
    try:
        _check(tmp_path / "symmetry.h5", to_gpu)
    finally:
        context.pop()
        context.detach()


def test_images_enclose_mirrored_receivers_and_reject_open_face():
    op, children = _observer()
    receiver = g.KSIRFrequencyRx((-0.2, 1.2, 0.5), "f")
    with pytest.raises(ValueError, match="strictly outside"):
        NativeNTFF(op, [*children, receiver], 0.1, 20)
    children[0].omit_faces = ("z0",)
    with pytest.raises(ValueError, match="cannot also omit"):
        NativeNTFF(op, children, 0.1, 20)


def test_time_far_agrees_with_completed_frequency_transform(tmp_path):
    _time_far(tmp_path)


@pytest.mark.gpu
def test_cuda_time_far_with_images(tmp_path, gpu_device):
    from pycuda import driver, gpuarray

    context = driver.Device(gpu_device).make_context()
    try:
        _time_far(tmp_path, gpuarray.to_gpu)
    finally:
        context.pop()
        context.detach()


def _time_far(tmp_path, convert=lambda field: field):
    op, children = _observer()
    children.extend(
        [
            g.NTFFTimeFarField(45, 10, "box"),
            g.KSIRFrequencyRx((2, 2, 0.5), "f", outputs=["Ex"]),
            g.KSIRTimeRx((2, 2, 0.5), "box", outputs=["Ex"]),
        ]
    )
    dt = 0.025
    observer = NativeNTFF(op, children, dt, 400)
    fields = np.random.default_rng(19).normal(size=(op.physical_count, op.n, 6))
    for index in range(400):
        time = index * dt
        observer.record(convert(fields * np.exp(-(((time - 5) / 0.75) ** 2))), time)
    with h5py.File(tmp_path / "time.h5", "w") as h5:
        observer.write(h5)
        root = h5["ntff/box"]
        for flux, history, quantity in (
            ("love/far_field/ff1", "time_far_field/ff1", "Ephi"),
            ("f/receivers/rx1", "time/rx1", "Ex"),
        ):
            values = root[f"{history}/fields/{quantity}"][0]
            t = root[f"{history}/times"][:]
            if "time_origins" in root[history]:
                t += root[f"{history}/time_origins"][0]
            phasor = dt * np.dot(values, np.exp(-0.2j * np.pi * t))
            expected = root[f"frequency/{flux}/fields/{quantity}"][0, 0]
            assert abs(expected) > 1e-6
            np.testing.assert_allclose(phasor, expected, rtol=1e-3)


def test_standalone_symmetry_removes_pml_and_writes_images(tmp_path):
    require_gmsh()
    scene = g.Scene()
    scene.add(g.OMPThreads(2))
    scene.add(g.TimeWindow(iterations=15))
    domain = g.DGTDDomain((0, 0, 0), (0.06, 0.06, 0.06))
    scene.add(domain)
    domain.add(g.DGTDSolver(field_order=1, time_integrator="rk4"))
    domain.add(g.DGTDMesh("coarse", min_size=0.006, max_size=0.011, max_frequency=2e9))
    domain.add(g.PMLThickness(thickness_m=(0.006, 0, 0, 0, 0, 0)))
    domain.add(g.SymmetryBoundary(face="x0", type="pmc"))
    domain.add(g.Waveform(wave_type="sine", amp=1, freq=0.8e9, id="tone"))
    domain.add(g.HertzianDipole(p1=(0.018, 0.03, 0.03), polarisation="z", waveform_id="tone"))
    domain.add(g.NTFFSurface((0, 0.01, 0.01), (0.04, 0.05, 0.05), "box"))
    domain.add(g.NTFFFrequencyTransform("box", "f", [0.8e9]))
    domain.add(g.NTFFFarField(90, 0, "f"))
    path = tmp_path / "reduced"
    g.run(
        scenes=[scene],
        outputfile=path,
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
    )
    with h5py.File(path.with_suffix(".h5"), "r") as h5:
        assert not np.any(h5["dgtd"].attrs["pml_thickness_m"])
        group = h5["ntff/box/frequency/f"]
        assert group.attrs["symmetry_plane_types"][0] == b"pmc"
        assert group.attrs["symmetry_image_count"] == 2
        assert np.any(group["far_field/ff1/fields/Etheta"][:])


def test_surface_ids_and_requested_components_checked_before_solve():
    op, children = _observer()
    children.append(g.NTFFFarField(10, 20, "love", id="ff1", outputs="Ephi"))
    with pytest.raises(ValueError, match="Duplicate DGTD NTFF far-field"):
        NativeNTFF(op, children, 0.1, 20)
    children[-1] = g.NTFFFarField(10, 20, "love", id="other", outputs=["Bogus"])
    with pytest.raises(ValueError, match="unknown outputs"):
        NativeNTFF(op, children, 0.1, 20)


@pytest.mark.gpu
def test_metal_time_far_with_images(tmp_path, metal_dgtd_device):
    from gprMax.dgtd.metal import Metal

    op, _ = _observer()
    op.k, op.nf = op.physical_count, op.ref.faces.shape[1]
    backend = Metal.standalone(op, metal_dgtd_device)
    _time_far(tmp_path, backend.buffer)
