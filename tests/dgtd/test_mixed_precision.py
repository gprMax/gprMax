"""Standalone mixed-field storage and comparison with the FP64 reference."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g

needs_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def test_precision_validation():
    with pytest.raises(ValueError, match="precision"):
        g.DGTDSolver(precision="single")
    assert g.DGTDSolver(precision="mixed", backend="metal").precision == "mixed"
    domain = g.DGTDDomain((0, 0, 0), (0.1,) * 3)
    domain.add(g.DGTDMesh(max_frequency=3e9))
    domain.add(g.DGTDSolver(precision="mixed", time_integrator="lts-ab3"))
    assert domain.make_spec().time_integrator == "lts-ab3"
    patch = g.SubGridDGTD((0.02,) * 3, (0.08,) * 3)
    patch.add(g.DGTDMesh(max_frequency=3e9))
    patch.add(g.DGTDSolver(precision="mixed"))
    with pytest.raises(ValueError, match="standalone"):
        patch.make_spec()


def _run(path, case, precision, gpu=None, metal=None):
    scene = g.Scene()
    scene.add(g.OMPThreads(n=1))
    scene.add(g.TimeWindow(iterations=128))
    planar = case.startswith("2d")
    if planar:
        scene.add(g.DomainMode(mode="TM"))
    w = np.inf if planar else 0.06
    region = g.DGTDDomain((0, 0, 0), (0.06, 0.05, w))
    scene.add(region)
    method = "lts-ab3" if case.endswith("-ab") else "rk4"
    region.add(g.DGTDSolver(field_order=2, time_integrator=method, precision=precision))
    region.add(g.DGTDMesh(preset="coarser", max_frequency=3e9, geometry_order=1))
    region.add(g.Waveform(wave_type="sine", amp=1, freq=3e9, id="drive"))
    z = np.inf if planar else 0.022
    point = (0.026, 0.022, z)
    if "wall" in case:
        region.add(g.SurfaceImpedance(id="skin", preset="copper", fit_frequency_range=(1e9, 4e9)))
        region.add(g.Plate(p1=(0.045, 0, 0), p2=(0.045, 0.05, w), material_id="skin"))
    if "terminal" in case:
        region.add(g.VoltageSource(point, "z", 0, "drive", id="source"))
    else:
        region.add(g.HertzianDipole(p1=point, polarisation="z", waveform_id="drive"))
    region.add(g.Rx(p1=(0.032, 0.026, z), outputs=["Ez"]))
    g.run(
        scenes=[scene], outputfile=path, gpu=gpu, metal=metal,
        gpu_precision="double" if metal and precision == "native" else "single",
        log_level=40, hide_progress_bars=True,
    )
    with h5py.File(path.with_suffix(".h5")) as f:
        attrs = f["dgtd"].attrs
        mixed = precision == "mixed"
        assert attrs["field_precision"] == ("single" if mixed else "double")
        fields = f["dgtd/final_fields"][:]
        assert fields.dtype == (np.float32 if mixed else np.float64)
        if mixed:
            assert attrs["precision"] == "mixed"
            assert attrs["operator_precision"] == "double"
            if metal:
                assert attrs["backend"] == "Metal+OpenMP"
                assert "binary64" in attrs["operator_arithmetic"]
            if case in ("3d", "3d-ab") and (gpu or metal):
                assert attrs["mixed_operator_buffer"] == "none"
            elif not planar:
                assert attrs["mixed_operator_buffer"] == "double"
        result = [fields, f["rxs/rx1/Ez"][:]]
        if "terminal" in case:
            result += [f["ports/source/Itotal"][:], f["ports/source/Vtotal"][:]]
        return result


def _compare(path, case, gpu=None):
    native = _run(path / "native", case, "native")
    mixed = _run(path / "mixed", case, "mixed", gpu)
    for a, b in zip(native, mixed):
        assert np.isfinite(b).all()
        assert np.linalg.norm(a) > 0
        assert np.linalg.norm(a - b) / np.linalg.norm(a) < 2e-5


@needs_gmsh
@pytest.mark.parametrize(
    "case",
    ["2d", "2d-ab", "2d-terminal", "3d", "3d-terminal", "3d-ab", "3d-terminal-ab", "3d-wall-ab"],
)
def test_mixed_openmp(tmp_path, case):
    _compare(tmp_path, case)


@needs_gmsh
def test_mixed_terminal_overflow_at_final_sample(tmp_path):
    """The last hard voltage projection occurs after the final RK update."""
    end = 1e-15

    def run(precision):
        scene = g.Scene()
        scene.add(g.OMPThreads(n=1))
        scene.add(g.TimeWindow(time=end))
        region = g.DGTDDomain((0, 0, 0), (0.06, 0.05, 0.06))
        scene.add(region)
        region.add(g.DGTDSolver(field_order=1, time_integrator="rk4", precision=precision))
        region.add(g.DGTDMesh(preset="coarser", max_frequency=3e9, geometry_order=1))
        region.add(g.Waveform(wave_type="impulse", amp=1e40, freq=3e9, id="drive"))
        region.add(g.VoltageSource((0.026, 0.022, 0.022), "z", 0, "drive", start=end, stop=2 * end))
        g.run(scenes=[scene], outputfile=tmp_path / precision, log_level=40, hide_progress_bars=True)

    run("native")
    with h5py.File(tmp_path / "native.h5") as f:
        fields = f["dgtd/final_fields"][:]
        assert np.isfinite(fields).all()
        assert np.abs(fields).max() > np.finfo(np.float32).max
    with pytest.raises(FloatingPointError, match="Nonfinite field"):
        run("mixed")
    assert not (tmp_path / "mixed.h5").exists()


@needs_gmsh
@pytest.mark.gpu
@pytest.mark.parametrize(
    "case",
    ["2d", "2d-ab", "2d-terminal", "3d", "3d-terminal", "3d-ab", "3d-terminal-ab", "3d-wall-ab"],
)
def test_mixed_cuda(tmp_path, gpu_device, case):
    _compare(tmp_path, case, gpu=[gpu_device])


@pytest.mark.gpu
def test_surface_dft_reads_fp32_and_accumulates_in_fp64(gpu_device):
    """A sub-ulp increment must survive the FP64 spectral sum on the device."""
    from pycuda import driver, gpuarray

    from gprMax.dgtd.native_ntff import _cuda_surface_dft

    context = driver.Device(gpu_device).make_context()
    try:
        ids = np.array([1, 2, 5], dtype=np.int32)
        state = np.arange(1, 8, dtype=np.float32)
        field = gpuarray.to_gpu(state)
        weights = np.exp(1j * np.linspace(0.01, 1, 65))
        total, accumulate = _cuda_surface_dft(ids, len(weights), field_dtype=np.float32)
        for scale in [1.0, 2**-30, -1.0]:
            accumulate(field, weights * scale)
        expected = 2**-30 * weights[:, None] * state[ids]
        np.testing.assert_allclose(total.get(), expected, atol=2e-15)
        del field, total, accumulate
    finally:
        context.pop()
        context.detach()


@needs_gmsh
@pytest.mark.gpu
@pytest.mark.parametrize(
    "case",
    ["2d", "2d-ab", "2d-terminal", "3d", "3d-terminal", "3d-ab", "3d-terminal-ab", "3d-wall-ab"],
)
@pytest.mark.parametrize("precision", ["mixed", "native"])
def test_mixed_metal(tmp_path, case, metal_dgtd_device, precision):
    cpu = _run(tmp_path / "cpu", case, precision)
    hybrid = _run(tmp_path / "hybrid", case, precision, metal=True)
    for ref, result in zip(cpu, hybrid):
        assert np.isfinite(result).all() and np.linalg.norm(ref) > 0
        assert np.linalg.norm(result - ref) / np.linalg.norm(ref) < (2e-6 if precision == "mixed" else 1e-10)
