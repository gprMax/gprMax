"""Line and distributed loads must both drive a coupled 2D Verlet shear."""

from importlib.util import find_spec
from math import inf

import h5py
import numpy as np
import pytest

import gprMax as g

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh"),
]


def _run(path, drive, *, line=True, distributed=True, gpu=None, metal=None):
    """Retain all mesh cuts when turning a source off for a superposition check."""
    tm = drive == "plane"
    component = "Ez" if tm else "Hz"
    scene = g.Scene()
    scene.add(g.DomainMode(mode="TM" if tm else "TE"))
    scene.add(g.Domain(p1=(0.12, 0.12, inf)))
    scene.add(g.Discretisation(p1=(0.005,) * 3))
    scene.add(g.PMLThickness(thickness=3))
    scene.add(g.TimeWindow(iterations=64))
    scene.add(g.OMPThreads(n=2))
    scene.add(g.Waveform(wave_type="ricker", amp=1e-4 if tm else 1, freq=3e9, id="line"))
    scene.add(g.Waveform(wave_type="ricker", amp=float(distributed), freq=3.5e9, id="incident"))
    scene.add(g.Rx(p1=(0.09, 0.06, inf), outputs=[component]))
    patch = g.SubGridDGTD((0.04, 0.04, 0), (0.08, 0.08, inf))
    patch.add(g.DGTDMesh(preset="coarser", max_frequency=6e9, geometry_order=1))
    patch.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
    patch.add(g.Rx(p1=(0.066, 0.061, inf), outputs=[component]))
    if line:
        source = g.HertzianDipole if tm else g.MagneticDipole
        patch.add(source(p1=(0.057, 0.058, inf), polarisation="z", waveform_id="line"))
    if tm:
        patch.add(
            g.DiscretePlaneWaveAngles(
                p1=(0.05, 0.05, inf),
                p2=(0.07, 0.07, inf),
                theta=90,
                phi=23,
                psi=90,
                waveform_id="incident",
            )
        )
    else:
        # Interior PEC plates terminate the two rims of the TEM aperture.
        for y in (0.045, 0.070):
            patch.add(g.Box(p1=(0.047, y, 0), p2=(0.073, y + 0.005, inf), material_id="pec"))
        patch.add(g.EigenmodeBand(id="band", fmin=0.5e9, fmax=11.5e9, points=3))
        patch.add(
            g.EigenmodePort(
                port=1, p1=(0.055, 0.05, inf), p2=(0.055, 0.07, inf), direction="+", modes=1
            )
        )
        if distributed:
            patch.add(g.EigenmodeExcitation(port=1, mode=1, waveform="incident"))
    scene.add(patch)
    g.run(
        scenes=[scene],
        outputfile=path,
        gpu=gpu,
        cpu_precision="double",
        gpu_precision=metal or "double",
        metal=True if metal else None,
        log_level=40,
        hide_progress_bars=True,
    )
    with h5py.File(path.with_suffix(".h5")) as out:
        name = {"single": "Metal", "double": "Metal+OpenMP"}.get(metal, "CUDA" if gpu else "OpenMP")
        assert out["dgtd"].attrs["backend"] == name
        if line:
            assert out["dgtd/line_sources/src1"].attrs["component"] == component
        return np.stack([out[f"{root}rxs/rx1/{component}"][:] for root in ("dgtd/", "")])


@pytest.mark.parametrize("drive", ["plane", "port"])
def test_coupled_mixed_superposition(tmp_path, drive):
    line = _run(tmp_path / "line", drive, distributed=False)
    incident = _run(tmp_path / "incident", drive, line=False)
    mixed = _run(tmp_path / "mixed", drive)
    assert np.linalg.norm(line[0]) > 0 and np.linalg.norm(incident[0]) > 0
    for actual, reference in zip(mixed, line + incident):
        assert np.isfinite(actual).all() and np.any(actual)
        np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-10 * abs(reference).max())


@pytest.mark.gpu
@pytest.mark.parametrize("drive", ["plane", "port"])
def test_coupled_mixed_cpu_cuda_parity(tmp_path, gpu_device, drive):
    """The compact line-only CUDA load must never discard the retarded wave or port."""
    cpu = _run(tmp_path / "cpu", drive)
    cuda = _run(tmp_path / "cuda", drive, gpu=[gpu_device])
    for actual, reference in zip(cuda, cpu):
        assert np.isfinite(reference).all() and np.any(reference)
        np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-10 * abs(reference).max())


@pytest.mark.gpu
@pytest.mark.parametrize("drive", ["plane", "port"])
@pytest.mark.parametrize("precision", ["single", "double"])
def test_coupled_mixed_metal_parity(tmp_path, metal_dgtd_device, drive, precision):
    """The line current and distributed source must both reach each shear."""
    cpu = _run(tmp_path / "cpu", drive)
    device = _run(tmp_path / "metal", drive, metal=precision)
    for actual, reference in zip(device, cpu):
        assert np.isfinite(reference).all() and np.any(reference)
        tol = 1e-4 if precision == "single" else 1e-8
        floor = 2e-5 if precision == "single" else 1e-10
        np.testing.assert_allclose(actual, reference, rtol=tol, atol=floor * abs(reference).max())
