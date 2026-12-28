"""Transfer through planar layers at TF/SF cuts and closed-box cancellation."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import c

import gprMax as g
from gprMax.dgtd.incident_profile import IncidentProfile, _propagation
from gprMax.dgtd.plane_wave import PlaneWave
from gprMax.materials import Material


def test_exact_slab_echoes_and_integral():
    wave = PlaneWave.__new__(PlaneWave)
    wave.dt, wave.start, wave.stop = 0.01, 0.0, 10.0
    times = np.arange(1001) * wave.dt
    wave.table = np.exp(-(((times - 0.5) / 0.1) ** 2))
    air, soil = Material(0, "air"), Material(1, "soil")
    soil.er = 4
    bulk = SimpleNamespace(
        eps0=1.0,
        mu0=1.0,
        materials=[air, soil],
        groups=np.array([0, 1, 0]),
        law_ids=np.array([0, 1, 0]),
    )
    projection = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
    profile = IncidentProfile(wave, bulk, [0, 1, 2], projection)
    np.testing.assert_allclose(profile.sample(0.5)[0], [1, 1], atol=1e-12)
    np.testing.assert_allclose(profile.sample(2.5)[0], [-1 / 3, 1 / 3], atol=1e-12)
    np.testing.assert_allclose(profile.sample(4.5)[-1], [8 / 9, 8 / 9], atol=1e-12)
    np.testing.assert_allclose(profile.sample(8.5)[-1], [8 / 81, 8 / 81], atol=1e-12)
    np.testing.assert_allclose(profile.sample(0.495, 0.01)[0], wave.mean(0.495, 0.01), atol=1e-12)
    # Neither the source gate nor the causal front is generally on a step boundary.
    wave.table = np.ones_like(times)
    wave.start, wave.stop = 1.003, 6.0
    profile = IncidentProfile(wave, bulk, [0, 1, 2], projection)
    np.testing.assert_array_equal(profile.sample(1.0), 0.0)
    np.testing.assert_array_equal(profile.sample(2.0)[1], 0.0)
    np.testing.assert_allclose(profile.sample(1.0, 0.01)[0], [0.7, 0.7], atol=1e-9)
    wave.stop = wave.start + 0.005
    with pytest.raises(ValueError, match="sample interval"):
        IncidentProfile(wave, bulk, [0, 1, 2], projection)
    wave.stop = 6.0
    bulk.law_ids[-1] = 1
    with pytest.raises(ValueError, match="disagree"):
        IncidentProfile(wave, bulk, [0, 1, 2], np.array([[0.0, 1.0], [1.0, 2.0], [0.5, 3.0]]))


def test_dispersive_impedance():
    material = SimpleNamespace(
        er=3.0, mr=1.0, se=0.2, sm=0.1, type="debye", poles=1, tau=[0.5], deltaer=[2.0]
    )
    s = np.asarray([1.0 + 2j, 2.0 + 3j])
    z, gamma = _propagation(material, s, 1.0, 1.0)
    np.testing.assert_allclose(gamma / z, s * (3 + 2 / (1 + 0.5 * s)) + 0.2)
    np.testing.assert_allclose(gamma * z, s + 0.1)


def layered_scene(mode, dispersive=False):
    scene = g.Scene()
    planar = mode != "3D"
    scene.add(g.OMPThreads(2))
    scene.add(g.TimeWindow(time=1.5e-10))
    domain = g.DGTDDomain((0.0,) * 3, (0.03, 0.03, np.inf if planar else 0.03))
    scene.add(domain)
    if mode == "TE":
        scene.add(g.DomainMode(mode=mode))
    domain.add(g.DGTDSolver(field_order=2))
    domain.add(g.DGTDMesh(max_frequency=3e9, max_size=0.003, min_size=0.002))
    domain.add(g.Material(id="soil", er=4, mr=1, se=0, sm=0))
    if dispersive:
        domain.add(
            g.AddDebyeDispersion(poles=1, er_delta=[0.5], tau=[0.04e-9], material_ids=["soil"])
        )
    domain.add(g.Box(p1=(0.015, 0.0, 0.0), p2=domain.p2, material_id="soil"))
    domain.add(
        g.Waveform(id="p", wave_type="user", user_func=lambda t: np.sin(2 * np.pi * 2e9 * t))
    )
    domain.add(
        g.DiscretePlaneWaveAxial(
            axis="x",
            psi=180 if mode == "TE" else 90,
            waveform_id="p",
            p1=(0.009, 0.009, 0 if planar else 0.009),
            p2=(0.021, 0.021, np.inf if planar else 0.021),
        )
    )
    for x in (0.018, 0.024):
        domain.add(
            g.Rx(
                p1=(x, 0.015, np.inf if planar else 0.015), outputs=["Ey" if mode == "TE" else "Ez"]
            )
        )
    return scene


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize(
    "mode,dispersive", [("TM", False), ("TE", False), ("3D", False), ("TM", True), ("3D", True)]
)
@pytest.mark.parametrize(
    "backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu), pytest.param("metal", marks=pytest.mark.gpu)]
)
def test_closed_box_transmission(tmp_path, mode, dispersive, backend, request):
    gpu = [request.getfixturevalue("gpu_device")] if backend == "cuda" else None
    options = {}
    if backend == "metal":
        request.getfixturevalue("metal_dgtd_device")
        options = dict(metal=True, gpu_precision="single")
    path = tmp_path / "pulse"
    g.run(
        scenes=[layered_scene(mode, dispersive)],
        outputfile=path,
        gpu=gpu,
        **options,
        log_level=40,
        hide_progress_bars=True,
    )
    with h5py.File(path.with_suffix(".h5")) as h5:
        field = "Ey" if mode == "TE" else "Ez"
        inside, outside = (h5[f"rxs/rx{i}/{field}"][:] for i in (1, 2))
        time = np.arange(len(inside)) * h5.attrs["dt"]
    incident = (2 / 3) * np.sin(2 * np.pi * 2e9 * np.maximum(0, time - 0.012 / c))
    assert np.max(np.abs(outside)) < 0.025
    assert np.max(np.abs(inside - incident)) < (0.065 if dispersive else 0.03)
