"""Timing of native impulsive sources on coupled DGTD inserts."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from tests.dgtd.test_native_studies import DEVICES, _run

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh"),
]


def _host(planar):
    scene = g.Scene()
    scene.add(g.Domain((0.09, 0.09, np.inf if planar else 0.09)))
    scene.add(g.Discretisation((0.003,) * 3))
    scene.add(g.TimeWindow(iterations=14))
    scene.add(g.PMLThickness(4))
    scene.add(g.OMPThreads(1))
    scene.add(g.Waveform(wave_type="impulse", amp=1, freq=1e9, id="drive"))
    if planar:
        scene.add(g.DomainMode("TM"))
    return scene


@pytest.mark.parametrize("device", DEVICES)
def test_lts_verlet_pins_the_current_shot_only(tmp_path, request, device):
    scene = _host(True)
    scene.add(g.SrcSteps((0.006, 0, 0)))
    patch = g.SubGridDGTD((0.024, 0.024, 0), (0.066, 0.066, np.inf), interface_matching="none")
    patch.add(g.DGTDMesh("coarse", max_frequency=2e9, max_size=0.006, geometry_order=1))
    patch.add(g.DGTDSolver(field_order=1, time_integrator="lts-verlet"))
    # The narrow PEC cylinder makes both source positions eligible for a slow tier.
    patch.add(g.Cylinder(p1=(0.036, 0.036, 0), p2=(0.036, 0.036, np.inf), r=0.0015, material_id="pec"))
    patch.add(g.HertzianDipole((0.052, 0.053, np.inf), "z", "drive"))
    patch.add(g.Rx((0.053, 0.053, np.inf), outputs=["Ez"]))
    scene.add(patch)
    _run(scene, tmp_path / "scan", request=request, device=device, n=2, geometry_fixed=True)
    strides, owners = [], []
    for i, x in enumerate((0.052, 0.058), 1):
        with h5py.File(tmp_path / f"scan{i}.h5") as output:
            dg = output["dgtd"]
            assert np.max(abs(dg["rxs/rx1/Ez"][:])) > 0
            position = dg["line_sources/src1"].attrs["Position"][:2]
            np.testing.assert_allclose(position, [x, 0.053])
            # Check the exported clock against the containing triangles.
            tri = dg["vertices"][:][dg["tri"][:], :2]
            delta = position - tri[:, 0]
            uv = np.linalg.solve((tri[:, 1:] - tri[:, :1]).transpose(0, 2, 1), delta[..., None])[:, :, 0]
            inside = (uv >= -1e-10).all(axis=1) & (uv.sum(axis=1) <= 1 + 1e-10)
            stride = dg["element_time_stride"][:]
            assert inside.any() and np.all(stride[inside] == 1)
            assert dg.attrs["slow_triangles"] == np.count_nonzero(stride > 1)
            strides.append(stride)
            owners.append(inside)
    assert np.any(strides[1][owners[0]] > 1)
    assert np.any(strides[0][owners[1]] > 1)


@pytest.mark.parametrize("source", [g.HertzianDipole, g.MagneticDipole])
def test_coupled_verlet_impulse_spectrum(tmp_path, source):
    frequency = 0.5e9
    electric = source == g.HertzianDipole

    def run(name, start):
        scene = _host(False)
        patch = g.SubGridDGTD((0.036,) * 3, (0.048,) * 3, interface_matching="none")
        patch.add(g.DGTDSolver(field_order=1, time_integrator="verlet"))
        patch.add(g.DGTDMesh("coarse", max_frequency=2e9, max_size=0.005, geometry_order=1))
        patch.add(g.Material(id="loss", er=2, se=0.1, mr=1, sm=0))
        patch.add(g.MaterialDensity(material_ids="loss", density=900))
        patch.add(g.Box(p1=(0.040,) * 3, p2=(0.044,) * 3, material_id="loss", tag="target"))
        patch.add(source((0.042,) * 3, "z", "drive", start=start, stop=1e-11))
        settings = dict(frequencies=frequency, waveform_id="drive", tags="target")
        normalisation = "current_moment" if electric else "waveform"
        patch.add(g.SAR(**settings, normalisation=normalisation, id="abs"))
        patch.add(g.Radiometry(**settings, window="hann", id="taper"))
        scene.add(patch)
        _run(scene, tmp_path / name)
        with h5py.File(tmp_path / f"{name}.h5") as output:
            dg = output["dgtd"]
            h = dg.attrs["integration_dt"]
            # Unit impulse lasts h for both fields. Magnetic kicks last h/2.
            step = h if electric else h / 2
            count = (output.attrs["Iterations"] - 1) * round(output.attrs["dt"] / step)
            t = np.arange(count) * step
            overlap = np.maximum(0, np.minimum(t + step, start + h) - np.maximum(t, start))
            phasor = np.exp(-2j * np.pi * frequency * (t + step / 2))
            result = dg["sar/abs"]
            assert result["valid"][0]
            assert result["tags/target/mass_average_sar"][0] > 0
            np.testing.assert_allclose(result["source_spectrum"][0], overlap @ phasor, rtol=1e-12)
            taper = np.hanning(2 * count + 1)[1::2]
            expected = overlap @ (taper * phasor)
            np.testing.assert_allclose(dg["radiometry/taper/source_spectrum"][0], expected, rtol=1e-10)
            return h

    h = run("first", 0.0)
    run("delayed", 1.25 * h)
