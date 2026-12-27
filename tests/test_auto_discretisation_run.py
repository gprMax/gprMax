"""Default Yee meshes must agree with runs using the reported spacings."""

from math import inf

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.auto_discretisation import infer_spacing
from gprMax.scene_settings import SceneSettingsWarning

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("mode", ["3D", "TM", "TE"])
def test_reported_automatic_steps_reproduce_waveform_with_default_pml(tmp_path, mode):
    z = 0.04 if mode == "3D" else inf
    dipole, component = (g.MagneticDipole, "Hz") if mode == "TE" else (g.HertzianDipole, "Ez")

    def model():
        scene = g.Scene()
        scene.add(g.OMPThreads(1))
        scene.add(g.Domain((0.04, 0.04, z)))
        if mode == "TE":
            scene.add(g.DomainMode("TE"))
        scene.add(g.TimeWindow(time=1e-9))
        scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="src"))
        scene.add(dipole((0.0175, 0.02, z / 2), "z", "src"))
        scene.add(g.Rx((0.02375, 0.02, z / 2), outputs=[component]))
        return scene

    auto = model()
    step = infer_spacing(auto)
    report = auto.validate()
    assert "Discretisation" in report.defaults and "PMLThickness" in report.defaults
    assert not any(isinstance(obj, g.Discretisation) for obj in auto.single_use_objects)

    explicit = model()
    explicit.add(g.Discretisation(step))
    explicit.add(g.PMLThickness(10))
    traces = []
    for scene, name in ((auto, "auto"), (explicit, "explicit")):
        with pytest.warns(SceneSettingsWarning) as messages:
            g.run(scenes=[scene], outputfile=tmp_path / name, log_level=40, hide_progress_bars=True)
        if scene is auto:
            assert any("Discretisation" in str(w.message) and str(step) in str(w.message) for w in messages)
        with h5py.File(tmp_path / (name + ".h5")) as result:
            np.testing.assert_array_equal(result.attrs["dx_dy_dz"], step)
            np.testing.assert_array_equal(result.attrs["nx_ny_nz"], report.settings["Grid cells"])
            traces.append(result[f"rxs/rx1/{component}"][:])
    assert np.isfinite(traces[0]).all() and np.any(traces[0])
    np.testing.assert_array_equal(*traces)
    assert not any(isinstance(obj, g.Discretisation) for obj in auto.single_use_objects)


def test_geometry_objects_read_uses_recorded_spacing_without_a_design_band(tmp_path):
    pitch = (0.001, 0.002, 0.0025)
    path = tmp_path / "geometry.h5"
    with h5py.File(path, "w") as geometry:
        geometry.attrs["dx_dy_dz"] = pitch
        geometry["material_keys"] = [b"pec"]
        geometry["data"] = np.zeros((2, 2, 2), dtype=np.int16)
    scene = g.Scene()
    scene.add(g.OMPThreads(1))
    scene.add(g.Domain(tuple(8 * dx for dx in pitch)))
    scene.add(g.TimeWindow(time=2e-11))
    scene.add(g.PMLThickness(0))
    scene.add(g.GeometryObjectsRead(p1=(0, 0, 0), geofile=path, material_database="fundamental"))
    scene.add(g.Rx(tuple(4 * dx for dx in pitch), outputs=["Ez"]))
    assert scene.validate().settings["Grid cells"] == (8, 8, 8)
    with pytest.warns(SceneSettingsWarning, match="Discretisation"):
        g.run(scenes=[scene], outputfile=tmp_path / "voxel", log_level=40, hide_progress_bars=True)
    with h5py.File(tmp_path / "voxel.h5") as result:
        np.testing.assert_array_equal(result.attrs["dx_dy_dz"], pitch)
