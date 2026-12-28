"""Yee reference-spacing semantics for DG wave vectors and circulation probes."""

import json
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.field_monitors import FieldMonitors
from gprMax.dgtd.hp_cache import _inputs
from gprMax.dgtd.monitors2d import FieldMonitors2D
from gprMax.dgtd.plane_wave import wave_axes
from gprMax.dgtd.portable_sources import prepare_reference_objects
from gprMax.dgtd.study import bind_case, case_objects
from gprMax.scene_settings import SceneSettingsWarning
from tests.cmds_multiuse.test_plane_wave_2d import _build_3d_vector_dpw
from tests.dgtd.test_dgtd_native_ports import _box
from tests.dgtd.test_native_studies import _planar, _run
from tests.dgtd.test_standalone2d import _pair


SPACING = (0.001, 0.002, 0.003)


@pytest.mark.parametrize("strides", [(1, 1, 0), (1, 0, 1), (0, 1, 1), (1, -2, 3)])
def test_3d_vector_resolves_same_normal_as_yee(tmp_path, strides):
    yee = _build_3d_vector_dpw(tmp_path, strides, dl=SPACING)
    wave = g.DiscretePlaneWaveVector(
        p1=(0.007,) * 3, p2=(0.021,) * 3, psi=90, waveform_id="w", m_vec=strides
    )
    objects = [wave]
    medium = SimpleNamespace(waveforms=[])
    native = _inputs(objects, medium)
    prepare_reference_objects(objects, SPACING, None)
    direction, electric = wave_axes(objects[0])
    expected = np.asarray(strides) / SPACING
    np.testing.assert_allclose(direction, expected / np.linalg.norm(expected), atol=1e-14)
    actual = np.rad2deg([np.arccos(direction[2]), np.arctan2(direction[1], direction[0])])
    np.testing.assert_allclose(actual, yee.actual_angles, atol=1e-12)
    np.testing.assert_allclose(electric, yee.projections[:3], atol=1e-12)
    assert native != _inputs(objects, medium)
    # The same declaration is still a physical direction on a native mesh.
    np.testing.assert_allclose(wave_axes(wave)[0], strides / np.linalg.norm(strides), atol=1e-14)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("mode,psi,component", [("TM", 90, "Ez"), ("TE", 0, "Hz")])
def test_plane_wave_study_vector_matches_explicit_azimuth(tmp_path, mode, psi, component):
    def model(source):
        scene = _planar(mode)
        scene.add(g.Discretisation(SPACING))
        scene.add(g.PMLThickness(thickness=0))
        scene.add(g.Waveform(wave_type="user", id="pw", user_func=lambda t: np.exp(-t / 4e-11)))
        scene.add(source)
        scene.add(g.Rx((0.029, 0.029, np.inf), outputs=[component]))
        return scene

    shared = dict(p1=(0.018, 0.018, np.inf), p2=(0.042, 0.042, np.inf), psi=psi, waveform_id="pw")
    wave = g.DiscretePlaneWaveVector(**shared, m_vec=(0, 1, 0))
    study = g.PlaneWaveStudy([g.StudyCase("test", [g.ObjectState(wave, m_vec=(1, 1, 0))])])
    _run(model(wave), tmp_path / "vector", study)
    phi = np.rad2deg(np.arctan2(1.0, 2.0))
    _run(model(g.DiscretePlaneWaveAngles(**shared, theta=90, phi=phi)), tmp_path / "angle")
    with h5py.File(tmp_path / "vector.h5") as case, h5py.File(tmp_path / "angle.h5") as ref:
        result = json.loads(case["study/resolved_case"][()])["objects"]["plane_wave_1"]
        np.testing.assert_allclose(result["actual_angles"], (90, phi))
        path = f"rxs/rx1/{component}"
        assert np.any(ref[path][:])
        np.testing.assert_allclose(case[path][:], ref[path][:], rtol=1e-10, atol=1e-15)
    assert wave.kwargs["m_vec"] == (0, 1, 0)


@pytest.mark.parametrize("kind", [g.HertzianDipole, g.MagneticDipole])
@pytest.mark.parametrize("owner", [g.DGTDDomain, g.SubGridDGTD])
@pytest.mark.parametrize("window", [{"start": 1}, {"stop": 2}, {"start": 0, "stop": np.inf}])
def test_incomplete_or_nonfinite_dipole_interval_is_rejected_before_meshing(kind, owner, window):
    region = owner((0, 0, 0), (1, 1, 1))
    source = kind((0.5,) * 3, "z", "wave", **window)
    if owner is g.SubGridDGTD:
        region.add(source)
    with pytest.raises(ValueError, match="start and stop times must be"):
        region.make_spec([source])


def test_inferred_loops_use_yee_half_edges_and_preserve_explicit_centres(tmp_path):
    op = _box()
    xyz = op.ref.nodes @ op.xyz
    state = np.zeros((op.k, op.n, 6))
    # H = (3yz, 4xz, 2xy), so curl H = (-2x, y, z).
    state[..., 3:] = xyz[..., [1, 0, 0]] * xyz[..., [2, 2, 1]] * [3, 4, 2]
    point, spacing = (1.0, 0.5, 0.5), (0.4, 0.2, 0.3)
    fields = ["Ix", "Iy", "Iz", "Hz"]
    shared = g.Rx(point, outputs=fields)
    objects = [shared, g.Rx(point, outputs=fields, current_loop=spacing)]
    prepare_reference_objects(objects, spacing, None)
    probes = FieldMonitors(op, OpenMP(1), state.ravel(), objects, 0.1, 1, tmp_path)
    probes.sample(state, 0)
    with h5py.File(tmp_path / "result.h5", "w") as h:
        probes.write(h)
        for i, offset in [(1, 0.5), (2, 0)]:
            trace = h[f"rxs/rx{i}"]
            np.testing.assert_allclose(trace.attrs["Position"], point)
            np.testing.assert_allclose(trace.attrs["CurrentLoopWidths_m"], spacing)
            assert trace["Hz"][0] == pytest.approx(1.0)
            for axis, field in enumerate(fields[:3]):
                center = point + offset * np.diag(spacing)[axis]
                area = np.prod(spacing) / spacing[axis]
                np.testing.assert_allclose(trace[field].attrs["CurrentLoopCenter_m"], center)
                assert trace[field][0] == pytest.approx([-2, 1, 1][axis] * center[axis] * area)
    assert shared.current_loop is None and not hasattr(shared, "_dgtd_reference_spacing")


def test_planar_current_widths_and_center_follow_study_position(tmp_path):
    op = _pair("TE", "rk4")
    state = np.zeros((op.k, op.n, 3))
    # Hz = x y gives Ix = x dy dz and Iy = -y dx dz on the respective edges.
    xy = op.ref.nodes @ op.xyz
    state[..., 2] = np.prod(xy, axis=-1)
    rx = g.Rx((0.3, 0.3, np.inf), outputs=["Ix", "Iy"])
    study = g.GPRStudy([g.StudyCase("move", [g.ObjectState(rx, position=(0.5, 0.4, 0))])])
    objects = bind_case(study, None, [rx], None, 0)
    prepare_reference_objects(objects, (0.2, 0.1, 0.3), 2)
    objects = case_objects(objects, SimpleNamespace(study=study), op.mode, 0)
    probes = FieldMonitors2D(op, objects, 0.1, 1, tmp_path)
    probes.sample(state, 0)
    with h5py.File(tmp_path / "probe.h5", "w") as h:
        probes.write(h, 1)
        probe = h["rxs/rx1"]
        assert probe["Ix"][0] == pytest.approx(0.6 * 0.1 * 0.3)
        assert probe["Iy"][0] == pytest.approx(-0.45 * 0.2 * 0.3)
        np.testing.assert_allclose(probe["Ix"].attrs["CurrentLoopCenter_m"], [0.6, 0.4, 0])
    assert rx.point == (0.3, 0.3, np.inf)


def test_inferred_loop_outside_the_domain_is_rejected(tmp_path):
    op = _box()
    objects = [g.Rx((1.95, 0.5, 0.5), outputs=["Ix"])]
    prepare_reference_objects(objects, (0.2, 0.1, 0.3), None)
    with pytest.raises(ValueError, match="current_loop extends outside"):
        FieldMonitors(op, OpenMP(1), np.zeros(op.size), objects, 0.1, 1, tmp_path)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_automatic_current_loop_warning_and_manual_equivalence(tmp_path):
    scene = _planar("TE")
    scene.add(g.Discretisation(SPACING))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(g.Waveform(wave_type="user", id="pw", user_func=lambda t: np.exp(-t / 4e-11)))
    scene.add(g.MagneticDipole((0.022, 0.022, np.inf), "z", "pw"))
    rx = g.Rx((0.029, 0.030, np.inf), outputs=["Ix", "Iy", "Hz"])
    scene.add(rx)
    scene.add(g.Rx((0.0295, 0.030, np.inf), outputs=["Ix"], current_loop=SPACING))
    scene.add(g.Rx((0.029, 0.031, np.inf), outputs=["Iy"], current_loop=SPACING))
    assert "Rx.current_loop" in scene.validate().defaults
    with pytest.warns(SceneSettingsWarning, match="Rx.current_loop") as messages:
        _run(scene, tmp_path / "current")
    assert any(str(SPACING) in str(w.message) for w in messages)
    assert rx.current_loop is None
    with h5py.File(tmp_path / "current.h5") as data:
        for i, component in enumerate(("Ix", "Iy"), 2):
            automatic = data[f"rxs/rx1/{component}"][:]
            manual = data[f"rxs/rx{i}/{component}"][:]
            assert np.any(manual)
            np.testing.assert_allclose(automatic, manual, rtol=1e-12, atol=1e-15)
