"""Receiver previews must describe the lattice actually built by each solver."""

from math import inf

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.field_monitors import array_points
from gprMax.receiver_preview import note_array
from gprMax.scene_settings import SceneReport, SceneSettingsWarning


def preview(array, *, dg=False, spacing=(1.0, 1.0, 1.0), axis=None, mode="3D"):
    report = SceneReport("DGTD" if dg else "FDTD")
    report.record("DomainMode", mode)
    note_array(report, array, dg=dg, spacing=spacing, axis=axis, key="RxArray")
    return report


def test_yee_rounding_and_partial_last_interval():
    array = g.RxArray((1.5, 1.7, 1.0), (6.2, 6.0, 1.0), (2.5, 1.6, 0.0))
    report = preview(array)
    line = report.defaults["RxArray"]
    assert "shape=(3, 3, 1), count=9" in line
    assert "first=(1, 2, 1) m, last=(5, 6, 1) m" in line
    assert "spacing=(2, 2, 0) m" in line
    assert "rounded" in line and "dl=(2.5, 1.6, 0)" in line
    with pytest.warns(SceneSettingsWarning, match="rounded"):
        report.notify()
    assert array.lower_point == (1.5, 1.7, 1.0)
    assert array.dl == (2.5, 1.6, 0.0)


def test_no_rounding_warning_for_unreachable_last_step_or_singleton_axis():
    array = g.RxArray((1, 0, 1), (4, 0, 1), (2, 0, 0))
    report = preview(array)
    assert "last=(3, 0, 1)" in report.settings["RxArray"]
    assert not report.defaults


def test_zero_step_uses_one_yee_cell_only_on_varying_axes():
    array = g.RxArray((0, 1, 1), (2, 1, 1), (0, 0, 0))
    line = preview(array).defaults["RxArray"]
    assert "count=3" in line and "spacing=(1, 0, 0) m" in line


@pytest.mark.parametrize("mode, z", [("2D TMz", 0), ("2D TEz", 2)])
def test_yee_array_uses_live_plane(mode, z):
    array = g.RxArray((0, 0, inf), (4, 4, inf), (1, 2, 0))
    report = preview(array, spacing=(1, 2, 2), axis=2, mode=mode)
    assert "shape=(5, 3, 1)" in report.settings["RxArray"]
    assert f"last=(4, 4, {z})" in report.settings["RxArray"]
    assert not report.defaults


def test_dg_lattice_respects_physical_spacing_and_exact_endpoint_tolerance():
    array = g.RxArray((0.1, 0.2, 0), (0.3, 0.5, 0.27), (0.1, 0.1, 0.1))
    points = array_points(array)
    report = preview(array, dg=True)
    line = report.settings["RxArray"]
    assert f"shape=(3, 4, 3), count={len(points)}" in line
    assert "first=(0.1, 0.2, 0) m, last=(0.3, 0.5, 0.2) m" in line
    assert "spacing=(0.1, 0.1, 0.1) m" in line
    assert "z fastest" in line
    np.testing.assert_allclose(points[:3], [[0.1, 0.2, z] for z in (0, 0.1, 0.2)])
    assert not report.defaults


@pytest.mark.parametrize("dg", [False, True])
def test_huge_lattice_is_described_without_allocating_points(dg):
    array = g.RxArray((1, 1, 1), (10**8,) * 3, (1, 1, 1))
    assert f"count={10**24}," in preview(array, dg=dg).settings["RxArray"]


@pytest.mark.parametrize("dg", [False, True])
@pytest.mark.parametrize("end, step", [(inf, 1), (np.nan, 1), (0.5, -1), (2, inf)])
def test_array_preview_checks_dgtd_bounds_and_leaves_yee_build_validation_intact(dg, end, step):
    array = g.RxArray((1, 1, 1), (end, 1, 1), (step, 0, 0))
    if dg:
        with pytest.raises(ValueError, match="DGTD RxArray"):
            preview(array, dg=dg)
        return
    report = preview(array, dg=dg)
    assert "build time" in report.settings["RxArray"]
    assert not report.defaults


def _receiver_scene(domain, receiver, *, axis=2, mode="TM", spacing=True):
    scene = g.Scene()
    extent = [0.04] * 3
    if axis is not None:
        extent[axis] = inf
        scene.add(g.DomainMode(mode))
    scene.add(domain(p1=tuple(extent)))
    if spacing:
        scene.add(g.Discretisation((0.001,) * 3))
    scene.add(g.PMLThickness(0))
    scene.add(g.TimeWindow(iterations=8))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
    scene.add(receiver)
    return scene


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("mode", ["TM", "TE"])
def test_domain_switch_previews_invariant_array_steps(axis, mode):
    def rotated(values):
        return tuple(np.roll(values, axis + 1))

    ends = rotated((0.022, 0.02, inf)), rotated((0.028, 0.02, inf))
    full = g.RxArray(*ends, dl=(0.002,) * 3)
    assert "count=4," in _receiver_scene(g.Domain, full, axis=axis, mode=mode).validate().settings["RxArray[1]"]
    with pytest.raises(ValueError, match=rf"invariant {'xyz'[axis]} axis.*dl\[{axis}\]=0"):
        _receiver_scene(g.DGTDDomain, full, axis=axis, mode=mode).validate()

    portable = g.RxArray(*ends, dl=rotated((0.002, 0, 0)))
    for domain in (g.Domain, g.DGTDDomain):
        report = _receiver_scene(domain, portable, axis=axis, mode=mode).validate()
        assert "count=4," in report.settings["RxArray[1]"]
    assert full.dl == (0.002,) * 3


@pytest.mark.parametrize("end, step, count, reason", [
    (0.028, 0, 7, "positive spacing"),
    (inf, 0.001, 19, "finite bounds on x"),
])
def test_domain_switch_previews_yee_array_shortcuts(end, step, count, reason):
    array = g.RxArray((0.022, 0.02, inf), (end, 0.02, inf), (step, 0, 0))
    report = _receiver_scene(g.Domain, array).validate()
    assert f"count={count}," in report.settings["RxArray[1]"]
    if step == 0:
        report = _receiver_scene(g.DGTDDomain, array).validate()
        assert f"count={count}," in report.settings["RxArray[1]"]
    with pytest.raises(ValueError, match=reason):
        _receiver_scene(g.DGTDDomain, array, spacing=False).validate()


@pytest.mark.parametrize("axis", [2, None])
def test_domain_switch_previews_current_loop_dimensions(axis):
    point = (0.022, 0.020, inf if axis is not None else 0.020)
    current = g.Rx(point, outputs=["Iz"])
    _receiver_scene(g.Domain, current, axis=axis, spacing=False).validate()
    with pytest.raises(ValueError, match="current_loop.*Discretisation"):
        _receiver_scene(g.DGTDDomain, current, axis=axis, spacing=False).validate()
    for domain in (g.Domain, g.DGTDDomain):
        report = _receiver_scene(domain, current, axis=axis).validate()
        assert ("Rx.current_loop" in report.defaults) == (domain is g.DGTDDomain)
    assert current.current_loop is None and not hasattr(current, "_dgtd_reference_spacing")

    explicit = g.Rx(point, outputs=["Iz"], current_loop=0.001)
    report = _receiver_scene(g.DGTDDomain, explicit, axis=axis, spacing=False).validate()
    assert "Rx.current_loop" not in report.defaults
    with pytest.raises(ValueError, match="omit current_loop and specify Discretisation"):
        _receiver_scene(g.Domain, explicit, axis=axis).validate()


@pytest.mark.parametrize("outputs, lengths", [(["Ex"], 0.001), (["Ix"], (0, 0.001, 0.001))])
def test_dgtd_preview_rejects_invalid_current_loops(outputs, lengths):
    rx = g.Rx((0.022, 0.02, inf), outputs=outputs, current_loop=lengths)
    with pytest.raises(ValueError, match="current_loop"):
        _receiver_scene(g.DGTDDomain, rx).validate()


@pytest.mark.parametrize("domain", [g.Domain, g.DGTDDomain])
def test_domain_switch_changes_preview_without_changing_receiver_requests(domain):
    scene = g.Scene()
    array = g.RxArray((0.002, 0.004, inf), (0.01, 0.004, inf), (0.0016, 0, 0))
    for obj in (
        domain((0.012, 0.012, inf)), g.Discretisation((0.001,) * 3),
        g.PMLThickness(0), g.TimeWindow(time=2e-11),
        g.Waveform(wave_type="ricker", amp=1, freq=2e9, id="src"), array,
        g.RxArray((0.003, 0.004, inf), (0.003, 0.004, inf), (0, 0, 0)),
    ):
        scene.add(obj)
    report = scene.validate()
    names = [key for key in report.settings if key.startswith("RxArray")]
    assert len(names) == 2
    assert "count=1," in report.settings[names[1]]
    if domain is g.Domain:
        assert "count=5," in report.defaults[names[0]]
    else:
        assert "count=6," in report.settings[names[0]]
        assert names[0] not in report.defaults
    assert array.dl == (0.0016, 0, 0)


@pytest.mark.integration
def test_preview_matches_persisted_yee_receiver_coordinates(tmp_path):
    scene = g.Scene()
    array = g.RxArray(
        (0.0021, 0.003, 0.004), (0.007, 0.005, 0.008), (0.0016, 0.002, 0.002)
    )
    for obj in (
        g.Domain((0.012,) * 3), g.Discretisation((0.001,) * 3),
        g.PMLThickness(0), g.TimeWindow(iterations=3), g.OMPThreads(1),
        g.Waveform(wave_type="ricker", amp=1, freq=2e9, id="src"),
        g.HertzianDipole((0.003,) * 3, "z", "src"), array,
    ):
        scene.add(obj)
    with pytest.warns(SceneSettingsWarning, match="RxArray"):
        g.run(scenes=[scene], outputfile=tmp_path / "array", log_level=40, hide_progress_bars=True)
    report = scene.validate()
    line = next(value for key, value in report.defaults.items() if key.startswith("RxArray"))
    with h5py.File(tmp_path / "array.h5") as file:
        count = int(file.attrs["nrx"])
        assert f"shape=(3, 2, 3), count={count}," in line
        points = np.asarray([file[f"rxs/rx{i}"].attrs["Position"] for i in range(1, count + 1)])
    assert "first=(0.002, 0.003, 0.004) m, last=(0.006, 0.005, 0.008) m" in line
    np.testing.assert_allclose(points[:2], [[0.002, 0.003, z] for z in (0.004, 0.006)])
    np.testing.assert_allclose(points[-1], [0.006, 0.005, 0.008])
