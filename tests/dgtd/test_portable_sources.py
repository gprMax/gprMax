"""Check Yee dipole strengths against integrated DGTD source loads."""

from types import SimpleNamespace

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.monitors2d import LineSources
from gprMax.dgtd.point_sources import point_sources, stepped_objects
from gprMax.dgtd.portable_sources import prepare_dipoles
from gprMax.dgtd.study import bind_case, case_objects, scaled_waveform
from gprMax.waveforms import Waveform
from tests.dgtd.test_dgtd_point_sources import _quadratic_tet
from tests.dgtd.test_standalone2d import _pair

SPACING = (0.002, 0.003, 0.005)


def _drive(name="pulse", amplitude=2.5):
    wave = Waveform()
    wave.ID, wave.type, wave.amp = name, "user", amplitude
    wave.userfunc = lambda t: 1.0
    return wave


def test_shared_waveform_3d_integrated_moments_after_scan():
    op = _quadratic_tet()
    point = (0.21, 0.17, 0.32)
    sources = [kind(point, axis, "pulse") for kind in (g.HertzianDipole, g.MagneticDipole) for axis in "xyz"]
    objects = [*sources, g.SrcSteps((0.01, 0, 0))]
    prepare_dipoles(objects, SPACING, None)
    moved = stepped_objects(objects, None, 2)
    wave = _drive()
    rhs = np.zeros(op.size)
    for load in point_sources(op, moved, {"pulse": wave}, 0.1):
        np.testing.assert_allclose(load.position, (0.23, 0.17, 0.32))
        load.bind(OpenMP(1), rhs).stage(0.0)

    # Integrate the electric and magnetic currents over the mapped tetrahedron,
    # restoring the permittivity (3) and permeability (2) of the test medium.
    moments = -(op.curved.mass[0] @ rhs.reshape(op.n, 6)).sum(axis=0) * [3, 3, 3, 2, 2, 2]
    np.testing.assert_allclose(moments, [0.005, 0.0075, 0.0125, 2.5, 2.5, 2.5])
    assert wave.amp == 2.5
    assert all(src.point == point and scaled_waveform(src, wave) is wave for src in sources)


@pytest.mark.parametrize(
    "family,expected",
    [
        ("TM", [2.5, 500, 500]),  # Ez, Hx, Hy
        ("TE", [1.0, 1.5, 500]),  # Ex, Ey, Hz
    ],
)
def test_planar_strength_per_metre_including_transverse_loads(family, expected):
    op = _pair(family, "rk4")
    kinds = {"E": g.HertzianDipole, "H": g.MagneticDipole}
    sources = [kinds[field]((0.5, 0.5, np.inf), axis, "pulse") for field, axis in op.components]
    prepare_dipoles(sources, SPACING, 2)
    wave = _drive()
    lines = LineSources(op, sources, {"pulse": wave}, 0.1)
    rhs = np.zeros((op.k, op.n, 3))
    lines.add(rhs, 0.0)
    np.testing.assert_allclose(-(op.mass @ rhs).sum(axis=(0, 1)), expected)
    assert wave.amp == 2.5


@pytest.mark.parametrize("axis,factor", [(None, 1.0), (0, 500.0), (1, 1 / 0.003), (2, 200.0)])
def test_study_gain_and_waveform_override_preserve_dipole_conversion(axis, factor):
    source = g.MagneticDipole((0.01, 0.02, 0.03), "x", "pulse")
    state = g.ObjectState(source, waveform_id="other", scale=-0.5)
    study = g.GPRStudy([g.StudyCase("drive", [state]), g.StudyCase("off", [])])
    medium = SimpleNamespace(study=study, timewindow=1.0, waveforms=[_drive(), _drive("other", 4.0)])
    objects = bind_case(study, None, [source], None, 0)
    prepare_dipoles(objects, SPACING, axis)
    for index, expected in ((0, -2 * factor), (1, 0.0), (0, -2 * factor)):
        (item,) = case_objects(objects, medium, None, index)
        wave = next(w for w in medium.waveforms if w.ID == item.waveform_id)
        assert scaled_waveform(item, wave).calculate_value(0.0, 0.1) == pytest.approx(expected)
    assert study._current_resolved_case["objects"]["magnetic_dipole_1"]["scale"] == -0.5
    assert source.waveform_id == "pulse"
    assert [w.amp for w in medium.waveforms] == [2.5, 4.0]
