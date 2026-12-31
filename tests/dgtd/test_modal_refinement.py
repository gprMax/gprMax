"""Keep DGTD source refinement independent of the measurement grid."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.line_modes import LineApertureFEM
from gprMax.dgtd.modal_refinement import ModalBank, initial_frequencies, tracking_vectors
from gprMax.dgtd.native_ports import NativePorts
from gprMax.dgtd.port_tracking import _assign
from gprMax.dgtd.ports2d import _solve_band
from gprMax.eigenmode_config import EigenmodeBandSpec, EigenmodeTrackingConfig
from gprMax.eigenmode_tracking import _assign_step, _tracking_vectors
from gprMax.mode2d import mode2d_geometry
from tests.dgtd.test_dgtd_port_order import _port, _rings
from tests.dgtd.test_dgtd_vector_modes import _second_mode_guide, rectangle


@pytest.mark.parametrize("correlation", [0.85, 0.95])
def test_matching_agrees_with_yee(correlation):
    z0 = np.sqrt(mu_0 / epsilon_0)
    vectors = []
    for profile in ([1, 0], [correlation, np.sqrt(1 - correlation**2)]):
        e = np.array(profile, complex)[:, None]
        zero = np.zeros_like(e)
        h = 1j * e / z0
        yee = SimpleNamespace(num_modes=1, Et=e, Ea=zero, Ew=zero, Ht=h, Ha=zero, Hw=zero)
        dg = tracking_vectors(np.vstack([e, zero, zero]).T, np.vstack([h, zero, zero]).T)
        vectors.append(_tracking_vectors(yee, z0))
        np.testing.assert_allclose(dg, vectors[-1])
    old, new = vectors
    assert abs(np.vdot(old, new)) ** 2 == pytest.approx(correlation**2)
    frame = SimpleNamespace(groups=(), frequency=1e9, beta=np.array([2 * np.pi * 1e9 / c]))
    config = EigenmodeTrackingConfig()
    roots = -np.ones(1)
    assigned, scores = _assign_step(old, new, roots, roots, config, roots)
    _, dg_scores, _ = _assign(frame, old, new, 0.02, 0.8, config, frame)
    np.testing.assert_allclose(dg_scores, scores)
    assert (assigned[0] < 0) == (correlation**2 < config.tracking_overlap)


@pytest.mark.parametrize("settings,native,worst", [
    (None, 7, 2.826e-4),
    ({}, 7, 2.826e-4),
    (EigenmodeTrackingConfig(), 7, 2.826e-4),
    ({"midpoint_refinement": False}, 3, 1.4852e-3),
    ({"midpoint_tolerance": 1e-2}, 3, 1.4852e-3),
])
def test_wr90_midpoint_is_not_an_eigensolve(monkeypatch, settings, native, worst):
    fem = rectangle(6, 3, order=2)
    band = EigenmodeBandSpec("wr90", 9e9, 10e9, 3)
    solve = fem.solve
    calls = []

    def count(hz, *args, **kwargs):
        calls.append(hz)
        return solve(hz, *args, **kwargs)

    def align(frame, previous):
        return fem.track(frame, previous, requested_modes=(1,))

    monkeypatch.setattr(fem, "solve", count)
    bank = ModalBank(fem, {"tracking_config": settings}, band, np.array([0]), 3, align)
    assert len(calls) == len(set(calls)) == native == bank.native_count
    assert len(bank.errors) == native - 1
    assert max(bank.errors) == pytest.approx(worst, rel=2e-4)
    assert min(f.overlap[0] for f in bank.frames.values()) > 0.998
    np.testing.assert_array_equal(band.dft_frequencies, [9e9, 9.5e9, 10e9])
    if native == 3:
        # A separate solved midpoint is an oracle, never part of the trial.
        truth = solve(9.25e9, 3).beta[0] / 9.25e9
        trial = np.mean([bank.frames[f].beta[0] / f for f in (9e9, 9.5e9)])
        assert abs((trial - truth) / truth) == pytest.approx(0.0014841, rel=1e-4)


@pytest.mark.parametrize("family,mode", [("TM", 0), ("TE", 1)])
def test_line_maxwell_checks(family, mode):
    x = np.linspace(0, 0.02286, 17)
    fem = LineApertureFEM(
        np.column_stack((x[:-1], x[1:])), (epsilon_0, mu_0), mode2d_geometry(f"2D {family}z"), 2
    )
    band = EigenmodeBandSpec("line", 9e9, 10e9, 3)
    bank = _solve_band(fem, {"tracking_config": {"extra_candidates": 0}}, band, np.array([mode]), 0)
    assert bank.native_count == 7
    assert max(bank.errors) < bank.config.midpoint_tolerance
    assert np.all(bank.tested)
    frame = bank.frames[9e9]
    assert fem.midpoint_residual(frame, frame, [mode]) < 1e-9


def test_cutoff_and_lossy_rim():
    def solve(fem, band):
        return ModalBank(fem, {}, band, np.array([0]), 3, lambda f, last: fem.track(f, last))

    cutoff = solve(rectangle(4, 2, order=2), EigenmodeBandSpec("cutoff", 6e9, 7e9, 3))
    assert not np.any(cutoff.tested)
    assert np.isnan(cutoff.errors).all()
    lossy = solve(
        rectangle(4, 2, order=2, lossy=True, resistance=0.02),
        EigenmodeBandSpec("loss", 9e9, 10e9, 3),
    )
    assert np.all(lossy.tested)
    assert 0 < max(lossy.errors) < lossy.config.midpoint_tolerance


def test_drive_guard_below_cutoff_preserves_wr90_measurement_phase():
    fem = rectangle(4, 2, order=2)
    below = fem.track(fem.solve(6e9, 3))
    direct = fem.track(fem.solve(8e9, 3))
    guarded = fem.track(fem.solve(8e9, 3), below)
    assert not below.propagating[0] and guarded.propagating[0]
    # TE10 must use the same reference on a driven and a passive port.
    for a, b in zip(direct.fields(), guarded.fields()):
        np.testing.assert_allclose(a[0], b[0], atol=1e-7, rtol=1e-7)


def test_rotated_pair_requires_unrequested_partner():
    fem = _port(*_rings(8, jitter=0.00023), symmetry="C16v")
    frame = fem.track(fem.solve(14e9, 4), mode_polarizations="y", requested_modes=(1,))
    assert (0, 1) in frame.groups and not frame.is_eigenmode[0]
    assert fem.midpoint_residual(frame, frame, np.array([0])) < 1e-8


def test_overlap_recovery_realigns_cached_native_upper():
    calls = []

    def solve(frequency, *args, **kwargs):
        calls.append(frequency)
        return SimpleNamespace(frequency=frequency, propagating=np.ones(1, bool), beta=np.ones(1))

    def align(frame, previous):
        assert not hasattr(frame, "overlap")
        ok = previous is None or frame.frequency - previous.frequency <= 0.5e9
        frame.overlap = np.array([float(ok)])
        return frame

    fem = SimpleNamespace(solve=solve, midpoint_residual=lambda *args: 1e-5)
    options = {"tracking_config": {"midpoint_refinement": False, "max_solves": 1}}
    band = EigenmodeBandSpec("test", 9e9, 10e9, 2)
    bank = ModalBank(fem, options, band, np.array([0]), 1, align)
    assert calls == [9e9, 10e9, 9.5e9]
    assert bank.reasons == ["overlap"]
    np.testing.assert_array_equal(bank.frequencies, [9e9, 9.5e9, 10e9])
    options["tracking_config"]["max_depth"] = 0
    with pytest.raises(ValueError, match="lost overlap"):
        ModalBank(fem, options, band, np.array([0]), 1, align)
    with pytest.raises(ValueError, match="max_solves"):
        ModalBank(fem, options, band, np.array([0]), 1, align, checks=1)


def test_required_bins_and_guard_coverage():
    config = EigenmodeTrackingConfig(max_solves=1)
    band = EigenmodeBandSpec("band", 9e9, 10e9, 201, significant_range=(8.5e9, 10.5e9))
    expected = [8.5e9, *band.dft_frequencies, 10.5e9]
    np.testing.assert_array_equal(initial_frequencies(band, "auto", config), expected)
    near = np.nextafter(9.5e9, np.inf)
    np.testing.assert_array_equal(initial_frequencies(band, (8.5e9, near, 10.5e9), config), expected)
    with pytest.raises(ValueError, match="significant drive"):
        initial_frequencies(band, (9e9, 10e9), config)


def test_one_wr90_bank_for_drive_fields_and_three_s_bins(monkeypatch, tmp_path):
    op, objects, *_ = _second_mode_guide(False, conductivity=0)
    objects[0].kwargs["modes"] = (1,)
    band = g.EigenmodeBand(id="guide", fmin=9e9, fmax=10e9, points=3)
    drive = g.EigenmodeExcitation(port=1, mode=1)
    output = g.EigenmodeFieldOutput("basis", (1,))
    from gprMax.dgtd.vector_modes import ApertureFEM

    calls = []
    solve = ApertureFEM.solve

    def counted(self, hz, *args, **kwargs):
        calls.append(hz)
        return solve(self, hz, *args, **kwargs)

    monkeypatch.setattr(ApertureFEM, "solve", counted)
    ports = NativePorts(
        [band, *objects, drive, output], op, OpenMP(1), np.zeros(op.size), np.zeros(op.size),
        1e-12, 8192, {}, output_prefix=tmp_path / "test",
    )
    source = ports.modal[0]
    frequencies = source.tracking_frequencies
    assert len(calls) == len(frequencies) == len(set(calls))
    assert frequencies[0] < 9e9 and frequencies[-1] > 10e9
    assert len(frequencies[(frequencies >= 9e9) & (frequencies <= 10e9)]) == 7
    with h5py.File(tmp_path / "basis.modes.h5") as fields:
        group = fields["ports/1"]
        np.testing.assert_array_equal(group["frequencies"], frequencies)
        assert group["fields/Ey/values"].shape[:2] == (len(frequencies), 1)
    with h5py.File(tmp_path / "port.h5", "w") as results:
        ports.write_hdf5(results)
        group = results["eigenmode_ports/port1"]
        np.testing.assert_array_equal(group["frequency"], [9e9, 9.5e9, 10e9])
        assert group["S"].shape == (1, 3)
        tracking = group["mode_tracking"]
        assert tracking.attrs["NativeSolveCount"] == len(calls)
        assert tracking["midpoint_tested"].shape == (len(calls) - 1, 1)
        np.testing.assert_array_equal(tracking["final_frequencies"], frequencies)
