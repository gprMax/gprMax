"""A stopped FDTD run must match a fixed window of exactly the recorded length."""

import h5py
import numpy as np
import pytest

import gprMax as g
from tests.updates.test_hard_source_timing_solve import BACKENDS, backend_options


def _solve(stem, iterations, resistance, limit, receiver, options, *, policy=None, runs=1):
    scene = g.Scene()
    feed = g.VoltageSource(
        p1=(0.016,) * 3,
        polarisation="z",
        resistance=resistance,
        waveform_id="pulse",
        id="feed",
        spectrum_limit=limit,
    )
    for obj in (
        g.Domain((0.032,) * 3),
        g.Discretisation((0.002,) * 3),
        g.TimeWindow(iterations=iterations),
        g.PMLThickness(3),
        g.OMPThreads(1),
        g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"),
        feed,
    ):
        scene.add(obj)
    if receiver:
        scene.add(g.Rx((0.020, 0.016, 0.016), outputs=["Ez", "Hy", "Iz"]))
    if policy is not None:
        scene.add(policy)
    g.run(
        scenes=[scene],
        n=runs,
        geometry_fixed=runs > 1,
        outputfile=stem,
        hide_progress_bars=True,
        log_level=50,
        **options,
    )
    return feed


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("resistance", "limit", "receiver"), [(0, "nyquist", True), (50, 10, False)]
)
def test_voltage_port_uses_only_completed_samples(
    tmp_path, request, backend, resistance, limit, receiver
):
    options = backend_options(request, backend, "double" if backend == "cpu" else "single")
    requested = 513
    policy = g.Convergence(
        frequencies=(5e9,),
        dft_tolerance=0.01,
        energy_tolerance=0.01,
        interval=5e-11,
        consecutive=2,
    )
    args = resistance, limit, receiver, options
    feed = _solve(tmp_path / "early", requested, *args, policy=policy, runs=2)
    with h5py.File(tmp_path / "early1.h5") as first:
        count = int(first.attrs["Iterations"])
        assert 2 <= count < requested
    # A hard port keeps E(0), while a resistive port averages adjacent E samples.
    aligned = count if resistance == 0 else count - 1
    assert feed.result.time.size == aligned
    assert all(samples.size == requested for samples in feed._monitor.receiver.outputs.values())

    _solve(tmp_path / "fixed", count, *args)
    with h5py.File(tmp_path / "fixed.h5") as fixed:
        assert "convergence" not in fixed
        for run in (1, 2):
            with h5py.File(tmp_path / f"early{run}.h5") as early:
                report = early["convergence"]
                assert report.attrs["requested_samples"] == requested
                assert report.attrs["reason"] == "converged"
                assert report.attrs["completed_samples"] == early.attrs["Iterations"] == count
                assert report["time_s"][-1] == pytest.approx(count * early.attrs["dt"])
                assert early.attrs["nrx"] == int(receiver)
                assert early["srcs/src1/excitation/samples"].attrs["SampleCount"] == count
                port = early["ports/feed"]
                assert port.attrs["IndependentFrequencyResolution"] == 1 / (aligned * early.attrs["dt"])
                assert port.attrs["MeshFrequencyLimit"] == fixed["ports/feed"].attrs["MeshFrequencyLimit"]
                # This also checks every per-frequency mask and both current/voltage clocks.
                for group in ("ports/feed", "srcs/src1/excitation", *(("rxs/rx1",) if receiver else ())):
                    for key in fixed[group]:
                        actual, reference = early[group][key][:], fixed[group][key][:]
                        if resistance and group == "srcs/src1/excitation" and key == "samples":
                            # The early run consumes the last half-step within
                            # its requested window. The shorter fixed window
                            # ends at E(N-1), before that generator sample.
                            t_last = (count - 0.5) * fixed.attrs["dt"]
                            assert fixed[group].attrs["SourceStopTime"] < t_last
                            assert early[group].attrs["SourceStopTime"] > t_last
                            assert reference[-1] == 0
                            np.testing.assert_array_equal(actual, feed._monitor.source.waveformvalues_halfdt[:count])
                            np.testing.assert_array_equal(actual[:-1], reference[:-1])
                        else:
                            np.testing.assert_array_equal(actual, reference)


def test_unfinished_voltage_transient_keeps_full_window(tmp_path):
    policy = g.Convergence(frequencies=(5e9,), interval=5e-11)
    _solve(tmp_path / "short", 87, 50, 10, True, {}, policy=policy)
    with h5py.File(tmp_path / "short.h5") as output:
        report = output["convergence"]
        assert report.attrs["reason"] == "time_window"
        assert report.attrs["completed_samples"] == report.attrs["requested_samples"] == 87
        assert output.attrs["Iterations"] == output["rxs/rx1/Hy"].size == 87
        assert output["srcs/src1/excitation/samples"].size == 87
        assert output["ports/feed/Vtotal"].size == 86
