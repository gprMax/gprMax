"""Split fields use the normal receiver clock and the incident snapshot cell."""

import h5py
import numpy as np
import pytest

import gprMax as g
from tests.impedance_surfaces.test_impedance_sheets import _wall
from tests.updates.test_hard_source_timing_solve import backend_options

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("suppress_sibc_fit_plots")]
DEVICES = ["cpu", *[pytest.param(b, marks=pytest.mark.gpu) for b in ("cuda", "metal")]]

# The split H correction subtracts the dense curl contribution. Fused
# multiply-add can leave roundoff on the dark side. Scale the field bound
# by the driven trace and square it for SAR and absorbed power.
ISOLATION_RTOL = 1e-12


@pytest.mark.parametrize("backend", DEVICES)
@pytest.mark.parametrize("mode,axis", [("TM", 0), ("TE", 1), ("3D", 2)])
def test_absorption_samples_only_the_incident_sector(tmp_path, request, backend, mode, axis):
    """The tagged high side should match its own wall without any receivers."""
    options = backend_options(request, backend, "single")

    def solve(name, high, plate):
        scene = _wall(mode, axis, high, plate, tag="target", receivers=False)
        scene.add(g.MaterialDensity(density=1000, material_ids="host"))
        for monitor, output in ((g.SAR, "loss"), (g.Radiometry, "power")):
            scene.add(monitor(frequencies=(14e9,), waveform_id="pulse", tags="target", id=output))
        g.run(
            scenes=[scene], outputfile=tmp_path / name,
            hide_progress_bars=True, log_level=50, **options,
        )
        with h5py.File(tmp_path / f"{name}.h5") as result:
            sar, power = result["sar/loss"], result["radiometry/power"]
            assert sar["valid"][0] and power["valid"][0]
            adjacent = sar["cell_indices"][:, axis] == 12
            values = sar["sar"][0, adjacent]
            np.testing.assert_allclose(
                power["absorbed_power_density"][0, adjacent], 1000 * values, rtol=1e-6,
            )
            return values

    reference = solve("volume", high=True, plate=False)
    lit = solve("lit", high=True, plate=True)
    dark = solve("dark", high=False, plate=True)
    peak = np.max(reference)
    assert peak > 0
    np.testing.assert_allclose(lit, reference, atol=2e-5 * peak, rtol=2e-5)
    assert np.max(dark) < 1e-10 * peak


@pytest.mark.parametrize("high", [False, True])
def test_absorption_at_diagonal_impedance_contact(tmp_path, high):
    """Two disconnected lossy cells share the same geometric Ez coordinate."""
    scene = g.Scene()
    source = 0.015 if high else 0.005
    for obj in (
        g.Domain((0.020, 0.020, np.inf)), g.Discretisation((0.001,) * 3), g.DomainMode("TM"),
        g.TimeWindow(iterations=160), g.OMPThreads(1), g.PMLThickness(0),
        g.SurfaceImpedance(id="wall", resistance=300, plot_fit=False),
        g.Waveform(wave_type="ricker", amp=1, freq=16e9, id="pulse"),
        g.Material(id="host", er=1.5, mr=1, se=0.05, sm=0),
        g.MaterialDensity(density=1000, material_ids="host"),
        g.Box(p1=(0, 0, 0), p2=(0.020, 0.020, np.inf), material_id="pec"),
        g.Box(p1=(0.001, 0.001, 0), p2=(0.010, 0.010, np.inf), material_id="host", tag="target"),
        g.Box(p1=(0.010, 0.010, 0), p2=(0.019, 0.019, np.inf), material_id="host", tag="target"),
        g.Box(p1=(0.001, 0.010, 0), p2=(0.010, 0.019, np.inf), material_id="wall"),
        g.Box(p1=(0.010, 0.001, 0), p2=(0.019, 0.010, np.inf), material_id="wall"),
        g.HertzianDipole((source, source, np.inf), "z", "pulse"),
        g.Rx(p1=(0.010, 0.010, np.inf), outputs=["Ez"]),
        g.SAR(frequencies=(14e9,), waveform_id="pulse", tags="target", id="loss"),
        g.Radiometry(frequencies=(14e9,), waveform_id="pulse", tags="target", id="power"),
    ):
        scene.add(obj)
    g.run(
        scenes=[scene], outputfile=tmp_path / "diagonal",
        cpu_precision="double", hide_progress_bars=True, log_level=50,
    )
    with h5py.File(tmp_path / "diagonal.h5") as result:
        primary = result["rxs/rx1/Ez"]
        secondary = result[primary.attrs["ExtraTraces"]]
        traces = np.column_stack((primary[:], secondary[:]))
        peak = np.max(abs(traces[:, int(high)]))
        assert np.isfinite(peak) and peak > 0
        assert np.max(abs(traces[:, int(not high)])) < ISOLATION_RTOL * peak
        for group, quantity in (("sar/loss", "sar"), ("radiometry/power", "absorbed_power_density")):
            output = result[group]
            assert output["valid"][0]
            x, y = output["cell_indices"][:, :2].T
            corner = (x == y) & ((x == 9) | (x == 10))
            values = output[quantity][0, corner]
            lit = values[int(high)]
            assert np.isfinite(lit) and lit > 0
            assert 0 <= values[int(not high)] < ISOLATION_RTOL**2 * lit


@pytest.mark.parametrize("backend", DEVICES)
@pytest.mark.parametrize("high", [False, True])
def test_snapshot_and_receiver_keep_both_sides(tmp_path, request, backend, high):
    options = backend_options(request, backend, "single")
    scene = _wall("3D", 0, high, True, steps=110)
    scene.add(g.Rx(p1=(0.012, 0.009, 0.008), outputs=["Ez", "Hx"]))
    scene.add(g.Convergence(frequencies=(16e9,), interval=3e-11, min_time=1e-9))
    for ext, iteration in ((".h5", 70), (".vtkhdf", 75)):
        scene.add(g.Snapshot(
            p1=(0.009, 0.006, 0.005), p2=(0.015, 0.012, 0.011), dl=(0.001,) * 3,
            outputs=["Ez", "Hx"], iterations=iteration, filename="cut", fileext=ext,
        ))
    g.run(scenes=[scene], outputfile=tmp_path / "wall", hide_progress_bars=True, log_level=50, **options)

    with h5py.File(tmp_path / "wall.h5") as result:
        assert list(result["impedance_fields/rxs"]) == ["rx3"]
        for name, masks in (("Ez", (9, 6)), ("Hx", (1, 2))):
            primary = result[f"rxs/rx3/{name}"]
            secondary = result[primary.attrs["ExtraTraces"]]
            assert secondary.attrs["PrimaryDataset"] == primary.name
            assert primary.attrs["RegionMask"] == masks[0]
            np.testing.assert_array_equal(secondary.attrs["RegionMasks"], masks[1:])
            assert secondary.shape == (110, 1)
            assert secondary.attrs["TimeSampleOffset"] == primary.attrs["TimeSampleOffset"]
            pair = np.column_stack((primary[:], secondary[:]))
            peak = np.abs(pair[:, int(high)]).max()
            assert peak > 0
            assert np.abs(pair[:, int(not high)]).max() < 2e-5 * peak
            for ext, iteration in (("h5", 70), ("vtkhdf", 75)):
                with h5py.File(next(tmp_path.rglob(f"cut.{ext}"))) as snap:
                    native = snap[f"impedance_fields/{name}"]
                    match = np.all(native["GridPosition"][:] == (12, 9, 8), axis=1)
                    np.testing.assert_array_equal(native["Side"][:][match], [0, 1])
                    np.testing.assert_array_equal(native["RegionMask"][:][match], masks)
                    np.testing.assert_array_equal(native["Values"][:][match], pair[iteration])
                    cell = snap[name][:] if ext == "h5" else snap[f"VTKHDF/CellData/{name}"][:].T
                    left, right = np.split(cell, 2)
                    dark, driven = (left, right) if high else (right, left)
                    assert np.max(abs(dark)) < 2e-5 * np.max(abs(driven))


def test_four_regions_at_a_sheet_crossing(tmp_path):
    scene = _wall("TM", 0, True, True, steps=80, tag="target")
    scene.add(g.Plate(p1=(0, 0.012, 0), p2=(0.024, 0.012, np.inf), material_id="wall"))
    scene.add(g.Rx(p1=(0.012, 0.012, np.inf), outputs=["Ez"]))
    scene.add(g.Radiometry(frequencies=(14e9,), waveform_id="pulse", tags="target", id="power"))
    g.run(
        scenes=[scene], outputfile=tmp_path / "cross",
        hide_progress_bars=True, log_level=50, cpu_precision="double",
    )
    with h5py.File(tmp_path / "cross.h5") as result:
        first = result["rxs/rx3/Ez"]
        extra = result[first.attrs["ExtraTraces"]]
        assert first.attrs["RegionMask"] == 1
        np.testing.assert_array_equal(extra.attrs["RegionMasks"], [2, 4, 8])
        # The source is on the high-x, low-y side of the crossing.
        peak = np.max(abs(extra[:, 0]))
        assert np.isfinite(peak) and peak > 0
        assert np.max(abs(first[:])) < ISOLATION_RTOL * peak
        assert np.max(abs(extra[:, 1:])) < ISOLATION_RTOL * peak
        output = result["radiometry/power"]
        assert output["valid"][0]
        x, y = output["cell_indices"][:, :2].T
        power = output["absorbed_power_density"][0]
        lit = power[(x == 12) & (y == 11)].item()
        assert np.isfinite(lit) and lit > 0
        assert 0 <= power[(x == 12) & (y == 12)].item() < ISOLATION_RTOL**2 * lit


def test_partial_coarse_snapshot_uses_the_last_cells_full_stencil(tmp_path):
    scene = _wall("3D", 0, True, True, steps=85)
    # Each span rounds up to two 5 mm cells. The second centre needs the
    # screen at 12 mm even for an 11 mm requested upper limit.
    for width, name in ((0.011, "partial"), (0.015, "aligned")):
        scene.add(g.Snapshot(
            p1=(0.005, 0.006, 0.005), p2=(width, 0.012, 0.011),
            dl=(0.005, 0.001, 0.001), outputs=["Ez", "Hx"],
            iterations=75, filename=name, fileext=".h5",
        ))
    g.run(scenes=[scene], outputfile=tmp_path / "wall", hide_progress_bars=True, log_level=50)
    with h5py.File(next(tmp_path.rglob("partial.h5"))) as a, h5py.File(next(tmp_path.rglob("aligned.h5"))) as b:
        for name in ("Ez", "Hx"):
            np.testing.assert_array_equal(a[name][:], b[name][:])
            assert name in a["impedance_fields"]
