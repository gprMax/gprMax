"""Compare matched ports at cut impedance walls with the same uniform guide."""

from math import inf

import h5py
import numpy as np
import pytest

import gprMax as g
from tests.updates.test_hard_source_timing_solve import backend_options


def _guide(mode, wall, drive, rear, *, axis="x", debye=False, mode_solver="cpu"):
    """Extend only the cross-section behind the two fixed reference planes."""

    def point(length, width, height):
        return (length, width, height) if axis == "x" else (width, length, height)

    scene = g.Scene()
    if mode != "3D":
        scene.add(g.DomainMode(mode))
    height = 0.018 if mode == "3D" else inf
    scene.add(g.Domain(p1=point(0.072, 0.026, height)))
    scene.add(g.Discretisation(p1=(0.001,) * 3))
    scene.add(g.PMLThickness(thickness=point(8, 0, 0) * 2))
    scene.add(g.TimeWindow(iterations=360))
    scene.add(g.OMPThreads(1))
    if wall == "copper":
        surface = dict(preset="copper", fit_frequency_range=(1e9, 200e9), fit_order=8)
    elif wall == "foster":
        surface = dict(conductivity=1e4, fit_frequency_range=(1e9, 200e9), fit_order=4)
    else:
        surface = dict(resistance=inf)
    scene.add(g.SurfaceImpedance(id="wall", plot_fit=False, **surface))

    x0, x1 = (24 - rear) * 0.001, (48 + rear) * 0.001
    if mode == "3D":
        z0, z1, probe_z = 0.003, 0.015, 0.009
        walls = [
            (0.002, 0.005, 0.002, 0.016),
            (0.021, 0.024, 0.002, 0.016),
            (0.005, 0.021, 0.002, 0.005),
            (0.005, 0.021, 0.013, 0.016),
        ]
    else:
        z0, z1, probe_z = 0, inf, inf
        walls = [(0.002, 0.005, 0, inf), (0.021, 0.024, 0, inf)]
    if debye:
        scene.add(g.Material(id="bulk", er=2.25, mr=1, se=0.001, sm=0))
        scene.add(
            g.AddDebyeDispersion(poles=1, er_delta=(0.12,), tau=(1e-11,), material_ids=("bulk",))
        )
        scene.add(
            g.Box(
                p1=point(x0, 0.005, 0), p2=point(x1, 0.021, inf), material_id="bulk", averaging="n"
            )
        )
    for lo, hi, bottom, top in walls:
        scene.add(
            g.Box(
                p1=point(x0, lo, bottom), p2=point(x1, hi, top), material_id="wall", averaging="n"
            )
        )

    frequency = 11e9 if debye else 22e9
    scene.add(g.Waveform(wave_type="contsine", amp=1, freq=frequency, id="drive"))
    scene.add(g.EigenmodeBand(id="band", fmin=frequency, fmax=frequency, points=1))
    for number, x, sign in ((1, 0.024, "+"), (2, 0.048, "-")):
        scene.add(
            g.EigenmodePort(
                port=number,
                p1=point(x, 0.003, z0),
                p2=point(x, 0.023, z1),
                direction=sign,
                modes=(1,),
                anchors="auto",
                matched=True,
                mode_solver=mode_solver,
                plot_fields=False,
            )
        )
    scene.add(g.EigenmodeExcitation(port=drive, mode=1, waveform="drive", plot_waveform=False))
    # Measure both a bulk field and the tangential electric field on the wall.
    scene.add(g.Rx(point(0.036, 0.010, probe_z), outputs=["Hz" if mode == "TE" else "Ez"]))
    scene.add(g.Rx(point(0.036, 0.005, probe_z), outputs=["E" + axis if mode == "TE" else "Ez"]))
    return scene


def _solve(path, mode, wall, drive, rear, *, device=None, **geometry):
    device = device or {"cpu_precision": "double"}
    g.run(
        scenes=[_guide(mode, wall, drive, rear, **geometry)],
        outputfile=path,
        hide_progress_bars=True,
        log_level=40,
        **device,
    )
    with h5py.File(path.with_suffix(".h5")) as result:
        ports = [result[f"eigenmode_ports/port{i}"] for i in (drive, 3 - drive)]
        for port in ports:
            assert port["power_wave_valid_S"][0, 0] and port["coefficient_valid_S"][0, 0]
        waves = np.array(
            [
                [p[key][0, 0] for key in ("S", "incident", "outgoing", "anchor_complex_neff")]
                for p in ports
            ]
        )
        fields = np.array([next(iter(rx.values()))[:] for rx in result["rxs"].values()])
    assert np.isfinite(waves).all() and np.isfinite(fields).all()
    assert np.all(np.max(np.abs(fields), axis=1) > 0)
    # These short CW records contain the turn-on transient. Check for through
    # propagation and negligible reflection before comparing the complex waves.
    assert abs(waves[0, 0]) < 0.01
    assert 0.6 < abs(waves[1, 0]) < 1.05
    if wall != "pmc":
        assert np.all(waves[:, 3].imag < 0)
    return waves, fields


def _compare(actual, reference, *, single=False):
    waves, fields = actual
    ref_waves, ref_fields = reference
    tolerance = 2e-4 if single else 2e-8
    np.testing.assert_allclose(waves, ref_waves, rtol=tolerance, atol=tolerance / 20)
    # Normalize each trace independently so agreement in the strong bulk
    # field cannot hide a missing SIBC history on the much weaker wall probe.
    for trace, ref in zip(fields, ref_fields):
        np.testing.assert_allclose(trace, ref, rtol=0, atol=tolerance * np.max(np.abs(ref)))


@pytest.mark.integration
@pytest.mark.parametrize(
    "mode,wall,drive,geometry",
    [
        ("TM", "copper", 1, {}),
        ("TM", "pmc", 2, {}),
        ("TE", "copper", 1, {}),
        ("TE", "foster", 2, {"axis": "y"}),
        ("TM", "copper", 2, {"axis": "y", "debye": True}),
        pytest.param("3D", "copper", 2, {}, marks=pytest.mark.slow),
    ],
)
def test_cut_impedance_walls_match_uniform_guide(tmp_path, mode, wall, drive, geometry):
    # Two cells behind each split recover the uniform two-sided Yee stencil.
    # The retained device and both reference planes stay fixed in every run.
    reference = _solve(tmp_path / "uniform", mode, wall, drive, rear=2, **geometry)
    for rear in (0, 1):
        actual = _solve(tmp_path / f"rear_{rear}", mode, wall, drive, rear, **geometry)
        _compare(actual, reference)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize(
    "mode,wall,drive,axis", [("TM", "copper", 1, "x"), ("TE", "foster", 2, "y")]
)
@pytest.mark.parametrize(
    "backend,precision", [("cuda", "double"), ("metal", "single"), ("metal", "double")]
)
def test_device_cut_impedance_walls_match_cpu_reference(
    tmp_path, request, backend, precision, mode, wall, drive, axis
):
    single = precision == "single"
    device = backend_options(request, backend, precision)
    reference = _solve(tmp_path / "uniform", mode, wall, drive, rear=2, axis=axis)
    actual = _solve(
        tmp_path / f"{backend}_cut", mode, wall, drive, rear=0, axis=axis,
        device=device, mode_solver="metal" if single else "cpu",
    )
    _compare(actual, reference, single=single)


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["cpu", *(pytest.param(b, marks=pytest.mark.gpu) for b in ("cuda", "metal"))])
def test_detached_wall_cannot_overwrite_matched_rim(tmp_path, request, backend):
    """A rear-only SIBC has no rows on the guide's device-side cross-section."""
    scene = g.Scene()
    scene.add(g.DomainMode("TE"))
    scene.add(g.Domain(p1=(0.072, 0.026, inf)))
    scene.add(g.Discretisation(p1=(0.001,) * 3))
    scene.add(g.PMLThickness(thickness=(8, 0, 0, 8, 0, 0)))
    scene.add(g.TimeWindow(iterations=180))
    scene.add(g.OMPThreads(1))
    scene.add(g.Material(id="core", er=2, se=0, mr=1, sm=0))
    scene.add(
        g.Box(p1=(0.024, 0.010, 0), p2=(0.048, 0.016, inf), material_id="core", averaging="n")
    )
    scene.add(
        g.SurfaceImpedance(
            id="wall", conductivity=1e4, fit_frequency_range=(1e9, 200e9), fit_order=4
        )
    )
    scene.add(
        g.Box(p1=(0.019, 0.003, 0), p2=(0.024, 0.017, inf), material_id="wall", averaging="n")
    )
    scene.add(g.Waveform(wave_type="contsine", amp=1, freq=15e9, id="drive"))
    scene.add(g.EigenmodeBand(id="band", fmin=15e9, fmax=15e9, points=1))
    scene.add(
        g.EigenmodePort(
            port=1,
            p1=(0.024, 0.003, 0),
            p2=(0.024, 0.023, inf),
            direction="+",
            modes=(1,),
            matched=True,
        )
    )
    scene.add(g.EigenmodeExcitation(port=1, mode=1, waveform="drive", plot_waveform=False))
    # The guide deposits normal E one half cell behind the aperture. The
    # lower wall edge is on the guide's PEC rim. The upper edge and its
    # mirror about the core centre carry opposite fields in the first mode.
    for y in (0.003, 0.017, 0.009):
        scene.add(g.Rx((0.023, y, inf), outputs=["Ex"]))

    options = backend_options(request, backend, "single" if backend == "metal" else "double")
    g.run(
        scenes=[scene],
        outputfile=tmp_path / "rear",
        hide_progress_bars=True,
        log_level=40,
        **options,
    )
    with h5py.File(tmp_path / "rear.h5") as output:
        live = output["rxs/rx2/Ex"][:]
        assert np.isfinite(live).all() and np.max(abs(live)) > 0
        assert not np.any(output["rxs/rx1/Ex"][:])
        tolerance = 1e-5 if backend == "metal" else 1e-10
        np.testing.assert_allclose(
            live, -output["rxs/rx3/Ex"][:], rtol=0, atol=tolerance * np.max(abs(live))
        )
