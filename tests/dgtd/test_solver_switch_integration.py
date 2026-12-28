"""Run a Yee model and its extent-only DGTD counterpart with the same declarations."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest
from scipy.constants import c

import gprMax as g

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh"),
]


def _scene(domain, objects):
    scene = g.Scene()
    scene.add(domain)
    for obj in objects:
        scene.add(obj)
    return scene


def _solve(scene, stem, component):
    g.run(scenes=[scene], outputfile=stem, log_level=40, hide_progress_bars=True)
    with h5py.File(stem.with_suffix(".h5")) as result:
        probe = result["rxs/rx1"]
        assert probe.attrs["Name"] == "probe"
        dataset = probe[component]
        samples = dataset[:]
        assert samples.shape == (result.attrs["Iterations"],)
        assert np.isfinite(samples).all() and np.any(samples)
        interval = dataset.attrs["SampleInterval"]
        times = dataset.attrs["TimeSampleOffset"] + np.arange(samples.size) * interval
        return times, samples


@pytest.mark.parametrize(
    "mode, dipole, component, native_amplitude",
    [
        ("3D", g.HertzianDipole, "Ez", 0.002),
        ("TM", g.HertzianDipole, "Ez", 1.0),
        ("TE", g.MagneticDipole, "Hz", 500.0),
    ],
)
def test_switch_domain_and_reuse_yee_inputs(tmp_path, mode, dipole, component, native_amplitude):
    """Switch domains, compare with explicit DG units, then repeat the original Yee solve."""
    planar = mode != "3D"
    extent = (0.012, 0.012, np.inf if planar else 0.024)
    source_point = (0.004, 0.006, extent[2] / 2)
    rx_point = (0.007, 0.006, extent[2] / 2)
    common = [g.OMPThreads(1), g.TimeWindow(time=3.2e-11)]
    if planar:
        common.append(g.DomainMode(mode))
    else:
        common.append(g.Material(id="slab", er=2, mr=1, se=0, sm=0))
        common.append(g.Box(p1=(0, 0, 0), p2=(0.012, 0.004, 0.024), material_id="slab"))

    spacing = g.Discretisation((0.001, 0.001, 0.002))
    pml = g.PMLThickness(thickness=2 if planar else 0)
    pulse = g.Waveform(wave_type="ricker", amp=1.0, freq=2e9, id="pulse")
    source = dipole(source_point, "z", "pulse")
    probe = g.Rx(rx_point, outputs=[component], id="probe")
    objects = [*common, spacing, pml, pulse, source, probe]
    if not planar:
        objects.append(g.TimeStepStabilityFactor(0.8))
    yee_scene = _scene(g.Domain(p1=extent), objects)
    yee_times, yee_samples = _solve(yee_scene, tmp_path / "yee", component)

    reference = g.DGTDDomain((0, 0, 0), extent)
    if planar:
        domain = g.DGTDDomain(extent)
        # The automatic size limit uses twice the shortest in-plane Yee spacing.
        reference.add(g.DGTDMesh(max_size=0.002))
    else:
        mesh = g.DGTDMesh(max_size=0.0035, geometry_order=1)
        solver = g.DGTDSolver(field_order=1, time_integrator="rk4")
        domain = g.DGTDDomain(p1=extent, mesh=mesh, solver=solver)
        reference.add(mesh)
        # The stability factor scales the native RK4 Courant number of 0.75.
        reference.add(g.DGTDSolver(field_order=1, time_integrator="rk4", courant=0.6))
    dg_times, dg_samples = _solve(_scene(domain, objects), tmp_path / "dg", component)
    widths = (0.002, 0.002, 0.0) * 2 if planar else (0.0,) * 6
    with h5py.File(tmp_path / "dg.h5") as result:
        mesh = result["dgtd"]
        np.testing.assert_array_equal(mesh.attrs["reference_spacing_m"], spacing.discretisation)
        np.testing.assert_allclose(mesh.attrs["pml_thickness_m"], widths)
        if planar:
            assert mesh.attrs["mode"] == f"2D {mode}z"
        else:
            assert "slab" in mesh["tet_names"].asstr()[:]
            assert mesh.attrs["order"] == 1
            assert mesh.attrs["time_integrator"] == "rk4"
            assert mesh.attrs["courant"] == pytest.approx(0.6)

    # The Yee electric source spans a 2 mm z edge. The magnetic source already
    # supplies a moment. Planar DG uses each moment per 2 mm of invariant length.
    native_inputs = [
        *common,
        g.PMLThickness(thickness_m=widths),
        g.Waveform(wave_type="ricker", amp=native_amplitude, freq=2e9, id="pulse"),
        dipole(source_point, "z", "pulse"),
        g.Rx(rx_point, outputs=[component], id="probe"),
    ]
    ref_times, ref_samples = _solve(_scene(reference, native_inputs), tmp_path / "native", component)
    with h5py.File(tmp_path / "native.h5") as result:
        assert "reference_spacing_m" not in result["dgtd"].attrs
    np.testing.assert_array_equal(dg_times, ref_times)
    np.testing.assert_allclose(dg_samples, ref_samples, rtol=1e-10, atol=1e-14)

    assert pulse.kwargs["amp"] == 1.0
    assert source.point == source_point and probe.point == rx_point
    assert pml.thickness_m is None
    assert domain.solver.courant is None
    if planar:
        assert domain.mesh.max_size is None
    repeat_times, repeat_samples = _solve(yee_scene, tmp_path / "repeat", component)
    np.testing.assert_array_equal(repeat_times, yee_times)
    np.testing.assert_array_equal(repeat_samples, yee_samples)


def test_switch_domain_with_matched_tem_ports(tmp_path):
    """Both end planes of a parallel-plate line are matched, with no rear cells."""
    length, width, frequency = 0.024, 0.012, 3e9
    extent = (length, width, np.inf)
    objects = [
        g.OMPThreads(1),
        g.DomainMode("TE"),
        g.Discretisation((0.004,) * 3),
        g.PMLThickness(thickness=0),
        g.TimeWindow(time=1.3e-9),
        g.Waveform(wave_type="ricker", amp=1, freq=frequency, id="pulse"),
        g.EigenmodeBand(id="band", fmin=frequency, fmax=frequency, points=1),
    ]
    for number, x, direction in ((1, 0, "+"), (2, length, "-")):
        objects.append(
            g.EigenmodePort(
                port=number,
                p1=(x, 0, np.inf),
                p2=(x, width, np.inf),
                direction=direction,
                modes=1,
                matched=True,
            )
        )
    objects.append(g.EigenmodeExcitation(port=1, mode=1, waveform="pulse"))

    def solve(domain):
        stem = tmp_path / domain.__name__
        g.run(
            scenes=[_scene(domain(p1=extent), objects)],
            outputfile=stem,
            cpu_precision="double",
            hide_progress_bars=True,
            log_level=40,
        )
        with h5py.File(stem.with_suffix(".h5")) as output:
            ports = [output[f"eigenmode_ports/port{i}"] for i in (1, 2)]
            for port in ports:
                assert port["coefficient_valid_S"][0, 0] and port["power_wave_valid_S"][0, 0]
                for name in ("incident", "outgoing", "S"):
                    assert np.isfinite(port[name][0, 0])
            return np.array([port["S"][0, 0] for port in ports])

    yee, dg = solve(g.Domain), solve(g.DGTDDomain)
    # Only TEM propagates at 3 GHz. The guide is lossless and the physical
    # distance between reference planes fixes the transmission phase.
    expected = [0, np.exp(-2j * np.pi * frequency * length / c)]
    for column in (yee, dg):
        np.testing.assert_allclose(column, expected, atol=0.005)
    np.testing.assert_allclose(np.abs(yee), np.abs(dg), atol=0.001)


@pytest.mark.slow
@pytest.mark.parametrize("domain", [g.Domain, g.DGTDDomain])
def test_matched_dielectric_contact(tmp_path, domain):
    """The downstream step reflects one ninth of the incident TEM power."""
    from examples.features.eigenmode_ports.matched_contact.matched_contact import solve

    internal = solve(domain, 0.003, tmp_path / "internal")
    exterior = solve(domain, 0.0, tmp_path / "exterior")
    for s11, s21 in (internal, exterior):
        assert abs(s11) == pytest.approx(1 / 3, abs=0.005)
        assert abs(s11) ** 2 + abs(s21) ** 2 == pytest.approx(1, abs=0.005)
    np.testing.assert_allclose(np.abs(internal), np.abs(exterior), atol=0.001)


def _sampled_model(domain, drive, *, depth=0):
    return _scene(domain((0.04, 0.04, np.inf)), [
        g.Discretisation((0.001, 0.001, 0.003)),
        g.PMLThickness(thickness_m=depth),
        g.TimeWindow(time=4e-11),
        g.OMPThreads(2),
        drive,
        g.HertzianDipole((0.016, 0.02, np.inf), "z", "pulse"),
        g.Rx((0.022, 0.02, np.inf), id="probe", outputs=["Ez"]),
    ])


@pytest.mark.parametrize("domain", [g.Domain, g.DGTDDomain])
def test_metric_pml_checks_only_active_faces(tmp_path, domain):
    pulse = g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse")
    scene = _sampled_model(domain, pulse, depth=0.004)
    report = scene.validate().settings
    key = "PML depths" if domain is g.Domain else "PMLThickness"
    assert report[key] == "(0.004, 0.004, 0, 0.004, 0.004, 0) m"
    _solve(scene, tmp_path / "metric", "Ez")
    if domain is g.Domain:
        with pytest.raises(ValueError, match="align with the Yee-cell faces"):
            _sampled_model(domain, pulse, depth=0.0045).validate()


@pytest.mark.parametrize("domain", [g.Domain, g.DGTDDomain])
def test_sampled_pulse_requires_matching_clock_or_times(tmp_path, domain):
    values = np.zeros(18)
    values[10] = 1
    untimed = g.Waveform(wave_type="user", user_values=values, id="pulse")
    scene = _sampled_model(domain, untimed)
    assert "Waveform[pulse].user_time" in scene.validate().defaults
    if domain is g.Domain:
        times, _ = _solve(scene, tmp_path / "implicit", "Ez")
        assert times.size == values.size
    else:
        with pytest.raises(ValueError, match=r"18 user_values.*requires \d+ samples at dt=.*user_time in seconds"):
            _solve(scene, tmp_path / "implicit", "Ez")
    times = np.arange(values.size) * 0.001 / (c * np.sqrt(2))
    timed = g.Waveform(wave_type="user", user_values=values, user_time=times, id="pulse")
    scene = _sampled_model(domain, timed)
    assert "Waveform[pulse].user_time" not in scene.validate().defaults
    _solve(scene, tmp_path / "explicit", "Ez")


@pytest.mark.parametrize("timed", [True, False])
def test_file_pulse_physical_time_across_solvers(tmp_path, monkeypatch, timed):
    times = np.arange(13) * 2.35e-12
    samples = np.zeros(times.size)
    samples[10] = 1
    path = tmp_path / "drive.txt"
    table = np.column_stack((times, samples)) if timed else samples
    np.savetxt(path, table, header="time pulse" if timed else "pulse", comments="")
    peaks = []
    build = g.ExcitationFile.build

    def observe(self, grid):
        build(self, grid)
        waveform = grid.waveforms[-1].userfunc
        peaks.append(waveform.x[np.argmax(waveform.y)])

    monkeypatch.setattr(g.ExcitationFile, "build", observe)
    for domain in (g.Domain, g.DGTDDomain):
        scene = _sampled_model(domain, g.ExcitationFile(filepath=str(path)))
        if timed:
            _solve(scene, tmp_path / domain.__name__, "Ez")
        else:
            with pytest.warns(UserWarning, match="leading 'time' column.*dt=.*seconds"):
                _solve(scene, tmp_path / domain.__name__, "Ez")
    if timed:
        np.testing.assert_allclose(peaks, [times[10]] * 2, atol=0)
    else:
        assert peaks[0] > 2 * peaks[1]


def test_single_cell_extent_needs_an_explicit_invariant_axis():
    def model(domain, height):
        return _scene(domain((0.04, 0.04, height)), [
            g.Discretisation((0.001,) * 3),
            g.PMLThickness(0),
            g.TimeWindow(iterations=8),
            g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"),
        ])

    model(g.Domain, 0.001).validate()
    with pytest.raises(ValueError, match="at least two cells.*use inf"):
        model(g.DGTDDomain, 0.001).validate()
    for domain in (g.Domain, g.DGTDDomain):
        model(domain, np.inf).validate()


def test_count_without_spacing_reports_mesh_dependent_depth(tmp_path):
    def model(domain):
        return _scene(domain((0.04, 0.04, np.inf)), [
            g.TimeWindow(iterations=8),
            g.PMLThickness(10),
            g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"),
            g.HertzianDipole((0.016, 0.02, np.inf), "z", "pulse"),
        ])

    assert "cells" in model(g.Domain).validate().settings["PMLThickness"]
    dg = model(g.DGTDDomain)
    assert "thickness_m" in dg.validate().defaults["PML depth per count"]
    with pytest.raises(ValueError, match="physical interior.*thickness_m"):
        g.run(scenes=[dg], outputfile=tmp_path / "depth", log_level=40)


def test_yee_edge_on_material_interface_is_ambiguous_for_a_dgtd_dipole(tmp_path):
    def model(domain, x):
        extent = (0.024,) * 3
        return _scene(domain(extent), [
            g.Discretisation((0.002,) * 3),
            g.TimeWindow(iterations=8),
            g.PMLThickness(0),
            g.OMPThreads(2),
            g.Material(id="core", er=2.5, mr=1, se=0, sm=0),
            g.Box(p1=(0.010, 0, 0), p2=extent, material_id="core"),
            g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"),
            g.HertzianDipole((x, 0.012, 0.012), "z", "pulse"),
        ])

    def solve(domain, x):
        scene = model(domain, x)
        scene.validate()
        g.run(scenes=[scene], outputfile=tmp_path / domain.__name__, log_level=40)

    solve(g.Domain, 0.010)
    with pytest.raises(ValueError, match="material interface.*inside one material"):
        solve(g.DGTDDomain, 0.010)
    solve(g.DGTDDomain, 0.012)
