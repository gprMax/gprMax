"""Physical line-guide modes, one-way launch, TF/SF fluxes and cylindrical NTFF."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0
from scipy.special import hankel2

import gprMax as g
import gprMax.config as config
from gprMax.dgtd.evolution2d import pml_profile
from gprMax.dgtd.mesh2d import read_mesh_2d
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.ports2d import LineApertureFEM, Ports2D
from gprMax.dgtd.standalone import _pml_thickness
from gprMax.dgtd.waves2d import Waves2D, cylindrical_far_field, embedded_lines
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry

needs_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


@pytest.mark.parametrize("family,first", [("TM", 1), ("TE", 0)])
@pytest.mark.parametrize("q", [1, 2, 3])
def test_parallel_plate_roots_power_and_vector_parity(family, first, q):
    width, frequency = 0.2, 1e9
    s = np.linspace(0, 1, 20 * q + 1)
    x = width * (s + 0.03 * np.sin(2 * np.pi * s))
    edges = np.stack([x[i : i + q + 1] for i in range(0, 20 * q, q)])
    fem = LineApertureFEM(edges, (epsilon_0, mu_0), mode2d_geometry(f"2D {family}z"), 3)
    frame = fem.solve(frequency, 3)
    k = 2 * np.pi * frequency / c
    exact = np.sqrt((k**2 - ((first + np.arange(3)) * np.pi / width) ** 2).astype(complex)).conj()
    np.testing.assert_allclose(frame.beta, exact, rtol=3e-6)
    assert frame.symmetry == frame.mesh_symmetry == "Cs"
    np.testing.assert_array_equal(frame.mirror_parity, [1, -1, 1] if first else [-1, 1, -1])
    assert max(frame.residual) < 1e-9
    power = (
        0.5
        * (-1 if first else 1)
        * np.einsum("meq,eqr,mer->m", frame.electric, fem.mass, frame.magnetic.conj())
    )
    np.testing.assert_allclose(power[frame.power_valid], 1, atol=1e-12)
    np.testing.assert_allclose(power[~frame.power_valid].real, 0, atol=1e-12)
    assert np.any(frame.power_valid) and np.any(~frame.power_valid)
    if family == "TE":
        np.testing.assert_allclose(frame.impedance[0], np.sqrt(mu_0 / epsilon_0), rtol=1e-10)


def test_material_symmetry_and_geometry_are_independent():
    x = np.array([0, 0.02, 0.05, 0.15, 0.2])
    edges = np.column_stack((x[:-1], x[1:]))
    mode = mode2d_geometry("2D TMx")
    media = (epsilon_0 * np.array([1, 1, 4, 1]), mu_0)
    fem = LineApertureFEM(edges, media, mode, 3)
    frame = fem.solve(1e9, 2)
    assert (frame.symmetry, frame.mesh_symmetry) == ("Cs", "C1")
    np.testing.assert_array_equal(frame.mirror_parity, [1, -1])
    media[0][-1] *= 2
    assert fem.solve(1e9, 2).symmetry == "C1"
    with pytest.raises(ValueError, match="Cs mirror"):
        LineApertureFEM(edges, media, mode, 2, symmetry="Cs").solve(1e9, 1)
    with pytest.raises(ValueError, match="line aperture symmetry"):
        LineApertureFEM(edges, media, mode, 2, symmetry="C2v")


def _operator(monkeypatch, family, commands):
    monkeypatch.setattr(
        config, "sim_config", SimpleNamespace(em_consts=config.SimulationConfig.em_consts)
    )
    domain = g.DGTDDomain(p1=(0, 0, 0), p2=(0.6, 0.4, np.inf))
    domain.add(g.DGTDMesh(max_frequency=2e9, geometry_order=3))
    domain.add(g.DGTDSolver(field_order=2))
    for obj in commands:
        domain.add(obj)
    spec = domain.make_spec(mode=family)
    materials = [Material(0, "free_space")]
    mesh = read_mesh_2d(spec, materials=materials)
    op = DGOperator2D(mesh, spec, materials, {}, epsilon_0, mu_0)
    pml_profile(op, commands, _pml_thickness(commands, op))
    return op


@needs_gmsh
@pytest.mark.parametrize("family", ["TM", "TE"])
def test_signed_modal_launch_and_measurement(monkeypatch, tmp_path, family):
    depth = 0.06
    objects = [
        g.PMLThickness(thickness_m=(depth, 0, 0, depth, 0, 0)),
        g.EigenmodeBand(id="band", fmin=805e6, fmax=1280e6, points=3),
        g.EigenmodeExcitation(port=1, mode=1),
        g.EigenmodeFieldOutput(filename="line"),
    ]
    for number, x, direction in ((1, 0.2, "+"), (2, 0.4, "-")):
        objects.append(
            g.EigenmodePort(
                port=number,
                p1=(x, 0, np.inf),
                p2=(x, 0.4, np.inf),
                direction=direction,
                modes=2,
                element_order="match",
                launch_offset=0.4 * depth,
            )
        )
    op = _operator(monkeypatch, family, objects)
    dt, steps = 5e-12, 20000
    ports = Ports2D(op, objects, {}, dt, steps)
    src, dest = ports.modal
    state = np.zeros((op.k, op.n, 3))
    rhs = np.zeros_like(state)
    peak = np.unravel_index(abs(src.drive_signals).argmax(), src.drive_signals.shape)[1]
    ports.add(rhs, dt * peak)
    assert np.linalg.norm(rhs) > 1
    # A +x incident mode has the same global E on both cuts. The relative
    # sign of the measured H coefficient reverses at the receiving port.
    for port, phase in ((src, 1), (dest, -1)):
        trace = port.trace
        frame = port.frames[0]
        fields = np.zeros((*trace.ids.shape[1:], 3))
        if family == "TM":
            fields[..., 0] = frame.electric[0].real
            fields[..., 2] = phase * trace.tangent[1] * frame.magnetic[0].real
        else:
            fields[..., 1] = trace.tangent[1] * frame.electric[0].real
            fields[..., 2] = phase * frame.magnetic[0].real
        state.reshape(-1, 3)[trace.ids] = fields
    ports.sample(state, 0)
    spectra = ports.spectra(1)
    np.testing.assert_allclose(spectra[0][0] / dt, [[1, 0], [0, 0]], atol=1e-11)
    np.testing.assert_allclose(spectra[1][0] / dt, [[0, 0], [1, 0]], atol=1e-11)
    with h5py.File(tmp_path / "results.h5", "w") as h5:
        ports.write(h5, 1)
        group = h5["eigenmode_ports/port2"]
        assert group.attrs["Termination"] == "Domain boundary"
        assert group.attrs["PMLThickness_m"] == 0
        assert group.attrs["LaunchOffset_m"] == pytest.approx(0.024)
        assert group.attrs["PowerUnits"] == "W/m"
        assert group.attrs["CrossSectionGeometryOrder"] == 3
        assert group.attrs["CrossSectionFEMOrder"] == 2
        assert group["S"][0, 0] == pytest.approx(1)
        assert group["power_wave_valid_S"][0, 0]
    ports.export(tmp_path / "case")
    with h5py.File(tmp_path / "line.modes.h5", "r") as h5:
        assert h5["ports/1/geometry_nodes"].shape[-2:] == (4, 3)
        np.testing.assert_array_equal(h5["ports/1/frequencies"], src.tracking_frequencies)
        assert len(src.tracking_frequencies) > len(src.frequencies) == 3
        assert h5["ports/1/fields/Ex/values"].shape[:2] == (len(src.tracking_frequencies), 2)
        component = "Ez" if op.tm else "Hz"
        assert np.max(abs(h5[f"ports/1/fields/{component}/values"][:])) > 0


def test_hankel_far_amplitude_and_plane_wave_cancellation():
    angles = 2 * np.pi * np.arange(128) / 128
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    k, radius = 8, 0.38
    x = normals * radius
    weights = np.full(len(x), 2 * np.pi * radius / len(x))
    amplitude = cylindrical_far_field(
        k,
        normals,
        x,
        normals,
        weights,
        hankel2(0, k * radius),
        -k * hankel2(1, k * radius),
    )
    np.testing.assert_allclose(
        amplitude, np.sqrt(2 / (np.pi * k)) * np.exp(0.25j * np.pi), atol=1e-13
    )
    plane = np.exp(-1j * k * x[:, 0])
    exterior = cylindrical_far_field(
        k, normals, x, normals, weights, plane, -1j * k * normals[:, 0] * plane
    )
    np.testing.assert_allclose(exterior, 0, atol=1e-13)


@needs_gmsh
@pytest.mark.parametrize("family,psi", [("TM", 90), ("TE", 0)])
def test_closed_tfsf_flux_and_ntff_units(monkeypatch, tmp_path, family, psi):
    objects = [
        g.DiscretePlaneWaveAngles(
            p1=(0.18, 0.14, np.inf),
            p2=(0.42, 0.26, np.inf),
            theta=90,
            phi=31,
            psi=psi,
            waveform_id="drive",
        ),
        g.NTFFSurface(p1=(0.10, 0.06, np.inf), p2=(0.50, 0.34, np.inf), id="box"),
        g.NTFFFrequencyTransform(surface_id="box", id="t", frequencies=[1e9]),
        g.NTFFFarField(theta=90, phi=[0, 45, 90], transform_id="t", outputs=["scattering_width"]),
    ]
    op = _operator(monkeypatch, family, objects)
    dt, steps = 5e-12, 1000
    waveform = SimpleNamespace(calculate_value=lambda t, dt: 1.0)
    waves = Waves2D(op, objects, {"drive": waveform}, dt, steps)
    wave = waves.waves[0]
    # A uniform total field has zero discrete curl at every interior node.
    # The TF/SF lift must exactly cancel every jump around its perimeter.
    centres = op.xyz.mean(axis=1)
    inside = np.all((centres > wave.lo) & (centres < wave.hi), axis=-1)
    state = np.zeros((op.k, op.n, 3))
    state[inside] = wave.field
    rhs = np.zeros_like(state)
    waves.add(rhs, 2e-9)
    assert np.linalg.norm(rhs) > 1
    np.testing.assert_allclose(rhs.ravel() + op.curl @ state.ravel(), 0, atol=1e-10)
    waves.sample(state, 0)
    with h5py.File(tmp_path / "ntff.h5", "w") as h5:
        waves.write(h5, steps)
        group = h5["ntff/box/frequency/t/far_field/ff1"]
        assert group["fields/scattering_width"].attrs["units"] == "m"
        assert group["scattering_width_valid"][0]
        np.testing.assert_array_equal(group["fields/scattering_width"][:], 0)
        assert "rcs" not in group["fields"]


@pytest.mark.parametrize("theta,psi,error", [(85, 90, "in-plane"), (90, 0, "inactive")])
def test_plane_wave_rejects_nonplanar_axes(theta, psi, error):
    obj = g.DiscretePlaneWaveAngles(
        p1=(0, 0, np.inf),
        p2=(1, 1, np.inf),
        theta=theta,
        phi=0,
        psi=psi,
        waveform_id="wave",
    )
    with pytest.raises(ValueError, match=error):
        embedded_lines([obj], mode2d_geometry("2D TMz"))


@needs_gmsh
@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "backend", ["OpenMP", pytest.param("Metal", marks=pytest.mark.gpu),
                pytest.param("CUDA", marks=pytest.mark.gpu)]
)
def test_two_port_tem_transmission(tmp_path, backend, request):
    gpu = [request.getfixturevalue("gpu_device")] if backend == "CUDA" else None
    metal = True if backend == "Metal" else None
    if metal:
        request.getfixturevalue("metal_dgtd_device")
    scene = g.Scene()
    scene.add(g.OMPThreads(n=1))
    scene.add(g.DomainMode(mode="TE"))
    scene.add(g.TimeWindow(time=14e-9))
    domain = g.DGTDDomain(p1=(0, 0, 0), p2=(0.42, 0.075, np.inf))
    scene.add(domain)
    domain.add(g.DGTDMesh(max_frequency=1.55e9, geometry_order=2))
    domain.add(g.DGTDSolver(field_order=2))
    domain.add(g.EigenmodeBand(id="band", fmin=0.8e9, fmax=1.3e9, points=5))
    depth = 0.072
    domain.add(g.PMLThickness(thickness_m=(depth, 0, 0, depth, 0, 0)))
    for n, x, direction in ((1, 0.15, "+"), (2, 0.27, "-")):
        domain.add(
            g.EigenmodePort(
                port=n,
                p1=(x, 0, np.inf),
                p2=(x, 0.075, np.inf),
                direction=direction,
                modes=1,
                element_order="match",
                launch_offset=0.4 * depth,
            )
        )
    drive = g.EigenmodeExcitation(port=1, mode=1)
    domain.add(drive)
    cases = [g.StudyCase(f"p{i}", (g.ObjectState(drive, port=i, mode=1),)) for i in (1, 2)]
    study = g.EigenmodeStudy(cases)
    g.run(
        scenes=[scene],
        study=study,
        outputfile=tmp_path / "guide",
        hide_progress_bars=True,
        log_level=40,
        gpu=gpu,
        metal=metal,
        gpu_precision="single" if metal else "double",
    )
    loaded = g.EigenmodeStudyResult.from_hdf5(tmp_path / "guide_study.h5")
    np.testing.assert_array_equal(loaded.s, study.result.s)
    assert loaded.s.shape == (5, 2, 2) and loaded.power_wave_valid_s.all()
    assert loaded.deembedding_valid.all()
    expected = np.exp(-2j * np.pi * loaded.frequency * 0.12 / c)
    for i in (0, 1):
        np.testing.assert_allclose(loaded.s[:, i, i], 0, atol=0.003)
        np.testing.assert_allclose(loaded.s[:, 1 - i, i], expected, atol=0.003)
    with h5py.File(tmp_path / "guide1.h5") as h5:
        assert h5["dgtd"].attrs["backend"] == backend
        np.testing.assert_allclose(
            h5["dgtd"].attrs["pml_thickness_m"], [depth, 0, 0, depth, 0, 0]
        )
        assert not h5["study"].attrs["GeometryReused"]
        source, receiver = (h5[f"eigenmode_ports/port{i}"] for i in (1, 2))
        assert source["valid_S11"][:].all() and receiver["valid_S21"][:].all()
        np.testing.assert_allclose(source["S11"][:], 0, atol=0.003)
        np.testing.assert_allclose(
            receiver["S21"][:], np.exp(-2j * np.pi * source["frequency"][:] * 0.12 / c), atol=0.003
        )
    with h5py.File(tmp_path / "guide2.h5") as h5:
        assert h5["study"].attrs["GeometryReused"]
        assert h5["eigenmode_ports/port2"].attrs["IsSource"]
        assert not h5["eigenmode_ports/port1"].attrs["IsSource"]


@needs_gmsh
@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "backend", ["OpenMP", pytest.param("Metal", marks=pytest.mark.gpu),
                pytest.param("CUDA", marks=pytest.mark.gpu)]
)
def test_pec_cylinder_width_against_cylindrical_harmonics(tmp_path, backend, request):
    from scipy.special import jv

    gpu = [request.getfixturevalue("gpu_device")] if backend == "CUDA" else None
    metal = True if backend == "Metal" else None
    if metal:
        request.getfixturevalue("metal_dgtd_device")
    scene = g.Scene()
    scene.add(g.OMPThreads(n=1))
    scene.add(g.DomainMode(mode="TM"))
    scene.add(g.TimeWindow(time=4e-9))
    domain = g.DGTDDomain(p1=(0, 0, 0), p2=(0.5, 0.5, np.inf))
    scene.add(domain)
    domain.add(g.DGTDMesh(max_frequency=1.55e9, geometry_order=2))
    domain.add(g.DGTDSolver(field_order=2, rcs_incident_floor_db=-32))
    domain.add(g.PMLThickness(thickness_m=0.065))
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=1.1e9, id="w"))
    domain.add(
        g.Cylinder(
            p1=(0.25, 0.25, 0),
            p2=(0.25, 0.25, np.inf),
            r=0.024,
            material_id="pec",
        )
    )
    domain.add(
        g.DiscretePlaneWaveAngles(
            p1=(0.18, 0.18, np.inf),
            p2=(0.32, 0.32, np.inf),
            theta=90,
            phi=0,
            psi=90,
            waveform_id="w",
        )
    )
    domain.add(g.NTFFSurface(p1=(0.115, 0.115, np.inf), p2=(0.385, 0.385, np.inf), id="box"))
    domain.add(g.NTFFFrequencyTransform(surface_id="box", id="s", frequencies=[1.1e9]))
    domain.add(g.NTFFFrequencyTransform("box", "weak", [1.5e9], rcs_incident_floor_db=-0.01))
    phi = [0, 45, 90, 135, 180]
    domain.add(g.NTFFFarField(theta=90, phi=phi, transform_id="s", outputs=["scattering_width"]))
    g.run(
        scenes=[scene],
        outputfile=tmp_path / "cylinder",
        hide_progress_bars=True,
        log_level=40,
        gpu=gpu,
        metal=metal,
        gpu_precision="single" if metal else "double",
    )
    with h5py.File(tmp_path / "cylinder.h5") as h5:
        assert h5["dgtd"].attrs["backend"] == backend
        transform = h5["ntff/box/frequency/s"]
        assert transform.attrs["scattering_width_incident_floor_db"] == -32
        weak = h5["ntff/box/frequency/weak"]
        assert weak.attrs["scattering_width_incident_floor_db"] == -0.01
        assert not weak["scattering_width_valid"][0]
        assert transform["scattering_width_valid"][0]
        measured = transform["far_field/ff1/fields/scattering_width"][0]
    k = 2 * np.pi * 1.1e9 / c
    n = np.arange(-15, 16)
    phase = np.exp(1j * np.deg2rad(phi)[:, None] * n)
    expected = 4 / k * abs(phase @ (jv(n, k * 0.024) / hankel2(n, k * 0.024))) ** 2
    np.testing.assert_allclose(measured, expected, rtol=0.015)


@needs_gmsh
@pytest.mark.integration
def test_geometry_only_exports_a_line_basis_without_a_drive_record(tmp_path):
    scene = g.Scene()
    scene.add(g.OMPThreads(n=1))
    scene.add(g.DomainMode(mode="TE"))
    scene.add(g.TimeWindow(iterations=2))
    domain = g.DGTDDomain(p1=(0, 0, 0), p2=(np.inf, 0.24, 0.08))
    scene.add(domain)
    domain.add(g.DGTDMesh(max_frequency=1e9, geometry_order=3))
    domain.add(g.DGTDSolver(field_order=2))
    domain.add(g.EigenmodeBand(id="band", fmin=0.8e9, fmax=1e9, points=2))
    domain.add(
        g.EigenmodePort(port=1, p1=(np.inf, 0.1, 0), p2=(np.inf, 0.1, 0.08), direction="+", modes=1)
    )
    domain.add(g.EigenmodeExcitation(port=1, mode=1))
    domain.add(g.EigenmodeFieldOutput(filename="guide_modes"))
    g.run(scenes=[scene], geometry_only=True, outputfile=tmp_path / "preview", log_level=40)
    with h5py.File(tmp_path / "guide_modes.modes.h5") as h5:
        port = h5["ports/1"]
        assert port.attrs["normal_axis"] == 1
        assert port.attrs["CrossSectionGeometryOrder"] == 3
        assert abs(port["fields/Hx/values"][:]).max() > 0
        assert abs(port["fields/Ez/values"][:]).max() > 0
        np.testing.assert_allclose(port["fields/Ex/values"][:], 0)


@needs_gmsh
@pytest.mark.parametrize("subgrid", [False, True])
def test_retarded_plane_uses_fine_table_and_synchronized_spectrum(monkeypatch, subgrid):
    commands = [
        g.DiscretePlaneWaveAngles(
            p1=(.18, .14, np.inf), p2=(.42, .26, np.inf),
            theta=90, phi=31, psi=90, waveform_id="drive",
        ),
        g.NTFFSurface((.10, .06, np.inf), (.50, .34, np.inf), "box"),
        g.NTFFFrequencyTransform("box", "f", [1e9]),
    ]
    op = _operator(monkeypatch, "TM", commands)
    dt, steps = 4e-12, 8
    waveform = SimpleNamespace(calculate_value=lambda t, h: float(abs(t - dt / 2) < h / 4))
    run = Waves2D(op, commands, {"drive": waveform}, dt, steps, integration_dt=dt / 4, subgrid=subgrid)
    wave = run.waves[0]
    assert wave.amplitude(dt / 2) == 1.
    assert wave.dt == dt / 4 and run.monitors["f"].dt == dt
    strides = np.full(op.k, 4)
    run.assign_fast_elements(strides)
    assert np.all(strides[wave.elements] == 1) and np.any(strides == 4)


@needs_gmsh
@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("subgrid", [False, True])
def test_planar_net_surface_power_per_unit_length(monkeypatch, tmp_path, family, subgrid):
    commands = [
        g.NTFFSurface((.10, .06, np.inf), (.50, .34, np.inf), "box"),
        g.NTFFFrequencyTransform("box", "f", [1e9], save_surface_dft=True),
    ]
    op = _operator(monkeypatch, family, commands)
    dt = 4.e-12
    run = Waves2D(op, commands, {}, dt, 1, subgrid=subgrid)
    state = np.zeros((op.k, op.n, 3))
    # Both polarisations have E × H = (x, 0, 0). Its integral through
    # the closed contour equals the enclosed area for unit depth.
    if family == "TM":
        state[..., 0], state[..., 2] = 1., -op.uv[..., 0]
    else:
        state[..., 1], state[..., 2] = op.uv[..., 0], 1.
    run.sample(state, 0)
    with h5py.File(tmp_path / "contour.h5", "w") as h5:
        run.write(h5, 1)
        power = h5["ntff/box/frequency/f/net_surface_power"]
        assert power.attrs["units"] == "W s^2/m"
        np.testing.assert_allclose(power[0], .5 * dt**2 * .40 * .28, rtol=1.e-12)
