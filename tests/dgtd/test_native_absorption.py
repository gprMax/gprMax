"""Native electric absorption checked against physical nodal field histories."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from tests.dgtd.test_dgtd_api import short_tet as short_tet
from tests.dgtd.test_native_studies import DEVICES, POINT, _planar, _run

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh"),
]


def _scene(mesh, density=True):
    region = g.DGTDDomain()
    region.add(g.GmshGeometry(mesh, length_scale=1e-3, materials={"free_space": "load"}))
    region.add(g.Material(id="load", er=2.5, se=0.2, mr=1, sm=0))
    if density:
        region.add(g.MaterialDensity(material_ids="load", density=800.0))
    region.add(g.DGTDSolver(field_order=1, time_integrator="rk4"))
    region.add(g.TimeWindow(iterations=90))
    scene = g.Scene()
    scene.add(region)
    scene.add(g.OMPThreads(n=1))
    scene.add(g.Waveform(wave_type="user", id="pulse", user_func=lambda t: np.exp(-t / 2e-11)))
    return scene


@pytest.mark.parametrize("device", DEVICES)
def test_absorption_integrates_polynomial(short_tet, tmp_path, request, device):
    scene = _scene(short_tet)
    scene.add(g.HertzianDipole(POINT, "z", "pulse"))
    for vertex in [(0, 0, 0), (0.01, 0, 0), (0, 0.01, 0), (0, 0, 0.005)]:
        scene.add(g.Rx(vertex))
    f = np.array([0.55e9, 0.84e9])
    common = dict(
        frequencies=f,
        tags="free_space",
        waveform_id="pulse",
        window="hann",
        target_amplitude=2.0,
    )
    adjacent = np.nextafter(1e-3, np.inf)
    sar = g.SAR(**common, normalisation="current_moment", averaging_masses=(1e-5, 1e-3, adjacent))
    scene.dgtd_domain.add(sar)
    scene.add(g.Radiometry(**common, id="abs"))
    _run(scene, tmp_path / "e", request=request, device=device)
    volume = 0.01 * 0.01 * 0.005 / 6
    with h5py.File(tmp_path / "e.h5") as h:
        dt, n = h.attrs["dt"], h.attrs["Iterations"]
        w = dt * np.hanning(n) * np.exp(-2j * np.pi * f[:, None] * dt * np.arange(n))
        samples = np.array([[h[f"rxs/rx{i}/E{c}"][:] for c in "xyz"] for i in range(1, 5)])
        drive = w @ np.exp(-dt * np.arange(n) / 2e-11)
        E = np.einsum("fn,kcn->fkc", w, samples) * (2 / drive[:, None, None])
        # Barycentric monomial integrals on a tetrahedron, independent of the DG operator.
        energy = ((abs(E) ** 2).sum(axis=1) + abs(E.sum(axis=1)) ** 2).sum(axis=1) / 20
        density = 0.5 * 0.2 * energy
        result = h["sar/sar1"]
        assert np.all(density > 0) and result["valid"][:].all()
        assert result.attrs["CollectionBackend"] == device.upper()
        assert "SourceLength" not in result.attrs
        assert h["radiometry/abs"].attrs["TargetAmplitudeUnits"] == "A m"
        assert h["radiometry/abs"].attrs["SourceQuantity"] == "electric_current_moment"
        assert list(result.attrs["TagNames"]) == ["free_space"]
        assert list(result["materials/name"].asstr()[:]) == ["load"]
        np.testing.assert_allclose(result["source_spectrum"][:], drive)
        np.testing.assert_allclose(result["element_volume"][:], volume)
        np.testing.assert_allclose(result["absorbed_power_density"][:, 0], density)
        np.testing.assert_allclose(result["tags/free_space/mass_average_sar"][:], density / 800.0)
        averaged = result["spatial_average/0.01g"]
        assert "cubical" in averaged.parent.attrs["Algorithm"]
        assert set(averaged) == {
            "sar", "status", "averaging_mass", "averaging_volume", "orientation", "peak_cell", "peak_sar",
            "position", "peak_position",
        }
        assert averaged["peak_cell"].shape == (2,)
        assert averaged["position"].shape == (averaged["sar"].shape[1], 3)
        assert averaged["sar"].attrs["AxisOrder"] == "frequency,position"
        assert np.all(averaged["peak_sar"][:] > 0)
        masses = averaged["averaging_mass"][:]
        np.testing.assert_allclose(masses[masses > 0], 1e-5, rtol=1e-8)
        np.testing.assert_allclose(averaged["peak_sar"][:], np.nanmax(averaged["sar"][:], axis=1))
        np.testing.assert_allclose(
            averaged["peak_position"][:],
            averaged["position"][:][averaged["peak_cell"][:]],
        )
        assert np.isnan(result["spatial_average/1g/sar"][:]).all()
        assert result["spatial_average/1.0000000000000002g"].attrs["TargetMass"] == adjacent
        np.testing.assert_allclose(sar.result.sar[:, 0], density / 800.0)
        np.testing.assert_allclose(h["radiometry/abs/tags/free_space/normalised_absorption"][:], density * volume / 4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family,source", [("TE", g.MagneticDipole), ("TM", g.HertzianDipole)])
@pytest.mark.parametrize("precision", ["native", "mixed"])
def test_planar_absorption_tag_per_unit_length(tmp_path, request, device, family, source, precision):
    plane = 0.02
    scene = _planar(family, precision, plane=plane)
    scene.add(g.Material(id="water", er=3, se=0.08, mr=1, sm=0))
    scene.add(g.MaterialDensity(material_ids=["water"], density=1000.0))
    scene.add(g.Box(p1=(0.01, 0.01, plane), p2=(0.05, 0.05, np.inf), material_id="water", tag="target"))
    scene.add(g.Waveform(wave_type="user", id="pulse", user_func=lambda t: np.exp(-t / 2e-11)))
    scene.add(source((0.021, 0.024, np.inf), "z", "pulse"))
    scene.add(g.SAR(frequencies=0.1e9, waveform_id="pulse", tags="target"))
    _run(scene, tmp_path / "e", request=request, device=device)
    with h5py.File(tmp_path / "e.h5") as h:
        group = h["sar/sar1"]
        assert group.attrs["TargetAmplitudeUnits"] == ("V" if family == "TE" else "A")
        np.testing.assert_allclose(group["element_center"][:, 2], plane)
        area = group["element_area"][:]
        np.testing.assert_allclose(area.sum(), 0.04**2)
        tag = group["tags/target"]
        assert tag.attrs["MassPerLengthUnits"] == "kg/m"
        assert tag.attrs["MassPerLength"] == pytest.approx(1.6)
        assert tag["absorbed_power_per_length"][0] > 0
        np.testing.assert_allclose(tag["mass_average_sar"][:], (group["sar"][:] @ area) / area.sum())


def test_absorption_incident_power_and_mesh_mask(short_tet, tmp_path):
    scene = _scene(short_tet, density=False)
    scene.add(g.VoltageSource(
        gap="free_space", polarisation="z", resistance=500.0, waveform_id="pulse", id="port"
    ))
    scene.add(
        g.Radiometry(
            frequencies=[0.55e9, 4e9],
            port_id="port",
            tags=["free_space"],
            normalisation="incident_power",
            target_power=2.0,
            spectrum_limit="nyquist",
            id="abs",
        )
    )
    _run(scene, tmp_path / "p")
    with h5py.File(tmp_path / "p.h5") as h:
        radiometry = h["radiometry/abs"]
        np.testing.assert_array_equal(radiometry["valid"][:], [True, False])
        density = radiometry["absorbed_power_density"][:]
        assert density[0, 0] > 0 and np.isnan(density[1, 0])
        np.testing.assert_allclose(radiometry["normalised_absorption_density"][:], density / 2)
        port = h["ports/port"]
        dt = h.attrs["dt"]
        drive = np.exp(-2j * np.pi * 0.55e9 * port["time"][:]) * dt
        wave = drive @ (port["Vtotal"][:] + 500 * port["Itotal"][:])
        np.testing.assert_allclose(radiometry["incident_power"][0], abs(wave) ** 2 / 4000)


@pytest.mark.parametrize(
    "tag,density,reason",
    [
        ("missing", True, "Unknown DGTD absorption tag"),
        ("free_space", False, "mass density"),
        ("free_space", True, "exactly one active"),
    ],
)
def test_absorption_invalid_inputs(short_tet, tmp_path, tag, density, reason):
    scene = _scene(short_tet, density)
    scene.add(g.SAR(frequencies=[0.5e9], tags=tag, waveform_id="pulse"))
    with pytest.raises(ValueError, match=reason):
        _run(scene, tmp_path / "invalid")


def test_current_loops_analytic_stokes_and_clipping(tmp_path):
    from gprMax.dgtd.backends import OpenMP
    from gprMax.dgtd.field_monitors import FieldMonitors
    from tests.dgtd.test_dgtd_native_ports import _box

    op = _box()
    state = np.zeros((op.k, op.n, 6))
    xyz = op.ref.nodes @ op.xyz
    # curl H = (2, 3, 4). All three loops cross internal mesh faces.
    state[..., 3:] = xyz[..., [2, 0, 1]] * [3, 4, 2]
    rx = g.Rx((1.0, 0.5, 0.5), outputs=["Ix", "Iy", "Iz", "Hz"], current_loop=(0.8, 0.4, 0.3))
    probes = FieldMonitors(op, OpenMP(1), state.ravel(), [rx], 0.1, 1, tmp_path)
    probes.sample(state, 0)
    with h5py.File(tmp_path / "result.h5", "w") as h:
        probes.write(h)
        trace = h["rxs/rx1"]
        assert trace["Ix"].attrs["Units"] == "A"
        np.testing.assert_allclose(
            [trace[f][0] for f in rx.outputs], [2 * 0.4 * 0.3, 3 * 0.3 * 0.8, 4 * 0.8 * 0.4, 1.0]
        )
    for extent in [None, -1, [0.1, 0.1, 0], np.nan, 3.0]:
        rx = g.Rx((1.0, 0.5, 0.5), outputs=["Ix"], current_loop=extent)
        with pytest.raises(ValueError, match="current_loop"):
            FieldMonitors(op, OpenMP(1), state.ravel(), [rx], 0.1, 1, tmp_path)


@pytest.mark.parametrize("device", DEVICES)
def test_te_loop_matches_opposite_legs(tmp_path, device, request):
    scene = _planar("TE")
    scene.add(g.Waveform(wave_type="user", id="p", user_func=lambda t: np.exp(-t / 1e-11)))
    scene.add(g.MagneticDipole((0.021, 0.024, np.inf), "z", "p"))
    scene.add(g.Rx((0.025, 0.03, np.inf), outputs=["Ix", "Iz"], current_loop=(0.01, 0.02, 0.04)))
    scene.add(g.Rx((0.025, 0.02, np.inf), outputs=["Hz"]))
    scene.add(g.Rx((0.025, 0.04, np.inf), outputs=["Hz"]))
    _run(scene, tmp_path / "i", request=request, device=device)
    with h5py.File(tmp_path / "i.h5") as h:
        assert np.any(h["rxs/rx1/Ix"][:])
        np.testing.assert_allclose(h["rxs/rx1/Ix"][:], 0.04 * (h["rxs/rx3/Hz"][:] - h["rxs/rx2/Hz"][:]), atol=1e-12)
        assert not np.any(h["rxs/rx1/Iz"][:])


@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize("on_host", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_coupled_absorption_uses_source_clock(tmp_path, planar, on_host, device, request):
    scene = g.Scene()
    end = np.inf if planar else 0.09
    axis = np.inf if planar else 0.042
    for obj in (
        g.Domain(p1=(0.09, 0.09, end)),
        g.Discretisation(p1=(0.003,) * 3),
        g.TimeWindow(iterations=20),
        g.TimeStepStabilityFactor(f=0.5),
        g.PMLThickness(thickness=4),
        g.OMPThreads(1),
        g.Waveform(wave_type="user", id="drive", user_func=lambda t: np.exp(-t / 1e-11)),
    ):
        scene.add(obj)
    if planar:
        scene.add(g.DomainMode("TM"))
    region = g.SubGridDGTD((0.036, 0.036, 0 if planar else 0.036), (0.048, 0.048, np.inf if planar else 0.048))
    region.add(g.DGTDSolver(field_order=2, time_integrator="verlet"))
    region.add(g.DGTDMesh("coarse", max_frequency=2e9, match_yee=True, geometry_order=1))
    if not planar:
        tag = "free_space" if on_host else "body"
        if not on_host:
            region.add(g.Material(id="tissue", er=1.5, se=0.04, mr=1, sm=0))
            region.add(g.Box(
                p1=(0.037,) * 3, p2=(0.047,) * 3, material_id="tissue", tag=tag,
            ))
        region.add(g.MaterialDensity(material_ids="free_space" if on_host else "tissue", density=1000.0 if on_host else 1200.0))
        region.add(g.SAR(
            frequencies=0.5e9, waveform_id="drive", tags=tag, averaging_masses=(1e-3, 1e-2),
        ))
    if on_host:
        scene.add(g.HertzianDipole((0.024, 0.042, axis), "z", "drive"))
    else:
        region.add(g.HertzianDipole((0.042, 0.042, axis), "z", "drive"))
    region.add(g.Radiometry(frequencies=0.5e9, waveform_id="drive", tags="free_space", id="abs"))
    scene.add(region)
    _run(scene, tmp_path / "c", request=request, device=device)
    with h5py.File(tmp_path / "c.h5") as h:
        group = h["dgtd/radiometry/abs"]
        assert group.attrs["TargetAmplitudeUnits"] == ("A" if on_host or planar else "A m")
        assert group["valid"][0]
        assert not group["absorbed_power_density"][:].any()
        if not planar:
            averages = h["dgtd/sar/sar1/spatial_average"]
            assert "converged" not in averages["1g"]
            assert np.isfinite(averages["1g/peak_position"][0]).all()
            if on_host:
                assert averages["1g/peak_sar"][0] == 0
            else:
                assert averages["1g/peak_sar"][0] > 0
            assert np.isnan(averages["10g/peak_position"][0]).all()
            assert np.isnan(averages["10g/peak_sar"][0])
        dt = h.attrs["dt"]
        if on_host:
            # The 20 field records span 19 updates. The last half-step
            # is outside the gate at the end of the time window.
            t = (np.arange(19) + 0.5) * dt
            source = np.exp(-t / 1e-11)
        else:
            # The DG field DFT uses 20 host samples. Integrate the applied
            # dipole over the 19 intervening host intervals on its fine clock.
            ticks = 2 * h["dgtd"].attrs["substeps_per_half_step"]
            dt /= ticks
            t = (np.arange(19 * ticks) + 0.5) * dt
            delta = dt * np.sqrt(3) / 6
            source = np.exp(-t / 1e-11) * np.cosh(delta / 1e-11)
        expected = dt * np.sum(source * np.exp(-2j * np.pi * 0.5e9 * t))
        np.testing.assert_allclose(group["source_spectrum"][:], expected, rtol=1e-12, atol=0)


def test_flux_normalisation_lossy_inclusion(tmp_path):
    scene = _planar()
    scene.add(g.Waveform(wave_type="user", id="incident", user_func=lambda t: np.exp(-t / 3e-11)))
    scene.add(g.Material(id="loss", er=1.8, se=0.12, mr=1, sm=0))
    scene.add(g.Box(p1=(0.02, 0.02, 0.0), p2=(0.04, 0.04, np.inf), material_id="loss", tag="body"))
    scene.add(
        g.DiscretePlaneWaveAngles(
            p1=(0.01, 0.01, np.inf),
            p2=(0.05, 0.05, np.inf),
            theta=90,
            phi=0,
            psi=90,
            waveform_id="incident",
        )
    )
    scene.add(
        g.Radiometry(
            frequencies=0.35e9,
            waveform_id="incident",
            tags="body",
            normalisation="incident_flux",
            target_flux=3.5,
            id="rad",
        )
    )
    _run(scene, tmp_path / "base")
    with h5py.File(tmp_path / "base.h5") as h:
        result = h["radiometry/rad"]
        expected = 0.5 * abs(result["source_spectrum"][:]) ** 2 / 376.730314
        np.testing.assert_allclose(result["incident_flux"][:], expected, rtol=1e-6, atol=0)
        tag = result["tags/body"]
        assert tag["absorbed_power_per_length"][0] > 0
        np.testing.assert_allclose(tag["normalised_absorption"][:], tag["absorbed_power_per_length"][:] / 3.5)


def test_reference_spacing_keeps_waveform_current_and_moment_distinct(tmp_path):
    scene = g.Scene()
    region = g.DGTDDomain((0, 0, 0), (0.012,) * 3)
    region.add(g.DGTDSolver(field_order=1, time_integrator="rk4"))
    region.add(g.DGTDMesh("coarse", max_frequency=2e9, geometry_order=1))
    region.add(g.TimeWindow(iterations=20))
    region.add(g.Material(id="load", er=2.5, se=0.2, mr=1, sm=0))
    region.add(g.MaterialDensity(material_ids="load", density=800.0))
    region.add(g.Box(p1=(0, 0, 0), p2=(0.012,) * 3, material_id="load", tag="body"))
    scene.add(region)
    scene.add(g.OMPThreads(n=1))
    scene.add(g.Waveform(wave_type="user", id="pulse", user_func=lambda t: np.exp(-t / 2e-11)))

    scene.add(g.Discretisation((0.001, 0.002, 0.003)))
    scene.add(g.PMLThickness(thickness=0))
    source = g.HertzianDipole(POINT, "z", "pulse")
    scene.add(source)
    common = dict(frequencies=[0.55e9], tags="body", waveform_id="pulse")
    scene.add(g.SAR(**common, id="amps"))
    scene.add(g.SAR(**common, id="moment", normalisation="current_moment"))
    scene.add(g.Radiometry(**common, id="weight"))
    study = g.GPRStudy([g.StudyCase("scaled", [g.ObjectState(source, scale=-0.5)])])
    _run(scene, tmp_path / "check", study)
    with h5py.File(tmp_path / "check.h5") as h:
        dt, n = h.attrs["dt"], h.attrs["Iterations"]
        t = dt * np.arange(n)
        drive = -0.5 * dt * np.sum(np.exp(-t / 2e-11) * np.exp(-2j * np.pi * 0.55e9 * t))
        amps, moment, weight = h["sar/amps"], h["sar/moment"], h["radiometry/weight"]
        for group in (amps, moment, weight):
            np.testing.assert_allclose(group["source_spectrum"][:], drive)
        assert amps.attrs["TargetAmplitudeUnits"] == "A"
        assert moment.attrs["TargetAmplitudeUnits"] == "A m"
        assert moment.attrs["SourceLength"] == pytest.approx(0.003)
        assert weight.attrs["NormalisedAbsorptionDensityUnits"] == "W/m3/(A)2"
        assert weight["tags/body"].attrs["NormalisedAbsorptionUnits"] == "W/(A)2"
        assert np.all(amps["sar"][:] > 0)
        np.testing.assert_allclose(amps["sar"][:], moment["sar"][:] * 0.003**2)
        np.testing.assert_allclose(weight["absorbed_power_density"][:], amps["absorbed_power_density"][:])
