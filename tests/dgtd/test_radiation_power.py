"""Common source inventory and physical power references for radiation outputs."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.antenna_power import port_metrics
from gprMax.dgtd.native_ntff import NativeNTFF
from gprMax.dgtd.native_ports import NativePorts
from gprMax.dgtd.ports2d import Ports2D
from gprMax.dgtd.terminal_spectrum import terminal_spectrum
from gprMax.ntff.conventions import engineering_dft
from tests.dgtd.test_dgtd_native_ntff import cube, scattering_objects
from tests.dgtd.test_flux_ntff import surface
from tests.dgtd.test_symmetry_ntff import _observer


def _feed(root, name, *, drive=1., load=False):
    group = root.create_group(name)
    t = np.arange(16) / 16
    generator = drive * np.cos(2 * np.pi * t)
    voltage = np.cos(2 * np.pi * t)
    group["time"], group["Vgenerator"], group["Vtotal"] = t, generator, voltage
    group.attrs.update(
        ReferenceImpedance=50., SampleInterval=1 / 16, Resistance=50.,
        MinimumWavelengthCells=10., MeshFrequencyLimit=2., SpectrumLimitMode="minimum_wavelength_cells",
    )
    if load:
        group["Inetwork"] = voltage / 100.
        group.attrs["WaveformID"] = ""
        incident = voltage / 4
    else:
        line = name.startswith(("tls", "frills"))
        if line:
            group["Vinc"] = generator
        incident = generator if line else generator / 2
        group["Itotal"] = (2 * incident - voltage) / 50.
    group["Vincident_spectrum"] = np.fft.rfft(incident) / len(t)
    return group


@pytest.mark.parametrize("kind", ["ports", "tls", "frills"])
@pytest.mark.parametrize("amp", [0., 1.e-14, -2.])
def test_voltage_wave_from_generator_at_arbitrary_frequency(tmp_path, kind, amp):
    request = g.NTFFAntennaPorts("f", ["a"])
    with h5py.File(tmp_path / "source.h5", "w") as h5:
        group = _feed(h5, kind + "/a", drive=amp)
        freq = [1.1]
        result = port_metrics(h5, request, freq)
        scale = .5 if kind == "ports" else 1.
        expected = scale * engineering_dft(group["Vgenerator"][:], freq, 1 / 16)
        np.testing.assert_allclose(result.incident_voltage_per_port[0], expected, rtol=1.e-12, atol=0)
        np.testing.assert_allclose(result.incident_power, abs(expected)**2 / 100, atol=0)
        if amp == 0:
            assert result.accepted_power[0] < 0
            assert result.terminal_valid[0] and not result.realized_gain_valid[0]


@pytest.mark.parametrize("kind", ["ports", "tls", "frills"])
def test_gated_generator_uses_fine_midpoints_between_output_samples(tmp_path, kind):
    request = g.NTFFAntennaPorts("f", ["a"])
    with h5py.File(tmp_path / "gated.h5", "w") as h5:
        group = _feed(h5, kind + "/a", drive=0.)
        dt = group.attrs["SampleInterval"]
        h = dt / 4
        applied = np.zeros(60)
        applied[2] = 1.
        group["Vgenerator_applied"] = applied
        group["Vgenerator_applied"].attrs.update(SampleInterval=h, TimeSampleOffset=h / 2)
        if kind == "frills":
            group.attrs["InnerConductorRadius"] = .001
        f = 1.125
        result = port_metrics(h5, request, [f])
        generator = h * np.exp(-2j * np.pi * f * 2.5 * h)
        incoming = generator / 2 if kind == "ports" else generator
        v = dt * (group["Vtotal"][:] @ np.exp(-2j * np.pi * f * group["time"][:]))
        if kind == "frills":
            v += 2 * generator
        i = (2 * incoming - v) / 50
        assert result.realized_gain_valid[0]
        assert result.incident_voltage_per_port[0, 0] == pytest.approx(incoming)
        assert result.terminal_voltage_per_port[0, 0] == pytest.approx(v)
        assert result.terminal_current_per_port[0, 0] == pytest.approx(i)
        assert result.accepted_power[0] == pytest.approx(.5 * (v * i.conjugate()).real)
        # The same records must also reproduce all native FFT bins.
        op = SimpleNamespace(bulk=SimpleNamespace(
            wavelength_resolution=lambda op, f: np.full_like(f, 20.)
        ))
        v, i, incoming, _, native, _ = terminal_spectrum(
            op, group["Vtotal"][:], group["Itotal"][:], dt, 50., "nyquist",
            incident_voltage=group["Vgenerator"][:], applied_voltage=applied, applied_dt=h,
            matched=kind != "ports", frill=kind == "frills",
        )
        actual = port_metrics(h5, request, native["frequency"], op=op)
        np.testing.assert_allclose(actual.incident_voltage_per_port[0], incoming, atol=1.e-15)
        np.testing.assert_allclose(actual.terminal_voltage_per_port[0], v, atol=1.e-15)
        np.testing.assert_allclose(actual.terminal_current_per_port[0], i, atol=1.e-15)


def test_hard_voltage_reaction_current_uses_physical_sample_time(tmp_path):
    request = g.NTFFAntennaPorts("f", ["a"])
    with h5py.File(tmp_path / "reaction.h5", "w") as h5:
        group = _feed(h5, "ports/a")
        dt = group.attrs["SampleInterval"]
        group.attrs.update(Resistance=0., CurrentTimeSampleOffset=dt / 2)
        # The last voltage is prescribed but has no associated reaction sample.
        time = group["time"][:-1]
        current = np.cos(2 * np.pi * (time + dt / 2)) / 50
        del group["Itotal"]
        group["Itotal"] = current
        result = port_metrics(h5, request, [1.1])
        v = dt * (group["Vtotal"][:-1] @ np.exp(-2j * np.pi * 1.1 * time))
        i = dt * (current @ np.exp(-2j * np.pi * 1.1 * (time + dt / 2)))
        assert result.accepted_power[0] == pytest.approx(.5 * (v * i.conjugate()).real)
        assert result.incident_power[0] == pytest.approx(abs(v + 50 * i)**2 / 400)


def test_passive_network_keeps_signed_power_and_resolution_mask(tmp_path):
    request = g.NTFFAntennaPorts("f", ["a", "load"])
    op = SimpleNamespace(bulk=SimpleNamespace(
        wavelength_resolution=lambda op, f: 12 / f
    ))
    with h5py.File(tmp_path / "network.h5", "w") as h5:
        source = _feed(h5, "ports/a", drive=4.)
        load = _feed(h5, "ports/load", drive=0., load=True)
        result = port_metrics(h5, request, [1., 1.3], op=op)
        assert not np.any(result.incident_power_per_port[1])
        assert result.accepted_power_per_port[1, 0] == pytest.approx(-.00125)
        np.testing.assert_array_equal(result.mesh_valid, [True, False])
        np.testing.assert_array_equal(result.gain_valid, [True, False])
        np.testing.assert_array_equal(result.realized_gain_valid, [True, False])
        for group in (source, load):
            group.attrs["SpectrumLimitMode"] = "nyquist"
        assert port_metrics(h5, request, [1.3], op=op).gain_valid[0]


def test_common_denominator_scale_and_full_band_floor(tmp_path):
    with h5py.File(tmp_path / "near-zero.h5", "w") as h5:
        source = _feed(h5, "ports/a", drive=2.)
        source["Itotal"][:] *= 1.e-17
        request = g.NTFFAntennaPorts("f", ["a"])
        result = port_metrics(h5, request, [1.])
        assert not result.gain_valid[0]
        assert result.realized_gain_valid[0]
        assert not port_metrics(h5, request, [2.]).realized_gain_valid[0]


@pytest.mark.parametrize("ksir", [True, False])
def test_complete_power_budget_and_surface_diagnostic(tmp_path, ksir):
    op = cube()
    transform, far, association = (
        (g.KSIRFrequencyTransform, g.KSIRFarField, g.KSIRAntennaPorts)
        if ksir else (g.NTFFFrequencyTransform, g.NTFFFarField, g.NTFFAntennaPorts)
    )
    objects = [
        surface(), transform("box", "f", [1.], save_surface_dft=True),
        far(90, 0, "f", outputs=["gain", "radiation_efficiency"]),
        association("f", ["a"]),
    ]
    with pytest.raises(ValueError, match="external"):
        NativeNTFF(op, objects, .125, 8, other_sources=True)
    extra = g.HertzianDipole((.5,) * 3, "z", "pulse")
    with pytest.raises(ValueError, match="non-port"):
        NativeNTFF(op, [*objects, extra], .125, 8)
    extra._dgtd_scale = 0
    ports = SimpleNamespace(
        modal=[], networks=[],
        lumped=[SimpleNamespace(name="ports/a"), SimpleNamespace(name="ports/b")],
    )
    with pytest.raises(ValueError, match="every physical port"):
        NativeNTFF(op, [*objects, extra], .125, 8, ports=ports)
    observer = NativeNTFF(op, [*objects, extra], .125, 8)
    # E = x-hat and H = z*y-hat give div(E x H) = 1 in the cube.
    xyz = op.ref.nodes @ op.xyz
    state = np.zeros((*xyz.shape[:2], 6))
    state[..., 0], state[..., 4] = 1., xyz[..., 2]
    for t in np.arange(8) / 8:
        observer.record(state * np.cos(2 * np.pi * t), t)
    with h5py.File(tmp_path / "normalised.h5", "w") as h5:
        feed = _feed(h5, "ports/a", drive=4.)
        feed.attrs["SpectrumLimitMode"] = "nyquist"
        observer.write(h5)
        tr = h5["ntff/box/frequency/f"]
        net = tr["net_surface_power"][0]
        assert net == pytest.approx(.5 * .5**2 * .8**3)
        pattern = tr["far_field/ff1"]
        p = pattern["port_power"]
        assert p["gain_valid"][0] and p["port_ids"][0] == b"a"
        assert p["mesh_valid_per_port"][0, 0] and p["terminal_valid_per_port"][0, 0]
        assert p["accepted_power"][0] == pytest.approx(.0075)
        assert p["surface_minus_accepted_power"][0] == pytest.approx(net - .0075)
        assert pattern["radiated_minus_surface_power"][0] == pytest.approx(pattern["radiated_power"][0] - net)


def test_crossing_planes_and_unrelated_open_faces():
    op = cube()
    plane = SimpleNamespace(lo=[.05, .2, .2], hi=[.6, .6, .6], active=True)
    frequency = g.NTFFFrequencyTransform("box", "f", [1.])
    for request in [frequency, g.NTFFTimeFarField(90, 0, "box")]:
        with pytest.raises(ValueError, match="every active TF/SF box"):
            NativeNTFF(op, [surface(), request], .025, 400, [plane])
    opening = surface(("x0",))
    source = g.HertzianDipole((.5, .95, .5), "z", "pulse")
    with pytest.raises(ValueError, match="except through an omitted face"):
        NativeNTFF(op, [opening, frequency, source], .025, 400)
    source = g.HertzianDipole((.05, .5, .5), "z", "pulse")
    with pytest.warns(RuntimeWarning, match="surface is not closed"):
        NativeNTFF(op, [opening, frequency, source], .025, 400)


def test_profiled_illumination_allows_raw_fields():
    op = cube()
    _, wave = scattering_objects(1.)
    wave.profile = object()
    objects = [surface(), g.NTFFFrequencyTransform("box", "f", [1.])]
    raw = g.NTFFFarField(90, 0, "f", outputs=["Ex"])
    monitor = NativeNTFF(op, [*objects, raw], .125, 8, [wave]).monitors["f"]
    assert monitor.incident is None
    rcs = g.NTFFFarField(90, 0, "f", outputs=["rcs"])
    with pytest.raises(ValueError, match="lossless homogeneous illumination"):
        NativeNTFF(op, [*objects, rcs], .125, 8, [wave])


def test_symmetry_marks_rcs_ineligible(tmp_path):
    op, objects = _observer()
    _, wave = scattering_objects(1.)
    wave.lo, wave.hi = np.array([.1, .7, .2]), np.array([.3, .9, .8])
    wave.amplitude = lambda t: np.cos(.2 * np.pi * t)
    observer = NativeNTFF(op, objects, .1, 20, [wave])
    for i in range(20):
        observer.record(np.zeros((op.k, op.n, 6)), i * .1)
    with h5py.File(tmp_path / "images.h5", "w") as output:
        observer.write(output)
        assert not output["ntff/box/frequency/love/rcs_valid"][0]
    objects.append(g.NTFFFarField(90, 0, "love", outputs=["rcs"]))
    with pytest.raises(ValueError, match="symmetry-completed"):
        NativeNTFF(op, objects, .1, 20, [wave])


@pytest.mark.parametrize("amp,scale,active", [(0, 1, False), (1, 0, False), (-1, 1, True)])
def test_only_live_nonmodal_drives_change_the_response_type(amp, scale, active):
    obj = g.HertzianDipole((.5,) * 3, "z", "pulse")
    obj._dgtd_scale = scale
    waves = {"pulse": SimpleNamespace(amp=amp)}
    assert NativePorts([obj], SimpleNamespace(n=1), None, None, None, .1, 20, waves).additional_drive is active
    assert Ports2D(None, [obj], waves, .1, 20).additional_drive is active
