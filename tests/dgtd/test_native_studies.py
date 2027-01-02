"""Reusable DG studies compared with fresh drives and direct voltage/current spectra."""

import json
from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import OrderSolver
from tests.dgtd.test_dgtd_api import short_tet as short_tet

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh"),
]

POINT = (0.002, 0.002, 0.001)
ALT = (0.003, 0.001, 0.0008)
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]

# The user waveforms have no design frequency. Fit two disjoint 2 mm
# columns inside short_tet, below its sloping face x + y + 2z = 10 mm.
X_FEED = dict(p1=POINT, p2=(0.004, 0.002, 0.001))
Y_FEED = dict(p1=(0.001, 0.001, 0.001), p2=(0.001, 0.003, 0.001))


def _tet(mesh, steps=80):
    domain = g.DGTDDomain()
    domain.add(g.GmshGeometry(mesh, length_scale=1e-3))
    domain.add(g.DGTDSolver(field_order=1, time_integrator="rk4"))
    domain.add(g.TimeWindow(iterations=steps))
    scene = g.Scene()
    scene.add(domain)
    scene.add(g.OMPThreads(n=1))
    return scene


def _run(scene, output, study=None, request=None, device="cpu", **kwargs):
    gpu = None if device == "cpu" else [request.getfixturevalue("gpu_device")]
    return g.run(
        scenes=[scene],
        outputfile=output,
        study=study,
        gpu=gpu,
        cpu_precision="double",
        gpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
        **kwargs,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_dipole_cases_and_named_file_waveforms(short_tet, tmp_path, request, device):
    pulse = tmp_path / "pulse.txt"
    pulse.write_text("time pulse other\n0 1 0\n5e-12 0.5 1\n1e-11 0 0\n")
    scene = _tet(short_tet)
    scene.add(g.ExcitationFile(pulse))
    src = g.HertzianDipole(POINT, "z", "pulse")
    rx = g.Rx(ALT, outputs=["Ez"], id="test")
    spare = g.Rx(POINT, outputs=["Ez"])
    scene.dgtd_domain.add(src)
    scene.add(rx)
    scene.dgtd_domain.add(spare)
    cases = [
        g.StudyCase("original", [g.ObjectState(src)]),
        g.StudyCase(
            "moved",
            [
                g.ObjectState("hertzian_dipole_1", waveform_id="other", scale=-0.5, position=ALT),
                g.ObjectState("test", position=POINT),
                g.ObjectState(spare, record=False),
            ],
        ),
        g.StudyCase("off", []),
        g.StudyCase("restored", [g.ObjectState(src)]),
    ]
    _run(scene, tmp_path / "scan", g.GPRStudy(cases), request, device)
    assert src.point == POINT and src.waveform_id == "pulse" and rx.point == ALT

    fresh = _tet(short_tet)
    fresh.add(g.Waveform(wave_type="user", id="other", user_values=[0.0, -0.5, 0.0], user_time=[0.0, 5e-12, 1e-11]))
    fresh.add(g.HertzianDipole(ALT, "z", "other"))
    fresh.add(g.Rx(POINT, outputs=["Ez"]))
    _run(fresh, tmp_path / "fresh", request=request, device=device)
    with (
        h5py.File(tmp_path / "scan1.h5") as first,
        h5py.File(tmp_path / "scan2.h5") as moved,
        h5py.File(tmp_path / "scan3.h5") as off,
        h5py.File(tmp_path / "scan4.h5") as last,
        h5py.File(tmp_path / "fresh.h5") as reference,
    ):
        assert not first["study"].attrs["GeometryReused"]
        assert moved["study"].attrs["GeometryReused"]
        assert moved.attrs["nrx"] == 2
        assert not moved["rxs/rx2"].attrs["Recorded"]
        assert "Ez" not in moved["rxs/rx2"]
        assert last["rxs/rx2"].attrs["Recorded"]
        assert np.any(first["rxs/rx1/Ez"][:])
        assert np.any(moved["rxs/rx1/Ez"][:])
        assert not np.any(off["rxs/rx1/Ez"][:])
        np.testing.assert_allclose(first["rxs/rx1/Ez"][:], last["rxs/rx1/Ez"][:])
        np.testing.assert_allclose(moved["rxs/rx1/Ez"][:], reference["rxs/rx1/Ez"][:])
        meta = json.loads(moved["study/resolved_case"][()])
        assert meta["objects"]["hertzian_dipole_1"]["scale"] == -0.5
        assert meta["objects"]["rx_1"]["position"] == list(POINT)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("named", [False, True])
def test_voltage_study_power_waves_and_restart(short_tet, tmp_path, request, device, named):
    scene = _tet(short_tet, 200)
    scene.add(g.Waveform(wave_type="user", id="pulse", user_func=lambda t: np.exp(-t / 1e-11)))
    if named:
        x = y = dict(gap="free_space")
    else:
        x, y = X_FEED, Y_FEED
    a = g.VoltageSource(
        **x, polarisation="x", resistance=500.0, waveform_id="pulse", id="entry"
    )
    b = g.VoltageSource(**y, polarisation="y", resistance=1250.0, waveform_id="pulse")
    scene.add(a)
    scene.dgtd_domain.add(b)
    study = g.PortStudy(
        [
            g.StudyCase("drive_b", [g.ObjectState(b, scale=-0.5)]),
            g.StudyCase("drive_a", [g.ObjectState("entry")]),
        ]
    )
    result = _run(scene, tmp_path / "v", study, request, device)["study"]
    assert result.port_ids == ("entry", "port1")
    assert result.case_ids == ("drive_a", "drive_b")
    assert result.s.dtype == np.complex128
    assert result.valid_s.any()
    assert not np.any(result.gap_correction)
    for j, name in enumerate(("v2.h5", "v1.h5")):
        with h5py.File(tmp_path / name) as h:
            incident, outgoing = [], []
            for i, key in enumerate(result.port_ids):
                port = h["ports/" + key]
                if named and key == "entry":
                    assert port.attrs["GapVolumeGroup"] == "free_space"
                    np.testing.assert_allclose(port.attrs["Position"], [0.0025, 0.0025, 0.00125])
                assert np.any(port["Vgenerator"][:]) == (i == j)
                z = port.attrs["ReferenceImpedance"]
                v, current = np.fft.rfft(port["Vtotal"][:]), np.fft.rfft(port["Itotal"][:])
                incident.append((v + z * current) / np.sqrt(z))
                outgoing.append((v - z * current) / np.sqrt(z))
                expected = np.fft.rfftfreq(len(port["Vtotal"]), h.attrs["dt"])
                np.testing.assert_allclose(port["frequency"], expected[:len(result.valid_s)])
            for i in range(2):
                valid = result.valid_s[:, i, j]
                np.testing.assert_allclose(result.s[valid, i, j], outgoing[i][:len(valid)][valid] / incident[j][:len(valid)][valid], atol=2e-12)
            assert h["study/port_response"].attrs["DrivenPortID"] == result.port_ids[j]
    assert a.result is not None and b.result is not None
    with h5py.File(result.output_file) as aggregate:
        assert aggregate.attrs["Complete"]
        np.testing.assert_allclose(aggregate["S"][:], result.s, equal_nan=True)
    restarted = _run(scene, tmp_path / "v", study, request, device, i=2)["study"]
    np.testing.assert_allclose(restarted.s, result.s, equal_nan=True)


def test_source_study_keeps_passive_loads_and_restores_generator(short_tet, tmp_path):
    scene = _tet(short_tet)
    scene.add(g.Waveform(id="pulse", wave_type="user", user_func=lambda t: 1.0))
    line = g.TransmissionLine(**X_FEED, polarisation="x", resistance=1200.0, waveform_id="pulse")
    feed = g.NetworkExcitation("feed", "pulse")
    scene.dgtd_domain.add(line)
    scene.add(g.RationalNetwork("load", conductance=0.001))
    scene.add(g.NetworkTerminal(**Y_FEED, polarisation="y", network_id="load", id="feed"))
    scene.add(feed)
    scene.add(g.NetworkPort("feed", spectrum_limit="nyquist"))
    study = g.SourceStudy(
        [
            g.StudyCase("line", [g.ObjectState(line)]),
            g.StudyCase("both", [g.ObjectState(line, scale=2.0), g.ObjectState(feed, scale=-0.5)]),
            g.StudyCase("network", [g.ObjectState(feed)]),
            g.StudyCase("off", []),
        ]
    )
    _run(scene, tmp_path / "s", study)
    with (
        h5py.File(tmp_path / "s1.h5") as line_only,
        h5py.File(tmp_path / "s2.h5") as both,
        h5py.File(tmp_path / "s3.h5") as network,
        h5py.File(tmp_path / "s4.h5") as off,
    ):
        assert np.all(both["tls/tl1/Vgenerator"][:] == 2.0)
        assert np.all(both["ports/feed/Vgenerator"][:] == -0.5)
        assert not np.any(network["tls/tl1/Vgenerator"][:])
        assert not np.any(line_only["ports/feed/Vgenerator"][:])
        assert not np.any(off["dgtd/final_fields"][:])
        for path in ("tls/tl1/Vtotal", "ports/feed/Vtotal"):
            expected = 2.0 * line_only[path][:] - 0.5 * network[path][:]
            assert np.any(expected)
            np.testing.assert_allclose(both[path][:], expected, atol=1e-12)


def _planar(family="TM", precision="native", *, plane=0.0):
    region = g.DGTDDomain((0.0, 0.0, plane), (0.06, 0.06, np.inf))
    region.add(g.DGTDMesh("extremely_coarse", max_frequency=1e9, max_size=0.02))
    region.add(g.DGTDSolver(field_order=1, time_integrator="rk4", precision=precision))
    region.add(g.TimeWindow(iterations=64))
    scene = g.Scene()
    scene.add(region)
    scene.add(g.OMPThreads(n=1))
    scene.add(g.DomainMode(family))
    return scene


@pytest.mark.parametrize("family,source", [("TE", g.MagneticDipole), ("TM", g.HertzianDipole)])
def test_planar_study_csv_with_implicit_waveform_clock(tmp_path, family, source):
    path = tmp_path / "trace.txt"
    path.write_text("pw\n1\n1\n0\n")
    scene = _planar(family)
    scene.dgtd_domain.add(g.ExcitationFile(path))
    scene.add(source((0.021, 0.024, np.inf), "z", "pw"))
    scene.add(g.Rx((0.026, 0.021, np.inf), id="sample"))
    csv = tmp_path / "cases.csv"
    key = "magnetic_dipole_1" if family == "TE" else "hertzian_dipole_1"
    csv.write_text(f"case_id,object_id,scale,record\na,{key},1,\nb,{key},-2,\nb,sample,,false\n")
    _run(scene, tmp_path / "p", g.Study.from_csv("gpr", csv))
    with h5py.File(tmp_path / "p1.h5") as first, h5py.File(tmp_path / "p2.h5") as second:
        assert np.any(first["dgtd/final_fields"][:])
        np.testing.assert_allclose(second["dgtd/final_fields"][:], -2 * first["dgtd/final_fields"][:])
        assert not second["rxs/rx1"].attrs["Recorded"]
        assert len(second["rxs/rx1"]) == 0
        assert second["study/source"].asstr()[()] == csv.read_text()


@pytest.mark.parametrize("device", DEVICES)
def test_plane_wave_case_rebuilds_incident_field_and_dft(tmp_path, request, device):
    def model(phi, amp):
        scene = _planar()
        scene.add(g.Waveform(wave_type="user", id="pw", user_func=lambda t: amp * np.exp(-t / 4e-11)))
        wave = g.DiscretePlaneWaveAngles(
            p1=(0.018, 0.018, np.inf), p2=(0.042, 0.042, np.inf), theta=90, phi=phi, psi=90, waveform_id="pw"
        )
        scene.dgtd_domain.add(wave)
        scene.add(g.Rx((0.029, 0.029, np.inf), outputs=["Ez"]))
        scene.add(g.NTFFSurface((0.009, 0.009, np.inf), (0.051, 0.051, np.inf), "box"))
        scene.add(g.NTFFFrequencyTransform("box", "ff", [1e9]))
        scene.add(g.NTFFFarField(theta=90, phi=20, transform_id="ff", outputs=["Ez"]))
        return scene, wave

    scene, wave = model(0, 1.0)
    study = g.PlaneWaveStudy(
        [
            g.StudyCase("x", [g.ObjectState(wave)]),
            g.StudyCase("oblique", [g.ObjectState("plane_wave_1", phi=60.0, scale=-0.5)]),
        ]
    )
    _run(scene, tmp_path / "w", study, request, device)
    fresh, _ = model(60.0, -0.5)
    _run(fresh, tmp_path / "single", request=request, device=device)
    assert wave.kwargs["phi"] == 0
    with h5py.File(tmp_path / "w2.h5") as case, h5py.File(tmp_path / "single.h5") as reference:
        for path in ("rxs/rx1/Ez", "ntff/box/frequency/ff/far_field/ff1/fields/Ez"):
            assert np.any(reference[path][:])
            np.testing.assert_allclose(case[path][:], reference[path][:], rtol=1e-10)
        assert json.loads(case["study/resolved_case"][()])["objects"]["plane_wave_1"]["phi"] == 60


@pytest.mark.parametrize(
    "parameters, error",
    [
        (dict(waveform_id="missing"), "unknown waveform"),
        (dict(position=(np.nan, 0, 0)), "finite physical"),
        (dict(start=1), "time window"),
        (dict(scale=np.inf), "finite scale"),
    ],
)
def test_invalid_drive_rejected_without_mutating_template(short_tet, tmp_path, parameters, error):
    scene = _tet(short_tet)
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=2e9, id="pulse"))
    src = g.HertzianDipole(POINT, "z", "pulse")
    scene.add(src)
    study = g.GPRStudy([g.StudyCase("invalid", [g.ObjectState(src, **parameters)])])
    with pytest.raises(ValueError, match=error):
        _run(scene, tmp_path / "bad", study)
    assert src.point == POINT and src.waveform_id == "pulse" and src.start is None
    assert not (tmp_path / "bad.h5").exists()


@pytest.mark.parametrize("change", ["polarity", "sampled_waveform"])
def test_port_restart_requires_same_signed_experiment(short_tet, tmp_path, change):
    def solve(restart):
        scene = _tet(short_tet, 200)
        tau = 2e-11 if restart and change == "sampled_waveform" else 1e-11
        scene.add(g.Waveform(wave_type="user", id="pulse", user_func=lambda t: np.exp(-t / tau)))
        # Leave clearance for the whole square feed below the face x + y + 2z = 10 mm.
        p1, p2 = POINT, (0.0045, 0.002, 0.001)
        if restart and change == "polarity":
            p1, p2 = p2, p1
        a = g.VoltageSource((0.0005, 0.002, 0.001), "x", 500, "pulse", id="entry", p2=POINT)
        b = g.VoltageSource(p1, "x", 1250, "pulse", id="exit", p2=p2)
        scene.add(a)
        scene.add(b)
        study = g.PortStudy([
            g.StudyCase("drive_b", [g.ObjectState(b)]),
            g.StudyCase("drive_a", [g.ObjectState(a)]),
        ])
        return _run(scene, tmp_path / "mixed", study, **({"i": 2} if restart else {}))["study"]

    aggregate = solve(False).output_file
    with h5py.File(aggregate) as h:
        assert h.attrs["StudyIdentity"].startswith("v1:")
    original = aggregate.read_bytes()
    with pytest.raises(ValueError, match="not compatible"):
        solve(True)
    assert aggregate.read_bytes() == original


def test_hp_uses_absolute_recording_sites_before_allocating_orders(tmp_path):
    def run(name, point, *, move=False):
        domain = g.DGTDDomain((0, 0, 0), (0.06, 0.06, np.inf))
        domain.add(g.DGTDMesh("extremely_coarse", max_frequency=1e9, max_size=0.01))
        hp = _DegreePolicy(
            selector="cost", goal="receivers", goal_radius=0.004, goal_strength=8,
            max_work_ratio=0.7, pilot=False,
        )
        domain.add(OrderSolver(field_order=2, time_integrator="rk4", hp_refinement=hp))
        domain.add(g.TimeWindow(iterations=120))
        scene = g.Scene()
        scene.add(domain)
        scene.add(g.OMPThreads(n=1))
        scene.add(g.DomainMode("TM"))
        scene.add(g.Waveform(wave_type="user", id="pulse", user_func=lambda t: np.exp(-t / 1e-10)))
        src = g.HertzianDipole((0.028, 0.029, np.inf), "z", "pulse")
        rx = g.Rx(point, id="obs", outputs=["Ez"])
        scene.add(src)
        scene.add(rx)
        study = None
        if move:
            mute = g.Rx(point, id="unused", outputs=["Ez"])
            scene.add(mute)
            study = g.GPRStudy([g.StudyCase("move", [
                g.ObjectState(src), g.ObjectState(rx, position=target), g.ObjectState(mute, record=False),
            ])])
        _run(scene, tmp_path / name, study)
        with h5py.File(tmp_path / f"{name}.h5") as h:
            return h["dgtd/hp/orders"][:], h["dgtd/hp/goal_seed"][:], h["rxs/rx1/Ez"][:]

    target = (0.049, 0.052, np.inf)
    moved = run("moved", (0.016, 0.013, np.inf), move=True)
    fresh = run("fresh", target)
    assert np.any(fresh[-1])
    for a, b in zip(moved, fresh):
        np.testing.assert_array_equal(a, b)


def test_convergence_uses_scheduled_carriers_and_only_recorded_receivers(tmp_path):
    scene = _planar()
    for key, frequency in (("first", 1e9), ("second", 2e9)):
        scene.add(g.Waveform(id=key, wave_type="gaussian", amp=1.0, freq=frequency))
    src = g.HertzianDipole((0.021, 0.024, np.inf), "z", "first")
    rx = g.Rx((0.026, 0.021, np.inf), outputs=["Ez"])
    scene.add(src)
    scene.add(rx)
    scene.add(g.Convergence(dft_tolerance=0.01, interval=1.2e-11))
    study = g.GPRStudy([
        g.StudyCase(name, [g.ObjectState(src, waveform_id=name)]) for name in ("first", "second")
    ])
    _run(scene, tmp_path / "c", study)
    for i in (1, 2):
        with h5py.File(tmp_path / f"c{i}.h5") as h:
            conv = h["dgtd/convergence"]
            np.testing.assert_array_equal(conv["frequencies_Hz"][:], [1e9, 2e9])
            assert conv["time_s"][-1] == pytest.approx(
                (h.attrs["Iterations"] - 1) * h.attrs["dt"], abs=1e-24
            )
    muted = g.GPRStudy([g.StudyCase("muted", [g.ObjectState(src), g.ObjectState(rx, record=False)])])
    with pytest.raises(ValueError, match="receiver"):
        _run(scene, tmp_path / "muted", muted)


def test_hp_study_uses_same_representative_on_restart_and_case_permutation(tmp_path):
    def run(name, order, **kwargs):
        domain = g.DGTDDomain((0, 0, 0.15), (0.06, 0.06, np.inf))
        domain.add(g.DGTDMesh("extremely_coarse", max_frequency=1e9, max_size=0.01))
        hp = _DegreePolicy(selector="cost", goal="receivers", max_work_ratio=0.7)
        domain.add(OrderSolver(field_order=2, time_integrator="rk4", hp_refinement=hp))
        domain.add(g.TimeWindow(iterations=64))
        scene = g.Scene()
        scene.add(domain)
        scene.add(g.OMPThreads(n=1))
        scene.add(g.DomainMode("TM"))
        scene.add(g.Waveform(wave_type="sine", freq=1e9, amp=1, id="pulse"))
        src = g.HertzianDipole((0.028, 0.029, np.inf), "z", "pulse")
        rx = g.Rx((0.012, 0.015, np.inf), outputs=["Ez"])
        scene.add(src)
        scene.add(rx)
        cases = []
        for case in order:
            x = 0.013 if case == "a" else 0.045
            cases.append(g.StudyCase(case, [
                g.ObjectState(src, position=(x, 0.029, np.inf)),
                g.ObjectState(rx, position=(x, 0.027, -np.inf)),
            ]))
        _run(scene, tmp_path / name, g.GPRStudy(cases), **kwargs)
        with h5py.File(tmp_path / f"{name}{order.index('b') + 1}.h5") as h:
            np.testing.assert_allclose(h["rxs/rx1"].attrs["Position"], [0.045, 0.027, 0.15])
            return h["dgtd/hp/orders"][:], h["dgtd/hp/goal_seed"][:], h["rxs/rx1/Ez"][:]

    original = run("scan", "ab")
    for repeat in (run("scan", "ab", i=2), run("reversed", "ba")):
        for a, b in zip(original, repeat):
            np.testing.assert_array_equal(a, b)
