"""Coherent excitation on one aperture and independently normalized channel outputs."""

import csv
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.modal_drives import drive_signals, group_drives
from gprMax.dgtd.native_ports import NativePorts
from tests.dgtd.test_dgtd_vector_modes import _second_mode_guide


def _drives(name, dt, plot=False):
    return [
        g.EigenmodeExcitation(port=1, mode=1, waveform=name, amplitude=0.4),
        g.EigenmodeExcitation(
            port=1,
            mode=2,
            waveform=name,
            power=0.49,
            phase_deg=90,
            delay_s=2.5 * dt,
            plot_waveform=plot,
        ),
    ]


def test_modal_drives_validate_channels_and_apply_true_delay():
    dt = 1 / 1024
    commands = _drives("pulse", dt)
    drives = group_drives(commands)[1]
    with pytest.raises(ValueError, match="port 1, mode 1"):
        group_drives([commands[0], *commands])
    with pytest.raises(ValueError, match="base waveform"):
        group_drives([commands[0], g.EigenmodeExcitation(port=1, mode=2)])
    with pytest.raises(ValueError, match="amplitude or power"):
        group_drives([g.EigenmodeExcitation(port=1, mode=2, power=1, amplitude=1)])
    # Analytically shift a well-contained narrowband pulse by half a sample
    # beyond two time steps. Linear interpolation would attenuate the carrier.
    t = dt * np.arange(1024) - 0.4
    phase = 2 * np.pi * 181
    pulse = np.exp(-400 * t**2) * np.cos(phase * t)
    delayed = t - 2.5 * dt
    expected = 0.4 * pulse - 0.7 * np.exp(-400 * delayed**2) * np.sin(phase * delayed)
    signal = next(drive_signals(pulse, dt, [181], np.ones((2, 1)), drives))
    np.testing.assert_allclose(signal, expected, atol=1e-13)


@pytest.mark.parametrize("virtual", (False, True))
def test_vector_lift_superposition_and_active_s(tmp_path, virtual):
    op, objects, *_ = _second_mode_guide(virtual)
    freq = 14.5e9
    dt, steps = 1 / (16 * freq), 128
    band = g.EigenmodeBand(id="band", fmin=freq, fmax=freq, points=1)
    tone = SimpleNamespace(freq=freq, calculate_value=lambda t, dt: np.cos(2 * np.pi * freq * t))
    state, rhs = np.zeros(op.size), np.zeros(op.size)
    drives = _drives("tone", dt, plot=True)

    def build(selected):
        ports = NativePorts(
            [band, *objects, *selected],
            op,
            OpenMP(1),
            state,
            rhs,
            dt,
            steps,
            {"tone": tone},
            integration_dt=op.dt_limit,
        )
        response = []
        for time in dt * np.array([10.5, 25, 47.25]):
            rhs.fill(0)
            ports.stage(time)
            response.append(rhs.copy())
        return ports, np.array(response)

    _, first = build(drives[:1])
    _, second = build(drives[1:])
    ports, combined = build(drives)
    assert len(ports.modal) == 1 and np.linalg.norm(first) > 0 and np.linalg.norm(second) > 0
    np.testing.assert_allclose(
        combined, first + second, rtol=1e-9, atol=1e-10 * abs(combined).max()
    )
    # Independent voltage and current coefficients check each denominator.
    a = np.array([[2 + 3j], [4 - 1j]])
    b = np.array([[-1 + 2j], [3 + 1j]])
    port = ports.modal[0]
    port.spectra = lambda *_: (a + b, a - b, a, b, np.ones_like(a, bool), port.impedance)
    with h5py.File(tmp_path / "run.h5", "w") as f:
        ports.write_hdf5(f, output_prefix=tmp_path / "run")
        output = f["eigenmode_ports/port1"]
        assert output.attrs["ResponseType"] == "driven"
        assert "S" not in output and "ExcitationMode" not in output.attrs
        np.testing.assert_array_equal(output.attrs["ExcitationModes"], [1, 2])
        np.testing.assert_allclose(output.attrs["DriveAmplitudes"], [0.4, 0.7])
        np.testing.assert_allclose(output.attrs["DriveDelays"], [0, 2.5 * dt])
        np.testing.assert_allclose(output.attrs["DrivePhasesDegrees"], [0, 90])
        np.testing.assert_allclose(output["active_S"][:], b / a)
        assert output["active_S_driven"][:].all()
        assert output["coefficient_valid_active_S"][:].all()
        assert not output["power_wave_valid_active_S"][:].any()
        # Both transporting modes have complex flux in the conducting fill.
        # Evaluate the total fields, including interference between directions.
        from gprMax.dgtd.antenna_power import port_metrics

        assert output["power_matrix_valid"][0]
        gram = output["electric_cross_power_matrix"][0]
        assert np.max(abs(gram.imag)) > 1e-6
        metrics = port_metrics(f, g.NTFFAntennaPorts("test", ["port1"]), [freq])
        np.testing.assert_allclose(metrics.incident_power, np.vdot(a, gram @ a).real)
        np.testing.assert_allclose(metrics.accepted_power, np.vdot(a - b, gram @ (a + b)).real)
        assert metrics.realized_gain_valid[0]
    with (tmp_path / "run_active_sparameters.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["mode"] for r in rows] == ["1", "2"]
    np.testing.assert_allclose([float(r["active_S_real"]) for r in rows], (b / a).real[:, 0])
    assert [p.name for p in tmp_path.glob("*.png")] == ["run_EigenmodeExcitation_Port1_Mode2.png"]


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("mixed_cuda", [False, pytest.param(True, marks=pytest.mark.gpu)])
def test_planar_transient_superposition(tmp_path, mixed_cuda, request):
    def run(name, drives):
        accelerated = mixed_cuda and len(drives) > 1
        gpu = [request.getfixturevalue("gpu_device")] if accelerated else None
        scene = g.Scene()
        scene.add(g.OMPThreads(n=1))
        scene.add(g.DomainMode(mode="TE"))
        scene.add(g.TimeWindow(time=4e-9))
        domain = g.DGTDDomain(p1=(0, 0, 0), p2=(0.42, 0.2, np.inf))
        scene.add(domain)
        domain.add(g.DGTDMesh(max_frequency=1.5e9, geometry_order=1, preset="coarse"))
        domain.add(g.DGTDSolver(field_order=1, precision="mixed" if accelerated else "native"))
        domain.add(g.EigenmodeBand(id="band", fmin=1e9, fmax=1e9, points=1))
        domain.add(g.Waveform(wave_type="sine", amp=1, freq=1e9, id="tone"))
        depth = 0.08
        domain.add(g.PMLThickness(thickness_m=(depth, 0, 0, 0, 0, 0)))
        domain.add(
            g.EigenmodePort(
                port=1,
                p1=(0.21, 0, np.inf),
                p2=(0.21, 0.2, np.inf),
                direction="+",
                modes=3,
                matched=False,
                launch_offset=0.4 * depth,
            )
        )
        domain.add(g.Rx(p1=(0.31, 0.055, np.inf), outputs=["Hz"]))
        for drive in drives:
            domain.add(drive)
        g.run(
            scenes=[scene],
            gpu=gpu,
            outputfile=tmp_path / name,
            hide_progress_bars=True,
            log_level=40,
        )
        with h5py.File(tmp_path / f"{name}.h5", "r") as f:
            port = f["eigenmode_ports/port1"]
            if len(drives) == 1:
                assert (tmp_path / f"{name}_sparameters.csv").is_file()
                assert "S" in port and "active_S" not in port
            else:
                np.testing.assert_array_equal(port["active_S_driven"][:].ravel(), [1, 1, 0])
                assert np.isnan(port["active_S"][2, 0])
                assert not port["coefficient_valid_active_S"][2, 0]
            return f["rxs/rx1/Hz"][:], port["incident"][:], port["outgoing"][:]

    drives = _drives("tone", 5e-12)
    left, right = run("left", drives[:1]), run("right", drives[1:])
    both = run("both", drives)
    for a, b, ab in zip(left, right, both):
        assert np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0
        if mixed_cuda:
            assert np.linalg.norm(ab - a - b) / np.linalg.norm(ab) < 5e-5
        else:
            np.testing.assert_allclose(ab, a + b, atol=1e-11 * abs(ab).max(), rtol=1e-10)


def test_lossless_degenerate_modes_preserve_complex_cross_power(tmp_path):
    from gprMax.dgtd.antenna_power import port_metrics
    from gprMax.dgtd.modal_results import modal_power_matrices

    # Two nonorthogonal polarizations in a lossless doublet, expressed in
    # orthonormal Cartesian power coordinates. The off-diagonal is imaginary.
    basis = np.array([[1, 0.6j], [0, 0.8]])
    cross = (basis.conj().T @ basis)[None, :, :]
    carrying = np.ones((2, 1), bool)
    matrix, valid = modal_power_matrices(cross, carrying, [])
    a = np.array([1.0, 0.5j])
    b = np.array([0.2, -0.1j])
    with h5py.File(tmp_path / "polarizations.h5", "w") as f:
        port = f.create_group("eigenmode_ports/port1")
        port.attrs.update(ModeIndices=[1, 2], ExcitationModes=[1, 2])
        port["frequency"] = [10e9]
        port["incident"], port["outgoing"] = a[:, None], b[:, None]
        port["power_wave_valid"] = np.zeros_like(carrying)
        port["power_basis_valid"] = port["coefficient_valid"] = port["incident_valid"] = carrying
        port["power_matrix"], port["power_matrix_valid"] = matrix, valid
        port["electric_cross_power_matrix"] = cross
        metrics = port_metrics(f, g.NTFFAntennaPorts("test", ["port1"]), [10e9])
        assert metrics.gain_valid[0] and metrics.realized_gain_valid[0]
        incident = np.linalg.norm(basis @ a) ** 2
        np.testing.assert_allclose(metrics.incident_power, incident)
        np.testing.assert_allclose(metrics.accepted_power, incident - np.linalg.norm(basis @ b) ** 2)


def test_antenna_power_only_counts_driven_physical_channels(tmp_path):
    from gprMax.dgtd.antenna_power import port_metrics

    with h5py.File(tmp_path / "power.h5", "w") as h5:
        port = h5.create_group("eigenmode_ports/port1")
        port.attrs.update(IsSource=True, ModeIndices=[1, 2], ExcitationModes=[1])
        port["frequency"] = [1e9, 2e9, 3e9]
        port["incident"] = [[1.0] * 3, [0.5] * 3]
        port["outgoing"] = np.zeros((2, 3))
        port["power_matrix"] = port["electric_cross_power_matrix"] = np.tile(np.eye(2), (3, 1, 1))
        port["power_basis_valid"] = [[True] * 3, [False, True, True]]
        port["power_wave_valid"] = [[True] * 3, [False, True, False]]
        port["power_matrix_valid"] = [True] * 3
        port["coefficient_valid"] = [[True] * 3, [True, True, False]]
        port["incident_valid"] = np.ones((2, 3), bool)
        association = g.NTFFAntennaPorts(transform_id="test", port_ids=("port1",))
        bins = np.nextafter(port["frequency"][:], np.inf)
        power = port_metrics(h5, association, bins)
        np.testing.assert_array_equal(power.realized_gain_valid, [True, True, False])
        np.testing.assert_allclose(power.incident_power[:2], 1)
        np.testing.assert_allclose(power.accepted_power[:2], [1, 1.25])
        with pytest.raises(ValueError, match="modal band"):
            port_metrics(h5, association, [1.01e9])


@pytest.mark.parametrize("anchors", ["auto", (9.5e9,)])
def test_preview_and_launch_use_same_sampled_bank(tmp_path, anchors):
    from gprMax.dgtd.mode_output import export_port_fields

    op, objects, *_ = _second_mode_guide(False, conductivity=0)
    objects[0].kwargs.update(modes=(1,), anchors=anchors)
    dt, steps = 1e-12, 8192
    waves = {"off": SimpleNamespace(amp=0.0)}
    commands = [
        g.EigenmodeBand(id="guide", fmin=9e9, fmax=10e9, points=3),
        *objects,
        g.EigenmodeExcitation(port=1, mode=1),
        g.EigenmodeFieldOutput("basis", (1,)),
        g.HertzianDipole((0.01, 0.005, 0.01), "y", "off"),
    ]
    export_port_fields(commands, op, dt, tmp_path / "preview", preview=(steps, waves))
    with h5py.File(tmp_path / "basis.modes.h5") as h:
        preview = h["ports/1/frequencies"][:]
    run = NativePorts(
        commands, op, OpenMP(1), np.zeros(op.size), np.zeros(op.size),
        dt, steps, waves, output_prefix=tmp_path / "run",
    )
    assert not run.additional_drive
    bank = run.modal[0].bank
    np.testing.assert_array_equal(preview, bank.frequencies)
    if anchors == "auto":
        assert preview[0] < 9e9 and preview[-1] > 10e9
    else:
        np.testing.assert_array_equal(bank.launch_frequencies, anchors)
        assert all(f in preview for f in (9e9, 9.5e9, 10e9))


@pytest.mark.parametrize(
    "propagating,verified,amplitude,expected",
    [
        ([[True], [True]], [[True], [False]], [[1], [0]], [False]),
        ([[False]], [[False]], [[1]], [False]),
        ([[True, True]], [[True, False]], [[1, 1e-9]], [True, False]),
    ],
)
def test_modal_coefficient_and_power_masks(tmp_path, propagating, verified, amplitude, expected):
    from gprMax.dgtd.modal_drives import ModalDrive
    from gprMax.dgtd.modal_results import write_modal_results

    incident = np.asarray(amplitude, complex)
    modes, bins = incident.shape
    frequencies = np.arange(1, bins + 1) * 1e9
    ones = np.ones_like(incident.real)
    port = SimpleNamespace(
        number=1, indices=list(range(1, modes + 1)), mode_name="guide", normal="z", direction="+",
        corners=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]), beta=ones, line_impedance=ones,
        band=SimpleNamespace(
            dft_frequencies=frequencies, fmin=frequencies[0], fmax=frequencies[-1], spectral_threshold=1e-3,
        ),
        drives=[ModalDrive(1, "auto", 1.0, 0.0, 0.0, False)],
        write_termination=lambda group: None, write_diagnostics=lambda group: None,
        launch_offset=0, tracking_frequencies=frequencies, overlap=ones,
        power_valid=np.array(verified), propagating=np.array(propagating),
        checks=[{"passed": row} for row in np.asarray(verified).T],
        cross_power=np.array([np.eye(modes)] * bins, complex),
        spectra=lambda dt, count: (
            1.25 * incident, 0.75 * incident, incident, 0.25 * incident, ones.astype(bool), ones,
        ),
    )
    with h5py.File(tmp_path / "modal.h5", "w") as h:
        write_modal_results(h, [port], 1e-12, 8192, False)
        group = h["eigenmode_ports/port1"]
        np.testing.assert_array_equal(group["power_matrix_valid"], expected)
        np.testing.assert_array_equal(group["power_wave_valid_S"][0], expected)
        assert group["coefficient_valid_S"][0, 0]
        if bins == 2:
            assert not group["incident_valid"][0, 1]
