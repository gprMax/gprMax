"""Fixed-volume studies must retain the same feed geometry across drive changes."""

import json

import h5py
import numpy as np
import pytest

import gprMax as g

pytestmark = pytest.mark.integration
IMPEDANCES = (50, 75)
CENTRES = np.array([[5, 7, 8], [11, 7, 8]]) * 1e-3
DELAYED = {"start": 12e-12, "stop": 220e-12}


def _scene(*, source_study=False, fresh=None, shift=0, wide=False, mixed=False):
    scene = g.Scene()
    scene.add(g.Domain(p1=(0.016,) * 3))
    scene.add(g.Discretisation(p1=(0.001,) * 3))
    scene.add(g.PMLThickness(thickness=2))
    scene.add(g.TimeWindow(iterations=156))
    scene.add(g.OMPThreads(1))
    for name, amp, kind in (
        ("base", 1, "gaussian"),
        ("off", 0, "gaussian"),
        ("alt", 1, "ricker"),
        ("negative", -0.5, "ricker"),
    ):
        scene.add(g.Waveform(wave_type=kind, amp=amp, freq=12e9, id=name))
    drives = []
    for index, (centre, resistance) in enumerate(zip(CENTRES, IMPEDANCES)):
        name = f"p{index}"
        point = centre + [shift * 1e-3 if index == 0 else 0, 0, 0]
        half = np.array([1, 2 if wide and index == 0 else 1, 1]) * 1e-3
        if mixed and index == 1:
            placement = {"p1": tuple(point)}
        else:
            scene.add(
                g.Box(
                    p1=tuple(point - half),
                    p2=tuple(point + half),
                    tag=name,
                    material_id="free_space",
                )
            )
            placement = {"gap": name}
        timing = {}
        waveform = "base"
        if fresh is not None and index != fresh:
            waveform = "off"
        elif fresh == 1:
            waveform = "negative"
            timing = DELAYED
        if not source_study:
            drive = g.VoltageSource(
                polarisation="z",
                resistance=resistance,
                waveform_id=waveform,
                id=name,
                **placement,
                **timing,
            )
        elif index == 0:
            drive = g.TransmissionLine(
                polarisation="z", resistance=resistance, waveform_id=waveform, **placement, **timing
            )
        else:
            scene.add(
                g.RationalNetwork(id="network", conductance=1 / resistance, capacitance=0.1e-12)
            )
            scene.add(
                g.NetworkTerminal(network_id="network", id=name, polarisation="z", **placement)
            )
            scene.add(g.NetworkPort(name, reference_impedance=resistance))
            drive = g.NetworkExcitation(name, waveform, **timing)
        scene.add(drive)
        drives.append(drive)
    scene.add(g.Rx(p1=(0.008, 0.006, 0.007), outputs=["Ez"]))
    return scene, drives


def _run(path, *, source_study=False, restart=False, fresh=None, **options):
    scene, drives = _scene(source_study=source_study, fresh=fresh, **options)
    study = None
    if fresh is None:
        study_cls = g.SourceStudy if source_study else g.PortStudy
        study = study_cls(
            [
                g.StudyCase("left", [g.ObjectState(drives[0])]),
                g.StudyCase(
                    "right", [g.ObjectState(drives[1], waveform_id="alt", scale=-0.5, **DELAYED)]
                ),
            ]
        )
    g.run(
        scenes=[scene],
        study=study,
        outputfile=path,
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
        **({"i": 2} if restart else {}),
    )
    return study


@pytest.mark.parametrize("source_study", [False, True])
def test_reused_volume_drives_match_fresh_solve(tmp_path, source_study):
    study = _run(tmp_path / "pair", source_study=source_study)
    if source_study:
        objects = ("transmission_line_1", "network_excitation_1")
        traces = (
            "tls/tl1/Vtotal",
            "tls/tl1/Itotal",
            "tls/tl1/Vinc",
            "ports/p1/Vgenerator",
            "ports/p1/Vtotal",
            "ports/p1/Inetwork",
        )
    else:
        objects = ("voltage_source_1", "voltage_source_2")
        traces = (
            "ports/p0/Vtotal",
            "ports/p0/Vgenerator",
            "ports/p1/Vtotal",
            "ports/p1/Vgenerator",
        )
    for j in range(2):
        _run(tmp_path / f"direct{j}", source_study=source_study, fresh=j)
        with (
            h5py.File(tmp_path / f"pair{j + 1}.h5") as case,
            h5py.File(tmp_path / f"direct{j}.h5") as direct,
        ):
            resolved = json.loads(case["study/resolved_case"][()])["objects"]
            for i, key in enumerate(objects):
                np.testing.assert_allclose(resolved[key]["position"], CENTRES[i])
                assert resolved[key]["active"] == (i == j)
            for key in (*traces, "rxs/rx1/Ez"):
                np.testing.assert_allclose(case[key][:], direct[key][:], rtol=1e-12, atol=1e-12)
            if source_study:
                continue
            result = study.result
            incident = direct[f"ports/p{j}/Vincident_spectrum"][:]
            for i in range(2):
                reflected = direct[f"ports/p{i}/Vreflected_source_spectrum"][:]
                valid = result.valid_s[:, i, j]
                assert valid.any()
                expected = (
                    np.sqrt(IMPEDANCES[j] / IMPEDANCES[i]) * reflected[valid] / incident[valid]
                )
                assert np.max(abs(expected)) > 0
                np.testing.assert_allclose(result.s[valid, i, j], expected, atol=1e-12)
    if not source_study:
        with h5py.File(tmp_path / "pair_study.h5") as aggregate:
            assert aggregate.attrs["GapCorrection"] == "none"
            assert aggregate.attrs["Complete"]
            np.testing.assert_array_equal(aggregate["reference_impedance"][:], IMPEDANCES)
            np.testing.assert_array_equal(aggregate["gap_correction_c"][:], 0)
            np.testing.assert_array_equal(result.valid_s, result.valid_s_source)
            np.testing.assert_array_equal(result.s[result.valid_s], result.s_source[result.valid_s])


def test_mixed_point_and_volume_only_correct_point_gap(tmp_path):
    result = _run(tmp_path / "mixed", mixed=True).result
    assert result.valid_s.any()
    np.testing.assert_array_equal(result.gap_correction[:, 0], 0)
    assert np.any(result.gap_correction[:, 1])
    with h5py.File(tmp_path / "mixed_study.h5") as aggregate:
        assert aggregate.attrs["GapCorrection"] == "multiport_diagonal_shunt_admittance"


def test_volume_study_restart_checks_realised_tag(tmp_path):
    path = tmp_path / "restart"
    original = _run(path).result
    resumed = _run(path, restart=True).result
    np.testing.assert_array_equal(original.s, resumed.s)
    # The Yee medium, generator declarations and tag names are unchanged.
    for change in ({"shift": 1}, {"wide": True}):
        with pytest.raises(ValueError, match="not compatible"):
            _run(path, restart=True, **change)
        with h5py.File(tmp_path / "restart_study.h5") as saved:
            np.testing.assert_array_equal(saved["S"][:], original.s)


def test_unavailable_cases_do_not_discard_a_raw_volume_column(tmp_path):
    study = _run(tmp_path / "partial", restart=True)
    assert study.result.case_ids == ("", "right")
    assert not study.result.valid_s[:, :, 0].any()
    assert np.isnan(study.result.s[:, :, 0]).all()
    assert study.result.valid_s[:, :, 1].any()
    valid = study.result.valid_s_source
    np.testing.assert_array_equal(study.result.s[valid], study.result.s_source[valid])


@pytest.mark.parametrize("source_study", [False, True])
@pytest.mark.parametrize("change", [{"position": (0.005,) * 3}, {"resistance": 25}, {"gap": "p1"}])
def test_volume_study_rejects_terminal_changes(change, source_study):
    scene, drives = _scene(source_study=source_study)
    study_cls = g.SourceStudy if source_study else g.PortStudy
    study = study_cls(
        [
            g.StudyCase("left", [g.ObjectState(drives[0], **change)]),
            g.StudyCase("right", [g.ObjectState(drives[1])]),
        ]
    )
    with pytest.raises(ValueError, match="does not support"):
        study.bind_scene(scene)
