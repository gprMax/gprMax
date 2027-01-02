"""Terminal summaries follow the realised DGTD mesh and output clock."""

import logging
import math
from threading import Event, current_thread
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import pytest

import gprMax as g
from gprMax import config
from gprMax.convergence import _checks_remaining, _remaining_time, convergence_progress
from gprMax.dgtd import diagnostics
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import with_orders
from tests.dgtd.gmsh_support import require_gmsh
from tests.dgtd.test_mesh_refinement import scene_for
from tests.test_shared_convergence import _scene as lossy_scene


def _scene(mode="TM"):
    z = float("inf") if mode == "TM" else 0.012
    scene = g.Scene()
    for obj in (
        g.DGTDDomain((0.012, 0.012, z)),
        g.DomainMode(mode),
        g.DGTDMesh("coarse", max_frequency=1e9, max_size=0.004),
        g.DGTDSolver(time_integrator="lts-ab3", field_order=1, lts_levels=2),
        g.TimeWindow(iterations=3),
        g.OMPThreads(1),
        g.Waveform(wave_type="ricker", amp=1, freq=2e9, id="pulse"),
        g.HertzianDipole((0.005, 0.006, z / 2), "z", "pulse"),
        g.Rx((0.008, 0.007, z / 2), outputs=["Ez"]),
    ):
        scene.add(obj)
    return scene


@pytest.mark.integration
@pytest.mark.parametrize("mode,shape", [("TM", "triangles"), ("3D", "tetrahedra")])
def test_completed_progress_and_output_clock(mode, shape, tmp_path, capsys):
    require_gmsh()
    path = tmp_path / "result"
    g.run(scenes=[_scene(mode)], outputfile=path, log_level=20)
    output = capsys.readouterr().out
    with h5py.File(path.with_suffix(".h5")) as result:
        label = "2D TMz" if mode == "TM" else "3D"
        assert f"Standalone DGTD {label} transient" in output
        assert shape in output and "field order P1" in output
        assert "DGTD bounds in metres, x=[0, 0.012], y=[0, 0.012]" in output
        assert ("z invariant" in output) is (mode == "TM")
        assert f"integration step {result['dgtd'].attrs['integration_dt']:.9g} s" in output
        assert f"3 samples every {result.attrs['dt']:.9g} s" in output
        assert "2 fine steps per output interval, up to 4 fine steps" in output
        dg = result["dgtd"]
        assert result.attrs["time_loop_seconds"] == dg.attrs["time_loop_seconds"] > 0
        assert dg.attrs["lts_levels"] == 2
        assert dg.attrs["courant"] == 0.25
        assert dg.attrs["element_dt_limit"] > 0
        assert dg.attrs["nodes_per_element"] == (3 if mode == "TM" else 4)
        assert dg.attrs[f"physical_{shape}"] == dg.attrs[shape]
        assert dg.attrs[f"slow_{shape}"] == (dg["element_time_stride"][:] > 1).sum()
        assert "elements by time stride" in output
        assert "dipoles=1" in output and "receivers=1" in output
        assert "|---> DGTD" in output and "3/3" in output
        assert "DGTD completed 3 samples" in output
        assert f"Written DGTD results to {path}.h5" in output


@pytest.mark.integration
@pytest.mark.parametrize(
    "options,bar,info",
    [
        ({"log_level": 20, "hide_progress_bars": True}, False, True),
        ({"log_level": 40}, False, False),
        ({"log_level": 40, "show_progress_bars": True}, True, False),
        ({"geometry_only": True, "log_level": 20}, False, True),
    ],
)
def test_progress_and_logging_controls(options, bar, info, tmp_path, capsys):
    require_gmsh()
    g.run(scenes=[_scene()], outputfile=tmp_path / "control", **options)
    output = capsys.readouterr().out
    assert ("|---> DGTD" in output) is bar
    assert ("DGTD output," in output) is info
    if options.get("geometry_only"):
        assert "Written DGTD geometry" in output
        assert "DGTD completed" not in output
        assert (tmp_path / "control.dgtd.msh").exists()


@pytest.mark.integration
@pytest.mark.parametrize("domain", [g.Domain, g.DGTDDomain])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_early_stop_counts_last_sample_and_logs_original_budget(domain, backend, tmp_path, capsys, request):
    if domain is g.DGTDDomain:
        require_gmsh()
    policy = g.Convergence(dft_tolerance=0.01, interval=1e-10, consecutive=2)
    scene = lossy_scene("TM", policy, domain=domain)
    options = {"gpu": [request.getfixturevalue("gpu_device")]} if backend == "cuda" else {}
    with patch("gprMax.model.get_terminal_width", return_value=80), patch.object(
        diagnostics, "get_terminal_width", return_value=80
    ):
        g.run(scenes=[scene], outputfile=tmp_path / "early", log_level=20, **options)
    output = capsys.readouterr().out
    with h5py.File(tmp_path / "early.h5") as h5:
        assert h5.attrs["time_loop_seconds"] > 0
        report = h5["dgtd/convergence" if domain is g.DGTDDomain else "convergence"]
        n = report.attrs["completed_samples"]
        counts = f"{report.attrs['completed_samples']}/{report.attrs['requested_samples']}"
        assert report.attrs["completed_samples"] < report.attrs["requested_samples"]
        assert any(
            f"{n}/{n}" in line and "100%" in line and "converged" in line
            for line in output.splitlines()
        )
        dft = report["relative_dft_change"][-1]
        db = 10 * math.log10(report["relative_energy"][-1])
        assert f"converged, DFT {dft:.2e} E {db:.1f} dB 2/2" in output
        if domain is g.DGTDDomain:
            assert f"DGTD converged at {counts} samples" in output
            assert f"final energy {db:.1f} dB" in output
        else:
            assert f"FDTD converged after {counts} steps" in output


def test_pilot_never_starts_a_bar(monkeypatch):
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(general={"progressbars": True}))
    monkeypatch.setattr(diagnostics, "tqdm", lambda **_: pytest.fail("unexpected pilot bar"))
    with diagnostics.progress(10, pilot=object()) as bar:
        assert bar is None


@pytest.mark.integration
def test_hp_pilot_reports_only_the_final_mesh_and_progress(tmp_path, capsys):
    require_gmsh()
    scene = scene_for(g.DGTDMeshRefinement(max_work_ratio=1), method="rk4")
    region = scene.dgtd_domain
    region.solver = with_orders(
        region.solver, field_order=2, hp_refinement=_DegreePolicy(selector="cost")
    )
    with patch.object(diagnostics, "tqdm", wraps=diagnostics.tqdm) as bars:
        g.run(scenes=[scene], outputfile=tmp_path / "hp", log_level=20)
    bars.assert_called_once()
    output = capsys.readouterr().out
    assert "DGTD elements by field order" in output
    assert output.count("DGTD completed") == 1
    assert any("|---> DGTD" in line and "100%" in line for line in output.splitlines())


@pytest.mark.integration
def test_coupled_region_uses_host_bar(tmp_path, capsys):
    require_gmsh()
    scene = scene_for(True, coupled=True)
    g.run(scenes=[scene], outputfile=tmp_path / "coupled", log_level=20, cpu_precision="double")
    output = capsys.readouterr().out
    assert "DGTD region" in output and output.count("per Yee half step, interface matching") == 1
    with h5py.File(tmp_path / "coupled.h5") as result:
        assert result.attrs["time_loop_seconds"] > 0
        attrs = result["dgtd"].attrs
        assert f"host step {attrs['host_dt']:.9g} s" in output
        assert f"element limit {attrs['element_dt_limit']:.9g} s" in output
        assert f"edge limit {attrs['edge_dt_limit']:.9g} s" in output
    assert "|---> DGTD" not in output
    assert any("|--->" in line and "36/36" in line for line in output.splitlines())


@pytest.mark.integration
def test_coupled_te_profile_and_clock_match_recorded_mesh(tmp_path, capsys):
    require_gmsh()
    z = float("inf")
    patch = g.SubGridDGTD(
        (0.04, 0.04, 0), (0.08, 0.08, z), id="target",
        mesh=g.DGTDMesh("coarser", max_frequency=6e9, geometry_order=1),
    )
    scene = g.Scene()
    for obj in (
        g.Domain((0.12, 0.12, z)), g.DomainMode("TE"), g.Discretisation((0.005,) * 3),
        g.TimeWindow(iterations=4), g.PMLThickness(3), g.OMPThreads(1), patch,
        g.Waveform(wave_type="ricker", amp=1, freq=2e9, id="pulse"),
        g.MagneticDipole((0.015, 0.06, z), "z", "pulse"),
        g.Rx((0.105, 0.06, z), outputs=["Hz"]),
    ):
        scene.add(obj)
    g.run(scenes=[scene], outputfile=tmp_path / "te", log_level=20)
    output = capsys.readouterr().out
    assert "DGTD region target bounds in metres, x=[0.04, 0.08], y=[0.04, 0.08], z invariant" in output
    assert "|---> DGTD" not in output
    assert any("|--->" in line and "4/4" in line for line in output.splitlines())
    with h5py.File(tmp_path / "te.h5") as result:
        attrs = result["dgtd"].attrs
        assert f"automatic interface matching selected {attrs['interface_matching']}" in output
        assert f"{attrs['interface_matching_rows']} exterior Yee rows" in output
        assert f"edge limit {attrs['edge_dt_limit']:.9g} s" in output


def test_cached_study_case_and_mpi_header(monkeypatch, caplog):
    sim = SimpleNamespace(current_model=1, model_end=2, geometry_only=False)
    monkeypatch.setattr(config, "sim_config", sim)
    study = SimpleNamespace(type="source", cases=[None, SimpleNamespace(id="right")])
    medium = SimpleNamespace(title="Scan", study=study)
    with caplog.at_level(logging.INFO, logger=diagnostics.__name__):
        diagnostics.start(SimpleNamespace(mode=None), medium, True, 4)
    assert "Model 2/2, source study case right, Scan" in caplog.text
    assert "reusing the tetrahedral mesh" in caplog.text and "4 MPI ranks" in caplog.text


@pytest.mark.parametrize("simulation", [None, SimpleNamespace()])
def test_progress_without_simulation_settings(monkeypatch, simulation):
    monkeypatch.setattr(config, "sim_config", simulation)
    with diagnostics.progress(5) as bar:
        assert bar is None


@pytest.mark.integration
@pytest.mark.parametrize("domain", [g.Domain, g.DGTDDomain])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_live_checkpoint_log_matches_history(domain, backend, tmp_path, capsys, request):
    if domain is g.DGTDDomain:
        require_gmsh()
    options = {"gpu": [request.getfixturevalue("gpu_device")]} if backend == "cuda" else {}
    scene = lossy_scene("TM", g.Convergence(dft_tolerance=0.01, interval=1e-10, consecutive=2), domain=domain)
    g.run(scenes=[scene], outputfile=tmp_path / "live", log_level=20, hide_progress_bars=True, **options)
    solver = "DGTD" if domain is g.DGTDDomain else "FDTD"
    records = [line for line in capsys.readouterr().out.splitlines() if f"{solver} convergence at" in line]
    with h5py.File(tmp_path / "live.h5") as h5:
        group = h5["dgtd/convergence" if domain is g.DGTDDomain else "convergence"]
        assert len(records) == len(group["time_s"]) > 1
        assert "DFT pending" in records[0]
        for i, line in enumerate(records):
            assert f"t={group['time_s'][i]:.6g} s" in line
            if i:
                assert f"DFT {group['relative_dft_change'][i]:.2e}" in line
            energy = group["relative_energy"][i]
            db = 10 * math.log10(energy) if energy else -math.inf
            assert f"energy {db:.1f} dB, passes {group['consecutive_passes'][i]}/2" in line


def test_slow_terminal_does_not_block_new_samples():
    from io import StringIO

    from tqdm import tqdm

    entered, release = Event(), Event()
    monitor = SimpleNamespace(history=[], spec=g.Convergence(consecutive=1), dt=0.1, stride=1, eligible=0.0)
    main = current_thread()
    with tqdm(total=20, file=StringIO(), ncols=120) as bar:
        set_text = bar.set_postfix_str

        def slow_display(text, **kwargs):
            if current_thread() is not main:
                entered.set()
                release.wait(3)
            set_text(text, **kwargs)

        bar.set_postfix_str = slow_display
        with convergence_progress(monitor, bar, "DGTD") as advance:
            monitor.history.append((0.1, 1., 1., math.inf, 0))
            advance()
            try:
                assert entered.wait(2)
                monitor.history.append((0.2, 0., 0., 0., 1))
                advance()
            finally:
                release.set()
        assert bar.n == bar.total == 2
        assert bar.postfix == "converged, DFT 0.00e+00, energy -inf dB, passes 1/1"


def test_eta_uses_slower_decay_and_remaining_passes():
    policy = g.Convergence(energy_db=-60, dft_tolerance=1e-3, consecutive=3)
    monitor = SimpleNamespace(spec=policy, dt=0.1, stride=10, eligible=0.0)
    # At t=4 the energy needs three more checks, DFT needs two. A further
    # two passing checks are required. Half the next interval has elapsed.
    rows = [(i + 1, 1., 10. ** -i, 10. ** (-i / 2 - 0.5), 0) for i in range(4)]
    assert _checks_remaining(rows, policy, 5) is None
    assert _checks_remaining(rows, policy, 0) == 5
    assert _remaining_time(monitor, rows, 45, 200, 45, initial_sample=False) == "ETA ~00:45"
    assert _remaining_time(monitor, rows, 46, 200, 46, initial_sample=True) == "ETA ~00:45"
    assert _remaining_time(monitor, rows, 45, 50, 45, initial_sample=False) == "window ~00:05"
    rows.append((5., 1., 1e-7, 1e-4, 2))
    assert _checks_remaining(rows, policy, 0) == 1
    assert _remaining_time(monitor, rows, 55, 200, 55, initial_sample=False) == "ETA ~00:05"


@pytest.mark.parametrize("values", [
    [math.inf, 1., .1, .01], [0., 0., 0., 0.], [.01, .02, .04, .08],
    [.1, .2, .1, .2], [.1, .1, .1, .1],
])
def test_eta_falls_back_to_window_for_unresolved_trends(values):
    policy = g.Convergence(dft_tolerance=0.01)
    rows = [(i + 1, 1., 1e-8, value, 0) for i, value in enumerate(values)]
    assert _checks_remaining(rows, policy, 0) is None
    monitor = SimpleNamespace(spec=policy, dt=1., stride=1, eligible=0.)
    assert _remaining_time(monitor, rows, 4, 100, 2, initial_sample=False) == "window ~00:48"
    assert _remaining_time(monitor, rows, 100, 100, 50, initial_sample=False) == ""
