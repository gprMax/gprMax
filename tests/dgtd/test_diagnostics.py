"""Terminal summaries follow the realised DGTD mesh and output clock."""

import logging
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import pytest

import gprMax as g
from gprMax import config
from gprMax.dgtd import diagnostics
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
    pytest.importorskip("gmsh")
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
    pytest.importorskip("gmsh")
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
def test_early_stop_counts_last_sample_and_logs_original_budget(domain, tmp_path, capsys):
    if domain is g.DGTDDomain:
        pytest.importorskip("gmsh")
    policy = g.Convergence(interval=1e-10, consecutive=2)
    scene = lossy_scene("TM", policy, domain=domain)
    g.run(scenes=[scene], outputfile=tmp_path / "early", log_level=20)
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
        if domain is g.DGTDDomain:
            assert f"DGTD converged at {counts} samples" in output
            assert f"relative energy {report['relative_energy'][-1]:.6g}" in output
        else:
            assert f"FDTD converged after {counts} steps" in output


def test_pilot_never_starts_a_bar(monkeypatch):
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(general={"progressbars": True}))
    monkeypatch.setattr(diagnostics, "tqdm", lambda **_: pytest.fail("unexpected pilot bar"))
    with diagnostics.progress(10, pilot=object()) as bar:
        assert bar is None


@pytest.mark.integration
def test_hp_pilot_reports_only_the_final_mesh_and_progress(tmp_path, capsys):
    pytest.importorskip("gmsh")
    scene = scene_for(g.DGTDMeshRefinement(max_work_ratio=1), method="rk4")
    region = scene.dgtd_domain
    region.solver = replace(
        region.solver, field_order=2, hp_refinement=g.DGTDHPRefinement(selector="cost")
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
    pytest.importorskip("gmsh")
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
    pytest.importorskip("gmsh")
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
