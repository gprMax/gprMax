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
        assert f"integration step {result['dgtd'].attrs['integration_dt']:.9g} s" in output
        assert f"3 samples every {result.attrs['dt']:.9g} s" in output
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
    assert "|---> DGTD" not in output
    assert any("|--->" in line and "36/36" in line for line in output.splitlines())


def test_cached_study_case_and_mpi_header(monkeypatch, caplog):
    sim = SimpleNamespace(current_model=1, model_end=2, geometry_only=False)
    monkeypatch.setattr(config, "sim_config", sim)
    study = SimpleNamespace(type="source", cases=[None, SimpleNamespace(id="right")])
    medium = SimpleNamespace(title="Scan", study=study)
    with caplog.at_level(logging.INFO, logger=diagnostics.__name__):
        diagnostics.start(SimpleNamespace(mode=None), medium, True, 4)
    assert "Model 2/2, source study case right, Scan" in caplog.text
    assert "reusing the tetrahedral mesh" in caplog.text and "4 MPI ranks" in caplog.text
