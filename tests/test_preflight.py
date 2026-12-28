import json
import subprocess
import sys

import pytest

import gprMax
from gprMax.preflight import validate_report_json_path

SMALL_MODEL = '''#title: preflight test
#domain: 0.060 0.060 0.002
#dx_dy_dz: 0.002 0.002 0.002
#time_window: 3e-9
#waveform: ricker 1 1.5e9 my_ricker
#hertzian_dipole: z 0.030 0.030 0.0 my_ricker
#rx: 0.036 0.030 0.0
'''


@pytest.mark.unit
def test_dry_run_skips_solver_and_writes_report_json(monkeypatch, tmp_path):
    model_path = tmp_path / "model.in"
    model_path.write_text(SMALL_MODEL, encoding="utf-8")
    report_path = tmp_path / "preflight.json"

    called = []
    monkeypatch.setattr("gprMax.contexts.create_solver", lambda model: called.append(model))

    gprMax.run(inputfile=str(model_path), dry_run=True, report_json=str(report_path))

    assert called == []
    assert report_path.is_file()
    assert not (tmp_path / "model.h5").exists()

    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["title"] == "preflight test"
    assert data["mode"] == "2D TMz"
    assert data["grid"]["nx"] == 30
    assert data["grid"]["ny"] == 30
    assert data["grid"]["nz"] == 1
    assert data["grid"]["cells"] == 900
    assert data["time"]["iterations"] > 0
    assert 0.0 < data["time"]["cfl_ratio"] <= 1.0
    assert data["mesh_resolution"]["cells_per_min_wavelength"] is not None
    assert data["memory_bytes"]["peak_estimated"] > 0
    assert data["output_bytes_estimated"] > 0
    assert isinstance(data["warnings"], list)


@pytest.mark.unit
def test_default_run_unchanged_without_preflight_flags(tmp_path):
    model_path = tmp_path / "normal.in"
    model_path.write_text(SMALL_MODEL, encoding="utf-8")

    gprMax.run(inputfile=str(model_path))

    assert (tmp_path / "normal.h5").is_file()


@pytest.mark.unit
def test_cli_dry_run_and_report_json(tmp_path):
    model_path = tmp_path / "cli_model.in"
    model_path.write_text(SMALL_MODEL, encoding="utf-8")
    report_path = tmp_path / "cli_report.json"

    result = subprocess.run(
        [sys.executable, "-m", "gprMax", str(model_path), "--dry-run", "--report-json", str(report_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Pre-flight summary" in result.stdout
    assert report_path.is_file()
    assert not (tmp_path / "cli_model.h5").exists()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["grid"]["cells"] == 900


@pytest.mark.unit
def test_validate_report_json_path_rejects_invalid_paths(tmp_path):
    with pytest.raises(ValueError, match="non-empty"):
        validate_report_json_path("   ")

    with pytest.raises(ValueError, match="directory"):
        validate_report_json_path(tmp_path)

    missing_parent = tmp_path / "no_such_dir" / "report.json"
    with pytest.raises(ValueError, match="parent directory does not exist"):
        validate_report_json_path(missing_parent)
