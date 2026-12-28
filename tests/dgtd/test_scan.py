"""Fixed-mesh matching forecasts and comparison with explicit profile solves."""

import json
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from examples.dgtd_subgrid.scan.dgtd_scan import scene
from gprMax.dgtd.coupling2d import YeeCoupling2D
from gprMax.dgtd.scan import MatchingScan
from tests.dgtd.test_coupling2d import _patch
from tests.dgtd.test_interface_matching import DX, _auto_scene


def _run(model, path, **options):
    g.run(
        scenes=[model],
        outputfile=path,
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
        **options,
    )


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("mode", ["TM", "TE"])
def test_preview_predicts_live_matching(tmp_path, mode):
    stem = tmp_path / "preview" / "scan"
    _run(scene(mode), stem, geometry_fixed=True, n=3, geometry_only=True)
    assert not list(stem.parent.glob("*.h5"))
    report = json.loads(stem.with_suffix(".dgtd.scan.json").read_text())
    assert report["interface_matching_requested"] == "auto"
    assert report["limiting_shot"] == 3 and report["common_profile"] == "none"
    assert report["clearance_changes"] == report["profile_changes"] == [2, 3]
    shots = report["shots"]
    assert [s["clear_rows"] for s in shots] == [4, 3, 2]
    assert [s["profile"] for s in shots] == ["broadband", "compact", "none"]
    source = "HertzianDipole" if mode == "TM" else "MagneticDipole"
    assert source in shots[-1]["reason"] and "[7, 7," in shots[-1]["nearest_source"]
    _run(scene(mode), tmp_path / "live", geometry_fixed=True, n=3)
    field = "Hz" if mode == "TE" else "Ez"
    peaks = []
    for shot in shots:
        with h5py.File(tmp_path / f"live{shot['shot']}.h5") as out:
            attrs = out["dgtd"].attrs
            assert attrs["interface_matching"] == shot["selected_profile"]
            assert attrs["interface_matching_rows"] == shot["rows"]
            trace = np.abs(out[f"rxs/rx1/{field}"][:])
            assert trace[-1] < 0.1 * trace.max()
            peaks.append(np.argmax(trace))
    assert peaks[0] > peaks[1] > peaks[2]


@pytest.mark.integration
@pytest.mark.parametrize("study", [False, True])
def test_common_profile_matches_explicit_3d_traces(tmp_path, monkeypatch, study):
    """The limiting shot lies in the middle of a nonmonotone trajectory."""
    common = "compact" if study else "none"
    positions = [1, 2, 13] if study else [2, 7, 12]
    profiles = ["broadband", common, "broadband"] if study else ["compact", common, "compact"]
    for name in ("auto-scan", common):
        model = _auto_scene(
            monkeypatch, 1, 1, "verlet", {"interface_matching": name}, moving=not study
        )
        if study:
            cases = [
                g.StudyCase(
                    f"case_{i}",
                    [g.ObjectState("hertzian_dipole_1", position=(i * DX, 6 * DX, 5 * DX))],
                )
                for i in positions
            ]
            _run(model, tmp_path / name, study=g.GPRStudy(cases))
        else:
            _run(model, tmp_path / name, geometry_fixed=True, n=3)
    for shot, (x, profile) in enumerate(zip(positions, profiles), 1):
        with (
            h5py.File(tmp_path / f"auto-scan{shot}.h5") as out,
            h5py.File(tmp_path / f"{common}{shot}.h5") as control,
        ):
            info = out["dgtd"].attrs
            assert info["interface_matching_requested"] == "auto-scan"
            assert info["interface_matching"] == common
            assert info["interface_matching_per_shot"] == profile
            assert info["interface_matching_limiting_shot"] == 2
            assert "shot 2" in info["interface_matching_reason"]
            assert f"[{x}, " in info["interface_matching_nearest_source"]
            assert info["dt"] == control["dgtd"].attrs["dt"]
            data = out["rxs/rx1/Ez"][:]
            assert np.isfinite(data).all() and np.any(data)
            np.testing.assert_array_equal(data, control["rxs/rx1/Ez"][:])


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_restart_and_strict_profile_preview(tmp_path):
    _run(
        scene("TM", "auto-scan"),
        tmp_path / "run",
        geometry_fixed=True,
        geometry_only=True,
        i=2,
        n=2,
    )
    report = json.loads((tmp_path / "run.dgtd.scan.json").read_text())
    assert report["limiting_shot"] == 3
    assert [s["shot"] for s in report["shots"]] == [2, 3]
    assert [s["clear_rows"] for s in report["shots"]] == [3, 2]
    assert [s["selected_profile"] for s in report["shots"]] == ["none", "none"]
    with pytest.raises(ValueError, match="Place Yee sources"):
        _run(
            scene("TE", "broadband"),
            tmp_path / "strict",
            geometry_fixed=True,
            geometry_only=True,
            n=3,
        )
    report = json.loads((tmp_path / "strict.dgtd.scan.json").read_text())
    assert report["common_profile"] is None
    assert [s["profile"] for s in report["shots"]] == ["broadband", None, None]
    with pytest.raises(ValueError, match="geometry_fixed=True"):
        _run(scene("TM", "auto-scan"), tmp_path / "moving", n=3)


def test_stationary_terminal_and_negative_step():
    grid, op = _patch("TM", "z", "auto-scan")
    grid.srcsteps = np.array([-1, 0, 0])
    origin = np.array([3, 6, 0])
    grid.hertziandipoles.append(SimpleNamespace(coord=origin, coordorigin=origin))
    fixed = np.array([1, 6, 0])
    grid.voltagesources.append(SimpleNamespace(coord=fixed))
    grid.dgtd_scan = scan = MatchingScan(range(4), None, None)
    link = YeeCoupling2D(op, grid)
    assert link.profile == "none" and link.can_reuse(grid)
    assert [s["clear_rows"] for s in scan.shots] == [1, 2, 3, 3]
    assert "[1, 6, 0]" in scan.shots[-1]["nearest_source"]
    np.testing.assert_array_equal(origin, [3, 6, 0])


@pytest.mark.parametrize("obstacle", ["material", "pml"])
def test_common_profile_respects_fixed_obstacles(obstacle):
    grid, op = _patch("TE", "z", "auto-scan")
    if obstacle == "pml":
        grid.pmls["thickness"]["x0"] = 2
        expected = "x-min"
    else:
        grid.solid[1, 7, 1] = 7
        expected = "[1, 7, 1]"
    grid.dgtd_scan = scan = MatchingScan(range(3), None, None)
    link = YeeCoupling2D(op, grid)
    assert link.profile == "compact"
    assert expected in scan.reason
    assert scan.shots[0]["clear_rows"] is None


@pytest.mark.integration
def test_future_source_in_one_cell_halo_rejected_before_solve(tmp_path, monkeypatch):
    model = _auto_scene(monkeypatch, 1, 1, "verlet", {"interface_matching": "auto-scan"})
    model.add(g.SrcSteps(p1=(3 * DX, 0, 0)))
    with pytest.raises(
        ValueError, match=r"No common DGTD interface profile.*shot 2.*HertzianDipole"
    ):
        _run(model, tmp_path / "invalid", geometry_fixed=True, n=2)
    assert not list(tmp_path.glob("*.h5"))
