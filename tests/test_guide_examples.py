"""Run each introductory program directly from its published source in a clean directory."""

import ast
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ROOT / "docs" / "source"
ASCANS = {
    "DGTD": "../../examples/dgtd/buried_cylinder/run.py",
    "DGTD_subgrid": "../../examples/dgtd_subgrid/buried_targets/run.py",
}


def _run_guide_block(guide, section, tmp_path, index=0):
    source = (GUIDES / f"{guide}.rst").read_text(encoding="utf-8")
    if section:
        source = source.split(f".. _{section}:", 1)[1]
    blocks = re.findall(
        r"^\.\. (code-block:: python|literalinclude:: .+)\n((?:[ \t]+.*\n|\n)*)", source, re.M
    )
    assert len(blocks) > index, f"Missing program in {guide} {section or ''}"
    directive, body = blocks[index]
    assert directive == "code-block:: python" and body.strip()
    code = dedent(body).strip() + "\n"
    if section is None and guide in ASCANS and index == 0:
        # Readers can copy the script from the RST itself. Keep it identical
        # to the packaged example, but always execute the text in the guide.
        assert code == (GUIDES / ASCANS[guide]).read_text(encoding="utf-8")
    local_packages = {"examples", "tests", "testing"}
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in local_packages
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] not in local_packages for alias in node.names)
    script = tmp_path / f"block_{index}.py"
    script.write_text(code, encoding="utf-8")
    # Use this checkout even when another editable installation exists.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, check=True, text=True, stdout=subprocess.PIPE
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "guide,section,outputs",
    [
        ("impedance_surfaces", None, ["cu.h5", "pec.h5"]),
        ("eigenmode_port", None, ["straight_waveguide.h5", "straight_waveguide_sparameters.csv"]),
        ("eigenmode_tracking", None, ["tracked.h5"]),
        ("DGTD", None, ["cylinder.h5"]),
        pytest.param("DGTD", "dgtd-planar-pulse", ["planar.h5"], marks=pytest.mark.slow),
        ("DGTD_subgrid", None, ["targets.h5"]),
        ("DGTD_subgrid", "dgtd-scan", ["survey.dgtd.scan.json"]),
        ("DGTD_API_reference", None, []),
        ("DGTD_migration", None, ["cells.vtkhdf", "dgtd.dgtd.vtkhdf", "coupled.dgtd.vtkhdf"]),
        pytest.param(
            "DGTD_migration",
            "solver-shared-model",
            ["yee.h5", "dgtd.h5", "coarse_yee.h5", "coarse_dgtd.h5"],
            marks=pytest.mark.slow,
        ),
    ],
)
def test_first_program_is_self_contained(guide, section, outputs, tmp_path):
    if guide.lower().startswith("dgtd"):
        pytest.importorskip("gmsh")
    result = _run_guide_block(guide, section, tmp_path)
    if guide == "DGTD_API_reference":
        assert "geometry_order=3" in result.stdout
        assert "field_order=3" in result.stdout
    for name in outputs:
        assert (tmp_path / name).stat().st_size > 0
    if section is None and guide in ASCANS:
        with h5py.File(tmp_path / outputs[0]) as out:
            _check_ascan(out, coupled=guide == "DGTD_subgrid")
        # The mesh and trace plot needs only the HDF5 file from the first block.
        _run_guide_block(guide, section, tmp_path, index=1)
    if guide == "eigenmode_port":
        with h5py.File(tmp_path / "straight_waveguide.h5") as out:
            shape = tuple(out.attrs["nx_ny_nz"])
            assert len(out["rxs"]) == 3
            for rx, x in zip(out["rxs"].values(), (0.11, 0.17, 0.23), strict=True):
                np.testing.assert_allclose(rx.attrs["Position"][:2], [x, 0.05])
                assert np.max(np.abs(rx["Ez"][:])) > 0
        snapshots = list((tmp_path / "straight_waveguide_snaps").glob("*.h5"))
        assert len(snapshots) == 12
        for path in snapshots:
            with h5py.File(path) as snapshot:
                assert snapshot["Ez"].shape == shape
    if section == "dgtd-scan":
        shots = json.loads((tmp_path / outputs[0]).read_text())["shots"]
        assert [shot["clear_rows"] for shot in shots] == [4, 3, 2]
        assert [shot["profile"] for shot in shots] == ["broadband", "compact", "none"]
    if guide == "DGTD_migration" and section is None:
        with h5py.File(tmp_path / "cells.vtkhdf") as cells:
            assert cells["VTKHDF/CellData/Material"].shape == (1, 30, 40)
        for filename, size in [("dgtd.dgtd.vtkhdf", [0.16, 0.12]), ("coupled.dgtd.vtkhdf", [0.064, 0.064])]:
            with h5py.File(tmp_path / filename) as mesh:
                np.testing.assert_allclose(np.ptp(mesh["VTKHDF/Points"][:, :2], axis=0), size)
        with h5py.File(tmp_path / "coupled.dgtd.vtkhdf") as patch:
            data = patch["VTKHDF/FieldData"]
            np.testing.assert_array_equal(data["yee_subgrid_lower"][:].ravel(), [12, 7, 0])
            np.testing.assert_array_equal(data["yee_subgrid_upper"][:].ravel(), [28, 23, 1])
    if section == "solver-shared-model":
        coarse = _probe_difference(tmp_path, "coarse_")
        fine = _probe_difference(tmp_path, "")
        # Compare physical probe traces over a common time interval, not indices.
        assert 0 <= fine < 0.005 and fine < 0.7 * coarse


def test_recorded_echo_errors_and_timings():
    """The published comparison can be checked without rerunning four P4 solves."""
    folder = ROOT / "examples" / "dgtd_subgrid" / "buried_targets" / "results"
    signals = np.genfromtxt(folder / "echoes.csv", delimiter=",", names=True)
    np.testing.assert_allclose(np.diff(signals["time_ns"]), 0.002)
    reference = signals["extra_fine_V_per_m"]
    with (folder / "summary.csv").open(encoding="utf-8", newline="") as file:
        rows = {row["case"]: row for row in csv.DictReader(file)}
    assert set(rows) == {"fdtd", "subgrid", "dgtd", "finer", "extra_fine"}
    for case, row in rows.items():
        delta = signals[f"{case}_V_per_m"] - reference
        error = 100 * np.linalg.norm(delta) / np.linalg.norm(reference)
        # The trace CSV stores nine significant digits.
        assert error == pytest.approx(float(row["relative_L2_percent"]), abs=1e-6)
        times = np.fromstring(row["wall_times_s"], sep=" ")
        assert np.all(times > 0)
        assert np.median(times) == pytest.approx(float(row["median_wall_s"]))


def _check_ascan(out, *, coupled):
    dg = out["dgtd"]
    assert dg.attrs["mode"] == "2D TMz" and dg.attrs["geometry_order"] == 2
    assert dg.attrs["order"] == 2
    assert dg.attrs["time_integrator"] == ("lts-verlet" if coupled else "lts-ab3")
    report = dg["mesh_refinement"]
    step = report["pass_1"]
    assert step.attrs["accepted"] and len(step["marked_centers"]) > 0
    assert report.attrs["base_mesh_sha256"] != dg.attrs["mesh_sha256"]
    assert step.attrs["candidate_mesh_sha256"] == dg.attrs["mesh_sha256"]

    vertices = dg["vertices"][:, :2]
    materials = dg["tri_names"].asstr()[:]
    assert set(materials) == {"free_space", "soil"}
    air = materials[dg["tri_group"][:]] == "free_space"
    air_points = vertices[dg["tri"][:][air].ravel()]
    if coupled:
        assert dg.attrs["interface_matching"] == "broadband"
        assert dg.attrs["interface_matching_rows"] == 4
        assert dg.attrs["host_dt"] == out.attrs["dt"] > dg.attrs["dt"]
        np.testing.assert_allclose(vertices.min(0), [0.10, 0.06])
        np.testing.assert_allclose(vertices.max(0), [0.26, 0.15])
        # The only air in the patch is a 15 mm radius void in the soil.
        np.testing.assert_allclose(air_points.min(0), [0.195, 0.075], atol=0.001)
        np.testing.assert_allclose(air_points.max(0), [0.225, 0.105], atol=0.001)
        source = out["srcs/src1"]
        centre = [0.15, 0.11]
    else:
        np.testing.assert_allclose(dg.attrs["pml_thickness_m"], [0.04, 0.04, 0] * 2)
        np.testing.assert_allclose(air_points.min(0), [0.0, 0.18], atol=1e-12)
        np.testing.assert_allclose(air_points.max(0), [0.36, 0.36])
        source = dg["line_sources/src1"]
        centre = [0.18, 0.10]
    pec = dg["edge_names"].asstr()[:][dg["edge_group"][:]] == "pec"
    points = vertices[dg["edge3"][:][pec].ravel()]
    # The standalone model also has a PEC boundary outside the PML.
    circle = points[((points > 0.04) & (points < 0.32)).all(axis=1)]
    assert len(circle) > 0
    np.testing.assert_allclose(np.linalg.norm(circle - centre, axis=1), 0.02)

    np.testing.assert_allclose(source.attrs["Position"][:2], [0.16, 0.20])
    np.testing.assert_allclose(out["rxs/rx1"].attrs["Position"][:2], [0.20, 0.20])
    field = out["rxs/rx1/Ez"]
    signal = field[:]
    assert signal.shape == (out.attrs["Iterations"],) and np.isfinite(signal).all()
    assert field.attrs["TimeSampleOffset"] == 0 and signal[0] == 0
    assert field.attrs["SampleInterval"] == out.attrs["dt"] > 0
    time_ns = np.arange(signal.size) * field.attrs["SampleInterval"] * 1e9
    assert abs(time_ns[-1] - 3.2) <= time_ns[1]
    # The direct pulse crosses 40 mm of air. A later positive return follows it.
    peak = np.argmax(np.abs(signal))
    assert 0.9 < time_ns[peak] < 1.1 and signal[peak] < 0
    assert signal[(time_ns > 1.6) & (time_ns < 2.1)].max() > 0.1 * abs(signal[peak])


def _probe_difference(folder, prefix):
    def read(solver):
        with h5py.File(folder / f"{prefix}{solver}.h5") as file:
            field = file["rxs/rx1/Ez"]
            t = field.attrs["TimeSampleOffset"] + np.arange(field.size) * field.attrs["SampleInterval"]
            return t, field[:]

    yee_t, yee = read("yee")
    dg_t, dg = read("dgtd")
    keep = (yee_t >= dg_t[0]) & (yee_t <= dg_t[-1])
    measured = yee[keep]
    residual = measured - np.interp(yee_t[keep], dg_t, dg)
    return np.linalg.norm(residual) / np.linalg.norm(measured)
