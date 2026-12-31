"""Run each introductory program directly from its published source in a clean directory."""

import ast
import csv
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


@pytest.mark.parametrize("solver", ["dgtd", "dgtd_subgrid"])
def test_dgtd_example_gallery(solver):
    gallery = (GUIDES / "DGTD_examples.rst").read_text(encoding="utf-8")
    root = ROOT / "examples" / solver
    index = (root / "README.md").read_text(encoding="utf-8")
    # Retired examples can leave ignored __pycache__ directories in an
    # existing checkout. Only folders with source or a guide are examples.
    cases = {
        folder.name
        for folder in root.iterdir()
        if not folder.name.startswith(("_", "."))
        and ((folder / "README.md").is_file() or any(folder.glob("*.py")))
    }
    assert cases == set(re.findall(r"\]\(([\w-]+)/\)", index))
    prefix = f"../../examples/{solver}/"
    assert cases == set(re.findall(rf"{re.escape(prefix)}([\w-]+)/README\.md>", gallery))
    for name in sorted(cases):
        folder = root / name
        case_prefix = f"{prefix}{name}/"
        readme = (folder / "README.md").read_text(encoding="utf-8")
        runner = next(p for p in (folder / "run.py", folder / "run_dgtd.py") if p.is_file())
        assert case_prefix + runner.name + ">" in gallery
        assert f"examples.{solver}.{folder.name}.{runner.stem}" in readme
        plots = re.findall(r"!\[[^]]+\]\(([^)]+\.png)\)", readme)
        assert any("mesh" not in plot and case_prefix + plot + ">" in gallery for plot in plots), folder
        for plot in plots:
            with (folder / plot).open("rb") as image:
                assert image.read(8) == b"\x89PNG\r\n\x1a\n"


def _guide_block(guide, section, index=0, *, language="python"):
    source = (GUIDES / f"{guide}.rst").read_text(encoding="utf-8")
    if section:
        source = source.split(f".. _{section}:", 1)[1]
    blocks = re.findall(
        rf"^\.\. (code-block:: {language}|literalinclude:: .+)\n((?:[ \t]+.*\n|\n)*)", source, re.M
    )
    assert len(blocks) > index, f"Missing program in {guide} {section or ''}"
    directive, body = blocks[index]
    assert directive == f"code-block:: {language}" and body.strip()
    return dedent(body).strip() + "\n"


@pytest.mark.parametrize(
    "guide", ["impedance_surfaces", "eigenmode_port", "eigenmode_tracking", "DGTD_subgrid"]
)
def test_starter_download_matches_first_program(guide):
    source = (GUIDES / f"{guide}.rst").read_text(encoding="utf-8")
    intro = source.split(".. code-block:: python", 1)[0]
    link = re.search(r":download:`([^<>]+\.py) <([^<>]+\.py)>`", intro)
    assert link, f"Missing starter download in {guide}"
    script = GUIDES / link[2]
    assert script.name == link[1]
    assert script.read_text(encoding="utf-8") == _guide_block(guide, None)


def _apply_guide_diff(code, section, index, *, guide="DGTD_migration", reverse=False):
    """Apply the guide's changed lines, checking each removed block occurs exactly once."""
    changes = _guide_block(guide, section, index, language="diff")
    for group in changes.strip().split("\n\n"):
        lines = group.splitlines()
        assert all(line.startswith(("- ", "+ ")) for line in lines)
        old = "".join(line[2:] + "\n" for line in lines if line.startswith("- "))
        new = "".join(line[2:] + "\n" for line in lines if line.startswith("+ "))
        if reverse:
            old, new = new, old
        assert old and code.count(old) == 1, f"Unmatched change in {section}: {old}"
        code = code.replace(old, new)
    return code


def _run_program(code, tmp_path, *args):
    local_packages = {"examples", "tests", "testing"}
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in local_packages
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] not in local_packages for alias in node.names)
    script = tmp_path / "block.py"
    script.write_text(code, encoding="utf-8")
    # Use this checkout even when another editable installation exists.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, str(script), *args], cwd=tmp_path, env=env, check=True, text=True, stdout=subprocess.PIPE
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "guide,section,outputs",
    [
        ("impedance_surfaces", None, ["cu.h5", "pec.h5"]),
        ("eigenmode_port", None, ["straight_waveguide.h5", "straight_waveguide_sparameters.csv"]),
        ("eigenmode_tracking", None, ["tracked.h5"]),
        ("DGTD_subgrid", None, ["targets.h5"]),
        ("DGTD_API_reference", "dgtd-api-reference", []),
    ],
)
def test_first_program_is_self_contained(guide, section, outputs, tmp_path):
    if guide.lower().startswith("dgtd"):
        pytest.importorskip("gmsh")
    code = _guide_block(guide, section)
    result = _run_program(code, tmp_path)
    if guide == "impedance_surfaces":
        _run_program(_apply_guide_diff(code, section, 0, guide=guide), tmp_path)
        comparison = _run_program(_guide_block(guide, section, 1), tmp_path)
        assert "Peak change (V/m)" in comparison.stdout
    if guide == "eigenmode_tracking":
        diagnostics = _run_program(_guide_block(guide, section, 1), tmp_path)
        assert diagnostics.stdout.count("All numerical checks passed True") == 2
        assert diagnostics.stdout.count("Unresolved intervals 0") == 2
    if section == "dgtd-api-reference":
        assert "geometry_order=3" in result.stdout
        assert "field_order=3" in result.stdout
    for name in outputs:
        assert (tmp_path / name).stat().st_size > 0
    if section is None and guide == "DGTD_subgrid":
        with h5py.File(tmp_path / outputs[0]) as out:
            _check_ascan(out, coupled=True)
        _run_program(_guide_block("DGTD_surveys", "dgtd-target-plots"), tmp_path)
    if guide == "eigenmode_port":
        _run_program(_guide_block(guide, section, 1), tmp_path)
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


@pytest.mark.integration
@pytest.mark.slow
def test_migration_free_space(tmp_path):
    pytest.importorskip("gmsh")
    section = "solver-shared-model"
    yee = _guide_block("DGTD_migration", section)
    dgtd = _apply_guide_diff(yee, section, 0)
    compare = _guide_block("DGTD_migration", section, 1)
    for code in (yee, dgtd, compare):
        _run_program(code, tmp_path)
    for code in (yee, dgtd):
        _run_program(_apply_guide_diff(code, section, 1), tmp_path)
    _run_program(_apply_guide_diff(compare, section, 2), tmp_path)
    coarse = _probe_difference(tmp_path, "coarse_")
    fine = _probe_difference(tmp_path, "")
    assert 0 <= fine < 0.005 and fine < 0.7 * coarse


@pytest.mark.integration
def test_migration_mesh_previews(tmp_path):
    pytest.importorskip("gmsh")
    section = "solver-migration"
    yee = _guide_block("DGTD_migration", section)
    for code in (yee, _apply_guide_diff(yee, section, 0), _apply_guide_diff(yee, section, 1)):
        preview = code.replace("geometry_only=False", "geometry_only=True")
        _run_program(preview.replace("geometry_order=2", "geometry_order=1"), tmp_path)
    assert not list(tmp_path.glob("*.h5"))
    with h5py.File(tmp_path / "cells.vtkhdf") as cells:
        assert cells["VTKHDF/CellData/Material"].shape == (1, 30, 40)
    for filename, size in [("dgtd.dgtd.vtkhdf", [0.16, 0.12]), ("coupled.dgtd.vtkhdf", [0.064, 0.064])]:
        with h5py.File(tmp_path / filename) as mesh:
            np.testing.assert_allclose(np.ptp(mesh["VTKHDF/Points"][:, :2], axis=0), size)
    with h5py.File(tmp_path / "coupled.dgtd.vtkhdf") as patch:
        data = patch["VTKHDF/FieldData"]
        np.testing.assert_array_equal(data["yee_subgrid_lower"][:].ravel(), [12, 7, 0])
        np.testing.assert_array_equal(data["yee_subgrid_upper"][:].ravel(), [28, 23, 1])


@pytest.mark.integration
def test_migrate_yee_cylinder(tmp_path):
    pytest.importorskip("gmsh")
    section = "solver-migration"
    yee = _guide_block("DGTD_migration", section)
    dgtd = _apply_guide_diff(yee, section, 0)
    coupled = _apply_guide_diff(yee, section, 1)
    for script in (yee, dgtd, coupled):
        _run_program(script, tmp_path)

    _run_program(_apply_guide_diff(yee, section, 2), tmp_path)
    _run_program(_apply_guide_diff(coupled, section, 3), tmp_path)
    _run_program(_guide_block("DGTD_migration", section, 1), tmp_path)

    for index, code in enumerate((dgtd, coupled)):
        assert _apply_guide_diff(code, section, index, reverse=True) == yee
    _run_program(_apply_guide_diff(yee, section, 4), tmp_path)
    _run_program(_guide_block("DGTD_migration", section, 2), tmp_path)

    traces = {}
    for name in ("fdtd", "dgtd", "yee_empty", "coupled_empty", "coupled", "yee_restored"):
        with h5py.File(tmp_path / f"{name}.h5") as out:
            trace = out["rxs/rx1/Ez"][:]
            assert np.isfinite(trace).all() and np.any(trace)
            traces[name] = trace
            if name in ("fdtd", "yee_empty", "yee_restored"):
                assert "dgtd" not in out
            else:
                settings = out["dgtd"].attrs
                assert settings["order"] == 2
                assert settings["time_integrator"] == ("lts-ab3" if name == "dgtd" else "lts-verlet")
    # The PEC cylinder attenuates the transmitted pulse in both setups.
    for target, control in (("fdtd", "yee_empty"), ("coupled", "coupled_empty")):
        assert np.max(np.abs(traces[target])) < np.max(np.abs(traces[control]))
    np.testing.assert_allclose(traces["yee_restored"], traces["fdtd"])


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


@pytest.mark.integration
def test_dgtd_plane_wave_and_rcs(tmp_path):
    """The excitation and scattering pages describe the same two nested boxes."""
    code = [
        "import gprMax as g",
        "region = g.DGTDDomain((0.162,) * 3)",
        "region.add(g.DGTDMesh(max_frequency=6e9))",
        _guide_block("DGTD_plane_wave", "dgtd-scattered-plane-wave"),
        _guide_block("DGTD_NTFF", "dgtd-rcs"),
        "assert len(region.make_spec().solid_cad['planes']) == 12",
    ]
    _run_program("\n".join(code), tmp_path)


@pytest.mark.integration
def test_dgtd_lumped_gap_and_circuit_examples(tmp_path):
    """Each documented circuit must accept each documented 3D gap."""
    common = _guide_block("DGTD_lumped", "dgtd-terminal-geometry")
    code = ["import gprMax as g"]
    for geometry in ("dgtd-volume-gap", "dgtd-sheet-gap", "dgtd-feed-physics"):
        gap = _guide_block("DGTD_lumped", geometry)
        for circuit in ("dgtd-voltage-feed", "dgtd-line-feed", "dgtd-network-feed"):
            code.extend([
                "region = g.DGTDDomain(p1=(0, 0, 0), p2=(0.08,) * 3)",
                common,
                gap,
                _guide_block("DGTD_lumped", circuit),
                "spec = region.make_spec()",
            ])
            if geometry == "dgtd-sheet-gap":
                code.append("assert list(spec.terminal_sheets) == ['feed_gap']")
            elif geometry == "dgtd-volume-gap":
                code.append("assert 'feed_gap' in spec.materials")
            else:
                code.append("assert len(spec.terminal_columns) == 1")
    _run_program("\n".join(code), tmp_path)


@pytest.mark.integration
def test_dgtd_pipe_starter(tmp_path):
    pytest.importorskip("gmsh")
    guide = (GUIDES / "DGTD.rst").read_text(encoding="utf-8")
    runner = ROOT / "examples/dgtd/buried_pipe/run.py"
    assert f":download:`run.py <../../{runner.relative_to(ROOT).as_posix()}>`" in guide
    command = _guide_block("DGTD", None, language="console").split()
    assert command[:3] == ["python", "-m", "examples.dgtd.buried_pipe.run"]
    _run_program(runner.read_text(encoding="utf-8"), tmp_path, *command[3:])
    folder = tmp_path / "runs/centre"
    for name in ("center_trace.csv", "picks.csv", "trace.png"):
        assert (folder / name).stat().st_size > 0
    with h5py.File(folder / "pipe.h5") as out:
        _check_ascan(out, coupled=False)
    result = _run_program(_guide_block("DGTD", "dgtd-ascan", 1), tmp_path)
    assert float(result.stdout.split("Return time (ns) ")[1].split()[0]) == pytest.approx(1.85, abs=0.03)


def _check_ascan(out, *, coupled):
    dg = out["dgtd"]
    assert dg.attrs["mode"] == "2D TMz"
    assert dg.attrs["geometry_order"] == dg.attrs["order"] == (2 if coupled else 1)
    assert dg.attrs["time_integrator"] == ("lts-verlet" if coupled else "lts-ab3")
    if coupled:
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
        np.testing.assert_allclose(air_points.max(0), [0.36, 0.30])
        source = dg["line_sources/src1"]
        centre = [0.18, 0.10]
    pec = dg["edge_names"].asstr()[:][dg["edge_group"][:]] == "pec"
    points = vertices[dg["edge3" if coupled else "edge"][:][pec].ravel()]
    # The standalone model also has a PEC boundary outside the PML.
    circle = points[((points > 0.04) & (points < [0.32, 0.26])).all(axis=1)]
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
