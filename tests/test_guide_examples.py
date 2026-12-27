"""Run each introductory program directly from its published source in a clean directory."""

import ast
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


@pytest.mark.integration
@pytest.mark.parametrize(
    "guide,outputs",
    [
        ("impedance_surfaces", ["cu.h5", "pec.h5"]),
        ("eigenmode_port", ["guide.h5", "guide_sparameters.csv"]),
        ("eigenmode_tracking", ["tracked.h5"]),
        pytest.param("DGTD", ["small_cavity.h5"], marks=pytest.mark.slow),
        pytest.param("DGTD_2D", ["planar.h5"], marks=pytest.mark.slow),
        ("DGTD_subgrid", ["sphere_native.h5"]),
        ("dgtd_scan", ["survey.dgtd.scan.json"]),
        pytest.param("solver_api", ["yee.h5", "dgtd.h5"], marks=pytest.mark.slow),
    ],
)
def test_first_program_is_self_contained(guide, outputs, tmp_path):
    if guide.lower().startswith("dgtd") or guide == "solver_api":
        pytest.importorskip("gmsh")
    source = (GUIDES / f"{guide}.rst").read_text(encoding="utf-8")
    match = re.search(r"^\.\. code-block:: python\n\n((?:[ \t]+.*\n|\n)+)", source, re.M)
    assert match and "literalinclude::" not in source[:match.start()]
    code = dedent(match[1])
    local_packages = {"examples", "tests", "testing"}
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in local_packages
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] not in local_packages for alias in node.names)
    script = tmp_path / "first_run.py"
    script.write_text(code, encoding="utf-8")
    # A subprocess in the temporary directory must use this checkout even
    # when another editable installation exists in the development environment.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, check=True)
    for name in outputs:
        assert (tmp_path / name).stat().st_size > 0
    if guide == "dgtd_scan":
        shots = json.loads((tmp_path / outputs[0]).read_text())["shots"]
        assert [shot["clear_rows"] for shot in shots] == [4, 3, 2]
        assert [shot["profile"] for shot in shots] == ["broadband", "compact", "none"]
    if guide == "solver_api":
        coarse = _probe_difference(tmp_path, "coarse_")
        fine = _probe_difference(tmp_path, "")
        # Compare physical probe traces over a common time interval, not indices.
        assert 0 <= fine < 0.005 and fine < 0.7 * coarse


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
