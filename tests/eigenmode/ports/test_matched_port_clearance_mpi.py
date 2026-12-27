"""Two-rank matched ports on the first and last global Yee planes."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

import gprMax as g
from tests.eigenmode.ports.test_matched_port_clearance import _guide
from tests.eigenmode.ports.test_virtual_waveguide_compatibility import _use_legacy


def _solve(path, axis, drive, *, split=None, conflict=False, legacy=()):
    scene = _guide(axis, None, drive, exterior=split is not None and not legacy, fill="graded")
    for number in legacy:
        _use_legacy(scene, number)
    if conflict:
        # Only one rank sees the nonzero local PML thickness.
        objects = scene.single_use_objects
        index = next(i for i, obj in enumerate(objects) if isinstance(obj, g.PMLThickness))
        objects[index] = g.PMLThickness(thickness=(0, 0, 0, 2, 0, 0))
    g.run(
        scenes=[scene],
        outputfile=path,
        mpi=None if split is None else tuple(2 if a == split else 1 for a in range(3)),
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )


def _distributed(path, *args):
    launcher = shutil.which("mpiexec", path=str(Path(sys.executable).parent)) or shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("MPI launcher unavailable")
    pytest.importorskip("mpi4py")
    env = os.environ.copy()
    env.pop("MPI4PY_RC_FINALIZE", None)
    env.update(
        PYTHONPATH=os.pathsep.join(
            filter(None, (str(Path(__file__).resolve().parents[3]), env.get("PYTHONPATH")))
        ),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    return subprocess.run(
        [launcher, "-n", "2", sys.executable, __file__, str(path), *map(str, args)],
        env=env,
        capture_output=True,
        check=False,
        text=True,
        timeout=90,
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "axis,drive,split,legacy",
    [
        (0, 1, 0, ()),
        (1, 2, 2, ()),
        (2, 1, 0, ()),
        pytest.param(0, 1, 0, (1, 2), id="two-legacy"),
        pytest.param(1, 2, 2, (2,), id="legacy-source"),
        pytest.param(2, 1, 0, (2,), id="legacy-receiver"),
    ],
)
def test_mpi_guides_match_extended_serial_guide(tmp_path, axis, drive, split, legacy):
    result = _distributed(tmp_path / "end", axis, drive, split, *legacy)
    assert result.returncode == 0, result.stdout + result.stderr
    _solve(tmp_path / "extended", axis, drive)
    with h5py.File(tmp_path / "extended.h5") as expected, h5py.File(tmp_path / "end.h5") as actual:
        fields = [f"rxs/rx1/{name}" for name in expected["rxs/rx1"]]
        assert any(np.any(expected[path][:]) for path in fields)
        assert abs(expected[f"eigenmode_ports/port{3 - drive}/S"][0, 0]) > 0.1
        waves = [
            f"eigenmode_ports/port{number}/{name}"
            for number in (1, 2)
            for name in ("incident", "outgoing", "S")
        ]
        for path in fields + waves:
            reference = expected[path][:]
            assert np.all(np.isfinite(reference))
            np.testing.assert_allclose(
                actual[path][:], reference, rtol=1e-9, atol=1e-11 * np.max(np.abs(reference))
            )


@pytest.mark.integration
def test_mpi_rejects_pml_on_one_rank_before_modal_collectives(tmp_path):
    result = _distributed(tmp_path / "invalid", 0, 2, 0, "pml")
    assert result.returncode != 0
    assert "requires zero PML thickness" in result.stdout + result.stderr
    assert not (tmp_path / "invalid.h5").exists()


if __name__ == "__main__":
    _solve(
        Path(sys.argv[1]),
        int(sys.argv[2]),
        int(sys.argv[3]),
        split=int(sys.argv[4]),
        conflict="pml" in sys.argv[5:],
        legacy=tuple(int(port) for port in sys.argv[5:] if port != "pml"),
    )
