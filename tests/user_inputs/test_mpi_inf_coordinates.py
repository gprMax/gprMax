"""Check symbolic 2D domain faces through a real two-rank field solve."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
MPIEXEC = shutil.which("mpiexec", path=str(Path(sys.executable).parent)) or shutil.which("mpiexec")


@pytest.mark.integration
@pytest.mark.skipif(
    MPIEXEC is None or importlib.util.find_spec("mpi4py") is None,
    reason="requires mpi4py and an MPI launcher",
)
@pytest.mark.parametrize(
    "mode,edge,material,polarisation,field,layer",
    [("TE", "edge", "pec", "x", "Ex", 1), ("TM", "magnetic_edge", "pmc", "z", "Hx", 0)],
)
def test_inf_reaches_global_face(tmp_path, mode, edge, material, polarisation, field, layer):
    model = tmp_path / "line.in"
    model.write_text(
        f"""#domain_mode: {mode}
#domain: 0.032 0.016 inf
#dx_dy_dz: 0.001 0.001 0.001
#time_window: 160
#pml_cells: 0
#omp_threads: 1
#waveform: ricker 1 5e9 pulse
#hertzian_dipole: {polarisation} 0.024 0.010 inf pulse
#{edge}: 0.002 0.006 inf inf 0.006 inf {material}
#rx: 0.024 0.006 inf on_edge {field}
#rx: 0.024 0.008 inf nearby {field}
#rx: inf 0.008 inf terminal {field}
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("MPI4PY_RC_FINALIZE", None)
    env.update(PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run(
        [MPIEXEC, "-n", "2", sys.executable, "-m", "gprMax", str(model), "--mpi", "2", "1", "1"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    # The seam is at x = 16 mm. On the second rank the conductor must
    # suppress its tangential component, but the nearby field must be live.
    with h5py.File(model.with_suffix(".h5")) as output:
        on_edge = output[f"rxs/rx1/{field}"][:]
        nearby = output[f"rxs/rx2/{field}"][:]
        assert on_edge.shape == nearby.shape == (160,)
        assert np.isfinite(nearby).all() and np.any(nearby != 0)
        np.testing.assert_array_equal(on_edge, 0)
        np.testing.assert_array_equal(output["rxs/rx3"].attrs["GridPosition"], (32, 8, layer))
