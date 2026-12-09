"""Real serial and two-rank scans: stepped names must match the recorded global positions."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

HELPER = Path(__file__).with_name("stepped_labels_probe.py")
LAUNCHER = Path(sys.executable).parent / "mpiexec"
LAUNCHER = str(LAUNCHER) if LAUNCHER.is_file() else shutil.which("mpiexec")
MODELS = 3
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(LAUNCHER is None, reason="MPI launcher unavailable"),
]


def run_scan(directory, step, start, geometry_fixed, *, mpi):
    directory.mkdir()
    command = [
        sys.executable,
        str(HELPER),
        "--directory",
        str(directory),
        f"--step={step}",
        f"--start={start}",
        f"--models={MODELS - start + 1}",
    ]
    if geometry_fixed:
        command.append("--geometry-fixed")
    if mpi:
        command = [LAUNCHER, "-n", "2", *command, "--mpi"]
    environment = os.environ.copy()
    environment.pop("MPI4PY_RC_FINALIZE", None)
    environment.update(FI_PROVIDER="shm", OMP_NUM_THREADS="1", MPLCONFIGDIR=str(directory / "mpl"))
    result = subprocess.run(command, capture_output=True, text=True, timeout=300, env=environment)
    assert result.returncode == 0, result.stdout + result.stderr


def expected_x(start_x, step, model):
    return (start_x if step > 0 else 24 - start_x) + model * step


def check_names_and_positions(output, step, model):
    sources = [output["srcs"][name].attrs for name in sorted(output["srcs"])]
    assert [(s["Type"], s["GridPosition"][0]) for s in sources] == [
        ("HertzianDipole", expected_x(6, step, model)),
        ("MagneticDipole", expected_x(7, step, model)),
    ]
    for source in sources:
        x, y, z = source["GridPosition"]
        assert source["ID"] == f"{source['Type']}({x},{y},{z})"

    receivers = [output["rxs"][f"rx{n}"].attrs for n in (1, 2, 3, 4)]
    assert [r["BuildIndex"] for r in receivers] == [0, 1, 2, 3]
    assert [r["NameKind"] for r in receivers] == ["generated", "user", "generated", "generated"]
    assert [r["GridPosition"][0] for r in receivers] == [
        expected_x(start_x, step, model) for start_x in (8, 9, 10, 14)
    ]
    assert receivers[1]["Name"] == "probe"
    for receiver in (receivers[0], receivers[2], receivers[3]):
        x, y, z = receiver["GridPosition"]
        assert receiver["Name"] == f"Rx({x},{y},{z})"


def compare(serial, distributed):
    assert sorted(distributed.attrs) == sorted(serial.attrs), serial.name
    for attr in serial.attrs:
        np.testing.assert_array_equal(distributed.attrs[attr], serial.attrs[attr], err_msg=attr)
    if isinstance(serial, h5py.Group):
        assert sorted(distributed) == sorted(serial), serial.name
        for name in serial:
            compare(serial[name], distributed[name])
    elif serial.dtype.kind == "f":
        np.testing.assert_allclose(distributed[...], serial[...], rtol=1e-5, atol=1e-12)
    else:
        np.testing.assert_array_equal(distributed[...], serial[...])


def check_same_output(serial, distributed):
    assert distributed.attrs["ReceiverLayout"] == serial.attrs["ReceiverLayout"]
    for group in ("srcs", "rxs"):
        compare(serial[group], distributed[group])
    # Guard against comparing two empty traces
    assert np.abs(distributed["rxs/rx1/Ez"][...]).max() > 0


@pytest.mark.parametrize("geometry_fixed", [False, True], ids=["rebuild", "reuse"])
@pytest.mark.parametrize("start", [1, 2], ids=["fresh", "restart"])
@pytest.mark.parametrize("step", [4, -4], ids=["positive", "negative"])
def test_stepped_names_match_between_serial_and_mpi(tmp_path, step, start, geometry_fixed):
    serial, distributed = tmp_path / "serial", tmp_path / "mpi"
    run_scan(serial, step, start, geometry_fixed, mpi=False)
    run_scan(distributed, step, start, geometry_fixed, mpi=True)

    for model in range(start - 1, MODELS):
        filename = f"result{model + 1}.h5"
        with h5py.File(serial / filename) as left, h5py.File(distributed / filename) as right:
            check_names_and_positions(left, step, model)
            check_names_and_positions(right, step, model)
            check_same_output(left, right)
