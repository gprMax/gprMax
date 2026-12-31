"""Ampere-loop currents on PMC symmetry walls.

A model with a PMC wall must reproduce the corresponding full model, in which
every source and conductor on the wall is whole. The mirrored full model needs
no wall treatment, so it is an independent reference for transmission-line
feeds and for ``Ix``/``Iy``/``Iz`` receivers placed on the wall.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.fields_outputs import store_outputs
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.receivers import Rx

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = Path(sys.executable).parent / "mpiexec"
MPIEXEC = str(LAUNCHER) if LAUNCHER.is_file() else shutil.which("mpiexec")
CELLS = 12
DL = np.array((0.002, 0.0025, 0.003))
WALLS = [
    ("x", ("y0",)),
    ("x", ("zmax",)),
    ("y", ("x0",)),
    ("y", ("zmax",)),
    ("z", ("xmax",)),
    ("z", ("y0",)),
    ("z", ("x0", "y0")),
    ("z", ("xmax", "ymax")),
]
WINDOW_WALLS = [
    ("x", ("ymax",)),
    ("y", ("x0",)),
    ("z", ("xmax",)),
    ("z", ("x0", "y0")),
]
# The drive stops in the middle of its pulse. The passive line's own window
# opens only after it has started to receive, and closes before the run ends.
DRIVE_WINDOW = (2e-11, 1.8e-10)
PASSIVE_WINDOW = (2.6e-10, 2.8e-10)


def _scene(
    polarisation, walls, full, source=gprMax.TransmissionLine, passive_line=False, **source_options
):
    """A wire fed at its centre, lying on every wall in ``walls``.

    ``passive_line`` puts an undriven transmission line in a second gap.
    """
    axis = "xyz".index(polarisation)
    cells = np.full(3, CELLS)
    feed = np.full(3, 5)
    inward = np.ones(3, dtype=int)
    for wall in walls:
        normal = "xyz".index(wall[0])
        if full:
            cells[normal], feed[normal] = 2 * CELLS, CELLS
        else:
            feed[normal] = 0 if wall.endswith("0") else CELLS
        inward[normal] = 1 if wall.endswith("0") else -1

    along = np.eye(3, dtype=int)[axis]
    remote = feed + 3 * inward
    faces = ("x0", "y0", "z0", "xmax", "ymax", "zmax")
    scene = gprMax.Scene()
    for obj in (
        gprMax.Domain(p1=tuple(cells * DL)),
        gprMax.Discretisation(p1=tuple(DL)),
        gprMax.TimeWindow(iterations=80),
        gprMax.OMPThreads(1),
        gprMax.PMLThickness(
            thickness=tuple(0 if face in walls and not full else 2 for face in faces)
        ),
        gprMax.Waveform(wave_type="gaussiandotnorm", amp=1, freq=6e9, id="pulse"),
        gprMax.Edge(
            p1=tuple((feed - 2 * along) * DL), p2=tuple((feed + 3 * along) * DL), material_id="pec"
        ),
        gprMax.Edge(p1=tuple(feed * DL), p2=tuple((feed + along) * DL), material_id="free_space"),
        source(
            p1=tuple(feed * DL),
            polarisation=polarisation,
            waveform_id="pulse",
            **(source_options or {"resistance": 50}),
        ),
        gprMax.Rx(p1=tuple((feed + along) * DL), id="wire", outputs=[f"I{polarisation}"]),
        gprMax.Rx(p1=tuple(remote * DL), id="remote", outputs=["Ex", "Ey", "Ez"]),
    ):
        scene.add(obj)
    if passive_line:
        gap = feed + 2 * along
        start, stop = PASSIVE_WINDOW
        for obj in (
            gprMax.Waveform(wave_type="gaussiandotnorm", amp=0, freq=6e9, id="silent"),
            gprMax.Edge(p1=tuple(gap * DL), p2=tuple((gap + along) * DL), material_id="free_space"),
            gprMax.TransmissionLine(
                p1=tuple(gap * DL),
                polarisation=polarisation,
                resistance=50,
                waveform_id="silent",
                start=start,
                stop=stop,
            ),
        ):
            scene.add(obj)
    if not full:
        for wall in walls:
            scene.add(gprMax.SymmetryBoundary(face=wall, type="pmc"))
    return scene


def _solve(output, polarisation, walls, full, backend=None, **scene_options):
    options = backend or {"cpu_precision": "double"}
    gprMax.run(
        scenes=[_scene(polarisation, walls, full, **scene_options)],
        n=1,
        outputfile=output,
        hide_progress_bars=True,
        log_level=40,
        **options,
    )
    return _read(output, polarisation)


def _read(output, polarisation):
    with h5py.File(output.with_suffix(".h5")) as f:
        receivers = {rx.attrs["Name"]: rx for rx in f["rxs"].values()}
        return {
            "wire current": receivers["wire"][f"I{polarisation}"][:],
            "line current": f["tls/tl1/Itotal"][:],
            "line voltage": f["tls/tl1/Vtotal"][:],
            "remote field": np.array([receivers["remote"][c][:] for c in ("Ex", "Ey", "Ez")]),
        }


def _solve_windowed(output, polarisation, walls, full, backend=None):
    """Return the results and both lines' incident voltage, current and times."""
    start, stop = DRIVE_WINDOW
    results = _solve(
        output,
        polarisation,
        walls,
        full,
        backend,
        passive_line=True,
        resistance=50,
        start=start,
        stop=stop,
    )
    with h5py.File(output.with_suffix(".h5")) as f:
        passive = f["tls/tl2"]
        results["passive line current"] = passive["Itotal"][:]
        results["passive line voltage"] = passive["Vtotal"][:]
        incident = passive["Vinc"][:]
        times = f.attrs["dt"] * np.arange(len(incident))
    return results, incident, times


def _assert_lines_stay_active(results, passive_incident, times):
    """Both lines keep responding outside their excitation windows."""
    np.testing.assert_array_equal(passive_incident, 0)
    before_start = times < PASSIVE_WINDOW[0]
    # The last sample is never written during the run.
    after_drive = np.flatnonzero(times > DRIVE_WINDOW[1])[1:-1]
    after_passive = np.flatnonzero(times > PASSIVE_WINDOW[1])[1:-1]
    for quantity in ("current", "voltage"):
        received = results[f"passive line {quantity}"]
        peak = np.max(np.abs(received))
        assert np.max(np.abs(received[before_start])) > 0.1 * peak > 0
        driven = results[f"line {quantity}"]
        for samples in (driven[after_drive], received[after_passive]):
            assert samples.size > 10
            assert np.count_nonzero(np.diff(samples)) > 0.9 * (samples.size - 1)


def _accelerator(request, backend):
    if backend == "metal":
        if sys.platform != "darwin":
            pytest.skip("Metal requires macOS")
        pytest.importorskip("Metal")
        return {"metal": [0]}
    if backend == "cuda":
        return {"gpu": [request.getfixturevalue("gpu_device")]}
    return {"opencl": [request.getfixturevalue("opencl_device")]}


def _assert_matches(actual, reference, tolerance):
    for name, expected in reference.items():
        scale = np.max(np.abs(expected))
        assert scale > 0, name
        np.testing.assert_allclose(
            actual[name], expected, rtol=0, atol=tolerance * scale, err_msg=name
        )


@pytest.mark.integration
@pytest.mark.parametrize("polarisation, walls", WALLS)
def test_transmission_line_on_pmc_wall_matches_full_model(tmp_path, polarisation, walls):
    reference = _solve(tmp_path / "full", polarisation, walls, full=True)
    actual = _solve(tmp_path / "wall", polarisation, walls, full=False)
    _assert_matches(actual, reference, 1e-12)


@pytest.mark.integration
def test_zero_resistance_port_on_maximum_pmc_wall_matches_full_model(tmp_path):
    impedance = []
    for full in (True, False):
        output = tmp_path / f"full_{full}"
        port = {"resistance": 0, "id": "feed"}
        gprMax.run(
            scenes=[_scene("z", ("xmax",), full, gprMax.VoltageSource, **port)],
            n=1,
            outputfile=output,
            hide_progress_bars=True,
            log_level=40,
            cpu_precision="double",
        )
        with h5py.File(output.with_suffix(".h5")) as f:
            impedance.append(f["ports/feed/Zin"][:])

    valid = np.isfinite(impedance[0])
    assert np.count_nonzero(valid) > 1
    np.testing.assert_allclose(impedance[1][valid], impedance[0][valid], rtol=1e-9)


@pytest.mark.integration
@pytest.mark.skipif(
    MPIEXEC is None or importlib.util.find_spec("mpi4py") is None,
    reason="requires mpi4py and an MPI launcher",
)
@pytest.mark.parametrize("ranks", ("2,1,1", "1,2,1"), ids=("across-wall", "along-wall"))
def test_two_ranks_on_pmc_wall_match_full_model(tmp_path, ranks):
    environment = os.environ.copy()
    environment.pop("MPI4PY_RC_FINALIZE", None)
    environment.pop("FI_PROVIDER", None)
    environment.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    environment.update(
        PYTHONPATH=str(ROOT) + os.pathsep + environment.get("PYTHONPATH", ""), OMP_NUM_THREADS="1"
    )
    result = subprocess.run(
        [MPIEXEC, "-n", "2", sys.executable, str(Path(__file__).resolve()), "wall", ranks],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    reference = _solve(tmp_path / "full", "z", ("x0",), full=True)
    _assert_matches(_read(tmp_path / "wall", "z"), reference, 1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ("cuda", "opencl", "metal"))
@pytest.mark.parametrize("polarisation, walls", WALLS)
def test_accelerator_transmission_line_on_pmc_wall(tmp_path, request, backend, polarisation, walls):
    options = _accelerator(request, backend)
    reference = _solve(tmp_path / "full", polarisation, walls, full=True)
    actual = _solve(tmp_path / "wall", polarisation, walls, full=False, backend=options)
    # Accelerators run in single precision by default.
    _assert_matches(actual, reference, 5e-6)


@pytest.mark.integration
@pytest.mark.parametrize("polarisation, walls", WINDOW_WALLS)
def test_windowed_and_passive_lines_on_pmc_wall_match_full_model(tmp_path, polarisation, walls):
    reference, *_ = _solve_windowed(tmp_path / "full", polarisation, walls, full=True)
    actual, incident, times = _solve_windowed(tmp_path / "wall", polarisation, walls, full=False)
    _assert_lines_stay_active(actual, incident, times)
    _assert_matches(actual, reference, 1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ("cuda", "opencl", "metal"))
@pytest.mark.parametrize("polarisation, walls", WINDOW_WALLS)
def test_accelerator_windowed_and_passive_lines_on_pmc_wall(
    tmp_path, request, backend, polarisation, walls
):
    options = _accelerator(request, backend)
    reference, *_ = _solve_windowed(tmp_path / "full", polarisation, walls, full=True)
    actual, incident, times = _solve_windowed(
        tmp_path / "wall", polarisation, walls, full=False, backend=options
    )
    _assert_lines_stay_active(actual, incident, times)
    _assert_matches(actual, reference, 5e-6)


def _grid(**symmetry_boundaries):
    grid = FDTDGrid()
    grid.nx, grid.ny, grid.nz = 6, 7, 8
    grid.dx, grid.dy, grid.dz = DL
    grid.symmetry_boundaries = symmetry_boundaries
    rng = np.random.default_rng(1)
    for name in ("Hx", "Hy", "Hz"):
        setattr(grid, name, rng.normal(size=(7, 8, 9)))
    return grid


@pytest.mark.unit
@pytest.mark.parametrize(
    "faces, position",
    [
        ({}, (0, 3, 3)),
        ({"x0": "pec"}, (0, 3, 3)),
        ({"xmax": "pmc"}, (0, 3, 3)),
        ({"x0": "pmc"}, (0, 0, 3)),
    ],
)
def test_loop_stays_open_on_a_domain_minimum_without_a_pmc_wall(faces, position):
    grid = _grid(**faces)
    assert grid.calculate_Iz(*position) == 0


@pytest.mark.unit
@pytest.mark.parametrize("component", ("Ix", "Iy", "Iz"))
def test_declared_wall_leaves_interior_currents_unchanged(component):
    position = (2, 3, 4)
    plain, walled = _grid(), _grid(x0="pmc", y0="pmc", z0="pmc", xmax="pmc")
    samples = []
    for grid in (plain, walled):
        receiver = Rx()
        receiver.coord = np.array(position)
        receiver.outputs = {component: np.zeros(1)}
        grid.rxs, grid.transmissionlines = [receiver], []
        store_outputs(grid, 0)
        samples.append(receiver.outputs[component][0])

    assert samples[0] == samples[1] != 0


if __name__ == "__main__":
    # Run under mpiexec by test_two_ranks_on_pmc_wall_match_full_model.
    gprMax.run(
        scenes=[_scene("z", ("x0",), full=False)],
        n=1,
        outputfile=sys.argv[1],
        mpi=[int(count) for count in sys.argv[2].split(",")],
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
    )
