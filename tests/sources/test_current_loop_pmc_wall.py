"""Ampere-loop currents on PMC symmetry walls.

A model with a PMC wall must reproduce the corresponding full model, in which
every source and conductor on the wall is whole. The mirrored full model needs
no wall treatment, so it is an independent reference for transmission-line
feeds and for ``Ix``/``Iy``/``Iz`` receivers placed on the wall.
"""

import sys

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.fields_outputs import store_outputs
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.receivers import Rx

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


def _scene(polarisation, walls, full):
    """A wire fed by a transmission line, lying on every wall in ``walls``."""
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
        gprMax.TransmissionLine(
            p1=tuple(feed * DL), polarisation=polarisation, resistance=50, waveform_id="pulse"
        ),
        gprMax.Rx(p1=tuple((feed + along) * DL), id="wire", outputs=[f"I{polarisation}"]),
        gprMax.Rx(p1=tuple(remote * DL), id="remote", outputs=["Ex", "Ey", "Ez"]),
    ):
        scene.add(obj)
    if not full:
        for wall in walls:
            scene.add(gprMax.SymmetryBoundary(face=wall, type="pmc"))
    return scene


def _solve(output, polarisation, walls, full, **backend):
    options = backend or {"cpu_precision": "double"}
    gprMax.run(
        scenes=[_scene(polarisation, walls, full)],
        n=1,
        outputfile=output,
        hide_progress_bars=True,
        log_level=40,
        **options,
    )
    with h5py.File(output.with_suffix(".h5")) as f:
        receivers = {rx.attrs["Name"]: rx for rx in f["rxs"].values()}
        return {
            "wire current": receivers["wire"][f"I{polarisation}"][:],
            "line current": f["tls/tl1/Itotal"][:],
            "line voltage": f["tls/tl1/Vtotal"][:],
            "remote field": np.array([receivers["remote"][c][:] for c in ("Ex", "Ey", "Ez")]),
        }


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


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ("cuda", "opencl", "metal"))
@pytest.mark.parametrize("polarisation, walls", WALLS)
def test_accelerator_transmission_line_on_pmc_wall(tmp_path, request, backend, polarisation, walls):
    if backend == "metal":
        if sys.platform != "darwin":
            pytest.skip("Metal requires macOS")
        pytest.importorskip("Metal")
        device = 0
    else:
        device = request.getfixturevalue("gpu_device" if backend == "cuda" else "opencl_device")
    reference = _solve(tmp_path / "full", polarisation, walls, full=True)
    actual = _solve(
        tmp_path / "wall",
        polarisation,
        walls,
        full=False,
        **{"gpu" if backend == "cuda" else backend: [device]},
    )
    # Accelerators run in single precision by default.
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
