"""The HSG surfaces must not turn a static field into one that grows in time.

A static E field is the gradient of a potential. Its Yee circulation is zero, so
no H may build up. If a surface hands over a tangential field with circulation,
the total magnetic flux out of some Yee cell changes at every step. The same
holds for static H and electric charge. The unit tests check that condition
exactly on both surfaces, and the solve checks its effect.
"""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.subgrids.surface_transfer import InnerSurfaceTransfer, edge_weights, node_weights

AXES = "xyz"
SPACING = (1.0, 1.5, 0.7)


def gradient(potential, spacing, magnetic):
    """Field components on Yee-shaped arrays (one sample larger than the cells).

    E nodes are cell corners and H nodes are cell centres, so H edges start at
    index one: edge q joins cells q - 1 and q.
    """
    field = []
    for axis in range(3):
        values = np.zeros_like(potential)
        target = [slice(None)] * 3
        target[axis] = slice(1, None) if magnetic else slice(None, -1)
        values[tuple(target)] = np.diff(potential, axis=axis) / spacing[axis]
        field.append(values)
    return field


def divergence(field, spacing, magnetic):
    """Charge at the nodes of the opposite family, away from the array ends."""
    total = 0
    for axis in range(3):
        # H flux through a cell uses faces q and q + 1; E charge uses q - 1 and q.
        change = np.diff(field[axis], axis=axis) / spacing[axis]
        inner = [slice(1, -2) if magnetic else slice(2, -1)] * 3
        inner[axis] = slice(1, -1)
        total = total + change[tuple(inner)]
    return total


def assert_no_charge(field, spacing, magnetic):
    largest = max(abs(values).max() for values in field)
    assert largest > 0.1
    assert abs(divergence(field, spacing, magnetic)).max() < 1e-10 * largest / min(spacing)


def unit_grid(shape, spacing):
    """Grid of one material whose curl coefficients are the inverse cell sizes."""
    coefficients = np.array([[1.0, *(1 / d for d in spacing), 0.0]])
    names = {name + axis: np.zeros(shape) for name in "EH" for axis in AXES}
    lookup = {name: i for i, name in enumerate(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"))}
    return dict(
        updatecoeffsE=coefficients,
        updatecoeffsH=coefficients,
        ID=np.zeros((6, *shape), np.uint32),
        IDlookup=lookup,
        **names,
    )


@pytest.fixture
def model(coupled_grids):
    """Factory for a coupled pair with unit coefficients and unequal cell sizes."""

    def _make(ratio=3, order=1, filtered=True):
        pair = coupled_grids(ratio=ratio, interpolation=order, filtered=filtered, filter=filtered)
        for grid, spacing in ((pair.main, SPACING), (pair.sub, [d / ratio for d in SPACING])):
            for name, value in unit_grid(grid.Ex.shape, spacing).items():
                setattr(grid, name, value)
            grid.dl = np.array(spacing)
        return pair

    return _make


@pytest.mark.unit
@pytest.mark.parametrize("ratio", [3, 5, 7])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
def test_edge_weights_are_differences_of_the_node_weights(ratio, order):
    source = np.arange(8.0)
    nodes = node_weights(source, np.arange(7 * ratio + 1) / ratio, order)
    potential = np.random.default_rng(0).normal(size=8)
    np.testing.assert_allclose(
        edge_weights(nodes, ratio) @ np.diff(potential), np.diff(nodes @ potential) * ratio, atol=1e-11
    )


@pytest.mark.unit
@pytest.mark.parametrize("static", ["E", "H"])
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("ratio,order", [(3, 1), (5, 1), (7, 1), (3, 2), (3, 3), (5, 5)])
def test_inner_surface_adds_no_charge(model, static, filtered, ratio, order):
    pair = model(ratio, order, filtered)
    main, fine = pair.main, pair.sub
    potential = np.random.default_rng(1).normal(size=main.Ex.shape)
    fields = gradient(potential, SPACING, magnetic=static == "H")
    transfer = InnerSurfaceTransfer(fine, SPACING, np.float64)
    samples = SimpleNamespace(**dict((transfer.electric if static == "E" else transfer.magnetic)(fields)))
    other = "H" if static == "E" else "E"
    (fine.update_magnetic_is if static == "E" else fine.update_electric_is)(samples)
    changed = [getattr(fine, other + axis) for axis in AXES]
    assert_no_charge(changed, fine.dl, magnetic=other == "H")


@pytest.mark.unit
@pytest.mark.parametrize("static", ["E", "H"])
@pytest.mark.parametrize("ratio", [1, 3, 5])
def test_outer_surface_adds_no_charge(model, static, ratio):
    pair = model(ratio, 1, False)
    main, fine = pair.main, pair.sub
    potential = np.random.default_rng(2).normal(size=fine.Ex.shape)
    for axis, values in zip(AXES, gradient(potential, fine.dl, magnetic=static == "H")):
        setattr(fine, static + axis, values)
    other = "H" if static == "E" else "E"
    (fine.update_magnetic_os if static == "E" else fine.update_electric_os)(main)
    changed = [getattr(main, other + axis) for axis in AXES]
    assert_no_charge(changed, main.dl, magnetic=other == "H")


def _magnetic_history(path, subgrid):
    d = 0.003
    scene = gprMax.Scene()
    for obj in (
        gprMax.Domain(p1=(22 * d,) * 3),
        gprMax.Discretisation(p1=(d,) * 3),
        gprMax.TimeWindow(iterations=300),
        gprMax.PMLThickness(thickness=4),
        gprMax.OMPThreads(n=1),
        # A Gaussian current leaves two static charges at the ends of the dipole.
        gprMax.Waveform(wave_type="gaussian", amp=1, freq=4e9, id="pulse"),
        gprMax.HertzianDipole(polarisation="z", p1=(5 * d, 11 * d, 11 * d), waveform_id="pulse"),
        gprMax.Rx(p1=(17 * d, 10 * d, 11 * d)),
    ):
        scene.add(obj)
    if subgrid:
        scene.add(gprMax.SubGridHSG(p1=(9 * d,) * 3, p2=(13 * d,) * 3, ratio=3, id="empty"))
    gprMax.run(
        scenes=[scene], outputfile=path, subgrid=subgrid, cpu_precision="double", hide_progress_bars=True, log_level=40
    )
    with h5py.File(path.with_suffix(".h5")) as output:
        return np.stack([output[f"rxs/rx1/H{axis}"][()] for axis in AXES])


@pytest.mark.integration
def test_empty_subgrid_does_not_make_the_magnetic_field_grow(tmp_path):
    plain = _magnetic_history(tmp_path / "plain", False)
    empty = _magnetic_history(tmp_path / "empty", True)
    peak = abs(plain).max()
    late = slice(200, 300)
    assert abs(plain[:, late]).max() < 0.01 * peak
    assert abs(empty[:, late] - plain[:, late]).max() < 0.002 * peak
